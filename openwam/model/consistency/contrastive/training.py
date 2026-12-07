"""Joint teacher calibration, distributed training, evaluation, and resume."""
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from .data import CachedTransitions, TaskBatchSampler, atomic_json, file_digest
from .model import ContrastiveTeacher, TeacherConfig
from .objective import DistanceWeights, objective, select_candidates, weighted_nce


def atomic_save(value, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def loader_for(dataset, config, *, rank=0, world=1, epoch=0, start_step=0, steps=None, seed=None):
    sampler = TaskBatchSampler(dataset, config["global_batch_size"], config["tasks_per_batch"],
                               config["seed"] if seed is None else seed, rank, world, steps, epoch, start_step)
    return DataLoader(dataset, batch_sampler=sampler, num_workers=config["workers"],
                      pin_memory=True, generator=torch.Generator().manual_seed(config["seed"] + rank))


def global_batch(batch, device, world):
    result = {}
    for key, value in batch.items():
        value = value.to(device, non_blocking=True)
        if device.type == "cpu" and value.is_floating_point():
            value = value.float()
        if world > 1:
            pieces = [torch.empty_like(value) for _ in range(world)]
            dist.all_gather(pieces, value)
            value = torch.cat(pieces)
        result[key] = value
    return result


def candidates_for(batch, anchors, config, seed):
    return select_candidates(batch, anchors, count=config["count"], same_task=config["same_task"],
                             generator=torch.Generator().manual_seed(seed))


def weights_for(weights, batch, anchors, candidates, valid):
    wa, wz = weights(batch["actions"][anchors], batch["actions"][candidates],
                     batch["future"][anchors], batch["future"][candidates])
    return wa * valid, wz * valid


@torch.no_grad()
def calibrate(config, device):
    dataset = CachedTransitions(config["cache_dir"], "train")
    train = config["training"]
    loader = loader_for(dataset, train, steps=config["calibration"]["batches"], seed=train["seed"] + 10000)
    batches = list(loader)
    channels = config["model"]["channels"]
    sums = torch.zeros(channels, dtype=torch.float64)
    squares = torch.zeros_like(sums)
    count = 0
    for batch in batches:
        future = batch["future"].double()
        sums += future.sum((0, 2, 3))
        squares += future.square().sum((0, 2, 3))
        count += len(future) * future.shape[-1] * future.shape[-2]
    weights = DistanceWeights(channels).to(device)
    std = (squares / count - (sums / count).square()).clamp_min(0).sqrt()
    weights.channel_std.copy_(std.to(device).clamp_min(weights.std_floor))
    distances = [[], [], []]
    for index, batch in enumerate(batches):
        batch = global_batch(batch, device, 1)
        anchors = torch.arange(len(batch["actions"]), device=device)
        ids, valid = candidates_for(batch, anchors, config["negatives"], train["seed"] + index)
        for values, target in zip(weights.distances(batch["actions"], batch["actions"][ids],
                                                   batch["future"], batch["future"][ids]), distances):
            target.append(values[valid].cpu())
    scales, summary = [], {}
    quantile = float(config["calibration"]["quantile"])
    if not 0 < quantile < 1:
        raise ValueError("Calibration quantile must lie in (0,1)")
    for name, chunks in zip(("motion", "gripper", "video"), distances):
        values = torch.cat(chunks)
        if not len(values):
            raise ValueError("No calibration negatives; increase windows/tasks in the cache")
        nonzero = values[values > 0]
        # A constant group contributes distance zero; its divisor has no effect.
        scale = torch.quantile(nonzero, quantile).item() if len(nonzero) else 1.
        scales.append(scale)
        summary[name] = {"d0": scale, "pairs": len(values), "zero_pairs": int((values == 0).sum()),
                         "constant": not bool(len(nonzero)), "median": values.median().item()}
    weights.scales.copy_(torch.tensor(scales, device=device))
    root = Path(config["output_dir"])
    root.mkdir(parents=True, exist_ok=True)
    saved = {"weights": weights.cpu().state_dict(), "summary": summary,
             "cache_identity": dataset.manifest["identity_key"], "quantile": quantile,
             "negatives": config["negatives"], "global_batch_size": train["global_batch_size"],
             "tasks_per_batch": train["tasks_per_batch"], "seed": train["seed"],
             "calibration_batches": config["calibration"]["batches"]}
    atomic_save(saved, root / "distance_stats.pt")
    atomic_json(root / "distance_stats.json", {k: v for k, v in saved.items() if k != "weights"})
    references = {key: torch.cat([batch[key] for batch in batches]) for key in batches[0]}
    atomic_save({"batch": references, "cache_identity": dataset.manifest["identity_key"]}, root / "reference.pt")
    print(json.dumps(summary), flush=True)
    return saved


def load_weights(config, device, cache_identity):
    path = Path(config["output_dir"]) / "distance_stats.pt"
    saved = torch.load(path, map_location="cpu", weights_only=False)
    expected = {"cache_identity": cache_identity, "quantile": config["calibration"]["quantile"],
                "negatives": config["negatives"], "global_batch_size": config["training"]["global_batch_size"],
                "tasks_per_batch": config["training"]["tasks_per_batch"], "seed": config["training"]["seed"],
                "calibration_batches": config["calibration"]["batches"]}
    if any(saved[key] != value for key, value in expected.items()):
        raise ValueError("Distance calibration does not match cache/sampling config; recalibrate in a new output_dir")
    weights = DistanceWeights(config["model"]["channels"]).to(device)
    weights.load_state_dict(saved["weights"])
    return weights


def reduce_mean(values, active, world):
    count = active.sum().to(dtype=torch.float32)
    if world > 1:
        dist.all_reduce(count)
    # DDP averages gradients across ranks; restore the global active-row mean.
    return (values * active).sum() * world / count.clamp_min(1)


def joint_loss(values, world):
    if "i_video" in values:
        return (.25 * reduce_mean(values["f_video"], values["f_video_active"], world)
                + .25 * reduce_mean(values["f_action"], values["f_action_active"], world)
                + .25 * reduce_mean(values["i_video"], values["i_video_active"], world)
                + .25 * reduce_mean(values["i_action"], values["i_action_active"], world))
    return (.25 * reduce_mean(values["f_video"], values["f_video_active"], world)
            + .25 * reduce_mean(values["f_action"], values["f_action_active"], world)
            + .5 * reduce_mean(values["i_action"], values["i_action_active"], world))


def metric_totals(scores, values, wa, wz, valid, temperature):
    totals = {}
    terms = [("f_video", "f_positive", wz), ("f_action", "f_positive", wa),
             ("i_action", "i_positive", wa)]
    if "i_video" in scores:
        terms.append(("i_video", "i_positive", wz))
    for name, pos, weights in terms:
        active = values[name + "_active"]
        totals[name + "/weighted_sum"] = (values[name].detach() * active).sum()
        totals[name + "/weighted_count"] = active.sum()
        raw, raw_active = weighted_nce(scores[pos].detach(), scores[name].detach(), valid.float(), temperature)
        totals[name + "/nll_sum"] = raw.sum()
        totals[name + "/count"] = raw_active.sum()
        # Strict retrieval: ties do not count as successful discrimination.
        top = scores[pos].detach() > scores[name].detach().masked_fill(~valid, -torch.inf).amax(1)
        totals[name + "/correct"] = (top & raw_active).sum()
        totals[name + "/weight_sum"] = weights.sum()
    totals["negative_count"] = valid.sum()
    totals["rows"] = valid.shape[0] * torch.ones((), device=valid.device)
    return {k: v.detach().double() for k, v in totals.items()}


def summarize(totals, world):
    keys = sorted(totals)
    packed = torch.stack([totals[k] for k in keys])
    if world > 1:
        dist.all_reduce(packed)
    values = dict(zip(keys, packed.cpu().tolist()))
    result = {"negatives_per_row": values["negative_count"] / max(values["rows"], 1)}
    has_iv = "i_video/nll_sum" in values
    names = ("f_video", "f_action", "i_video", "i_action") if has_iv else ("f_video", "f_action", "i_action")
    for name in names:
        result[name + "/nll"] = values[name + "/nll_sum"] / max(values[name + "/count"], 1)
        result[name + "/weighted_nll"] = values[name + "/weighted_sum"] / max(values[name + "/weighted_count"], 1)
        result[name + "/top1"] = values[name + "/correct"] / max(values[name + "/count"], 1)
        result[name + "/mean_weight"] = values[name + "/weight_sum"] / max(values["negative_count"], 1)
        result[name + "/active_fraction"] = values[name + "/weighted_count"] / max(values["rows"], 1)
    if has_iv:
        result["nll"] = (.25 * result["f_video/nll"] + .25 * result["f_action/nll"]
                         + .25 * result["i_video/nll"] + .25 * result["i_action/nll"])
        result["weighted_nll"] = (.25 * result["f_video/weighted_nll"] + .25 * result["f_action/weighted_nll"]
                                  + .25 * result["i_video/weighted_nll"] + .25 * result["i_action/weighted_nll"])
    else:
        result["nll"] = .25 * result["f_video/nll"] + .25 * result["f_action/nll"] + .5 * result["i_action/nll"]
        result["weighted_nll"] = (.25 * result["f_video/weighted_nll"] + .25 * result["f_action/weighted_nll"]
                                  + .5 * result["i_action/weighted_nll"])
    return result


@torch.no_grad()
def evaluate(model, weights, dataset, config, device, rank, world):
    was_training = model.training
    model.eval()
    train = config["training"]
    loader = loader_for(dataset, train, rank=rank, world=world, steps=train["validation_batches"],
                        seed=train["seed"] + 20000)
    totals = {}
    for step, batch in enumerate(loader):
        size = len(batch["actions"])
        batch = global_batch(batch, device, world)
        anchors = torch.arange(rank * size, (rank + 1) * size, device=device)
        # Select for the full batch before slicing, so metrics do not depend on rank count.
        ids, valid = candidates_for(batch, torch.arange(len(batch["actions"]), device=device),
                                    config["negatives"], train["seed"] + 30000 + step)
        ids, valid = ids[anchors], valid[anchors]
        wa, wz = weights_for(weights, batch, anchors, ids, valid)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            scores = model(batch, anchors, ids)
        if not train.get("use_i_video", True):
            scores.pop("i_video", None)
        values = objective(scores, wa, wz, train["temperature"])
        for key, value in metric_totals(scores, values, wa, wz, valid, train["temperature"]).items():
            totals[key] = totals.get(key, 0.) + value
    result = summarize(totals, world)
    model.train(was_training)
    return result


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def save_checkpoint(path, model, weights, optimizer, scheduler, config, cache_identity,
                    epoch, next_step, global_step, best, stale, rank, world):
    states = [None] * world
    state = rng_state()
    if world > 1:
        dist.all_gather_object(states, state)
    else:
        states[0] = state
    if rank == 0:
        atomic_save({"format": "openwam_contrastive_v1", "model_config": model.specification(),
                     "model": model.state_dict(), "distance_weights": weights.state_dict(),
                     "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "config": config, "cache_identity": cache_identity, "epoch": epoch, "next_step": next_step,
                     "global_step": global_step, "best": best, "stale": stale, "rng": states}, path)


def train_teacher(config, device, rank=0, world=1, resume=None, stop_after_steps=None, init_ckpt=None):
    train = config["training"]
    random.seed(train["seed"] + rank)
    np.random.seed(train["seed"] + rank)
    torch.manual_seed(train["seed"] + rank)
    root = Path(config["output_dir"])
    root.mkdir(parents=True, exist_ok=True)
    dataset = CachedTransitions(config["cache_dir"], "train")
    validation = CachedTransitions(config["cache_dir"], "val")
    identity = dataset.manifest["identity_key"]
    weights = load_weights(config, device, identity)
    model = ContrastiveTeacher(TeacherConfig(**config["model"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train["learning_rate"],
                                  betas=tuple(train["betas"]), weight_decay=train["weight_decay"])
    steps_per_epoch = math.ceil(len(dataset) / train["global_batch_size"])
    total_steps = steps_per_epoch * train["epochs"]
    warmup = max(1, round(total_steps * train["warmup_ratio"]))

    def schedule(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1., (step - warmup) / max(1, total_steps - warmup))
        return .01 + .99 * .5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    epoch, start_step, global_step, best, stale = 0, 0, 0, float("inf"), 0
    saved = None
    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        if saved["cache_identity"] != identity or saved["config"] != config or len(saved["rng"]) != world:
            raise ValueError("Exact resume requires unchanged config, cache and world size")
        model.load_state_dict(saved["model"])
        weights.load_state_dict(saved["distance_weights"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        epoch, start_step, global_step = saved["epoch"], saved["next_step"], saved["global_step"]
        best, stale = saved["best"], saved["stale"]
    elif (root / "checkpoint_latest.pt").exists():
        raise FileExistsError("Existing run: pass --resume or choose a new output_dir")
    elif init_ckpt:
        init_saved = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(init_saved["model"], strict=False)
        if rank == 0:
            print(f"[contrastive] Initialized model weights from {init_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    wrapped = DDP(model, device_ids=[device.index] if device.type == "cuda" else None) if world > 1 else model
    if saved:
        restore_rng(saved["rng"][rank])
    if rank == 0:
        repo = Path(__file__).resolve().parents[4]
        sources = [*Path(__file__).parent.glob("*.py"), repo / "scripts/consistency/contrastive.py",
                   repo / "openwam/dataloader/robotwin.py",
                   repo / "openwam/model/video_backbone/encoder/wan22_vae.py"]
        source_hashes = {str(path.relative_to(repo)): file_digest(path) for path in sources}
        if not (root / "source").exists():
            for path in sources:
                target = root / "source" / path.relative_to(repo)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        atomic_json(root / "config.json", config)
        atomic_json(root / "run.json", {"cache_identity": identity, "diagnostic": dataset.manifest["diagnostic"],
                                        "world_size": world, "parameters": sum(p.numel() for p in model.parameters()),
                                        "torch": torch.__version__, "windows": len(dataset),
                                        "steps_per_epoch": steps_per_epoch, "global_batch_size": train["global_batch_size"],
                                        "distance_stats_sha256": file_digest(root / "distance_stats.pt"),
                                        "runtime_source_sha256": source_hashes,
                                        "snapshot_source_sha256": {
                                            str(path.relative_to(root / "source")): file_digest(path)
                                            for path in (root / "source").rglob("*.py")}})

    def log(value):
        if rank == 0:
            value["global_step"] = global_step
            with (root / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(value) + "\n")
            print(json.dumps(value), flush=True)

    initial_step = global_step
    started = time.monotonic()
    for current_epoch in range(epoch, train["epochs"]):
        model.train()
        loader = loader_for(dataset, train, rank=rank, world=world, epoch=current_epoch,
                            start_step=start_step if current_epoch == epoch else 0)
        offset = start_step if current_epoch == epoch else 0
        for step, batch in enumerate(loader, start=offset):
            size = len(batch["actions"])
            batch = global_batch(batch, device, world)
            anchors = torch.arange(rank * size, (rank + 1) * size, device=device)
            ids, valid = candidates_for(batch, torch.arange(len(batch["actions"]), device=device),
                                        config["negatives"], train["seed"] + global_step)
            ids, valid = ids[anchors], valid[anchors]
            wa, wz = weights_for(weights, batch, anchors, ids, valid)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                scores = wrapped(batch, anchors, ids)
                if not train.get("use_i_video", True):
                    scores.pop("i_video", None)
                values = objective(scores, wa, wz, train["temperature"])
                loss = joint_loss(values, world)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            global_step += 1
            if global_step % train["log_every"] == 0 or global_step == initial_step + 1:
                metrics = summarize(metric_totals(scores, values, wa, wz, valid, train["temperature"]), world)
                log({"split": "train", "epoch": current_epoch, **metrics, "grad_norm": float(grad_norm),
                     "lr": optimizer.param_groups[0]["lr"],
                     "rank0_peak_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.,
                     "seconds_per_step": (time.monotonic() - started) / (global_step - initial_step)})
            end_epoch = step + 1 == steps_per_epoch
            stop = bool(stop_after_steps and global_step - initial_step >= stop_after_steps)
            should_eval = global_step % train["validate_every"] == 0 or end_epoch or stop
            next_epoch, next_step = (current_epoch + 1, 0) if end_epoch else (current_epoch, step + 1)
            if should_eval:
                metrics = evaluate(model, weights, validation, config, device, rank, world)
                if metrics["negatives_per_row"] == 0:
                    raise ValueError("Validation has no negatives; cannot select a teacher")
                log({"split": "val", **metrics})
                improved = metrics["nll"] < best
                best, stale = (metrics["nll"], 0) if improved else (best, stale + 1)
                if improved:
                    save_checkpoint(root / "checkpoint_best.pt", model, weights, optimizer, scheduler, config,
                                    identity, next_epoch, next_step, global_step, best, stale, rank, world)
            if should_eval or global_step % train["save_every"] == 0:
                save_checkpoint(root / "checkpoint_latest.pt", model, weights, optimizer, scheduler, config,
                                identity, next_epoch, next_step, global_step, best, stale, rank, world)
            if stop or stale >= train["patience"]:
                return


def load_teacher(path, device="cpu", freeze=True):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved["format"] != "openwam_contrastive_v1":
        raise ValueError("Not a contrastive FDM/IDM checkpoint")
    model = ContrastiveTeacher(TeacherConfig(**saved["model_config"])).to(device)
    model.load_state_dict(saved["model"])
    weights = DistanceWeights(saved["model_config"]["channels"]).to(device)
    weights.load_state_dict(saved["distance_weights"])
    if freeze:
        model.frozen()
    return model, weights, saved
