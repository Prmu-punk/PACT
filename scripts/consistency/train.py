from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Subset

from openwam.model.consistency.data import (
    LiberoConsistencyConfig,
    RoboTwinConsistencyConfig,
    build_libero_dataset,
    build_robotwin_dataset,
    build_loader,
    build_mixed_loader,
    split_episodes,
    transition_batch,
)
from openwam.model.consistency.features import build_feature_encoder
from openwam.model.consistency.geolam import GeoLAMFDM, GeoLAMIDM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--dataset-type", choices=("libero", "robotwin"), default="libero")
    parser.add_argument("--normalization-stats-path")
    parser.add_argument("--ood-dataset-dir")
    parser.add_argument("--ood-ratio", type=float, default=0.0)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--model", choices=("idm", "fdm", "both"), default="both",
        help="Train IDM, FDM on ground-truth actions, or both jointly with IDM-predicted actions",
    )
    parser.add_argument("--feature-backend", choices=("dinov3", "patch"), default="dinov3")
    parser.add_argument(
        "--feature-model-path",
        default=str(Path(__file__).resolve().parents[2] / "assets/visual_encoder_ckpt/dinov3-vitb16-pretrain-lvd1689m"),
    )
    parser.add_argument("--feature-dim", type=int, default=768)
    parser.add_argument("--num-tokens", type=int, default=256)
    parser.add_argument("--feature-image-size", type=int, default=256)
    parser.add_argument("--state-dim", type=int, default=1024)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--state-depth", type=int, default=2)
    parser.add_argument("--idm-depth", type=int, default=8)
    parser.add_argument("--query-depth", type=int, default=2)
    parser.add_argument("--fdm-depth", type=int, default=8)
    parser.add_argument("--fdm-self-attn-every", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--teacher-micro-batch-size", type=int,
                        help="Limit windows per teacher backward pass while keeping --batch-size per optimizer step")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--val-batches", type=int, default=0, help="0 evaluates the full validation split")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--lambda-idm", type=float, default=1.0)
    parser.add_argument("--lambda-fdm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--wandb-project")
    parser.add_argument("--run-name")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume")
    source.add_argument("--init-checkpoint")
    args = parser.parse_args()
    if args.teacher_micro_batch_size is not None and args.teacher_micro_batch_size < 1:
        parser.error("--teacher-micro-batch-size must be positive")
    return args


def build_models(args: argparse.Namespace, device: torch.device) -> dict[str, torch.nn.Module]:
    kwargs = {
        "feature_dim": args.feature_dim,
        "state_dim": args.state_dim,
        "action_dim": getattr(args, "action_dim", 10),
        "action_horizon": getattr(args, "action_horizon", 4),
        "num_tokens": args.num_tokens,
        "heads": args.heads,
        "state_depth": args.state_depth,
    }
    models: dict[str, torch.nn.Module] = {}
    if args.model in ("idm", "both"):
        models["idm"] = GeoLAMIDM(**kwargs, idm_depth=args.idm_depth, query_depth=args.query_depth).to(device)
    if args.model in ("fdm", "both"):
        models["fdm"] = GeoLAMFDM(**kwargs, fdm_depth=args.fdm_depth, self_attn_every=args.fdm_self_attn_every).to(
            device
        )
    return models


def batch_features(encoder, batch: dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        features = encoder(batch["images"])
    return features.reshape(len(batch["actions"]), 9, features.shape[1], features.shape[2])


def losses(models, transitions: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Joint IDM -> FDM supervision; FDM-only training uses ground-truth actions."""
    current = transitions["current"]
    future = transitions["future"]
    actions = transitions["actions"]
    values: dict[str, torch.Tensor] = {}
    enabled = current.device.type == "cuda"
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=enabled):
        fdm_actions = actions
        if "idm" in models:
            fdm_actions = models["idm"](current, future).actions
            values["idm"] = F.mse_loss(fdm_actions, actions)
        if "fdm" in models:
            # Keep the IDM prediction differentiable so the future-feature loss
            # also trains the inverse model when both teachers are present.
            values["fdm"] = F.mse_loss(models["fdm"](current, fdm_actions).predicted_features, future)
    return values


def backward_losses(models, transitions, weights, micro_batch_size=None):
    """Accumulate the same transition-mean objective in smaller teacher graphs."""
    size = len(transitions["current"])
    windows = transitions["mask"].shape[0]
    chunks = 1 if micro_batch_size is None else (windows + micro_batch_size - 1) // micro_batch_size
    # Training windows contain at least one valid transition. Derive the chunk
    # count from window count, not valid transitions, so all DDP ranks perform
    # the same number of forwards/backwards despite different padding masks.
    if size < chunks:
        raise ValueError("Teacher microbatching requires at least one valid transition per chunk")
    parts = {key: transitions[key].tensor_split(chunks) for key in ("current", "future", "actions")}
    totals = {}
    for index in range(chunks):
        part = {key: value[index] for key, value in parts.items()}
        fraction = len(part["current"]) / size
        with ExitStack() as context:
            if index < chunks - 1:
                for model in models.values():
                    if isinstance(model, DistributedDataParallel):
                        context.enter_context(model.no_sync())
            values = losses(models, part)
            total_loss = sum(weights[name] * value for name, value in values.items()) * fraction
            total_loss.backward()
        for name, value in values.items():
            totals[name] = totals.get(name, 0.0) + value.detach() * fraction
    return totals


@torch.no_grad()
def evaluate(models, encoder, loader, device: torch.device, limit: int = 0) -> dict[str, float]:
    modes = {name: model.training for name, model in models.items()}
    for model in models.values():
        model.eval()
    eval_models = {
        name: model.module if isinstance(model, DistributedDataParallel) else model for name, model in models.items()
    }
    totals = {name: 0.0 for name in models}
    count = 0
    for batch_index, batch in enumerate(loader):
        if limit and batch_index >= limit:
            break
        batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        features = batch_features(encoder, batch, device)
        transitions = transition_batch(features, batch["actions"], batch["action_masks"], batch["video_masks"])
        if transitions["current"].shape[0] == 0:
            continue
        values = losses(eval_models, transitions)
        size = transitions["current"].shape[0]
        for name, value in values.items():
            totals[name] += float(value) * size
        count += size
    if dist.is_available() and dist.is_initialized():
        values = torch.tensor([totals[name] for name in models] + [count], device=device, dtype=torch.float64)
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
        totals = {name: float(values[index]) for index, name in enumerate(models)}
        count = int(values[-1].item())
    for name, model in models.items():
        model.train(modes[name])
    if count == 0:
        raise ValueError("validation split has no valid transitions")
    return {f"val/{name}": value / count for name, value in totals.items()}


def save_checkpoint(
    path: Path,
    args,
    models,
    optimizer,
    step: int,
    best_val: float,
    val_loss: float,
    splits,
    epoch: int,
    batch_in_epoch: int,
) -> None:
    def state_dict(model):
        return (model.module if isinstance(model, DistributedDataParallel) else model).state_dict()

    payload = {
        "step": step,
        "best_val": best_val,
        "val_loss": val_loss,
        "args": vars(args),
        "models": {name: state_dict(model) for name, model in models.items()},
        "optimizer": optimizer.state_dict(),
        "splits": splits,
        "epoch": epoch,
        "batch_in_epoch": batch_in_epoch,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if distributed:
        args.device = f"cuda:{local_rank}"
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device.index or 0)
    if distributed:
        dist.init_process_group(backend="nccl")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_dir = Path(args.output_dir)
    if not args.resume and any(output_dir.glob("checkpoint_*.pt")):
        raise ValueError("output directory already contains checkpoints; use a new directory or --resume")
    if args.dataset_type == "robotwin":
        dataset_cfg = RoboTwinConsistencyConfig(
            dataset_dir=args.dataset_dir, normalization_stats_path=args.normalization_stats_path,
        )
        build_data = build_robotwin_dataset
        args.action_dim = 20
    else:
        dataset_cfg = LiberoConsistencyConfig(dataset_dir=args.dataset_dir)
        build_data = build_libero_dataset
        args.action_dim = 10
    args.action_horizon = dataset_cfg.video_stride
    dataset = build_data(dataset_cfg, split="train")
    datasets, base_manifest = split_episodes(dataset, args.val_ratio, args.test_ratio, args.seed)
    splits = {"base": base_manifest, "ood": []}
    ood_dataset = None
    if args.ood_dataset_dir:
        ood_dataset = build_data(replace(dataset_cfg, dataset_dir=args.ood_dataset_dir), split="train")
        ood_datasets, splits["ood"] = split_episodes(ood_dataset, args.val_ratio, args.test_ratio, args.seed + 1)
        ood_dataset = ood_datasets["train"]
    encoder = build_feature_encoder(
        args.feature_backend,
        model_path=args.feature_model_path,
        feature_dim=args.feature_dim,
        num_tokens=args.num_tokens,
        image_size=args.feature_image_size,
        device=device,
    )
    train_loader = build_mixed_loader(
        datasets["train"],
        ood_dataset,
        args.ood_ratio,
        args.batch_size,
        args.workers,
        args.seed,
        encoder.preprocess,
        distributed=distributed,
    )
    val_dataset = datasets["val"]
    if args.val_batches:
        count = args.val_batches * args.batch_size * (dist.get_world_size() if distributed else 1)
        indices = np.linspace(0, len(val_dataset) - 1, min(count, len(val_dataset)), dtype=np.int64).tolist()
        val_dataset = Subset(val_dataset, indices)
    val_loader = build_loader(
        val_dataset, args.batch_size, args.workers, False, encoder.preprocess, distributed, args.seed
    )
    models = build_models(args, device)
    if args.init_checkpoint:
        initial = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        for name, model in models.items():
            model.load_state_dict(initial["models"][name])
        del initial
    if distributed:
        models = {
            name: DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank)
            for name, model in models.items()
        }
    optimizer = torch.optim.AdamW(
        [parameter for model in models.values() for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    start_step = 0
    start_epoch = 0
    start_batch = 0
    best_val = float("inf")
    last_val_loss = float("inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint.get("splits") != splits:
            raise ValueError("checkpoint split manifest is missing or different; start a fresh training run")
        for name, model in models.items():
            target = model.module if isinstance(model, DistributedDataParallel) else model
            target.load_state_dict(checkpoint["models"][name])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])
        best_val = float(checkpoint.get("best_val", "inf"))
        last_val_loss = float(checkpoint["val_loss"])
        start_epoch = int(checkpoint["epoch"])
        start_batch = int(checkpoint["batch_in_epoch"])
        del checkpoint
    output_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        (output_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
        (output_dir / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {
                    "windows": {name: len(value) for name, value in datasets.items()},
                    "episodes": {name: sum(len(item["episodes"][name]) for item in base_manifest) for name in datasets},
                }
            ),
            flush=True,
        )
    run = None
    if rank == 0 and args.wandb_project:
        import wandb

        id_path = output_dir / "wandb_id.txt"
        run = wandb.init(project=args.wandb_project, name=args.run_name, config=vars(args),
                         dir=str(output_dir), id=id_path.read_text().strip() if args.resume and id_path.exists() else None,
                         resume="allow")
        id_path.write_text(run.id + "\n")
    for model in models.values():
        model.train()
    step = start_step
    stop = args.max_steps is not None and step >= args.max_steps
    parameters = [p for model in models.values() for p in model.parameters() if p.requires_grad]
    for epoch in range(start_epoch, args.epochs):
        if stop:
            break
        sampler = getattr(train_loader, "sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        log_start = time.perf_counter()
        log_step = step
        batch_in_epoch = 0
        skip = start_batch if epoch == start_epoch else 0
        if skip:
            from accelerate import skip_first_batches

            epoch_loader = skip_first_batches(train_loader, skip)
        else:
            epoch_loader = train_loader
        for batch_index, batch in enumerate(epoch_loader, start=skip):
            batch_in_epoch = batch_index + 1
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            features = batch_features(encoder, batch, device)
            transitions = transition_batch(features, batch["actions"], batch["action_masks"], batch["video_masks"])
            if transitions["current"].shape[0] == 0:
                continue
            optimizer.zero_grad(set_to_none=True)
            values = backward_losses(
                models, transitions, {name: getattr(args, f"lambda_{name}") for name in models},
                micro_batch_size=args.teacher_micro_batch_size,
            )
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            step += 1
            if rank == 0 and step % args.log_every == 0:
                metrics = {name: float(value) for name, value in values.items()}
                metrics["seconds_per_step"] = (time.perf_counter() - log_start) / (step - log_step)
                print(json.dumps({"step": step, **metrics}, sort_keys=True), flush=True)
                if run is not None:
                    run.log(metrics, step=step)
                log_start, log_step = time.perf_counter(), step
            stop = args.max_steps is not None and step >= args.max_steps
            if step % args.save_every == 0 or batch_in_epoch == len(train_loader) or stop:
                metrics = evaluate(models, encoder, val_loader, device, limit=args.val_batches)
                last_val_loss = args.lambda_idm * metrics.get("val/idm", 0.0) + args.lambda_fdm * metrics.get("val/fdm", 0.0)
                improved = last_val_loss < best_val
                best_val = min(best_val, last_val_loss)
                next_epoch, next_batch = (epoch + 1, 0) if batch_in_epoch == len(train_loader) else (epoch, batch_in_epoch)
                if rank == 0:
                    print(json.dumps({"epoch": epoch + 1, "step": step, **metrics}, sort_keys=True), flush=True)
                    if run is not None:
                        run.log(metrics, step=step)
                    save_checkpoint(
                        output_dir / "checkpoint_latest.pt",
                        args,
                        models,
                        optimizer,
                        step,
                        best_val,
                        last_val_loss,
                        splits,
                        next_epoch,
                        next_batch,
                    )
                    if improved:
                        save_checkpoint(
                            output_dir / "checkpoint_best.pt",
                            args,
                            models,
                            optimizer,
                            step,
                            best_val,
                            last_val_loss,
                            splits,
                            next_epoch,
                            next_batch,
                        )
                if distributed:
                    dist.barrier()
                log_start, log_step = time.perf_counter(), step
            if stop:
                break
    if run is not None:
        run.finish()
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
