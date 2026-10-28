import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from openwam.dataloader.registry import build_dataset
from openwam.train.teacher_cache import (
    CACHE_EPOCHS, CACHE_SCHEMA, IndexedDataset, dataset_signature, sample_draw,
    schedule_spec, teacher_clean_predictions,
)
from openwam.train.utils.ckpt_model_loader import build_architecture_from_ckpt_dir

logger = logging.getLogger("teacher_cache")


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="outputs/openwam_single_libero/teacher_cache")
    parser.add_argument("--cycle", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--benchmark", type=int, nargs="+", help="Benchmark per-GPU batch sizes, without writing cache")
    args = parser.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    logging.basicConfig(level=logging.INFO if rank == 0 else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s", force=True)
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", device_id=device)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(args.checkpoint).resolve()
    _, arch, cfg = build_architecture_from_ckpt_dir(str(checkpoint), weights_required=True)
    arch.set_dtype_device(torch.bfloat16, device)
    arch.eval().requires_grad_(False)
    arch.init_training_schedulers(1000)
    arch.set_training_runtime()
    if arch.bridge_mode != "bidirectional_bridge":
        raise ValueError("Teacher must be the bidirectional bridge checkpoint.")
    data_cfg = OmegaConf.create(OmegaConf.to_container(cfg.dataloader, resolve=True))
    data_cfg.split = "train"
    if data_cfg.get("color_jitter", {}).get("enabled", False):
        raise ValueError("Offline targets require deterministic input transforms.")
    dataset = build_dataset(data_cfg, split="train")
    count = min(len(dataset), args.max_samples) if args.max_samples else len(dataset)
    with torch.inference_mode():
        inputs = arch.prepare_inputs([dataset[0]])
    video_shape, action_shape = list(inputs["input_latents"].shape[1:]), list(inputs["actions"].shape[1:])
    future_shape = [video_shape[0], video_shape[1] - 1, *video_shape[2:]]
    schedule = schedule_spec(arch, cfg.training)
    if args.benchmark:
        for batch_size in args.benchmark:
            loader = DataLoader(Subset(IndexedDataset(dataset), list(range(rank, batch_size * world * 3, world))),
                                batch_size=batch_size, num_workers=args.num_workers, collate_fn=list)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            timings = []
            oom = False
            try:
                with torch.inference_mode():
                    start_batch = time.monotonic()
                    for batch_number, batch in enumerate(loader):
                        inputs = arch.prepare_inputs(batch)
                        for slot in range(CACHE_EPOCHS):
                            draws = [sample_draw(args.seed, args.cycle, s["cache_index"], slot, video_shape,
                                                 action_shape, schedule["video_bounds"], schedule["action_steps"])
                                     for s in batch]
                            result = teacher_clean_predictions(
                                arch, inputs, torch.stack([d[1] for d in draws]),
                                torch.stack([d[2] for d in draws]), torch.tensor([d[0] for d in draws]))
                            host_result = [r.cpu() for r in result]
                        torch.cuda.synchronize()
                        timings.append(time.monotonic() - start_batch)
                        start_batch = time.monotonic()
            except torch.OutOfMemoryError:
                oom = True
            stats = torch.tensor([float(oom), sum(timings[1:]), torch.cuda.max_memory_allocated() / 2**30], device=device)
            dist.all_reduce(stats, op=dist.ReduceOp.MAX)
            if rank == 0:
                print(json.dumps({"batch_size": batch_size, "oom": bool(stats[0]),
                                  "windows_per_second": 0 if stats[0] else 2 * batch_size * world / float(stats[1]),
                                  "peak_allocated_GiB": float(stats[2])}), flush=True)
            if stats[0]:
                break
        dist.destroy_process_group()
        return
    metadata = {
        "schema": CACHE_SCHEMA, "status": "processing", "cycle": args.cycle, "seed": args.seed,
        "checkpoint": str(checkpoint), "checkpoint_size": checkpoint.stat().st_size,
        "checkpoint_mtime_ns": checkpoint.stat().st_mtime_ns,
        "num_samples": count, "cache_epochs": CACHE_EPOCHS, "torch_version": torch.__version__,
        "generation_batch_size": args.batch_size, "world_size": world,
        "dataset_signature": dataset_signature(data_cfg, len(dataset)), "schedule": schedule,
        "video_noise_shape": video_shape, "action_noise_shape": action_shape,
        "noise": "CPU torch.Generator; blake2b seed/cycle/index/slot; sample_draw in openwam/train/teacher_cache.py",
        "targets": "clean predictions: noisy + sigma * bridge velocity; video forward, action reverse; no prefix",
        "arrays": {
            "video": {"file": "video.bf16", "dtype": "uint16", "shape": [count, CACHE_EPOCHS, *future_shape]},
            "action": {"file": "action.bf16", "dtype": "uint16", "shape": [count, CACHE_EPOCHS, *action_shape]},
            "timesteps": {"file": "timesteps.i16", "dtype": "int16", "shape": [count, CACHE_EPOCHS, 2]},
            "completed": {"file": "completed.u8", "dtype": "uint8", "shape": [count]},
        },
    }
    if args.resume:
        previous = json.loads((output / "metadata.json").read_text())
        for key in ("schema", "cycle", "seed", "checkpoint", "checkpoint_size", "checkpoint_mtime_ns",
                    "num_samples", "torch_version", "dataset_signature", "schedule", "arrays"):
            if previous[key] != metadata[key]:
                raise ValueError(f"Cannot resume cache with changed {key}")
        if previous["status"] == "ready":
            if rank == 0:
                logger.info("Cache already ready: %s", output)
            dist.destroy_process_group()
            return
    elif rank == 0:
        required = sum(int(np.prod(s["shape"])) * np.dtype(s["dtype"]).itemsize
                       for s in metadata["arrays"].values())
        reclaimable = sum((output / s["file"]).stat().st_size for s in metadata["arrays"].values()
                          if (output / s["file"]).exists())
        fs = os.statvfs(output)
        if required > fs.f_bavail * fs.f_frsize + reclaimable:
            raise RuntimeError(f"Insufficient disk space: cache needs {required / 1e9:.2f} GB")
        write_json(output / "metadata.json", metadata)
        for spec in metadata["arrays"].values():
            with (output / spec["file"]).open("wb") as stream:
                stream.truncate(int(np.prod(spec["shape"])) * np.dtype(spec["dtype"]).itemsize)
        print(f"Cache allocated: {output}; {count} windows, 10 draws/window, {required / 1e9:.2f} GB", flush=True)
    dist.barrier()
    arrays = {key: np.memmap(output / spec["file"], mode="r+", dtype=spec["dtype"], shape=tuple(spec["shape"]))
              for key, spec in metadata["arrays"].items()}
    indices = [i for i in range(rank, count, world) if not arrays["completed"][i]]
    loader = DataLoader(Subset(IndexedDataset(dataset), indices), batch_size=args.batch_size,
                        num_workers=args.num_workers, collate_fn=list, pin_memory=True)
    start = time.monotonic()
    processed = 0
    pending = []
    with torch.inference_mode():
        for batch_number, batch in enumerate(loader, 1):
            ids = [sample["cache_index"] for sample in batch]
            inputs = arch.prepare_inputs(batch)
            for slot in range(CACHE_EPOCHS):
                draws = [sample_draw(args.seed, args.cycle, i, slot, video_shape, action_shape,
                                     schedule["video_bounds"], schedule["action_steps"]) for i in ids]
                timestep_ids = torch.tensor([d[0] for d in draws], dtype=torch.long)
                vn, an = torch.stack([d[1] for d in draws]), torch.stack([d[2] for d in draws])
                video, action = teacher_clean_predictions(arch, inputs, vn, an, timestep_ids)
                arrays["video"][ids, slot] = video.cpu().contiguous().view(torch.uint16).numpy()
                arrays["action"][ids, slot] = action.cpu().contiguous().view(torch.uint16).numpy()
                arrays["timesteps"][ids, slot] = timestep_ids.numpy()
            processed += len(ids)
            pending.extend(ids)
            if batch_number == 1 or batch_number % 25 == 0:
                for key in ("video", "action", "timesteps"):
                    arrays[key].flush()
                arrays["completed"][pending] = 1
                arrays["completed"].flush()
                pending.clear()
                if rank == 0:
                    rate = processed * world / (time.monotonic() - start)
                    done = int(np.count_nonzero(arrays["completed"]))
                    print(f"windows={done}/{count} rate={rate:.2f} windows/s ETA={(count-done)/rate/3600:.2f}h", flush=True)
    for key in ("video", "action", "timesteps"):
        arrays[key].flush()
    arrays["completed"][pending] = 1
    arrays["completed"].flush()
    dist.barrier()
    if rank == 0:
        if not np.all(arrays["completed"]):
            raise RuntimeError("Incomplete windows after preprocessing")
        metadata.update(status="ready", elapsed_seconds=time.monotonic() - start)
        write_json(output / "metadata.json", metadata)
        print(f"Cache READY: {output} ({metadata['elapsed_seconds']:.1f}s)", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
