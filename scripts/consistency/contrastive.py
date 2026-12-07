"""Prepare, calibrate, train or evaluate the Clean50 contrastive FDM/IDM teacher."""
import argparse
import json
import os
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from openwam.model.consistency.contrastive.data import CachedTransitions, atomic_json, prepare_cache
from openwam.model.consistency.contrastive.training import calibrate, evaluate, load_teacher, train_teacher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "calibrate", "train", "evaluate"))
    parser.add_argument("--config", default="configs/consistency/robotwin_clean50_contrastive.yaml")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume")
    parser.add_argument("--init-ckpt")
    parser.add_argument("--checkpoint")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--stop-after-steps", type=int, help="Save and exit after N additional optimizer steps; preserve LR schedule")
    parser.add_argument("--max-windows-per-task", type=int, default=0, help="Prepare a diagnostic cache only")
    parser.add_argument("--task-limit", type=int, default=0, help="Prepare a diagnostic cache only")
    parser.add_argument("overrides", nargs="*", help="OmegaConf key=value overrides")
    args, overrides = parser.parse_known_args()
    overrides = args.overrides + overrides
    if any("=" not in value or value.startswith("--") for value in overrides):
        parser.error("Unknown arguments; config overrides must have key=value form")
    config = OmegaConf.to_container(OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(overrides)), resolve=True)
    world, rank, local = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0)), int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local}" if args.device == "cuda" else args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=timedelta(hours=8))
    try:
        if args.stage == "prepare":
            prepare_cache(config, device, rank, world, args.max_windows_per_task, args.task_limit)
        elif args.stage == "calibrate":
            if rank == 0:
                calibrate(config, device)
            if world > 1:
                dist.barrier()
        elif args.stage == "train":
            train_teacher(config, device, rank, world, args.resume, args.stop_after_steps, init_ckpt=args.init_ckpt)
        else:
            checkpoint = args.checkpoint or str(Path(config["output_dir"]) / "checkpoint_best.pt")
            model, weights, saved = load_teacher(checkpoint, device)
            dataset = CachedTransitions(config["cache_dir"], args.split)
            if saved["cache_identity"] != dataset.manifest["identity_key"]:
                raise ValueError("Checkpoint and evaluation cache differ")
            if saved["config"] != config:
                raise ValueError("Use the training config for the fixed evaluation protocol")
            metrics = evaluate(model, weights, dataset, config, device, rank, world)
            if rank == 0:
                atomic_json(Path(config["output_dir"]) / f"{args.split}_metrics.json",
                            {"checkpoint": checkpoint, "global_step": saved["global_step"],
                             "diagnostic": dataset.manifest["diagnostic"], **metrics})
                print(json.dumps(metrics), flush=True)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
