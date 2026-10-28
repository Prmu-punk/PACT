import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from omegaconf import OmegaConf

from openwam.train.teacher_cache import CACHE_EPOCHS, CACHE_SCHEMA


def load_config(args):
    output = Path(args.output).resolve()
    if args.resume:
        cfg = OmegaConf.load(output / "config.yaml")
        if "policy" not in cfg.training:
            raise ValueError("Resume directory is not a policy run.")
        for argument, key in ((args.epochs, "num_epochs"), (args.batch_size, "batch_size"),
                              (args.learning_rate, "learning_rate")):
            if argument is not None and argument != cfg.training[key]:
                raise ValueError(f"Resume must retain training.{key} and the original LR horizon.")
        if cfg.training.policy.world_size != len(args.gpus.split(",")):
            raise ValueError("Resume requires the same world size to preserve epoch/sample ordering.")
        for argument, key in ((args.align_video, "lambda_video"), (args.align_action, "lambda_action")):
            if argument is not None and argument != cfg.training.policy[key]:
                raise ValueError(f"Resume must retain policy.{key}.")
        for argument, key in ((args.teacher, "teacher"), (args.cache, "cache")):
            if argument is not None and str(Path(argument).resolve()) != cfg.training.policy[key]:
                raise ValueError(f"Resume must retain policy.{key}.")
        cfg.training.finetune_ckpt_path = None
        cfg.training.resume_ckpt_path = str(output)
        return cfg
    if not args.teacher:
        raise ValueError("A fresh run requires --teacher pointing to the 6k .safetensors file.")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory is nonempty; use a new directory or --resume.")
    teacher = Path(args.teacher).resolve()
    cfg = OmegaConf.load(teacher.parent / "config.yaml")
    cfg.model.architecture.bridge_mode = "joint"
    t = cfg.training
    t.num_epochs = args.epochs if args.epochs is not None else 10
    t.max_steps = None
    t.debug = False
    t.batch_size = args.batch_size if args.batch_size is not None else t.batch_size
    t.dataset_num_workers = 2
    t.learning_rate = args.learning_rate if args.learning_rate is not None else t.learning_rate
    t.finetune_ckpt_path, t.resume_ckpt_path = str(teacher), None
    t.output_path = str(output.parent)
    t.save_full_states_for_resume = True
    t.policy = dict(cache=str(Path(args.cache or "outputs/openwam_single_libero/teacher_cache").resolve()),
                    teacher=str(teacher), seed=42,
                    lambda_video=args.align_video if args.align_video is not None else 1.0,
                    lambda_action=args.align_action if args.align_action is not None else 1.0,
                    run_dir=str(output), world_size=len(args.gpus.split(",")))
    if OmegaConf.select(cfg, "project.wandb") is not None:
        cfg.project.wandb.run_id = hashlib.sha256(str(output).encode()).hexdigest()[:12]
    return cfg


def resume_epoch(output):
    state = json.loads((Path(output) / "accel_state_latest" / "trainer_state.json").read_text())
    return state["global_step"] // state["batches_per_epoch"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="One exact run directory; reused across cache cycles")
    parser.add_argument("--teacher", help="Explicit frozen teacher .safetensors file (fresh run)")
    parser.add_argument("--cache", help="Default: outputs/openwam_single_libero/teacher_cache")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, help="Per-GPU student batch size; default: teacher config")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--align-video", type=float, help="Clean video MSE coefficient; default 1")
    parser.add_argument("--align-action", type=float, help="Clean action MSE coefficient; default 1")
    parser.add_argument("--gpus", default="2,3,4,5,6,7")
    parser.add_argument("--cache-batch-size", type=int, default=32)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    cfg = load_config(args)
    if args.worker:
        import torch.distributed as dist
        from scripts.train import _train

        try:
            _train(cfg)
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()
        return
    if cfg.training.num_epochs < 1:
        raise ValueError("--epochs must be positive")
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=args.gpus, TOKENIZERS_PARALLELISM="false")
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
               f"--nproc_per_node={len(args.gpus.split(','))}"]
    epoch = resume_epoch(args.output) if args.resume else 0
    while epoch < cfg.training.num_epochs:
        policy = cfg.training.policy
        cycle = epoch // CACHE_EPOCHS
        manifest = Path(policy.cache) / "metadata.json"
        metadata = json.loads(manifest.read_text()) if manifest.exists() else {}
        matches = (metadata.get("schema") == CACHE_SCHEMA and metadata.get("cycle") == cycle
                   and metadata.get("checkpoint") == policy.teacher and metadata.get("seed") == policy.seed)
        if metadata.get("status") == "processing":
            raise RuntimeError("Cache is processing. Wait for its writer; if interrupted, resume scripts/cache_teacher.py first.")
        if not (matches and metadata.get("status") == "ready"):
            cache_command = command + ["scripts/cache_teacher.py", "--checkpoint", policy.teacher,
                                       "--output", policy.cache, "--cycle", str(cycle),
                                       "--seed", str(policy.seed), "--batch-size", str(args.cache_batch_size)]
            subprocess.run(cache_command, env=env, check=True)
        print(f"Policy epochs {epoch + 1}..{min((cycle+1)*CACHE_EPOCHS, cfg.training.num_epochs)}; cache cycle {cycle}", flush=True)
        worker_arguments = [arg for arg in sys.argv[1:] if arg != "--resume"]
        if args.resume:
            worker_arguments.append("--resume")
        subprocess.run(command + ["scripts/train_policy.py", *worker_arguments, "--worker"], env=env, check=True)
        next_epoch = resume_epoch(args.output)
        if next_epoch <= epoch:
            raise RuntimeError("Training block exited without advancing an epoch; inspect the checkpoint/log.")
        epoch = next_epoch
        args.resume = True
        cfg = load_config(args)
    print(f"Policy training complete: {args.output}", flush=True)


if __name__ == "__main__":
    main()
