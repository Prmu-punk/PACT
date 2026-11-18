"""Hydra entry point for OpenWAM training.

Launch with torchrun (DeepSpeed via HuggingFace Accelerate):
    torchrun --nproc_per_node=4 scripts/train.py

World size comes from torchrun; everything else (mixed precision, ZeRO stage,
gradient accumulation/clipping, optimizer offload) from cfg.training
(e.g. select the ZeRO stage via ``training.zero_stage=1``).
"""

import faulthandler
import logging
import os
import sys
import traceback
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

def _disable_training_compilation() -> None:
    """Keep the training path eager; compile workers starve the WAM pipeline."""
    import torch

    def identity_compile(fn=None, *args, **kwargs):
        if fn is None:
            return lambda value: value
        return fn

    torch.compile = identity_compile
    if hasattr(torch, "compiler"):
        torch.compiler.compile = identity_compile
    try:
        import torch._dynamo

        torch._dynamo.optimize = lambda fn=None, *args, **kwargs: identity_compile(fn, *args, **kwargs)
        torch._dynamo.config.disable = True
    except Exception:
        pass
    try:
        import torch._inductor

        torch._inductor.compile = identity_compile
    except Exception:
        pass

faulthandler.enable(file=sys.stderr, all_threads=True)


def _force_flush_excepthook(exc_type, exc_value, exc_tb):
    rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "?"))
    sys.stderr.write(f"\n===== UNHANDLED EXCEPTION ON RANK {rank} =====\n")
    traceback.print_exception(exc_type, exc_value, exc_tb, file=sys.stderr)
    sys.stderr.flush()
    sys.stdout.flush()


sys.excepthook = _force_flush_excepthook

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _StartupNoiseFilter(logging.Filter):
    # Hide optional compiler probes while keeping warnings and errors visible.
    _HIDDEN_PREFIXES = ("gcc -pthread ", "NCCL version ")

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return not (record.name == "root" and message.startswith(self._HIDDEN_PREFIXES))


def _install_startup_noise_filter() -> None:
    # Suppress verbose optional-op probes emitted by DeepSpeed/distutils.
    noise_filter = _StartupNoiseFilter()
    root = logging.getLogger()
    for handler in root.handlers:
        handler.addFilter(noise_filter)


logger = logging.getLogger(__name__)


def _build_accelerator(cfg: DictConfig):
    """Build a DeepSpeed Accelerator for the torchrun launch path.

    torchrun has already initialised torch.distributed (``RANK``, ``WORLD_SIZE``,
    ``LOCAL_RANK`` are set); we construct the ``DeepSpeedPlugin`` from cfg.training
    so DeepSpeed is activated without ``accelerate launch``.
    """
    import accelerate

    t = cfg.training
    grad_accum = int(t.gradient_accumulation_steps)
    max_grad_norm = getattr(t, "max_grad_norm", None)
    mixed_precision = str(t.mixed_precision)
    if int(t.zero_stage) in (1, 2) and bool(t.get("deepspeed_cache_used_parameters", False)):
        from openwam.train.utils.deepspeed_compat import set_deepspeed_parameter_count_cache

        set_deepspeed_parameter_count_cache(True)
    if os.environ.get("LOCAL_RANK", "0") == "0":
        logger.info("mixed_precision = %s (from cfg.training.mixed_precision)", mixed_precision)

    plugin = accelerate.DeepSpeedPlugin(
        zero_stage=int(t.zero_stage),
        gradient_accumulation_steps=grad_accum,
        # DeepSpeed clips internally with this value (the loop's clip_grad_norm_ only reads
        # back the norm under DeepSpeed); single source = training.max_grad_norm, 0.0 = off.
        gradient_clipping=float(max_grad_norm) if max_grad_norm else 0.0,
        offload_optimizer_device=str(t.offload_optimizer_device),
    )

    return accelerate.Accelerator(
        gradient_accumulation_steps=grad_accum,
        deepspeed_plugin=plugin,
        mixed_precision=mixed_precision,
        dynamo_backend="no",
    )


def _inject_project_seed(cfg: DictConfig) -> None:
    """Propagate ``cfg.project.seed`` down to ``cfg.dataloader.seed``.

    Dataloader yamls no longer carry their own ``seed`` field; the
    authoritative source is ``project.seed`` in train.yaml. When
    ``project.seed`` is null (production stochastic runs), the dataset
    ctor's ``seed=42`` default kicks in.
    """
    project_seed = OmegaConf.select(cfg, "project.seed", default=None)
    if project_seed is None:
        return
    dl = cfg.get("dataloader", None)
    if dl is None:
        return
    OmegaConf.update(dl, "seed", int(project_seed), force_add=True)


def _train(cfg: DictConfig) -> None:
    """Package-native training path."""
    _inject_project_seed(cfg)
    _train_openwam(cfg)


def _train_openwam(cfg: DictConfig) -> None:
    """Original OpenWAM training path."""
    if os.environ.get("OPENWAM_TRAIN_EAGER") == "1":
        # DeepSpeed imports torch after the entry-point patch in some launch
        # paths; repeat it immediately before model construction.
        _disable_training_compilation()
        import torch

        logging.getLogger(__name__).info("Training eager mode: torch.compile=%r", torch.compile)
    from openwam.dataloader.registry import build_dataset
    from openwam.train.openwam_trainer import OpenWAMTrainer
    from openwam.train.utils.seeding import seed_everything

    # Seed Python random / numpy / torch BEFORE dataset construction so that
    # any reader-time randomness (e.g. MixtureDataset index_map shuffle when
    # seed isn't explicitly set, lerobot splits, etc.) is reproducible.
    # OpenWAMTrainer.__init__ re-seeds via seed_process for model init using the
    # same RANK_OFFSET rank stride (cudnn stays as configured here). Null
    # cfg.project.seed = production stochastic run, so we skip seeding here.
    project_seed = OmegaConf.select(cfg, "project.seed", default=None)
    if project_seed is not None:
        rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", 0)))
        seed_everything(int(project_seed), rank=rank)

    accelerator = _build_accelerator(cfg)

    # Build dataset via registry
    rollout_dataset_dir = cfg.get("rollout_dataset_dir")
    if rollout_dataset_dir is not None:
        from openwam.model.consistency.data import RolloutDataset

        width = int(cfg.model.architecture.action_dim)
        dataset = RolloutDataset(str(rollout_dataset_dir), "train", action_dim=width)
        val_dataset = RolloutDataset(str(rollout_dataset_dir), "val", action_dim=width)
    elif cfg.dataloader.get("episode_split_manifest"):
        import json
        from openwam.model.consistency.data import split_episodes

        data = build_dataset(cfg.dataloader, split="train")
        parts, manifest = split_episodes(data, seed=int(cfg.project.seed))
        expected = json.loads(Path(cfg.dataloader.episode_split_manifest).read_text())["base"]
        if manifest != expected:
            raise ValueError("Policy episode split differs from the teacher split manifest")
        dataset, val_dataset = parts["train"], parts["val"]
        logger.info("Episode-disjoint policy windows: train=%d, val=%d", len(dataset), len(val_dataset))
    elif cfg.get("consistency") is not None and (Path(cfg.dataloader.dataset_dir) / "manifest.json").is_file():
        from openwam.model.consistency.data import ReplayDataset, RolloutDataset, split_episodes

        width = int(cfg.model.architecture.action_dim)
        success_only = bool(cfg.dataloader.get("success_only", False))
        replay_cfg = cfg.get("replay")
        condition_only = cfg.consistency.get("source", "noise") == "noise"
        if replay_cfg is not None and not condition_only:
            raise ValueError("LIBERO replay requires noise-source consistency")
        dataset = RolloutDataset(cfg.dataloader.dataset_dir, "train", action_dim=width, success_only=success_only,
                                 condition_only=condition_only)
        val_dataset = RolloutDataset(cfg.dataloader.dataset_dir, "val", action_dim=width, success_only=success_only)
        if replay_cfg is not None:
            base_cfg = OmegaConf.masked_copy(cfg.dataloader, [key for key in cfg.dataloader if key != "success_only"])
            base_cfg.dataset_dir = replay_cfg.dataset_dir
            seed = int(cfg.project.seed)
            base = build_dataset(base_cfg, split="train")
            parts, _ = split_episodes(base, seed=seed)
            dataset = ReplayDataset(dataset, parts["train"], float(replay_cfg.ratio), seed)
            val_dataset = ReplayDataset(val_dataset, parts["val"], float(replay_cfg.ratio), seed)
            logger.info("Training samples: %d rollout conditions + %d LIBERO FM", len(dataset.datasets[0]), len(dataset.datasets[1]))
    else:
        dataset = build_dataset(cfg.dataloader, split="train")
        val_dataset = build_dataset(cfg.dataloader, split="val")
        if cfg.get("consistency") is not None and cfg.consistency.get("source", "noise") == "noise":
            from openwam.model.consistency.data import NoiseConsistencyDataset

            dataset = NoiseConsistencyDataset(dataset)
            val_dataset = NoiseConsistencyDataset(val_dataset)

    # Build trainer and run
    trainer = OpenWAMTrainer(cfg, accelerator=accelerator, dataset=dataset, val_dataset=val_dataset)
    trainer.train()


@hydra.main(version_base=None, config_path=str(PROJECT_ROOT / "configs"), config_name="train")
def main(cfg: DictConfig) -> None:
    _install_startup_noise_filter()

    # Only print on rank 0
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if local_rank == 0:
        print("=" * 60)
        print("OpenWAM Training")
        print("=" * 60)
        print(OmegaConf.to_yaml(cfg))
        print("=" * 60)
    else:
        # Silence stray ``print(...)`` calls in vendored loaders (e.g. diffsynth's
        # ``model_loader.py``) on non-main ranks — they otherwise print "Loading
        # models from: ..." / "Loaded model: { ... }" once per rank, doubling
        # the startup log. Logging-based output is unaffected.
        import builtins

        builtins.print = lambda *a, **kw: None

    sys.path.insert(0, str(PROJECT_ROOT))

    try:
        _train(cfg)
    except BaseException:
        # Bypass non-main ranks' muted print and let torchrun stop peers.
        # Collective teardown here can hang while peers are still training.
        import traceback as _tb

        rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "?"))
        sys.stderr.write(f"\n===== RANK {rank} EXCEPTION (pre-destroy) =====\n")
        sys.stderr.write(_tb.format_exc())
        sys.stderr.flush()
        sys.stdout.flush()
        raise
    else:
        # Avoid `destroy_process_group() was not called before program exit`
        # warning on shutdown by tearing down the NCCL process group cleanly.
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
