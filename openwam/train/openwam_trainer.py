"""OpenWAM joint video-action trainer (self-contained).

Call order — core skeleton only:

  __init__():  seed -> build_architecture -> freeze -> init_schedulers
               -> [latent setup] -> log param counts
  train():     build optimizer/dataloader/scheduler -> setup output dir
               -> accelerate prepare -> loop{ compute_loss -> backward/clip/step
               -> reduce metrics -> log step -> maybe save ckpt }
               -> finish_training (final ckpt, drop resume state, close wandb)

Methods below are ordered by call sequence: __init__, train, then the
helpers in the order train() reaches them (sub-helpers follow their caller).

Stateless helpers live in ``openwam.train.utils`` (config / param report / LR /
wandb / metric reduction / debug-CSV / checkpoint mgmt / optimizer groups /
seeding).

Usage:
    trainer = OpenWAMTrainer(cfg, accelerator, dataset)
    trainer.train()
"""

import itertools
import json
import logging
import math
import os
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from PIL import Image

from openwam.train.utils.checkpointing import (
    compute_resume_position,
    find_latest_accel_state,
    load_full_state,
    save_config,
    save_full_state,
    save_normalization_stats,
    save_weights,
    verify_resume_normalization_stats,
)
from openwam.train.utils.optimizer_groups import build_trainable_parameters
from openwam.train.utils.ema import EMA
from openwam.train.utils.seeding import per_step_seed, seed_process, wire_sampler_seed
from openwam.train.utils.training_utils import (
    build_cosine_scheduler,
    cfg_get,
    init_wandb,
    log_parameter_counts,
    reduce_step_metrics,
    write_debug_loss_row,
)

logger = logging.getLogger(__name__)


def _frames_to_tensor(frames) -> torch.Tensor:
    values = [
        torch.from_numpy(np.asarray(frame.convert("RGB"), dtype=np.float32).copy()).permute(2, 0, 1) / 255.0
        for frame in frames
    ]
    return torch.stack(values, dim=1)


def _video_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = (pred.float() - target.float()).pow(2).mean(dim=(0, 2, 3))
    return float((10.0 * torch.log10(1.0 / (mse + 1e-8))).mean())


def _video_ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred = pred.float().permute(1, 0, 2, 3).contiguous()
    target = target.float().permute(1, 0, 2, 3).contiguous()
    coords = torch.arange(11, dtype=pred.dtype, device=pred.device) - 5
    gaussian = torch.exp(-(coords**2) / (2.0 * 1.5**2))
    gaussian = gaussian / gaussian.sum()
    kernel = torch.outer(gaussian, gaussian).view(1, 1, 11, 11).repeat(3, 1, 1, 1)
    mean_pred = F.conv2d(pred, kernel, padding=5, groups=3)
    mean_target = F.conv2d(target, kernel, padding=5, groups=3)
    var_pred = F.conv2d(pred * pred, kernel, padding=5, groups=3) - mean_pred.square()
    var_target = F.conv2d(target * target, kernel, padding=5, groups=3) - mean_target.square()
    covariance = F.conv2d(pred * target, kernel, padding=5, groups=3) - mean_pred * mean_target
    numerator = (2 * mean_pred * mean_target + 0.01**2) * (2 * covariance + 0.03**2)
    denominator = (mean_pred.square() + mean_target.square() + 0.01**2) * (
        var_pred + var_target + 0.03**2
    )
    return float((numerator / (denominator + 1e-12)).mean())


class OpenWAMTrainer:
    """Joint video-action trainer for OpenWAM. See module docstring for call order.

    Args:
        cfg: Hydra DictConfig with model, training, data, project sections.
        accelerator: HuggingFace Accelerator instance.
        dataset: Training dataset (used for action stats loading).
    """

    # (1) Constructor — seed -> build architecture -> freeze -> init schedulers -> param report.
    def __init__(self, cfg: DictConfig, accelerator=None, dataset=None, val_dataset=None):
        self.cfg = cfg
        self.dataset = dataset
        self.val_dataset = val_dataset
        self.accelerator = accelerator

        # ---- Reproducible seed (FastWAM-style, yaml-driven) ----
        # Seed before build_architecture so DiT/ActionDiT weight init is
        # deterministic. seed_process uses the same RANK_OFFSET rank stride as
        # per_step_seed and the launcher's seed_everything, so a process's init
        # and per-step seeds share one rank window (cudnn left to the launcher).
        project_cfg = getattr(cfg, "project", None)
        yaml_seed = getattr(project_cfg, "seed", None) if project_cfg is not None else None
        self._rank = int(os.environ.get("RANK", 0))
        self._run_seed = int(yaml_seed) if yaml_seed is not None else None
        if self._run_seed is not None:
            seed_process(self._run_seed, rank=self._rank)
            if self._rank == 0:
                logger.info("Reproducible mode: cfg.project.seed=%d (rank=%d)", self._run_seed, self._rank)

        t = cfg.training
        m = cfg.model
        self.policy = cfg_get(t, "policy", None)
        self.teacher_cache = None

        # Build architecture (creates video_backbone internally from config).
        from openwam.model import build_architecture, resolve_architecture_config

        # Finetune/resume: build from the self-contained checkpoint dir
        # (skeletons from its config.yaml component specs, weights from its
        # safetensors) so model.video_backbone.model_path need not exist on
        # this host. Weights land here, BEFORE the freeze below. The ckpt config
        # is the reconstruction BASE only — on finetune this run's cfg.model is
        # layered on top (see ckpt_model_loader.merge_ckpt_model_cfg).
        finetune_path = cfg_get(t, "finetune_ckpt_path", None) or None
        resume_path = cfg_get(t, "resume_ckpt_path", None) or None
        if finetune_path and resume_path:
            raise ValueError("finetune_ckpt_path and resume_ckpt_path are mutually exclusive; set at most one.")
        self._ckpt_source_dir = finetune_path or resume_path
        if self._ckpt_source_dir is not None:
            from openwam.train.utils.ckpt_model_loader import (
                build_architecture_from_ckpt_dir,
                propagate_component_specs,
                warn_live_model_cfg_ignored,
            )

            # Finetune starts a NEW run: the ckpt config is only the
            # reconstruction base (it alone carries the component/tokenizer
            # specs), and this run's cfg.model overrides it — merged in place, so
            # the architecture built here and the config save_config() writes to
            # the new run dir are the same one. Resume continues ONE run whose
            # config.yaml is already on disk and is reused untouched, so there the
            # ckpt config stays authoritative and divergence is only reported.
            resolved_arch, self.architecture, ckpt_cfg = build_architecture_from_ckpt_dir(
                self._ckpt_source_dir,
                weights_required=finetune_path is not None,
                override_cfg=cfg if finetune_path is not None else None,
            )
            if finetune_path is not None:
                # The merge replaced the cfg.model node, so `m` (bound above)
                # still points at the pre-merge one — rebind it before `freeze`
                # and the architecture logging below read from it.
                m = cfg.model
            else:
                warn_live_model_cfg_ignored(ckpt_cfg, cfg, self._ckpt_source_dir)
                propagate_component_specs(ckpt_cfg, cfg)
        else:
            resolved_arch = resolve_architecture_config(m)
            self.architecture = build_architecture(resolved_arch.registry_name, resolved_arch.params)
        logger.info(
            "Architecture: %s (framework=%s variant=%s)",
            resolved_arch.registry_name,
            resolved_arch.canonical.framework,
            resolved_arch.canonical.variant,
        )

        # Device placement: skip .to(device) when initialize_model_on_cpu and a real
        # training Accelerator is present — DeepSpeed's prepare() then handles the move.
        _init_on_cpu = bool(t.get("initialize_model_on_cpu", False))
        if not (_init_on_cpu and self.accelerator is not None):
            self.architecture.set_dtype_device(self.architecture.dtype, self.architecture.device)

        # --- Freeze: declared per-architecture in the model yaml (freeze:);
        # freeze_modules silently skips paths absent on a given architecture.
        freeze_list = list(getattr(m, "freeze", []))
        consistency_cfg = cfg.get("consistency")
        decoder_freeze_list = []
        if consistency_cfg is not None:
            decoder_freeze_list = [name for name in freeze_list if name in (
                "video_backbone.vae", "video_backbone.video_encoder",
            )]
            freeze_list = [name for name in freeze_list if name not in decoder_freeze_list]
        if self.policy is not None:
            if self.architecture.bridge_mode != "joint":
                raise ValueError("Policy training must use bridge_mode=joint.")
            freeze_list.append("bridge_direction_embedding")
        for name in self.architecture.freeze_modules(freeze_list):
            logger.info("Frozen: %s", name)
        if decoder_freeze_list:
            for name in self.architecture.freeze_modules(decoder_freeze_list, no_grad=False):
                logger.info("Frozen with input gradients: %s", name)

        # Initialize all schedulers (video + action) inside architecture
        self.architecture.init_training_schedulers(1000)

        # Loss weights from the training config
        self.lambda_video = float(t.lambda_video)
        self.lambda_action = float(t.lambda_action)

        # Push forward-time training flags onto the architecture so prepare_inputs
        # is self-contained.
        self.architecture.set_training_runtime(
            use_gradient_checkpointing=bool(t.use_gradient_checkpointing),
            use_gradient_checkpointing_offload=bool(t.use_gradient_checkpointing_offload),
            max_timestep_boundary=float(t.max_timestep_boundary),
            min_timestep_boundary=float(t.min_timestep_boundary),
        )

        self.consistency = None
        self._project_auxiliary_gradients = False
        if consistency_cfg is not None:
            consistency_source = str(consistency_cfg.get("source", "noise"))
            if consistency_source == "contrastive":
                from openwam.model.consistency.contrastive_loss import ContrastiveConsistencyLoss as ConsistencyLoss
            else:
                from openwam.model.consistency.loss import ConsistencyLoss

            if self.architecture.bridge_mode != "joint" or self.policy is not None:
                raise ValueError("Consistency training requires joint WAM without policy distillation")
            self.consistency = ConsistencyLoss(consistency_cfg, self.accelerator.device)
            self._project_auxiliary_gradients = bool(
                consistency_cfg.get("project_auxiliary_gradients", False)
            )
            if self._project_auxiliary_gradients and int(t.gradient_accumulation_steps) != 1:
                raise ValueError(
                    "consistency.project_auxiliary_gradients currently requires "
                    "training.gradient_accumulation_steps=1"
                )
        backbone = self.architecture.video_backbone
        if not any(p.requires_grad for p in backbone.text_encoder.parameters()):
            backbone.train_prompt_cache = {}

        self.model = self  # self-reference some external callers expect

        is_main = self.accelerator is None or self.accelerator.is_main_process
        log_parameter_counts(self.architecture, is_main=is_main)

    # (2) Driver — build optimizer/dataloader/scheduler -> setup dir -> accelerate prepare
    #     -> (resume) -> epoch/step loop{compute_loss -> log_step -> save} -> finish_training.
    def train(self, num_epochs: int = None, max_steps: int = None):
        """Run the training loop (HuggingFace Accelerate distributed).

        Three entry modes (train.yaml finetune/resume fields): fresh, finetune warm-start
        (weights loaded at construction), or resume (load full state after prepare).
        """
        t = self.cfg.training
        num_epochs = num_epochs or cfg_get(t, "num_epochs", None)
        num_epochs = int(num_epochs) if num_epochs is not None else None
        max_steps = max_steps or getattr(t, "max_steps", None)
        batch_size = int(t.batch_size)
        grad_accum = int(t.gradient_accumulation_steps)

        debug = bool(getattr(t, "debug", False))
        if debug:
            max_steps = 20
            logger.info("DEBUG mode: max_steps=20, validation-driven checkpointing, constant LR")

        # num_epochs=null means step-only training: max_steps is the sole stop condition.
        if num_epochs is None and not max_steps:
            raise ValueError(
                "training.num_epochs and training.max_steps are both unset; "
                "set num_epochs, or set max_steps for step-only training."
            )

        # finetune/resume validation + architecture construction happen in
        # __init__ (self-contained ckpt-dir path); only resume needs a path here.
        resume_path = cfg_get(t, "resume_ckpt_path", None) or None

        optimizer = self.build_optimizer()
        dataloader = self.build_dataloader(batch_size)
        val_dataloader = self.build_validation_dataloader()
        max_grad_norm = float(t.max_grad_norm) if getattr(t, "max_grad_norm", None) else None

        n_proc = self.accelerator.num_processes
        steps_per_epoch = math.ceil(len(dataloader) / grad_accum)
        # max_steps counts micro-steps (global_step); convert to optimizer steps for the LR horizon.
        max_opt_steps = math.ceil(max_steps / grad_accum) if max_steps else None
        if num_epochs is not None:
            # prepare() shards the dataloader ~1/n_proc; fold that in so total_opt_steps is the
            # per-process optimizer steps the loop actually runs (same unit as max_opt_steps).
            steps_per_epoch = math.ceil(steps_per_epoch / n_proc)
            total_opt_steps = steps_per_epoch * num_epochs
            if max_opt_steps:
                total_opt_steps = min(total_opt_steps, max_opt_steps)
        else:
            total_opt_steps = max_opt_steps
        scheduler = self.build_lr_scheduler(optimizer, total_opt_steps, debug=debug)

        save_full_states_for_resume = bool(getattr(t, "save_full_states_for_resume", False))
        save_best_full_state = bool(getattr(t, "save_best_full_state", True))
        ema_decay = cfg_get(t, "ema_decay", None)
        if ema_decay is not None and (save_full_states_for_resume or resume_path):
            raise ValueError("EMA training saves latest/best weights only; optimizer-state resume is not supported")

        # Finetune warm-start weights were already loaded at architecture
        # construction (__init__, self-contained ckpt-dir path). Step stays 0.

        is_main = self.accelerator.is_main_process
        output_path, resume_state_dir = self.setup_output_dir(debug, resume_path)
        selection_key = "loss_fm" if self.consistency is not None or cfg_get(self.cfg, "rollout_dataset_dir", None) else "loss"
        best_val_loss = self._load_best_validation_loss(output_path)
        if is_main and math.isfinite(best_val_loss):
            logger.info("[checkpoint] Existing best validation %s: %.6f", selection_key, best_val_loss)
        optimizer, dataloader, scheduler, val_dataloader = self.prepare_accelerate(
            optimizer, dataloader, scheduler, val_dataloader
        )
        ema = EMA(self.accelerator.unwrap_model(self.architecture), float(ema_decay)) if ema_decay is not None else None

        if self._run_seed is not None:
            from openwam.dataloader.mixture import MixtureDataset

            if isinstance(self.dataset, MixtureDataset):
                logger.info(
                    "Skipping DataLoader sampler seed wiring for MixtureDataset; "
                    "its index-map shuffle is seeded by the dataset itself."
                )
            else:
                wire_sampler_seed(dataloader, int(self._run_seed), rank=self._rank)

        all_params = [p for group in optimizer.param_groups for p in group["params"]]

        is_main = self.accelerator is None or self.accelerator.is_main_process
        wandb_run = None if (debug or not is_main) else init_wandb(self.cfg)

        from tqdm import tqdm

        if num_epochs is not None:
            total_steps = len(dataloader) * num_epochs
            if max_steps:
                total_steps = min(total_steps, max_steps)
        else:
            total_steps = max_steps

        import time as _time

        opt_step = 0
        global_step = 0
        start_epoch = 0
        skip_first = 0

        # Resume: restore full state AFTER prepare, then map global_step -> (epoch, skip).
        if resume_state_dir is not None:
            global_step, opt_step, start_epoch, skip_first = self.resume_if_configured(
                resume_state_dir, dataloader, grad_accum
            )
            already_done = (num_epochs is not None and start_epoch >= num_epochs) or (
                max_steps and global_step >= max_steps
            )
            if already_done:
                logger.info("[resume] global_step=%d already complete; finishing.", global_step)
                self.finish_training(
                    output_path,
                    wandb_run,
                )
                return
            if skip_first > 0 and self._run_seed is None:
                logger.warning(
                    "[resume] mid-epoch resume (skip_first=%d) without project.seed: DataLoader "
                    "shuffle is non-reproducible, so the resumed epoch's batch order differs from "
                    "the original run — samples may be silently re-fed or skipped. Set project.seed "
                    "for faithful mid-epoch resume.",
                    skip_first,
                )

        _step_t0 = _time.monotonic()
        if self.policy is not None:
            from pathlib import Path
            from openwam.train.teacher_cache import CACHE_EPOCHS, TeacherCache, dataset_signature, schedule_spec

            self.teacher_cache = TeacherCache(
                self.policy.cache, cycle=start_epoch // CACHE_EPOCHS,
                signature=dataset_signature(self.cfg.dataloader, len(self.dataset)),
                schedule=schedule_spec(self.accelerator.unwrap_model(self.architecture), t))
            metadata = self.teacher_cache.metadata
            checkpoint = Path(self.policy.teacher)
            if (metadata["num_samples"] != len(self.dataset) or metadata["seed"] != self.policy.seed
                    or metadata["checkpoint"] != str(checkpoint.resolve())
                    or metadata["checkpoint_size"] != checkpoint.stat().st_size
                    or metadata["checkpoint_mtime_ns"] != checkpoint.stat().st_mtime_ns):
                raise ValueError("Policy cache does not match the specified teacher, dataset or seed.")
        pbar = tqdm(total=total_steps, desc="Training", unit="step", initial=min(global_step, total_steps))

        assert self.accelerator is not None, "OpenWAMTrainer requires an Accelerator"

        # Per-step manual_seed makes timestep + noise sampling in compute_loss
        # reproducible across runs and ZeRO stages: same (rank, step) -> same RNG,
        # different ranks at the same step keep in-batch timestep diversity.
        # Gated on _run_seed so unseeded production runs stay fully stochastic.
        epochs = itertools.count(start_epoch) if num_epochs is None else range(start_epoch, num_epochs)
        for epoch in epochs:
            self._epoch = epoch
            if hasattr(dataloader, "set_epoch"):
                dataloader.set_epoch(epoch)
            if hasattr(self.dataset, "set_epoch"):
                self.dataset.set_epoch(epoch)
            # On the resumed epoch, skip the batches already consumed before the checkpoint.
            if epoch == start_epoch and skip_first > 0:
                from accelerate import skip_first_batches

                epoch_iter = skip_first_batches(dataloader, skip_first)
            else:
                epoch_iter = dataloader
            for batch in epoch_iter:
                if self._run_seed is not None:
                    step_seed = per_step_seed(self._run_seed, rank=self._rank, step=global_step)
                    torch.manual_seed(step_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(step_seed)
                # Consistency updates can be scheduled independently while keeping
                # the configured lambda weights unchanged.  ``opt_step`` is the
                # optimizer-update index (rather than the micro-step index), so a
                # gradient-accumulation window consistently uses one branch.
                consistency_mode = self._consistency_update_mode(opt_step)
                with self.accelerator.accumulate(self.architecture):
                    if consistency_mode is None:
                        losses = self.compute_loss(batch)
                    else:
                        losses = self.compute_loss(batch, consistency_mode=consistency_mode)
                    loss = losses["total"]
                    projection_metrics = {}
                    if (
                        getattr(self, "_project_auxiliary_gradients", False)
                        and self.consistency is not None
                        and consistency_mode in (None, "joint", "both", "fdm", "idm")
                    ):
                        fm_objective = losses.pop("_fm_objective", None)
                        auxiliary_objective = losses.pop("_auxiliary_objective", None)
                        if fm_objective is None or auxiliary_objective is None:
                            raise RuntimeError(
                                "Gradient projection requested but differentiable FM/auxiliary "
                                "loss components were not returned by the architecture."
                            )
                        projection_metrics = self._backward_with_projected_auxiliary(
                            fm_objective, auxiliary_objective
                        )
                    else:
                        # These entries are private differentiable handles and
                        # must never leak into scalar logging.
                        losses.pop("_fm_objective", None)
                        losses.pop("_auxiliary_objective", None)
                        self.accelerator.backward(loss)
                    losses.update(projection_metrics)

                    grad_norm = torch.tensor(0.0, device=loss.device)
                    if self.accelerator.sync_gradients:
                        if max_grad_norm is not None:
                            grad_norm_val = self.accelerator.clip_grad_norm_(all_params, max_grad_norm)
                            grad_norm = torch.tensor(float(grad_norm_val), device=loss.device)
                        optimizer.step()
                        if ema is not None and not self.accelerator.optimizer_step_was_skipped:
                            ema.update()
                        if scheduler is not None:
                            scheduler.step()
                        optimizer.zero_grad()
                        opt_step += 1

                global_step += 1

                metrics = reduce_step_metrics(self.accelerator, losses, grad_norm)

                current_lr = optimizer.param_groups[0]["lr"]
                _now = _time.monotonic()
                steps_per_sec = 1.0 / max(_now - _step_t0, 1e-9)
                _step_t0 = _now

                self.log_step(
                    metrics=metrics,
                    global_step=global_step,
                    opt_step=opt_step,
                    epoch=epoch,
                    lr=current_lr,
                    steps_per_sec=steps_per_sec,
                    batch_size=batch_size,
                    pbar=pbar,
                    wandb_run=wandb_run,
                    debug=debug,
                    output_path=output_path,
                )

                validation_steps = int(cfg_get(t, "validation_steps", 0) or 0)
                if validation_steps and global_step % validation_steps == 0:
                    save_weights(self.accelerator, self.architecture, output_path, global_step, tag="latest")
                    if save_full_states_for_resume:
                        save_full_state(
                            self.accelerator,
                            output_path,
                            global_step,
                            opt_step,
                            epoch,
                            tag="latest",
                            extra_state={"batches_per_epoch": len(dataloader)} if self.policy is not None else None,
                        )
                    with ema.apply() if ema is not None else nullcontext():
                        validation_metrics = self.validate(val_dataloader, output_path, global_step)
                        if is_main:
                            logger.info("[validation %s step %d] %s", "ema" if ema is not None else "model",
                                        global_step, validation_metrics)
                            if wandb_run is not None:
                                wandb_run.log(
                                    {f"validation/{key}": value for key, value in validation_metrics.items()},
                                    step=global_step,
                                )
                        candidate_val_loss = float(validation_metrics.get(selection_key, float("inf")))
                        if math.isfinite(candidate_val_loss) and candidate_val_loss < best_val_loss:
                            best_val_loss = candidate_val_loss
                            if is_main:
                                logger.info("[checkpoint] New best validation %s %.6f at step %d",
                                            selection_key, best_val_loss, global_step)
                            save_weights(self.accelerator, self.architecture, output_path, global_step, tag="best")
                            if save_full_states_for_resume and save_best_full_state:
                                save_full_state(
                                    self.accelerator, output_path, global_step, opt_step, epoch, tag="best",
                                    extra_state={
                                        "batches_per_epoch": len(dataloader),
                                        "validation_loss": candidate_val_loss,
                                    } if self.policy is not None else {"validation_loss": candidate_val_loss},
                                )
                    _step_t0 = _time.monotonic()
                if max_steps and global_step >= max_steps:
                    if self.policy is not None:
                        self._save_policy_checkpoint(output_path, global_step, opt_step, epoch, len(dataloader))
                    elif self.consistency is not None and not (
                        validation_steps and global_step % validation_steps == 0
                    ):
                        save_weights(self.accelerator, self.architecture, output_path, global_step, tag="latest")
                        if save_full_states_for_resume:
                            save_full_state(self.accelerator, output_path, global_step, opt_step, epoch, tag="latest")
                    pbar.close()
                    self.finish_training(
                        output_path,
                        wandb_run,
                    )
                    return

            if self.policy is not None and ((epoch + 1) % CACHE_EPOCHS == 0 or epoch + 1 == num_epochs):
                self._save_policy_checkpoint(output_path, global_step, opt_step, epoch, len(dataloader))
                pbar.close()
                self.finish_training(output_path, wandb_run)
                return

        if self.consistency is not None and global_step > 0 and not (
            validation_steps and global_step % validation_steps == 0
        ):
            save_weights(self.accelerator, self.architecture, output_path, global_step, tag="latest")
            if save_full_states_for_resume:
                save_full_state(self.accelerator, output_path, global_step, opt_step, epoch, tag="latest")
        pbar.close()
        self.finish_training(
            output_path,
            wandb_run,
        )

    def _save_policy_checkpoint(self, output_path, global_step, opt_step, epoch, batches_per_epoch):
        save_weights(self.accelerator, self.architecture, output_path, global_step, tag="latest")
        save_full_state(self.accelerator, output_path, global_step, opt_step, epoch, tag="latest",
                        extra_state={"batches_per_epoch": batches_per_epoch})

    # (3) Called by train() first — AdamW over the per-module (action/video) LR param groups.
    def build_optimizer(self) -> torch.optim.Optimizer:
        """AdamW over the per-module (action/video) LR parameter groups."""
        t = self.cfg.training
        params = build_trainable_parameters(
            self,
            action_lr=float(t.action_lr) if getattr(t, "action_lr", None) else None,
            video_lr=float(t.video_lr) if getattr(t, "video_lr", None) else None,
        )
        betas = tuple(getattr(t, "adam_betas", [0.9, 0.95]))
        return torch.optim.AdamW(params, lr=float(t.learning_rate), weight_decay=float(t.weight_decay), betas=betas)

    # (4) Called by train() — build the training DataLoader (seeded generator when reproducible).
    def build_dataloader(self, batch_size: int) -> torch.utils.data.DataLoader:
        """Build the training DataLoader.

        ``MixtureDataset`` already owns a shuffled virtual index map and
        reshuffles it in ``set_epoch``.  Do not wrap it in PyTorch's
        ``RandomSampler``: on a large mixture that would build a second full-size
        permutation, convert it to Python integers, and duplicate it in every
        rank. Other datasets keep the standard DataLoader shuffle.

        When ``cfg.project.seed`` is set, wires a per-rank ``generator`` and a
        ``worker_init_fn`` so dataset-side randomness is reproducible across
        runs while keeping per-epoch / per-worker variation.
        """
        from openwam.dataloader.mixture import MixtureDataset

        t = self.cfg.training
        shuffle = not isinstance(self.dataset, MixtureDataset)
        kwargs: dict = dict(
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=int(t.dataset_num_workers),
            collate_fn=list,
            pin_memory=True,
        )
        if kwargs["num_workers"] > 0:
            kwargs["prefetch_factor"] = 1
        if not shuffle:
            logger.info(
                "DataLoader shuffle disabled for MixtureDataset; its shuffled index map "
                "is reshuffled by dataset.set_epoch(epoch)."
            )
        if self._run_seed is not None:
            from openwam.train.utils.seeding import dataloader_worker_init_fn, make_dataloader_generator

            kwargs["generator"] = make_dataloader_generator(self._run_seed, rank=self._rank)
            kwargs["worker_init_fn"] = dataloader_worker_init_fn
        dataset = self.dataset
        if getattr(self, "policy", None) is not None:
            from openwam.train.teacher_cache import IndexedDataset
            dataset = IndexedDataset(dataset)
        return torch.utils.data.DataLoader(dataset, **kwargs)

    def build_validation_dataloader(self):
        if self.val_dataset is None or len(self.val_dataset) == 0:
            return None
        t = self.cfg.training
        requested = int(cfg_get(t, "validation_loss_samples", 256))
        sample_count = min(requested, len(self.val_dataset))
        indices = np.linspace(0, len(self.val_dataset) - 1, sample_count, dtype=np.int64).tolist()
        subset = torch.utils.data.Subset(self.val_dataset, indices)
        kwargs = dict(
            dataset=subset,
            batch_size=int(cfg_get(t, "validation_loss_batch_size", 8)),
            shuffle=False,
            num_workers=int(t.dataset_num_workers),
            collate_fn=list,
            pin_memory=True,
        )
        if kwargs["num_workers"] > 0:
            kwargs["prefetch_factor"] = 1
        return torch.utils.data.DataLoader(
            **kwargs,
        )

    # (5) Called by train() — linear-warmup + cosine schedule, or None (constant LR / debug).
    def build_lr_scheduler(self, optimizer, total_opt_steps: int, debug: bool = False):
        """Linear-warmup + cosine schedule, or None (constant LR / debug)."""
        t = self.cfg.training
        if debug:
            return None
        if getattr(t, "lr_scheduler", None) == "cosine":
            return build_cosine_scheduler(
                optimizer, total_opt_steps=total_opt_steps, cfg=self.cfg, num_processes=self.accelerator.num_processes
            )
        return None

    # (6) Called by train() — locate/create the run dir and resolve the resume state dir.
    def setup_output_dir(self, debug: bool, resume_path: str | None) -> tuple[str, str | None]:
        """Locate/create the run dir and resolve the resume state dir.

        With a usable resume state the run dir is REUSED (assets/config/norm already
        present); otherwise rank-0 creates a fresh timestamped dir and broadcasts it.
        All ranks resolve ``resume_state_dir`` independently (shared FS, deterministic),
        so a missing-state error raises on every rank without deadlocking the broadcast.
        Returns ``(output_path, resume_state_dir)``.
        """
        base_output_path = getattr(self.cfg.training, "output_path", "./models")
        is_main = self.accelerator.is_main_process

        resume_state_dir = find_latest_accel_state(resume_path) if resume_path else None
        if resume_path and resume_state_dir is None:
            raise FileNotFoundError(
                f"resume_ckpt_path={resume_path} has no usable accel_state_latest; full states "
                f"are only written when training.save_full_states_for_resume=true — use finetune_ckpt_path "
                f"to warm-start from weights instead."
            )
        if resume_state_dir is not None:
            output_path = os.path.dirname(resume_state_dir)
            logger.info("[resume] reusing run dir %s (state=%s)", output_path, os.path.basename(resume_state_dir))
            # Keep the checkpoint-dir deploy artifact; refuse resume when it
            # diverges from the dataset transform (legacy or regenerated stats).
            if self.dataset is not None:
                verify_resume_normalization_stats(output_path, self.dataset)
            return output_path, resume_state_dir

        if is_main:
            from datetime import datetime

            run_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            if debug:
                run_dir_name += "_debug"
            output_path = (str(self.policy.run_dir) if getattr(self, "policy", None) is not None
                           else os.path.join(base_output_path, run_dir_name))
            os.makedirs(output_path, exist_ok=True)
            # Self-contained deploy: backbones save assets, then config + action stats.
            # BEFORE save_config so config.yaml carries the merged reconstruction specs.
            self.architecture.save_assets_for_deployment(output_path, self.cfg)
            if self._ckpt_source_dir is not None:
                # Self-contained finetune/resume: model_path may be unreachable,
                # so relay the tokenizer files from the source ckpt dir instead.
                from openwam.train.utils.ckpt_model_loader import copy_ckpt_artifacts

                copy_ckpt_artifacts(self._ckpt_source_dir, output_path)
            save_config(output_path, self.cfg)
            if self.dataset is not None:
                save_normalization_stats(output_path, self.dataset)
        else:
            output_path = None
        import torch.distributed as dist

        path_list = [output_path] if is_main else [None]
        dist.broadcast_object_list(path_list, src=0)
        output_path = path_list[0]
        logger.info("Checkpoints will be saved to %s", output_path)
        return output_path, None

    # (7) Called by train() — wrap architecture/optimizer/dataloader with the DeepSpeed Accelerator.
    def prepare_accelerate(self, optimizer, dataloader, scheduler, val_dataloader=None):
        """Wrap architecture/optimizer/dataloader with the DeepSpeed Accelerator."""
        prepare_args = [self.architecture, optimizer, dataloader]
        if val_dataloader is not None:
            prepare_args.append(val_dataloader)
        if scheduler is not None:
            prepare_args.append(scheduler)
            prepared = self.accelerator.prepare(*prepare_args)
            self.architecture, optimizer, dataloader = prepared[:3]
            if val_dataloader is not None:
                val_dataloader, scheduler = prepared[3], prepared[4]
            else:
                scheduler = prepared[3]
        else:
            prepared = self.accelerator.prepare(*prepare_args)
            self.architecture, optimizer, dataloader = prepared[:3]
            if val_dataloader is not None:
                val_dataloader = prepared[3]
        # After prepare, self.architecture is the wrapped handle used for the loop's
        # forward/backward. Architecture-level helpers must run on the UNDERLYING
        # module, not the wrapper: DeepSpeedEngine.__getattr__ forwards unknown attrs
        # to the inner module, but DistributedDataParallel does NOT — so calling
        # set_dtype_device/move_frozen_to_device on the wrapper would raise
        # AttributeError under a hypothetical plain-DDP accelerator (world_size>1).
        # unwrap_model returns the inner module for both backends (no-op single-GPU,
        # where Accelerate adds no wrapper). NB: this only covers these setup-time
        # helpers — the training loop's self.architecture.prepare_inputs/compute_loss
        # calls would hit the same non-forwarding wrapper if a non-DeepSpeed multi-GPU
        # path is ever reintroduced.
        arch = self.accelerator.unwrap_model(self.architecture)
        # Propagate device down through architecture; frozen modules (T5/VAE) idempotent move.
        arch.set_dtype_device(arch.dtype, self.accelerator.device)
        arch.move_frozen_to_device(self.accelerator.device)
        logger.info(
            "architecture wrapped (%s), device=%s",
            type(self.architecture).__name__,
            self.accelerator.device,
        )
        return optimizer, dataloader, scheduler, val_dataloader

    # (8) Called by train() on the resume path — restore full state, map step -> (start_epoch, skip).
    def resume_if_configured(self, resume_state_dir: str, dataloader, grad_accum: int) -> tuple[int, int, int, int]:
        """Load full state (after prepare) and map global_step -> (start_epoch, skip_first_batches).

        Returns (global_step, opt_step, start_epoch, skip).
        """
        is_main = self.accelerator.is_main_process
        if is_main:
            logger.info("[resume] loading Accelerate state from %s", resume_state_dir)
        meta = load_full_state(self.accelerator, resume_state_dir)
        global_step = int(meta.get("global_step", 0))
        # Align global_step to the grad_accum boundary skip was floored to, then derive
        # opt_step from it — otherwise floored-off batches re-train and per-step seeds
        # (keyed on global_step) drift. No-op at grad_accum=1.
        start_epoch, skip, global_step = compute_resume_position(global_step, len(dataloader), grad_accum)
        opt_step = global_step // grad_accum
        if is_main:
            logger.info(
                "[resume] resumed at global_step=%d opt_step=%d epoch=%d skip_first=%d",
                global_step,
                opt_step,
                start_epoch,
                skip,
            )
        return global_step, opt_step, start_epoch, skip

    # (9) Called each step in train()'s loop — joint video-action loss dict (total/video/action).
    def _consistency_update_mode(self, opt_step: int) -> str | None:
        """Return the active consistency branch for an optimizer update.

        The default ``joint`` mode preserves the original behavior.  In
        ``alternating`` mode, ``fdm_steps`` updates use only the FDM
        consistency term, followed by ``idm_steps`` updates using only IDM.
        The configured ``lambda_idm``/``lambda_fdm`` values remain untouched;
        the mode only masks the inactive branch for this update.
        """
        consistency_cfg = self.cfg.get("consistency")
        if self.consistency is None or consistency_cfg is None:
            return None
        mode = str(consistency_cfg.get("update_mode", "joint")).lower()
        if mode in ("joint", "both", "simultaneous"):
            return None
        if mode not in ("alternating", "alternate"):
            raise ValueError(
                "Unknown consistency.update_mode={!r}; expected 'joint' or 'alternating'.".format(mode)
            )
        fdm_steps = int(consistency_cfg.get("fdm_steps", 1))
        idm_steps = int(consistency_cfg.get("idm_steps", 1))
        if fdm_steps < 1 or idm_steps < 1:
            raise ValueError("consistency.fdm_steps and consistency.idm_steps must both be >= 1")
        position = int(opt_step) % (fdm_steps + idm_steps)
        return "fdm" if position < fdm_steps else "idm"

    def compute_loss(self, batch, consistency_mode: str | None = None) -> dict:
        """Compute joint video-action loss. Returns dict: total/video/action."""
        if not isinstance(batch, list):
            batch = [batch]

        inputs = self.architecture.prepare_inputs(batch)
        if self.lambda_action > 0 and inputs.get("actions") is None:
            raise ValueError("lambda_action > 0 but no action in data.")

        if getattr(self, "teacher_cache", None) is not None:
            inputs["teacher_targets"] = self.teacher_cache.batch(
                [sample["cache_index"] for sample in batch], self._epoch, inputs["input_latents"].device)
            inputs["lambda_align_video"] = float(self.policy.lambda_video)
            inputs["lambda_align_action"] = float(self.policy.lambda_action)
        if self.consistency is not None:
            self.consistency.metrics = {}
        compute_kwargs = dict(
            **inputs,
            lambda_video=self.lambda_video,
            lambda_action=self.lambda_action,
            consistency=self.consistency,
        )
        # Only the joint consistency architecture consumes this control key.
        # Avoid passing it through unrelated architecture ``**inputs`` paths
        # (for example the standalone IDM architecture).
        if self.consistency is not None:
            compute_kwargs["consistency_mode"] = consistency_mode
        result = self.architecture.compute_loss(**compute_kwargs)

        losses = {
            "total": result["loss"],
            "video": result.get("loss_video", torch.tensor(0.0)),
            "action": result.get("loss_action", torch.tensor(0.0)),
        }
        if "loss_fm_for_grad" in result:
            losses["_fm_objective"] = result["loss_fm_for_grad"]
        if consistency_mode == "idm" and "loss_idm_for_grad" in result:
            losses["_auxiliary_objective"] = result["loss_idm_for_grad"]
        elif consistency_mode == "fdm" and "loss_fdm_for_grad" in result:
            losses["_auxiliary_objective"] = result["loss_fdm_for_grad"]
        elif consistency_mode in (None, "joint", "both"):
            # Joint mode projects the combined consistency gradient.  This
            # keeps both IDM and FDM active on every update while requiring
            # only one auxiliary gradient evaluation.
            auxiliary_terms = [
                result[key]
                for key in ("loss_idm_for_grad", "loss_fdm_for_grad")
                if key in result
            ]
            if auxiliary_terms:
                losses["_auxiliary_objective"] = sum(auxiliary_terms[1:], auxiliary_terms[0])
        for key in ("align_video", "align_action", "idm", "fdm"):
            if f"loss_{key}" in result:
                losses[key] = result[f"loss_{key}"]
        if self.consistency is not None:
            losses.update(self.consistency.metrics)
        return losses

    def _backward_with_projected_auxiliary(self, fm_loss, auxiliary_loss) -> dict:
        """Backprop FM plus an auxiliary loss after removing opposing gradient.

        The projection is standard half-space surgery applied to the combined
        IDM+FDM auxiliary gradient in joint mode:

            g_aux <- g_aux - min(0, <g_aux,g_fm>) / ||g_fm||² * g_fm

        Under ZeRO-2 the two backward passes leave only the local gradient
        partition on each rank.  We keep one local FM copy, all-reduce two
        scalar statistics, edit the auxiliary partition in place, and let the
        normal DeepSpeed step consume it.  This avoids gathering full model
        gradients on every GPU.
        """
        if self.accelerator is None:
            raise RuntimeError("Gradient projection requires an Accelerator")

        distributed_type = getattr(self.accelerator, "distributed_type", None)
        is_deepspeed = getattr(distributed_type, "name", str(distributed_type)) == "DEEPSPEED"
        if is_deepspeed:
            return self._backward_projected_deepspeed(fm_loss, auxiliary_loss)

        # Plain single-process/DDP fallback.  This path is useful for small
        # unit tests and keeps the projection semantics independent of ZeRO.
        params = [p for p in self.accelerator.unwrap_model(self.architecture).parameters() if p.requires_grad]
        fm_grads = torch.autograd.grad(fm_loss, params, retain_graph=True, allow_unused=True)
        aux_grads = torch.autograd.grad(auxiliary_loss, params, allow_unused=True)
        fm_norm_sq = torch.zeros((), device=fm_loss.device, dtype=torch.float32)
        dot = torch.zeros_like(fm_norm_sq)
        for fm_grad, aux_grad in zip(fm_grads, aux_grads):
            if fm_grad is None:
                continue
            fm_value = fm_grad.float()
            fm_norm_sq = fm_norm_sq + fm_value.square().sum()
            if aux_grad is not None:
                dot = dot + (aux_grad.float() * fm_value).sum()
        coefficient = dot / fm_norm_sq.clamp_min(1e-12)
        applied = bool(dot.item() < 0.0 and fm_norm_sq.item() > 0.0)
        for parameter, fm_grad, aux_grad in zip(params, fm_grads, aux_grads):
            if fm_grad is None and aux_grad is None:
                parameter.grad = None
                continue
            fm_value = torch.zeros_like(parameter) if fm_grad is None else fm_grad
            aux_value = torch.zeros_like(parameter) if aux_grad is None else aux_grad
            if applied:
                combined = aux_value + fm_value * (1.0 - coefficient.to(fm_value.dtype))
            else:
                combined = aux_value + fm_value
            parameter.grad = combined
        aux_norm_sq = torch.zeros_like(fm_norm_sq)
        for aux_grad in aux_grads:
            if aux_grad is not None:
                aux_norm_sq = aux_norm_sq + aux_grad.float().square().sum()
        cosine = dot / (fm_norm_sq * aux_norm_sq).clamp_min(1e-12).sqrt()
        return {
            "aux_grad_cosine": cosine.detach(),
            "aux_grad_projected": torch.tensor(float(applied), device=fm_loss.device),
        }

    @staticmethod
    def _reset_deepspeed_gradient_partition(zero_optimizer) -> None:
        """Clear ZeRO-2's transient gradient buffers before a second backward."""
        zero_optimizer.zero_grad(set_to_none=True)
        for name in ("averaged_gradients", "all_grad_tensors"):
            buffers = getattr(zero_optimizer, name, None)
            if buffers is not None:
                for key in list(buffers):
                    buffers[key] = None
        # A second backward reuses the same forward graph.  Reinitialize the
        # per-backward bookkeeping that a normal engine.forward would reset.
        clear_seen = getattr(zero_optimizer, "clear_backward_seen_flag", None)
        if clear_seen is not None:
            clear_seen()
        if hasattr(zero_optimizer, "ready_for_gradients"):
            zero_optimizer.ready_for_gradients = False
        if hasattr(zero_optimizer, "micro_step_id"):
            zero_optimizer.micro_step_id = -1

    def _backward_projected_deepspeed(self, fm_loss, auxiliary_loss) -> dict:
        """ZeRO-2 implementation of :meth:`_backward_with_projected_auxiliary`."""
        engine = self.accelerator.deepspeed_engine_wrapped.engine
        zero_optimizer = engine.optimizer
        engine.set_gradient_accumulation_boundary(is_boundary=True)

        engine.backward(fm_loss, retain_graph=True, scale_wrt_gas=True)
        fm_partitions = {
            group: [gradient.detach().clone() for gradient in gradients]
            for group, gradients in zero_optimizer.averaged_gradients.items()
            if gradients is not None
        }
        self._reset_deepspeed_gradient_partition(zero_optimizer)

        engine.backward(auxiliary_loss, retain_graph=False, scale_wrt_gas=True)
        auxiliary_partitions = zero_optimizer.averaged_gradients

        dot = torch.zeros((), device=fm_loss.device, dtype=torch.float32)
        fm_norm_sq = torch.zeros_like(dot)
        aux_norm_sq = torch.zeros_like(dot)
        for group, fm_gradients in fm_partitions.items():
            aux_gradients = auxiliary_partitions.get(group)
            if aux_gradients is None:
                continue
            for fm_gradient, aux_gradient in zip(fm_gradients, aux_gradients):
                fm_value = fm_gradient.float()
                aux_value = aux_gradient.float()
                fm_norm_sq = fm_norm_sq + fm_value.square().sum()
                aux_norm_sq = aux_norm_sq + aux_value.square().sum()
                dot = dot + (fm_value * aux_value).sum()

        # The local partitions are disjoint, so scalar all-reduction gives the
        # dot products and norms of the full model gradients.
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(dot, op=dist.ReduceOp.SUM)
            dist.all_reduce(fm_norm_sq, op=dist.ReduceOp.SUM)
            dist.all_reduce(aux_norm_sq, op=dist.ReduceOp.SUM)

        apply_projection = bool(dot.item() < 0.0 and fm_norm_sq.item() > 0.0)
        coefficient = (dot / fm_norm_sq.clamp_min(1e-12)).item()
        for group, fm_gradients in fm_partitions.items():
            aux_gradients = auxiliary_partitions.get(group)
            if aux_gradients is None:
                continue
            for fm_gradient, aux_gradient in zip(fm_gradients, aux_gradients):
                # ``averaged_gradients`` is the exact buffer consumed by
                # ZeRO-2's optimizer step; edit it in place.
                aux_gradient.add_(fm_gradient, alpha=(1.0 - coefficient) if apply_projection else 1.0)

        # DeepSpeed's backward wrapper normally calls engine.step itself.  We
        # used the engine directly for the two-pass surgery, so perform that
        # step here; the AcceleratedOptimizer.step() in the outer loop is a
        # documented no-op for DeepSpeed.
        engine.step()
        cosine = dot / (fm_norm_sq * aux_norm_sq).clamp_min(1e-12).sqrt()
        return {
            "aux_grad_cosine": cosine.detach(),
            "aux_grad_projected": torch.tensor(float(apply_projection), device=fm_loss.device),
        }

    @torch.no_grad()
    def validate(self, dataloader, output_path: str, global_step: int) -> dict[str, float]:
        """Evaluate FM loss broadly and endpoint generation on eight fixed windows."""

        if dataloader is None or self.val_dataset is None:
            return {}
        arch = self.accelerator.unwrap_model(self.architecture)
        was_training = arch.training
        arch.eval()

        loss_keys = ["loss", "loss_video", "loss_action"]
        if self.consistency is not None:
            loss_keys += ["loss_idm", "loss_fdm"]
        loss_sums = torch.zeros(len(loss_keys) + 1, device=self.accelerator.device, dtype=torch.float64)
        fm_validation = self.consistency is not None
        fm_sums = torch.zeros(3, device=self.accelerator.device, dtype=torch.float64)
        for batch_index, batch in enumerate(dataloader):
            seed = int(cfg_get(self.cfg.project, "seed", 42)) + 100_000 + batch_index + self._rank * 10_000
            torch.manual_seed(seed)
            if fm_validation:
                fm_batch = [
                    {key: value for key, value in sample.items() if key != "consistency_only"}
                    for sample in batch if sample.get("success", True)
                ]
                if fm_batch:
                    with self.accelerator.autocast():
                        inputs = arch.prepare_inputs(fm_batch)
                        result = arch.compute_loss(
                            **inputs, lambda_video=self.lambda_video, lambda_action=self.lambda_action,
                            consistency=None,
                        )
                    fm_sums += torch.tensor(
                        [float(result["loss_video"]), float(result["loss_action"]), 1.0],
                        device=fm_sums.device, dtype=fm_sums.dtype,
                    ) * len(fm_batch)
                torch.manual_seed(seed)
            if self.consistency is not None and self.consistency.source == "noise":
                batch = [dict(sample, consistency_only=sample.get("consistency_only", True)) for sample in batch]
            with self.accelerator.autocast():
                inputs = arch.prepare_inputs(batch)
                result = arch.compute_loss(
                    **inputs,
                    lambda_video=self.lambda_video,
                    lambda_action=self.lambda_action,
                    consistency=self.consistency,
                )
            count = len(batch)
            loss_sums += torch.tensor(
                [float(result[key]) for key in loss_keys] + [1.0],
                device=loss_sums.device,
                dtype=loss_sums.dtype,
            ) * count
        loss_sums = self.accelerator.reduce(loss_sums, reduction="sum")
        loss_count = max(float(loss_sums[-1]), 1.0)
        if fm_validation:
            fm_sums = self.accelerator.reduce(fm_sums, reduction="sum")

        requested_generations = min(int(cfg_get(self.cfg.training, "validation_generation_samples", 8)), len(self.val_dataset))
        generation_indices = np.linspace(
            0, len(self.val_dataset) - 1, requested_generations, dtype=np.int64
        ).tolist()
        metric_sums = torch.zeros(9, device=self.accelerator.device, dtype=torch.float64)
        for slot in range(self.accelerator.process_index, requested_generations, self.accelerator.num_processes):
            dataset_index = generation_indices[slot]
            sample = self.val_dataset[dataset_index]
            if self.consistency is not None:
                sample = {key: value for key, value in sample.items() if key != "consistency_only"}
            inputs = arch.prepare_inputs([sample])
            steps = int(cfg_get(self.cfg.training, "validation_inference_steps", 10))
            seed = int(cfg_get(self.cfg.project, "seed", 42)) + slot
            if arch.bridge_mode == "bidirectional_bridge":
                forward = arch.sample_bidirectional_bridge(inputs, direction=0, num_inference_steps=steps, seed=seed)
                reverse = arch.sample_bidirectional_bridge(inputs, direction=1, num_inference_steps=steps, seed=seed)
                predicted_video = arch.video_backbone.decode_video(forward["video_latents"], tiled=False)
                pred_action = reverse["actions"][0].float().cpu().numpy()
            else:
                from openwam.deploy.denoise_schedule import schedule_sync

                schedule = schedule_sync(
                    arch.video_backbone.scheduler, arch.action_backbone.scheduler, num_steps=steps,
                    shift=arch.action_backbone.shift_action or 5.0,
                    shift_video=arch.video_backbone.shift_video or 5.0)
                generated = arch.generate(
                    schedule, sample["prompt"], first_frame_image=sample["video"][0],
                    num_frames=len(sample["video"]), action_num_frames=len(sample["action"]) + 1,
                    height=sample["video"][0].height, width=sample["video"][0].width,
                    seed=seed, tiled=False, num_inference_steps=steps, proprio=inputs.get("proprio"))
                predicted_video, pred_action = generated["video"], generated["actions"]
                arch.init_training_schedulers(1000)
            reconstructed_video = arch.video_backbone.decode_video(inputs["input_latents"], tiled=False)
            pred = _frames_to_tensor(predicted_video)
            recon = _frames_to_tensor(reconstructed_video)
            target = _frames_to_tensor(sample["video"])
            if pred.shape != target.shape or recon.shape != target.shape:
                raise ValueError(
                    f"validation video shapes differ: generated={tuple(pred.shape)}, "
                    f"decoded={tuple(recon.shape)}, target={tuple(target.shape)}"
                )
            if pred.shape[1] < 2:
                raise ValueError("validation video must contain a clean frame and future frames")
            pred_metric = pred[:, 1:]
            recon_metric = recon[:, 1:]
            target_metric = target[:, 1:]

            target_action = sample["action"].float().cpu().numpy()
            action_mask = sample.get("action_mask")
            valid_steps = np.ones(target_action.shape[0], dtype=bool)
            if action_mask is not None:
                mask = action_mask.cpu().numpy().astype(bool)
                valid_steps = mask.any(axis=-1) if mask.ndim == 2 else mask
            pred_action = self._unnormalize_validation_action(dataset_index, pred_action[valid_steps])
            target_action = self._unnormalize_validation_action(dataset_index, target_action[valid_steps])
            difference = pred_action - target_action

            values = [
                _video_psnr(pred_metric, target_metric),
                _video_ssim(pred_metric, target_metric),
                _video_psnr(pred_metric, recon_metric),
                _video_ssim(pred_metric, recon_metric),
                _video_psnr(recon_metric, target_metric),
                _video_ssim(recon_metric, target_metric),
                float(np.mean(np.abs(difference))),
                float(np.mean(np.square(difference))),
                1.0,
            ]
            metric_sums += torch.tensor(values, device=metric_sums.device, dtype=metric_sums.dtype)
            self._save_validation_video(predicted_video, reconstructed_video, sample["video"], output_path, global_step, slot)

        metric_sums = self.accelerator.reduce(metric_sums, reduction="sum")
        generation_count = max(float(metric_sums[-1]), 1.0)
        if was_training:
            arch.train()
        metrics = {
            "loss": float(loss_sums[0] / loss_count),
            "loss_video": float(loss_sums[1] / loss_count),
            "loss_action": float(loss_sums[2] / loss_count),
            "psnr_rg": float(metric_sums[0] / generation_count),
            "ssim_rg": float(metric_sums[1] / generation_count),
            "psnr_rd": float(metric_sums[2] / generation_count),
            "ssim_rd": float(metric_sums[3] / generation_count),
            "psnr_dg": float(metric_sums[4] / generation_count),
            "ssim_dg": float(metric_sums[5] / generation_count),
            "action_l1": float(metric_sums[6] / generation_count),
            "action_l2": float(metric_sums[7] / generation_count),
        }
        metrics.update({key: float(loss_sums[index] / loss_count) for index, key in enumerate(loss_keys)})
        if fm_validation:
            metrics["loss_video"] = float(fm_sums[0] / fm_sums[2]) if fm_sums[2] > 0 else float("nan")
            metrics["loss_action"] = float(fm_sums[1] / fm_sums[2]) if fm_sums[2] > 0 else float("nan")
            metrics["fm_samples"] = int(fm_sums[2])
        metrics["loss_fm"] = metrics["loss_video"] + metrics["loss_action"]
        if self.accelerator.is_main_process:
            metrics_path = os.path.join(output_path, "validation_metrics.jsonl")
            with open(metrics_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"step": global_step, **metrics}, sort_keys=True) + "\n")
        return metrics

    def _load_best_validation_loss(self, output_path: str) -> float:
        """Read the best recorded validation loss for a resumed run."""
        metrics_path = os.path.join(output_path, "validation_metrics.jsonl")
        key = "loss_fm" if self.consistency is not None or cfg_get(self.cfg, "rollout_dataset_dir", None) else "loss"
        best = float("inf")
        if not os.path.isfile(metrics_path):
            return best
        try:
            with open(metrics_path, encoding="utf-8") as handle:
                for line in handle:
                    try:
                        value = float(json.loads(line).get(key, float("inf")))
                    except (TypeError, ValueError, json.JSONDecodeError):
                        continue
                    if math.isfinite(value):
                        best = min(best, value)
        except OSError:
            return float("inf")
        return best

    def _unnormalize_validation_action(self, index: int, action: np.ndarray) -> np.ndarray:
        if hasattr(self.val_dataset, "buckets"):
            return self.val_dataset.unnormalize_action(index, action)
        return self.val_dataset.unnormalize_action(action)

    @staticmethod
    def _save_validation_video(predicted, reconstructed, target, output_path: str, step: int, slot: int) -> None:
        import imageio.v2 as imageio

        directory = os.path.join(output_path, "validation_videos")
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"step_{step:06d}_sample_{slot:02d}.mp4")
        writer = imageio.get_writer(path, fps=8, codec="libx264", pixelformat="yuv420p")
        try:
            for frames in zip(predicted, reconstructed, target):
                arrays = [np.asarray(frame.convert("RGB")) for frame in frames]
                writer.append_data(np.concatenate(arrays, axis=1))
        finally:
            writer.close()

    # (10) Called each step in train()'s loop — progress bar, wandb log, debug loss-history CSV.
    def log_step(
        self,
        *,
        metrics,
        global_step,
        opt_step,
        epoch,
        lr,
        steps_per_sec,
        batch_size,
        pbar,
        wandb_run,
        debug,
        output_path,
    ) -> None:
        """Update progress bar, log to wandb, and (debug) write the loss-history CSV row."""
        labels = [("action", "loss_action")]
        labels.extend((name, f"loss_{name}") for name in ("align_video", "align_action", "idm", "fdm") if f"loss_{name}" in metrics)
        loss_total = metrics["loss_total"]
        loss_video = metrics["loss_video"]
        grad_norm = metrics["grad_norm"]

        if pbar is not None:
            postfix = {"loss": f"{loss_total:.4f}", "video": f"{loss_video:.4f}"}
            for name, key in labels:
                postfix[name] = f"{metrics[key]:.4f}"
            postfix["lr"] = f"{lr:.2e}"
            postfix["epoch"] = epoch
            pbar.set_postfix(postfix)
            pbar.update(1)

        if wandb_run is not None:
            num_procs = self.accelerator.num_processes if self.accelerator is not None else 1
            log_dict = {
                "train/loss": loss_total,
                "train/loss_video": loss_video,
                "train/grad_norm": grad_norm,
                "train/lr": lr,
                "performance/steps_per_sec": steps_per_sec,
                "performance/samples_per_sec": steps_per_sec * batch_size * num_procs,
            }
            for name, key in labels:
                log_dict[f"train/loss_{name}"] = metrics[key]
            for name in ("idm_raw", "fdm_raw", "idm_active", "fdm_active"):
                if f"loss_{name}" in metrics:
                    log_dict[f"train/{name}"] = metrics[f"loss_{name}"]
            wandb_run.log(log_dict, step=global_step)

        if not debug:
            return
        is_main = self.accelerator is None or self.accelerator.is_main_process
        if not is_main:
            return
        loss_parts = " ".join(f"{name}={metrics[key]:.6f}" for name, key in labels)
        msg = (
            f"[debug][step {global_step:04d} opt {opt_step:04d}] "
            f"loss={loss_total:.6f} video={loss_video:.6f} {loss_parts} "
            f"grad_norm={grad_norm:.6f} lr={lr:.3e} epoch={epoch} "
            f"steps_per_sec={steps_per_sec:.3f}"
        )
        logger.info(msg)
        if pbar is not None:
            pbar.write(msg)
        else:
            print(msg, flush=True)

        if output_path:
            write_debug_loss_row(
                output_path,
                labels=labels,
                metrics=metrics,
                global_step=global_step,
                opt_step=opt_step,
                epoch=epoch,
                lr=lr,
                steps_per_sec=steps_per_sec,
            )

    # (11) Called on every train() exit — close wandb.
    def finish_training(
        self,
        output_path: str,
        wandb_run,
    ) -> None:
        """Close the logging run after validation-owned checkpoint writes."""
        if wandb_run is not None:
            wandb_run.finish()
