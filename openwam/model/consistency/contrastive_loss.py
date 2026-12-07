"""Frozen contrastive teacher loss for WAM generated video/action chunks.

The teacher is trained separately on real transitions.  During WAM training
this module scores the clean estimates produced by the two denoising streams;
it never replaces the ordinary flow-matching targets. The consistency term
maximizes compatibility, using a normalized soft sigma weight. Optional SG
blocks FDM gradients to action outputs and IDM gradients to video outputs.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .contrastive.training import load_teacher


EEF20_FROM_UNIFIED80 = tuple(range(10)) + tuple(range(34, 44))


class ContrastiveConsistencyLoss(nn.Module):
    """Score all native Wan transitions in a generated WAM chunk.

    A Clean50 WAM sample contains three Wan latent timestamps and 32 unified
    action steps.  The frozen teacher consumes two transitions, each with one
    future latent and a 16-step, 20D EEF action chunk. With stop_gradient=True,
    FDM differentiates only video inputs and IDM only action inputs. WAM's
    internal cross-modal attention can still propagate to both experts.
    """

    source = "contrastive"

    def __init__(self, config, device):
        super().__init__()
        get = config.get if hasattr(config, "get") else lambda key, default=None: getattr(config, key, default)
        checkpoint = Path(str(get("checkpoint"))).expanduser()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Contrastive teacher checkpoint not found: {checkpoint}")
        self.teacher, _, saved = load_teacher(checkpoint, device=device, freeze=True)
        self.teacher.eval()
        self.teacher_checkpoint = str(checkpoint.resolve())

        teacher_cfg = saved["model_config"]
        self.horizon = int(teacher_cfg["horizon"])
        self.action_dim = int(teacher_cfg["action_dim"])
        if self.horizon != 16 or self.action_dim != 20:
            raise ValueError(
                "The Clean50 WAM adapter expects a 16-step, 20D contrastive teacher; "
                f"got horizon={self.horizon}, action_dim={self.action_dim}."
            )

        self.lambda_idm = float(get("lambda_idm", 0.05))
        self.lambda_fdm = float(get("lambda_fdm", 0.05))
        self.stop_gradient = bool(get("stop_gradient", False))
        self.sigma_tau = float(get("sigma_tau", 0.3))
        if self.lambda_idm < 0 or self.lambda_fdm < 0 or self.sigma_tau <= 0:
            raise ValueError("Contrastive consistency weights must be non-negative and sigma_tau > 0")

        self.teacher_batch_size = int(get("teacher_batch_size", 16))
        if self.teacher_batch_size < 1:
            raise ValueError("contrastive.teacher_batch_size must be >= 1")

        self.sigma_min = float(get("sigma_min", 0.1))
        self.sigma_max = float(get("sigma_max", 0.4))
        if not 0 <= self.sigma_min <= self.sigma_max:
            raise ValueError("contrastive sigma_min/sigma_max must satisfy 0 <= min <= max")

        self.metrics = {}
        self.requires_grad_(False).to(device).eval()

    @staticmethod
    def _select_eef20(actions):
        if actions.shape[-1] == 20:
            return actions
        if actions.shape[-1] == 80:
            return actions[..., EEF20_FROM_UNIFIED80]
        raise ValueError(f"Contrastive Clean50 teacher expects 20D or unified 80D actions, got {actions.shape}")

    @staticmethod
    def _transition_valid(action_masks, video_masks):
        if action_masks is None or video_masks is None:
            return None
        if action_masks.ndim != 3 or action_masks.shape[1] != 32:
            raise ValueError(f"Expected action masks [B,32,D], got {tuple(action_masks.shape)}")
        # WAM carries actions in the 80D unified embodiment space, where only
        # the two EEF blocks consumed by the contrastive teacher are valid for
        # Clean50.  The remaining unified slots are intentionally masked out;
        # requiring all 80 dimensions to be valid would therefore mark every
        # transition invalid and silently disable the consistency loss.
        if action_masks.shape[-1] == 80:
            action_masks = action_masks[..., EEF20_FROM_UNIFIED80]
        elif action_masks.shape[-1] != 20:
            raise ValueError(f"Expected action masks with 20 or 80 dims, got {tuple(action_masks.shape)}")
        if video_masks.ndim != 2:
            raise ValueError(f"Expected video masks [B,T], got {tuple(video_masks.shape)}")
        if video_masks.shape[1] == 9:
            video0 = video_masks[:, :5].all(1)
            video1 = video_masks[:, :9].all(1)
        elif video_masks.shape[1] == 3:
            video0 = video_masks[:, :2].all(1)
            video1 = video_masks[:, :3].all(1)
        else:
            raise ValueError(f"Expected 9 RGB or 3 latent video masks, got {video_masks.shape[1]}")
        action0 = action_masks[:, :16].flatten(1).all(1)
        action1 = action_masks[:, 16:32].flatten(1).all(1)
        return torch.stack((action0 & video0, action1 & video1), dim=1)

    def _score(self, current, actions, future, roles):
        # WAM denoising estimates are bf16, while the frozen contrastive
        # checkpoint is stored in fp32.  Cast only the teacher inputs: `.to`
        # preserves the graph back to WAM, and keeping teacher weights in fp32
        # avoids mixed-dtype Conv/Linear failures without changing its scores.
        teacher_dtype = next(self.teacher.parameters()).dtype
        current = current.to(dtype=teacher_dtype)
        actions = actions.to(dtype=teacher_dtype)
        future = future.to(dtype=teacher_dtype)
        values = []
        for start in range(0, len(current), self.teacher_batch_size):
            end = min(start + self.teacher_batch_size, len(current))
            # The teacher parameters are frozen, but its input graph must remain
            # live so gradients reach WAM's clean estimates.
            values.append(self.teacher.score_transition(
                current[start:end], actions[start:end], future[start:end], roles[start:end],
                stop_gradient=self.stop_gradient,
            ))
        return {
            key: torch.cat([part[key] for part in values], dim=0)
            for key in ("fdm", "idm")
        }

    def sigma_weights(self, sigma):
        """Soft sigma weight: high weight at low sigma, decaying at high sigma.

        No hard cutoff.  The weight is exp(-sigma / sigma_tau): 1 at sigma=0,
        decaying smoothly.  Every sample contributes, while noisy high-sigma
        estimates are downweighted.
        """
        return torch.exp(-sigma.float() / self.sigma_tau)

    def forward(
        self, backbone, video, actions, first_images, action_masks, video_masks,
        sample_weights=None,
    ):
        del backbone, first_images
        if video.ndim != 5 or tuple(video.shape[1:]) != (
            self.teacher.config.channels, 3, self.teacher.config.height, self.teacher.config.width
        ):
            raise ValueError(
                "Contrastive WAM loss expects video clean estimates [B,48,3,24,20], "
                f"got {tuple(video.shape)}"
            )
        if actions.ndim != 3 or actions.shape[1] != 32:
            raise ValueError(f"Contrastive WAM loss expects actions [B,32,D], got {tuple(actions.shape)}")

        valid = self._transition_valid(action_masks, video_masks)
        if valid is None:
            valid = torch.ones((len(video), 2), dtype=torch.bool, device=video.device)
        if sample_weights is None:
            sample_weights = torch.ones(len(video), dtype=torch.float32, device=video.device)
        else:
            sample_weights = sample_weights.to(device=video.device, dtype=torch.float32)
            if sample_weights.ndim != 1 or sample_weights.shape[0] != len(video):
                raise ValueError(
                    f"Contrastive sample_weights must have shape [B], got {tuple(sample_weights.shape)}"
                )

        eef_actions = self._select_eef20(actions)
        current = torch.stack((video[:, :, 0], video[:, :, 1]), dim=1)
        future = torch.stack((video[:, :, 1], video[:, :, 2]), dim=1)
        action_chunks = eef_actions.reshape(len(video), 2, self.horizon, self.action_dim)
        roles = torch.arange(2, device=video.device).view(1, 2).expand(len(video), 2)

        flat_current = current.reshape(-1, *current.shape[2:])
        flat_future = future.reshape(-1, *future.shape[2:])
        flat_actions = action_chunks.reshape(-1, self.horizon, self.action_dim)
        flat_roles = roles.reshape(-1)
        scores = self._score(flat_current, flat_actions, flat_future, flat_roles)

        # No score floor: directly maximize the teacher score.
        fdm_element = -scores["fdm"].float()
        idm_element = -scores["idm"].float()
        flat_valid = valid.reshape(-1)
        flat_weights = sample_weights.repeat_interleave(2)
        effective = flat_valid.float() * flat_weights
        denom = effective.sum().clamp_min(torch.finfo(effective.dtype).eps)
        fdm = (fdm_element * effective).sum() / denom
        idm = (idm_element * effective).sum() / denom

        fdm_score = (scores["fdm"].detach().float() * effective).sum() / denom
        idm_score = (scores["idm"].detach().float() * effective).sum() / denom

        self.metrics = {
            "contrastive_fdm_score": fdm_score,
            "contrastive_idm_score": idm_score,
            "contrastive_weight": effective.sum().detach() / len(flat_valid),
        }
        return idm, fdm
