import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .data import transition_batch
from .features import build_feature_encoder
from .geolam import GeoLAMFDM, GeoLAMIDM


class ConsistencyLoss(torch.nn.Module):
    def __init__(self, config, device):
        super().__init__()
        saved = torch.load(config.checkpoint, map_location="cpu", weights_only=False)
        args = saved["args"]
        kwargs = {key: args[key] for key in ("feature_dim", "state_dim", "num_tokens", "heads", "state_depth")}
        kwargs["action_dim"] = int(args.get("action_dim", 10))
        kwargs["action_horizon"] = int(args.get("action_horizon", 4))
        self.idm = GeoLAMIDM(**kwargs, idm_depth=args["idm_depth"], query_depth=args["query_depth"])
        self.fdm = GeoLAMFDM(**kwargs, fdm_depth=args["fdm_depth"], self_attn_every=args["fdm_self_attn_every"])
        self.idm.load_state_dict(saved["models"]["idm"])
        self.fdm.load_state_dict(saved["models"]["fdm"])
        self.encoder = build_feature_encoder(
            args["feature_backend"],
            model_path=args["feature_model_path"],
            feature_dim=args["feature_dim"],
            num_tokens=args["num_tokens"],
            image_size=args["feature_image_size"],
        )
        self.lambda_idm, self.lambda_fdm = float(config.lambda_idm), float(config.lambda_fdm)
        self.source = str(config.get("source", "noise"))
        if self.source not in ("noise", "interpolated"):
            raise ValueError(f"Unknown consistency source: {self.source}")
        if self.source == "interpolated":
            self.sigma_min, self.sigma_max = float(config.sigma_min), float(config.sigma_max)
        self.stop_gradient = bool(config.get("stop_gradient", False))
        # None preserves the legacy stop_gradient routing for IDM video inputs.
        self.idm_detach_video = config.get("idm_detach_video", None)
        self.idm_detach_action = bool(config.get("idm_detach_action", False))
        # FDM can be routed through the action prediction path only by
        # detaching both video observations (current input and future target).
        # The action input remains differentiable when ``stop_gradient`` is
        # false, so this branch can update the action expert.
        self.fdm_detach_video = bool(config.get("fdm_detach_video", False))
        self.idm_threshold = float(config.get("idm_threshold", 0.0))
        self.fdm_threshold = float(config.get("fdm_threshold", 0.0))
        self.metrics = {}
        self.feature_batch_size = int(config.get("feature_batch_size", 1))
        self.teacher_batch_size = int(config.get("teacher_batch_size", 32))
        self.requires_grad_(False).to(device).eval()

    def forward(self, backbone, video, actions, first_images, action_masks, video_masks):
        from openwam.model.video_backbone.wan.encode import decode_latents

        def features(latents, first):
            pixels = decode_latents(
                latents.to(backbone.dtype),
                vae=backbone.vae,
                encoder=backbone.video_encoder,
                device=latents.device,
                tiled=False,
                batched=True,
            )
            pixels = (pixels.float() + 1) / 2
            pixels = torch.cat((first[:, :, None], pixels[:, :, 1:]), dim=2)
            batch, channels, frames, height, width = pixels.shape
            encoded = self.encoder.encode_pixels(pixels.transpose(1, 2).reshape(-1, channels, height, width))
            return encoded.reshape(batch, frames, *encoded.shape[1:])

        with torch.autocast(device_type=video.device.type, dtype=torch.bfloat16, enabled=video.is_cuda):
            # Checkpoint each chunk so backward only materializes one decoder/DINO batch.
            z = torch.cat([
                checkpoint(features, latents, first, use_reentrant=False)
                if torch.is_grad_enabled() else features(latents, first)
                for latents, first in zip(
                    video.split(self.feature_batch_size), first_images.split(self.feature_batch_size)
                )
            ])
        action_dim = self.idm.action_dim
        indices = list(range(action_dim))
        if actions.shape[-1] == 80 and action_dim == 20:
            indices = list(range(10)) + list(range(34, 44))
        transitions = transition_batch(z, actions[..., indices], action_masks[..., indices], video_masks)
        current, future, action = (transitions[k] for k in ("current", "future", "actions"))
        if len(current) == 0:
            zero = (video.sum() + actions.sum()) * 0
            return zero, zero

        def loss(current, future, action):
            detach_video = getattr(self, "idm_detach_video", None)
            if detach_video is None:
                detach_video = self.stop_gradient
            idm_current = current.detach() if detach_video else current
            idm_future = future.detach() if detach_video else future
            idm_action = action.detach() if getattr(self, "idm_detach_action", False) else action
            fdm_action = action.detach() if self.stop_gradient else action
            idm = F.mse_loss(self.idm(idm_current, idm_future).actions.float(), idm_action.float(), reduction="none").flatten(1).mean(1)
            fdm_detach_video = getattr(self, "fdm_detach_video", False)
            fdm_current = current.detach() if fdm_detach_video else current
            fdm_future = future.detach() if fdm_detach_video else future
            fdm = F.mse_loss(
                self.fdm(fdm_current, fdm_action).predicted_features.float(),
                fdm_future.float(), reduction="none",
            ).flatten(1).mean(1)
            return (
                F.relu(idm - self.idm_threshold).mean(), F.relu(fdm - self.fdm_threshold).mean(),
                idm.detach().mean(), fdm.detach().mean(),
                (idm.detach() > self.idm_threshold).float().mean(),
                (fdm.detach() > self.fdm_threshold).float().mean(),
            )

        with torch.autocast(device_type=video.device.type, dtype=torch.bfloat16, enabled=video.is_cuda):
            losses = []
            for c, f, a in zip(
                current.split(self.teacher_batch_size),
                future.split(self.teacher_batch_size),
                action.split(self.teacher_batch_size),
            ):
                values = (
                    checkpoint(loss, c, f, a, use_reentrant=False)
                    if torch.is_grad_enabled() else loss(c, f, a)
                )
                losses.append(torch.stack(values) * (len(c) / len(current)))
            values = torch.stack(losses).sum(dim=0)
            self.metrics = dict(zip(("idm_raw", "fdm_raw", "idm_active", "fdm_active"), values[2:].detach().unbind()))
            return values[0], values[1]

    @torch.inference_mode()
    def rollout_losses(self, video_frames, actions, *, normalizer=None) -> dict[str, float]:
        """Measure GeoLAM loss on an already generated, clean rollout chunk.

        This path deliberately does not decode or denoise anything.  ``video_frames``
        are the frames returned by the policy's final VAE decode and ``actions`` are
        the corresponding physical actions returned by ``generate``.  The action
        normalizer is inverted here because the teacher was trained on normalized
        actions.  The returned values are raw MSEs (before any training threshold).
        """
        import numpy as np

        if video_frames is None or actions is None:
            raise ValueError("rollout consistency requires decoded video frames and actions")
        if len(video_frames) < 2:
            raise ValueError(f"rollout consistency needs at least two frames, got {len(video_frames)}")

        # VAE decoders normally return PIL images.  Keep this conversion local so
        # the metric also accepts ndarray/Tensor frames in lightweight tests.
        pixels = []
        for frame in video_frames:
            if torch.is_tensor(frame):
                value = frame.detach().float().cpu()
                if value.ndim == 3 and value.shape[0] in (1, 3):
                    value = value[:3].permute(1, 2, 0)
                if value.ndim != 3 or value.shape[-1] != 3:
                    raise ValueError(f"unsupported rollout frame shape {tuple(value.shape)}")
                if float(value.max()) > 1.5:
                    value = value / 255.0
                pixels.append(value.permute(2, 0, 1))
            else:
                value = np.asarray(frame.convert("RGB") if hasattr(frame, "convert") else frame)
                if value.ndim != 3 or value.shape[-1] != 3:
                    raise ValueError(f"unsupported rollout frame shape {value.shape}")
                pixels.append(torch.from_numpy(value.transpose(2, 0, 1).copy()).float().div(255.0))
        pixels = torch.stack(pixels).to(self._device_of_teacher(), non_blocking=True)

        raw_actions = np.asarray(actions, dtype=np.float32)
        if raw_actions.ndim != 2:
            raise ValueError(f"rollout actions must have shape [T,A], got {raw_actions.shape}")
        if normalizer is not None:
            raw_actions = normalizer.normalize(raw_actions)
        action_tensor = torch.as_tensor(raw_actions, device=pixels.device, dtype=torch.float32)

        with torch.autocast(device_type=pixels.device.type, dtype=torch.bfloat16, enabled=pixels.is_cuda):
            encoded = self.encoder.encode_pixels(pixels)
            action_dim = self.idm.action_dim
            indices = list(range(action_dim))
            if action_tensor.shape[-1] == 80 and action_dim == 20:
                indices = list(range(10)) + list(range(34, 44))
            selected = action_tensor[:, indices]
            transitions = transition_batch(
                encoded.unsqueeze(0),
                selected.unsqueeze(0),
                torch.ones_like(selected, dtype=torch.bool).unsqueeze(0),
                torch.ones(1, encoded.shape[0], dtype=torch.bool, device=encoded.device),
            )
            current, future, action = (
                transitions[key] for key in ("current", "future", "actions")
            )
            if len(current) == 0:
                raise ValueError("rollout consistency produced no valid frame/action transitions")
            idm = self.idm(current, future).actions.float()
            fdm = self.fdm(current, action).predicted_features.float()
            idm_loss = F.mse_loss(idm, action.float()).item()
            fdm_loss = F.mse_loss(fdm, future.float()).item()
        return {
            "idm_raw": float(idm_loss),
            "fdm_raw": float(fdm_loss),
            "total_raw": float(idm_loss + fdm_loss),
            "frames": int(encoded.shape[0]),
            "action_steps": int(action_tensor.shape[0]),
        }

    def _device_of_teacher(self):
        return next(self.parameters()).device
