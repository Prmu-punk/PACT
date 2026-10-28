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
        transitions = transition_batch(z, actions[..., :10], action_masks[..., :10], video_masks)
        current, future, action = (transitions[k] for k in ("current", "future", "actions"))
        if len(current) == 0:
            zero = (video.sum() + actions.sum()) * 0
            return zero, zero

        def loss(current, future, action):
            idm_current = current.detach() if self.stop_gradient else current
            idm_future = future.detach() if self.stop_gradient else future
            fdm_action = action.detach() if self.stop_gradient else action
            idm = F.mse_loss(self.idm(idm_current, idm_future).actions.float(), action.float(), reduction="none").flatten(1).mean(1)
            fdm = F.mse_loss(self.fdm(current, fdm_action).predicted_features.float(), future.float(), reduction="none").flatten(1).mean(1)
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
