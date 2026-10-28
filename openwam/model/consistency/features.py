from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class ImagePreprocessor:
    def __init__(self, image_size: int | None, processor=None):
        self.image_size = image_size
        self.processor = processor

    def __call__(self, images: Sequence[Image.Image]) -> torch.Tensor:
        if self.processor is not None:
            return self.processor(
                images=list(images),
                return_tensors="pt",
                size={"height": self.image_size, "width": self.image_size},
                crop_size={"height": self.image_size, "width": self.image_size},
            )["pixel_values"]
        arrays = []
        for image in images:
            image = image.convert("RGB")
            if self.image_size is not None:
                image = image.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
            arrays.append(np.asarray(image))
        return torch.from_numpy(np.stack(arrays).transpose(0, 3, 1, 2).copy())


class PatchFeatureEncoder(nn.Module):
    def __init__(self, feature_dim: int = 768, num_tokens: int = 256, image_size: int = 256):
        super().__init__()
        side = int(num_tokens**0.5)
        if side * side != num_tokens or image_size % side:
            raise ValueError("PatchFeatureEncoder requires a square token grid dividing image_size")
        patch = image_size // side
        if 3 * patch * patch != feature_dim:
            raise ValueError("patch backend requires feature_dim = 3 * patch_size^2")
        self.feature_dim = int(feature_dim)
        self.num_tokens = int(num_tokens)
        self.image_size = int(image_size)
        self.patch_size = patch
        self.preprocess = ImagePreprocessor(None)

    def forward(self, images: Sequence[Image.Image] | torch.Tensor) -> torch.Tensor:
        if len(images) == 0:
            return torch.empty(0, self.num_tokens, self.feature_dim)
        values = images if isinstance(images, torch.Tensor) else self.preprocess(images)
        values = values.float().div(255.0)
        values = F.interpolate(values, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        patches = values.unfold(2, self.patch_size, self.patch_size).unfold(3, self.patch_size, self.patch_size)
        return patches.permute(0, 2, 3, 1, 4, 5).reshape(len(images), self.num_tokens, self.feature_dim)


class DinoV3FeatureEncoder(nn.Module):
    def __init__(self, model_path: str, num_tokens: int = 256, image_size: int = 256):
        super().__init__()
        config_path = Path(model_path, "config.json")
        config_data = {}
        if config_path.is_file():
            config_data = json.loads(config_path.read_text())
        native_checkpoint = Path(model_path, "model.safetensors").is_file() and (
            config_data.get("library_name") == "codon" or config_data.get("key_layout") == "codon"
        )
        self.processor = None
        if native_checkpoint:
            from .dinov3_native import DINOv3ViTBase

            self.model = DINOv3ViTBase(model_path)
        else:
            from transformers import AutoImageProcessor, AutoModel

            self.processor = AutoImageProcessor.from_pretrained(model_path, trust_remote_code=True)
            self.model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        config = getattr(self.model, "config", None)
        feature_dim = getattr(config, "hidden_size", None) if config is not None else None
        if feature_dim is None:
            feature_dim = getattr(config, "embed_dim", getattr(self.model, "feature_dim", None))
        if feature_dim is None:
            raise ValueError("DINOv3 model does not expose feature dimension")
        self.feature_dim = int(feature_dim)
        self.num_tokens = int(num_tokens)
        self.image_size = int(image_size)
        self.preprocess = ImagePreprocessor(self.image_size, self.processor)
        self.register_buffer("_device_marker", torch.empty(0), persistent=False)
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1), persistent=False)
        self.num_register_tokens = int(
            getattr(config, "num_register_tokens", getattr(self.model, "register_tokens", 0))
        )

    def encode_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
        pixels = F.interpolate(
            pixels, size=(self.image_size, self.image_size), mode="bicubic", align_corners=False, antialias=True
        ).clamp(0, 1)
        values = pixels * 255 if self.processor is None else (pixels - self.mean) / self.std
        return self(values)

    def forward(self, images: Sequence[Image.Image] | torch.Tensor) -> torch.Tensor:
        if len(images) == 0:
            return torch.empty(0, self.num_tokens, self.feature_dim, device=self._device_marker.device)
        values = images if isinstance(images, torch.Tensor) else self.preprocess(images)
        values = values.to(self._device_marker.device, non_blocking=True)
        if self.processor is None:
            values = values.float().div(255.0)
            tokens = self.model((values - self.mean) / self.std)
        else:
            outputs = self.model(pixel_values=values)
            tokens = getattr(outputs, "last_hidden_state", outputs[0] if isinstance(outputs, tuple) else None)
        if tokens is None:
            raise TypeError("DINOv3 output does not expose last_hidden_state")
        tokens = tokens[:, 1 + self.num_register_tokens :]
        if tokens.shape[1] != self.num_tokens:
            side = int(tokens.shape[1] ** 0.5)
            target_side = int(self.num_tokens**0.5)
            if side * side != tokens.shape[1] or target_side * target_side != self.num_tokens:
                raise ValueError(f"DINOv3 patch tokens {tokens.shape[1]} cannot form a square grid")
            tokens = (
                F.interpolate(
                    tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], side, side),
                    size=(target_side, target_side),
                    mode="bilinear",
                    align_corners=False,
                )
                .flatten(2)
                .transpose(1, 2)
            )
        return F.layer_norm(tokens, (self.feature_dim,))


def build_feature_encoder(
    backend: str,
    *,
    model_path: str | None = None,
    feature_dim: int = 768,
    num_tokens: int = 256,
    image_size: int = 256,
    device: torch.device | str = "cpu",
) -> nn.Module:
    if backend == "patch":
        encoder = PatchFeatureEncoder(feature_dim, num_tokens, image_size)
    elif backend == "dinov3":
        if not model_path:
            raise ValueError("feature_model_path is required for the dinov3 backend")
        encoder = DinoV3FeatureEncoder(model_path, num_tokens, image_size)
    else:
        raise ValueError(f"Unknown consistency feature backend: {backend}")
    if int(getattr(encoder, "feature_dim")) != int(feature_dim):
        raise ValueError(f"feature backend outputs {encoder.feature_dim} channels, expected {feature_dim}")
    return encoder.to(device).eval()
