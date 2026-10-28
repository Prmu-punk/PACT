from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class _RoPE(nn.Module):
    def __init__(self, dim: int, heads: int, base: float = 100.0):
        super().__init__()
        head_dim = dim // heads
        if head_dim % 4:
            raise ValueError("DINOv3 head dimension must be divisible by four")
        periods = base ** (2 * torch.arange(head_dim // 4, dtype=torch.float32) / (head_dim // 2))
        self.register_buffer("periods", periods, persistent=False)
        self.head_dim = head_dim

    def forward(self, height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.periods.device
        h = torch.arange(0.5, height, device=device, dtype=torch.float32) / height
        w = torch.arange(0.5, width, device=device, dtype=torch.float32) / width
        coords = torch.stack(torch.meshgrid(h, w, indexing="ij"), dim=-1).flatten(0, 1)
        coords = 2.0 * coords - 1.0
        angles = 2.0 * torch.pi * coords[:, :, None] / self.periods[None, None, :]
        angles = angles.flatten(1, 2).tile(2)
        return angles.sin(), angles.cos()


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int, hidden: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.o_proj = nn.Linear(dim, dim, bias=True)
        self.gamma1 = nn.Parameter(torch.ones(dim))
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.up_proj = nn.Linear(dim, hidden, bias=True)
        self.down_proj = nn.Linear(hidden, dim, bias=True)
        self.gamma2 = nn.Parameter(torch.ones(dim))
        self.heads = heads

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        residual = x
        y = self.norm1(x)
        b, n, dim = y.shape
        q = self.q_proj(y).reshape(b, n, self.heads, -1).transpose(1, 2)
        k = self.k_proj(y).reshape(b, n, self.heads, -1).transpose(1, 2)
        v = self.v_proj(y).reshape(b, n, self.heads, -1).transpose(1, 2)
        sin, cos = rope
        prefix = n - sin.shape[-2]
        q_patch = q[:, :, prefix:]
        k_patch = k[:, :, prefix:]
        q_patch = q_patch * cos + _rotate_half(q_patch) * sin
        k_patch = k_patch * cos + _rotate_half(k_patch) * sin
        q = torch.cat((q[:, :, :prefix], q_patch), dim=2)
        k = torch.cat((k[:, :, :prefix], k_patch), dim=2)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, dim)
        x = residual + self.gamma1 * self.o_proj(y)
        y = self.down_proj(F.gelu(self.up_proj(self.norm2(x))))
        return x + self.gamma2 * y


class DINOv3ViTBase(nn.Module):
    def __init__(self, model_path: str):
        super().__init__()
        root = Path(model_path)
        with (root / "config.json").open() as handle:
            config = json.load(handle)
        self.feature_dim = int(config.get("hidden_size", 768))
        self.patch_size = int(config.get("patch_size", 16))
        self.register_tokens = int(config.get("num_register_tokens", 4))
        depth = int(config.get("num_hidden_layers", 12))
        heads = int(config.get("num_attention_heads", 12))
        hidden = int(config.get("intermediate_size", self.feature_dim * 4))
        self.patch_embed = nn.Conv2d(3, self.feature_dim, self.patch_size, self.patch_size)
        self.cls_token = nn.Parameter(torch.empty(1, 1, self.feature_dim))
        self.storage_tokens = nn.Parameter(torch.empty(1, self.register_tokens, self.feature_dim))
        self.blocks = nn.ModuleList([_Block(self.feature_dim, heads, hidden) for _ in range(depth)])
        self.norm = nn.LayerNorm(self.feature_dim, eps=float(config.get("layer_norm_eps", 1e-5)))
        self.rope = _RoPE(self.feature_dim, heads, float(config.get("rope_theta", 100.0)))
        state = load_file(str(root / "model.safetensors"), device="cpu")
        missing, unexpected = self.load_state_dict(state, strict=False)
        allowed_missing = {"mask_token"}
        missing = set(missing) - allowed_missing
        unexpected = set(unexpected) - allowed_missing
        if missing or unexpected:
            raise RuntimeError(f"DINOv3 checkpoint mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        patches = self.patch_embed(images)
        height, width = patches.shape[-2:]
        x = patches.flatten(2).transpose(1, 2)
        b = x.shape[0]
        x = torch.cat(
            [self.cls_token.expand(b, -1, -1), self.storage_tokens.expand(b, -1, -1), x],
            dim=1,
        )
        rope = self.rope(height, width)
        for block in self.blocks:
            x = block(x, rope)
        return self.norm(x)
