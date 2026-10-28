"""Small attention blocks used by the isolated GeoLAM consistency models."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def init_grid_pos_embed(num_slots: int, dim: int) -> torch.Tensor:
    """Create a fixed 2-D Fourier grid embedding for query slots."""
    side = int(num_slots**0.5)
    if side * side != num_slots:
        return torch.zeros(1, num_slots, dim)

    coords = torch.linspace(-1.0, 1.0, side)
    y_grid, x_grid = torch.meshgrid(coords, coords, indexing="ij")
    xy = torch.stack([x_grid.reshape(-1), y_grid.reshape(-1)], dim=-1)
    num_freqs = max(1, dim // 4)
    freqs = torch.arange(1, num_freqs + 1, dtype=torch.float32) * torch.pi
    x_angles = xy[:, 0:1] * freqs.unsqueeze(0)
    y_angles = xy[:, 1:2] * freqs.unsqueeze(0)
    pos = torch.cat([xy, x_angles.sin(), x_angles.cos(), y_angles.sin(), y_angles.cos()], dim=-1)
    if pos.shape[-1] < dim:
        pos = F.pad(pos, (0, dim - pos.shape[-1]))
    return pos[:, :dim].unsqueeze(0)


def init_temporal_pos_embed(num_steps: int, dim: int) -> torch.Tensor:
    """Create a fixed 1-D sinusoidal embedding for action-chunk positions."""
    positions = torch.arange(num_steps, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32) * (-torch.log(torch.tensor(10000.0)) / dim)
    )
    pos = torch.zeros(num_steps, dim)
    pos[:, 0::2] = torch.sin(positions * frequencies)
    pos[:, 1::2] = torch.cos(positions * frequencies[: pos[:, 1::2].shape[1]])
    return pos.unsqueeze(0)


class FeedForward(nn.Module):
    def __init__(self, dim: int, ratio: float = 4.0) -> None:
        super().__init__()
        hidden = int(dim * ratio)
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SelfAttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ffn_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ffn = FeedForward(dim, ffn_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm(x)
        attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
        x = x + attn_out
        return x + self.ffn(x)


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ffn_ratio: float = 4.0) -> None:
        super().__init__()
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ffn = FeedForward(dim, ffn_ratio)

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        query_norm = self.q_norm(query)
        context_norm = self.kv_norm(context)
        attn_out, _ = self.attn(query_norm, context_norm, context_norm, need_weights=False)
        query = query + attn_out
        return query + self.ffn(query)
