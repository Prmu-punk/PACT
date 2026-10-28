"""Feature-to-token adapter shared by the isolated IDM and FDM."""

from __future__ import annotations

import torch
import torch.nn as nn

from .modules import SelfAttentionBlock


class StateTokenEncoder(nn.Module):
    """Encode one visual feature grid into GeoLAM state tokens.

    Input and output contracts are ``[B, N, feature_dim]`` and
    ``[B, N, state_dim]``. ``N`` is fixed by the visual feature extractor and
    is configured explicitly so a checkpoint cannot silently change its token
    geometry.
    """

    def __init__(
        self,
        feature_dim: int = 768,
        state_dim: int = 1024,
        num_tokens: int = 256,
        heads: int = 16,
        depth: int = 2,
        ffn_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.state_dim = int(state_dim)
        self.num_tokens = int(num_tokens)
        self.norm = nn.LayerNorm(self.feature_dim)
        self.proj = nn.Linear(self.feature_dim, self.state_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, self.state_dim))
        self.blocks = nn.ModuleList([SelfAttentionBlock(self.state_dim, heads, ffn_ratio) for _ in range(depth)])

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3:
            raise ValueError(f"Expected visual features [B, N, C], got {tuple(features.shape)}")
        if features.shape[-1] != self.feature_dim:
            raise ValueError(f"Expected feature dim {self.feature_dim}, got {features.shape[-1]}")
        if features.shape[1] != self.num_tokens:
            raise ValueError(f"Expected {self.num_tokens} visual tokens, got {features.shape[1]}")

        tokens = self.proj(self.norm(features)) + self.pos_embed.to(
            device=features.device, dtype=features.dtype
        )
        for block in self.blocks:
            tokens = block(tokens)
        return tokens
