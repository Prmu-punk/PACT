"""GeoLAM-style forward dynamics model for OpenWAM consistency supervision."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .modules import CrossAttentionBlock, SelfAttentionBlock, init_temporal_pos_embed
from .state import StateTokenEncoder


@dataclass(frozen=True)
class FDMOutput:
    """Outputs of the forward dynamics model."""

    predicted_features: torch.Tensor
    feature_delta: torch.Tensor
    state_tokens: torch.Tensor
    action_tokens: torch.Tensor


class GeoLAMFDM(nn.Module):
    """Predict the next visual feature grid from the current grid and action chunk."""

    def __init__(
        self,
        feature_dim: int = 768,
        state_dim: int = 1024,
        action_dim: int = 10,
        action_horizon: int = 4,
        num_tokens: int = 256,
        heads: int = 16,
        state_depth: int = 2,
        fdm_depth: int = 8,
        self_attn_every: int = 2,
        ffn_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        if self_attn_every < 0:
            raise ValueError("self_attn_every must be non-negative")
        self.feature_dim = int(feature_dim)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.action_horizon = int(action_horizon)
        self.self_attn_every = int(self_attn_every)
        self.state_encoder = StateTokenEncoder(
            feature_dim=feature_dim,
            state_dim=state_dim,
            num_tokens=num_tokens,
            heads=heads,
            depth=state_depth,
            ffn_ratio=ffn_ratio,
        )
        self.action_encoder = nn.Sequential(
            nn.LayerNorm(self.action_dim),
            nn.Linear(self.action_dim, self.state_dim),
            nn.GELU(),
            nn.Linear(self.state_dim, self.state_dim),
        )
        self.action_pos_embed = nn.Parameter(
            init_temporal_pos_embed(self.action_horizon, self.state_dim), requires_grad=False
        )
        self.blocks = nn.ModuleList([CrossAttentionBlock(state_dim, heads, ffn_ratio) for _ in range(fdm_depth)])
        num_spatial_blocks = fdm_depth // self.self_attn_every if self.self_attn_every else 0
        self.spatial_blocks = nn.ModuleList(
            [SelfAttentionBlock(state_dim, heads, ffn_ratio) for _ in range(num_spatial_blocks)]
        )
        self.out_norm = nn.LayerNorm(state_dim)
        self.feature_head = nn.Sequential(
            nn.LayerNorm(state_dim),
            nn.Linear(state_dim, state_dim),
            nn.GELU(),
            nn.Linear(state_dim, self.feature_dim),
        )
        nn.init.zeros_(self.feature_head[-1].weight)
        nn.init.zeros_(self.feature_head[-1].bias)

    def forward(self, current_features: torch.Tensor, actions: torch.Tensor) -> FDMOutput:
        if current_features.ndim != 3:
            raise ValueError(f"Expected current features [B, N, C], got {tuple(current_features.shape)}")
        if actions.ndim != 3:
            raise ValueError(f"Expected actions [B, H, A], got {tuple(actions.shape)}")
        if actions.shape[0] != current_features.shape[0]:
            raise ValueError("FDM feature and action batches must match")
        if actions.shape[1:] != (self.action_horizon, self.action_dim):
            raise ValueError(
                f"Expected actions [{self.action_horizon}, {self.action_dim}] per sample, "
                f"got {tuple(actions.shape[1:])}"
            )

        state_tokens = self.state_encoder(current_features)
        action_tokens = self.action_encoder(actions)
        action_tokens = action_tokens + self.action_pos_embed.to(
            device=action_tokens.device, dtype=action_tokens.dtype
        )
        tokens = state_tokens
        spatial_idx = 0
        for block_idx, block in enumerate(self.blocks, start=1):
            tokens = block(tokens, action_tokens)
            if self.self_attn_every and block_idx % self.self_attn_every == 0:
                tokens = self.spatial_blocks[spatial_idx](tokens)
                spatial_idx += 1
        tokens = self.out_norm(tokens)
        feature_delta = self.feature_head(tokens)
        return FDMOutput(
            predicted_features=current_features + feature_delta,
            feature_delta=feature_delta,
            state_tokens=tokens,
            action_tokens=action_tokens,
        )
