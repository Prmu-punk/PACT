"""GeoLAM-style inverse dynamics model for OpenWAM consistency supervision."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .modules import CrossAttentionBlock, SelfAttentionBlock, init_temporal_pos_embed
from .state import StateTokenEncoder


@dataclass(frozen=True)
class IDMOutput:
    """Outputs of the inverse dynamics model."""

    actions: torch.Tensor
    action_tokens: torch.Tensor
    transition_tokens: torch.Tensor


class GeoLAMIDM(nn.Module):
    """Infer an executable action chunk from two visual feature grids.

    The GeoLAM transition-difference and query-token design is retained, but
    the latent-action bottleneck is replaced by a direct executable-action
    head. The model maps ``[B, N, C]`` pairs to ``[B, H, A]``.
    """

    def __init__(
        self,
        feature_dim: int = 768,
        state_dim: int = 1024,
        action_dim: int = 10,
        action_horizon: int = 4,
        num_tokens: int = 256,
        heads: int = 16,
        state_depth: int = 2,
        idm_depth: int = 8,
        query_depth: int = 2,
        ffn_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.action_dim = int(action_dim)
        self.action_horizon = int(action_horizon)
        self.state_encoder = StateTokenEncoder(
            feature_dim=feature_dim,
            state_dim=state_dim,
            num_tokens=num_tokens,
            heads=heads,
            depth=state_depth,
            ffn_ratio=ffn_ratio,
        )
        self.transition = nn.Sequential(
            nn.LayerNorm(state_dim),
            nn.Linear(state_dim, state_dim),
            nn.GELU(),
            nn.Linear(state_dim, state_dim),
        )
        self.blocks = nn.ModuleList([SelfAttentionBlock(state_dim, heads, ffn_ratio) for _ in range(idm_depth)])
        self.action_queries = nn.Parameter(torch.randn(1, self.action_horizon, state_dim) * 0.02)
        self.action_pos_embed = nn.Parameter(
            init_temporal_pos_embed(self.action_horizon, state_dim), requires_grad=False
        )
        self.query_blocks = nn.ModuleList(
            [CrossAttentionBlock(state_dim, heads, ffn_ratio) for _ in range(query_depth)]
        )
        self.action_head = nn.Sequential(
            nn.LayerNorm(state_dim),
            nn.Linear(state_dim, state_dim),
            nn.GELU(),
            nn.Linear(state_dim, self.action_dim),
        )

    def forward(self, current_features: torch.Tensor, next_features: torch.Tensor) -> IDMOutput:
        if current_features.shape != next_features.shape:
            raise ValueError(
                "IDM current and next feature grids must have the same shape, "
                f"got {tuple(current_features.shape)} and {tuple(next_features.shape)}"
            )
        current_tokens = self.state_encoder(current_features)
        next_tokens = self.state_encoder(next_features)
        transition_tokens = self.transition(next_tokens - current_tokens)
        for block in self.blocks:
            transition_tokens = block(transition_tokens)

        action_tokens = self.action_queries + self.action_pos_embed.to(
            device=transition_tokens.device, dtype=transition_tokens.dtype
        )
        action_tokens = action_tokens.expand(transition_tokens.shape[0], -1, -1)
        for block in self.query_blocks:
            action_tokens = block(action_tokens, transition_tokens)
        actions = self.action_head(action_tokens)
        return IDMOutput(
            actions=actions,
            action_tokens=action_tokens,
            transition_tokens=transition_tokens,
        )
