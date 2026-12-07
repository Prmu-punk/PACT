"""Conditional FDM/IDM matching on native Wan latents and real action chunks."""
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class TeacherConfig:
    channels: int = 48
    height: int = 24
    width: int = 20
    patch_size: int = 2
    action_dim: int = 20
    horizon: int = 16
    dim: int = 384
    projection_dim: int = 128
    heads: int = 6
    encoder_depth: int = 2
    fdm_depth: int = 4
    idm_depth: int = 4
    query_depth: int = 2
    negative_chunk: int = 16
    checkpoint_negatives: bool = True

    def __post_init__(self):
        if self.height % self.patch_size or self.width % self.patch_size or self.dim % self.heads:
            raise ValueError("Patch size and attention heads must divide their respective dimensions")
        if min(self.negative_chunk, self.horizon, self.projection_dim) < 1:
            raise ValueError("Invalid teacher dimensions")


def transformer(dim, heads, depth):
    # Independent layer initializations, zero dropout: fixed candidate validation is reproducible.
    return nn.Sequential(*[
        nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0., activation="gelu",
                                   batch_first=True, norm_first=True)
        for _ in range(depth)
    ])


class CrossBlock(nn.Module):
    def __init__(self, dim, heads, memories=1):
        super().__init__()
        self.self_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=0., batch_first=True)
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(memories)])
        self.cross = nn.ModuleList([nn.MultiheadAttention(dim, heads, dropout=0., batch_first=True)
                                    for _ in range(memories)])
        self.ff = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, query, *memories):
        q = self.self_norm(query)
        query = query + self.self_attn(q, q, q, need_weights=False)[0]
        for norm, attn, memory in zip(self.norms, self.cross, memories):
            query = query + attn(norm(query), memory, memory, need_weights=False)[0]
        return query + self.ff(query)


class ContrastiveTeacher(nn.Module):
    """Shared encoders; separate conditional queries. No action or pixel decoder."""
    def __init__(self, config: TeacherConfig):
        super().__init__()
        self.config = config
        c = config
        rows, cols = c.height // c.patch_size, c.width // c.patch_size
        self.patch = nn.Conv2d(c.channels, c.dim, c.patch_size, stride=c.patch_size)
        self.row_pos = nn.Parameter(torch.randn(rows, c.dim) * .02)
        self.col_pos = nn.Parameter(torch.randn(cols, c.dim) * .02)
        self.visual_role = nn.Embedding(2, c.dim)  # observed first frame / later causal block
        self.visual_encoder = transformer(c.dim, c.heads, c.encoder_depth)
        self.action_input = nn.Linear(c.action_dim, c.dim)
        self.action_pos = nn.Parameter(torch.randn(c.horizon, c.dim) * .02)
        self.action_encoder = transformer(c.dim, c.heads, c.encoder_depth)
        self.future_queries = nn.Parameter(torch.randn(rows * cols, c.dim) * .02)
        self.fdm = nn.ModuleList([CrossBlock(c.dim, c.heads, 2) for _ in range(c.fdm_depth)])
        self.delta = nn.Linear(c.dim, c.dim)
        self.transition_roles = nn.Parameter(torch.randn(3, c.dim) * .02)
        self.idm = transformer(c.dim, c.heads, c.idm_depth)
        self.action_queries = nn.Parameter(torch.randn(c.horizon, c.dim) * .02)
        self.idm_queries = nn.ModuleList([CrossBlock(c.dim, c.heads) for _ in range(c.query_depth)])
        self.f_query_proj = nn.Linear(c.dim, c.projection_dim)
        self.f_key_proj = nn.Linear(c.dim, c.projection_dim)
        self.i_query_proj = nn.Linear(c.dim, c.projection_dim)
        self.i_key_proj = nn.Linear(c.dim, c.projection_dim)

    def encode_video(self, z, role):
        c = self.config
        if tuple(z.shape[1:]) != (c.channels, c.height, c.width):
            raise ValueError(f"Expected [B,{c.channels},{c.height},{c.width}], got {tuple(z.shape)}")
        pos = (self.row_pos[:, None] + self.col_pos[None]).flatten(0, 1)
        tokens = self.patch(z).flatten(2).transpose(1, 2) + pos
        if not torch.is_tensor(role):
            role = torch.full((len(z),), role, device=z.device, dtype=torch.long)
        return self.visual_encoder(tokens + self.visual_role(role)[:, None])

    def encode_action(self, action):
        if tuple(action.shape[1:]) != (self.config.horizon, self.config.action_dim):
            raise ValueError(f"Invalid action chunk: {tuple(action.shape)}")
        return self.action_encoder(self.action_input(action) + self.action_pos)

    def future_query(self, current_tokens, action_tokens):
        q = current_tokens + self.future_queries
        for block in self.fdm:
            q = block(q, current_tokens, action_tokens)
        return F.normalize(self.f_query_proj(q).float(), dim=-1)

    def inverse_query(self, current_tokens, future_tokens):
        parts = [current_tokens, future_tokens, self.delta(future_tokens - current_tokens)]
        memory = self.idm(torch.cat([p + self.transition_roles[i] for i, p in enumerate(parts)], dim=1))
        q = self.action_queries[None].expand(len(memory), -1, -1)
        for block in self.idm_queries:
            q = block(q, memory)
        return F.normalize(self.i_query_proj(q).float(), dim=-1)

    def video_key(self, tokens):
        return F.normalize(self.f_key_proj(tokens).float(), dim=-1)

    def action_key(self, tokens):
        return F.normalize(self.i_key_proj(tokens).float(), dim=-1)

    @staticmethod
    def similarity(query, key):
        return (query * key).sum(-1).mean(-1)

    def score_transition(self, current, actions, future, role, *, stop_gradient=False):
        current_tokens = self.encode_video(current, role)
        future_tokens = self.encode_video(future, 1)
        action_tokens = self.encode_action(actions)
        return {
            "fdm": self.similarity(
                self.future_query(current_tokens, action_tokens.detach() if stop_gradient else action_tokens),
                self.video_key(future_tokens)),
            "idm": self.similarity(
                self.inverse_query(current_tokens.detach() if stop_gradient else current_tokens,
                                   future_tokens.detach() if stop_gradient else future_tokens),
                self.action_key(action_tokens)),
        }

    def forward(self, batch, anchors, candidates):
        """Global raw batch, local anchors, [local B,K] candidate indices.

        FDM action swaps require re-running the conditional query with z_t FIXED.
        Merely transposing the future retrieval matrix would change this objective.
        """
        current = self.encode_video(batch["current"][anchors], batch["role"][anchors])
        future = self.encode_video(batch["future"], 1)
        actions = self.encode_action(batch["actions"])
        fkeys, ikeys = self.video_key(future), self.action_key(actions)
        fq = self.future_query(current, actions[anchors])
        iq = self.inverse_query(current, future[anchors])
        fp = self.similarity(fq, fkeys[anchors])
        ip = self.similarity(iq, ikeys[anchors])
        fz = self.similarity(fq[:, None], fkeys[candidates])
        ia = self.similarity(iq[:, None], ikeys[candidates])
        row = torch.arange(len(anchors), device=anchors.device)[:, None].expand_as(candidates).flatten()
        col = candidates.flatten()

        def score_action_swaps(ct, at, fk):
            return self.similarity(self.future_query(ct, at), fk)

        def score_video_swaps(ct, ft, ik):
            return self.similarity(self.inverse_query(ct, ft), ik)

        fa, iv = [], []
        for r, j in zip(row.split(self.config.negative_chunk), col.split(self.config.negative_chunk)):
            args_a = (current[r], actions[j], fkeys[anchors[r]])
            args_v = (current[r], future[j], ikeys[anchors[r]])
            if self.config.checkpoint_negatives and self.training and torch.is_grad_enabled():
                val_a = checkpoint(score_action_swaps, *args_a, use_reentrant=False)
                val_v = checkpoint(score_video_swaps, *args_v, use_reentrant=False)
            else:
                val_a = score_action_swaps(*args_a)
                val_v = score_video_swaps(*args_v)
            fa.append(val_a)
            iv.append(val_v)
        return {"f_positive": fp, "i_positive": ip, "f_video": fz,
                "f_action": torch.cat(fa).reshape_as(candidates),
                "i_video": torch.cat(iv).reshape_as(candidates),
                "i_action": ia}

    def frozen(self):
        return self.requires_grad_(False).eval()

    def specification(self):
        return asdict(self.config)
