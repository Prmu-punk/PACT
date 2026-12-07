"""Fixed data distances, candidate masking, and weighted conditional InfoNCE."""
import math

import torch
from torch import nn


def distance_weight(ratio):
    return -torch.expm1(-math.log(2.) * ratio.float().square())


class DistanceWeights(nn.Module):
    def __init__(self, channels=48, motion_scale=1., gripper_scale=1., video_scale=1.,
                 gripper_indices=(9, 19), std_floor=1e-4):
        super().__init__()
        self.register_buffer("channel_std", torch.ones(channels))
        self.register_buffer("scales", torch.tensor([motion_scale, gripper_scale, video_scale], dtype=torch.float32))
        self.gripper_indices = tuple(gripper_indices)
        self.std_floor = float(std_floor)

    @torch.no_grad()
    def distances(self, action, other_action, future, other_future):
        # [B,16,20] vs [B,K,16,20]; never average actions across time first.
        motion = [i for i in range(action.shape[-1]) if i not in self.gripper_indices]
        diff = action[:, None].float() - other_action.float()
        dm = diff[..., motion].square().mean((-1, -2)).sqrt()
        dg = diff[..., list(self.gripper_indices)].abs().amax((-1, -2))
        dz = ((future[:, None].float() - other_future.float()) /
              self.channel_std.clamp_min(self.std_floor)[None, None, :, None, None])
        dz = dz.square().mean((-1, -2, -3)).sqrt()
        return dm, dg, dz

    @torch.no_grad()
    def forward(self, action, other_action, future, other_future):
        if not torch.isfinite(self.scales).all() or (self.scales <= 0).any():
            raise ValueError("Distance scales must be finite and strictly positive")
        dm, dg, dz = self.distances(action, other_action, future, other_future)
        return distance_weight(torch.maximum(dm / self.scales[0], dg / self.scales[1])), distance_weight(dz / self.scales[2])


def weighted_nce(positive, negative, weights, temperature=.1):
    """Zero-weight negatives are absent. Empty rows contribute zero, without NaNs.

    No sum-to-one normalization of weights. Temperature is applied exactly once.
    """
    if temperature <= 0 or positive.shape != negative.shape[:1] or weights.shape != negative.shape:
        raise ValueError("Invalid InfoNCE shapes/temperature")
    weights = weights.detach().float()
    if not torch.isfinite(weights).all() or (weights < 0).any() or (weights > 1).any():
        raise ValueError("Negative weights must be finite and in [0,1]")
    logits = (negative.float() - positive.float()[:, None]) / temperature
    log_weights = torch.where(weights > 0, weights.clamp_min(torch.finfo(torch.float32).tiny).log(), -torch.inf)
    loss = torch.logsumexp(torch.cat([torch.zeros_like(positive[:, None]), logits + log_weights], dim=1), dim=1)
    return loss, (weights > 0).any(dim=1)


def objective(scores, action_weights, video_weights, temperature=.1):
    values = {}
    terms = [
        ("f_video", "f_positive", video_weights),
        ("f_action", "f_positive", action_weights),
        ("i_action", "i_positive", action_weights),
    ]
    if "i_video" in scores:
        terms.append(("i_video", "i_positive", video_weights))
    for name, positive, weights in terms:
        loss, active = weighted_nce(scores[positive], scores[name], weights, temperature)
        values[name] = loss
        values[name + "_active"] = active
    # Row-wise values allow exact global reductions under DDP and partial candidate masks.
    return values


@torch.no_grad()
def select_candidates(batch, anchors, count=32, same_task=24, generator=None):
    """Nearest current states within task + random other tasks; exclude window overlap.

    Metadata columns: globally unique episode ID, raw window start, task ID.
    The entire causal 33-frame window is excluded, including overlapping history.
    Candidates must have the same first-frame/later-block role as the anchor.
    No substitution of another complete legal triple as a negative.
    """
    if not 0 <= same_task <= count or count < 1:
        raise ValueError("Invalid negative candidate counts")
    device = batch["current"].device
    meta = batch["meta"]
    # Shuffled task pools can wrap inside a batch. Count each recorded window once.
    _, inverse = torch.unique(torch.cat((meta, batch["role"][:, None]), dim=1), dim=0, return_inverse=True)
    positions = torch.arange(len(meta), device=device)
    first = torch.full((len(meta),), len(meta), device=device, dtype=torch.long)
    first.scatter_reduce_(0, inverse, positions, reduce="amin", include_self=True)
    unique = positions == first[inverse]
    # Only used for candidate selection, with frozen native latents.
    current = batch["current"].float().flatten(1)
    ids = torch.zeros((len(anchors), count), dtype=torch.long, device=device)
    valid = torch.zeros_like(ids, dtype=torch.bool)
    for row, anchor in enumerate(anchors.tolist()):
        same_episode = meta[:, 0] == meta[anchor, 0]
        overlaps = same_episode & ((meta[:, 1] - meta[anchor, 1]).abs() < 33)
        allowed = ~overlaps & unique & (batch["role"] == batch["role"][anchor])
        within = torch.where(allowed & (meta[:, 2] == meta[anchor, 2]))[0]
        outside = torch.where(allowed & (meta[:, 2] != meta[anchor, 2]))[0]
        if len(within):
            distance = (current[within] - current[anchor]).square().mean(1)
            within = within[torch.argsort(distance, stable=True)[:same_task]]
        if len(outside):
            order = torch.randperm(len(outside), generator=generator, device="cpu").to(device)
            outside = outside[order[:count - same_task]]
        chosen = torch.cat([within, outside])
        ids[row].fill_(anchor)  # safe index for padded entries; excluded by the valid mask
        ids[row, :len(chosen)] = chosen
        valid[row, :len(chosen)] = True
    return ids, valid
