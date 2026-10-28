from contextlib import contextmanager

import torch
import torch.distributed as dist


class EMA:
    """Keep FP32 averages on their owning ranks; broadcast only for evaluation."""

    def __init__(self, model, decay):
        self.decay = decay
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.params = []
        self.shadow = {}
        sizes = [0] * self.world_size
        parameters = sorted(model.named_parameters(), key=lambda item: item[1].numel(), reverse=True)
        for name, param in parameters:
            if not param.requires_grad:
                continue
            owner = min(range(self.world_size), key=sizes.__getitem__)
            sizes[owner] += param.numel()
            self.params.append((name, param, owner))
            if owner == self.rank:
                self.shadow[name] = param.detach().float().clone()

    @torch.no_grad()
    def update(self):
        for name, param, owner in self.params:
            if owner == self.rank:
                self.shadow[name].lerp_(param.detach().float(), 1 - self.decay)

    @contextmanager
    @torch.no_grad()
    def apply(self):
        original = {}
        try:
            for name, param, owner in self.params:
                if owner == self.rank:
                    original[name] = param.detach().clone()
                    param.copy_(self.shadow[name])
                if self.world_size > 1:
                    dist.broadcast(param.data, src=owner)
            yield
        finally:
            for name, param, owner in self.params:
                if owner == self.rank:
                    param.copy_(original[name])
                if self.world_size > 1:
                    dist.broadcast(param.data, src=owner)
