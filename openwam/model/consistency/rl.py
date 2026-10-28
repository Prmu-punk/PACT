"""Joint flow generation and negative-aware reward optimization."""

import math
from contextlib import contextmanager

import torch
from torch import nn
import torch.nn.functional as F


class Adapter(nn.Module):
    def __init__(self, layer, rank):
        super().__init__()
        self.base = layer.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(rank, layer.in_features, device=layer.weight.device, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(layer.out_features, rank, device=layer.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.enabled = True

    def forward(self, value):
        output = self.base(value)
        if self.enabled:
            output = output + F.linear(F.linear(value, self.a.to(value.dtype)), self.b.to(value.dtype))
        return output


def add_adapters(model, rank=8):
    model.requires_grad_(False)
    adapters = {}
    for name, layer in list(model.named_modules()):
        if (isinstance(layer, nn.Linear) and name.rsplit('.', 1)[-1] in ('q', 'v')
                and name.startswith(('video_backbone.dit.', 'action_backbone.'))):
            parent, attr = name.rsplit('.', 1)
            adapter = Adapter(layer, rank)
            setattr(model.get_submodule(parent), attr, adapter)
            adapters[name] = adapter
    return adapters


@contextmanager
def reference(adapters):
    for layer in adapters.values():
        layer.enabled = False
    try:
        yield
    finally:
        for layer in adapters.values():
            layer.enabled = True


def advantages(rewards):
    return (rewards - rewards.mean()) / rewards.std(unbiased=False).clamp_min(.25)


def move(value, device):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device)
    if isinstance(value, dict):
        return {key: move(item, device) for key, item in value.items()}
    return value


class Capture:
    def __init__(self, action_scheduler, seed=42, eta=0.):
        self.action_scheduler = action_scheduler
        self.seed, self.eta = seed, eta
        self.generator = None
        self.record = None
        self.action = None

    def __call__(self, step, inputs, action, video_time, action_time, video_pred, action_pred, sigmas):
        sv, nv, sa, na = sigmas
        if nv != 0 or na != 0:
            if not self.eta:
                return None
            if self.generator is None:
                self.generator = torch.Generator(device=action.device).manual_seed(self.seed)
            video = self.sample(inputs['latents'], video_pred, sv, nv)
            action = self.sample(action, action_pred, sa, na)
            video[:, :, :1] = inputs['latents'][:, :, :1]
            action[..., 10:] = 0
            return video, action
        video = inputs['latents'] + video_pred * (nv - sv)
        action = self.action_scheduler.flow_step(action_pred, sa, na, action)
        video[:, :, :1] = inputs['latents'][:, :, :1]
        action[..., 10:] = 0
        self.record = move(dict(inputs=dict(inputs), video=video, action=action,
                                video_time=video_time, action_time=action_time), 'cpu')
        self.action = action[..., :10].detach()
        return video, action

    def sample(self, value, velocity, sigma, following):
        # Flow-GRPO's ODE-to-SDE drift; the final step remains deterministic.
        dt = following - sigma
        diffusion = self.eta * math.sqrt(sigma / (1 - (following if sigma == 1 else sigma)))
        variance = diffusion * diffusion
        mean = value.float() * (1 + variance * dt / (2 * sigma))
        mean = mean + velocity.float() * (1 + variance * (1 - sigma) / (2 * sigma)) * dt
        noise = torch.randn(mean.shape, generator=self.generator, device=mean.device)
        return (mean + diffusion * math.sqrt(-dt) * noise).to(value.dtype)


def nft_loss(noisy, prediction, clean, sigma, advantage):
    """On-policy DiffusionNFT objective, beta=1 (NVlabs/DiffusionNFT)."""
    prediction, noisy, clean = prediction.float(), noisy.float(), clean.float()
    negative = 2 * prediction.detach() - prediction
    positive_error = noisy - sigma * prediction - clean
    negative_error = noisy - sigma * negative - clean
    positive_scale = positive_error.detach().double().abs().mean().clamp_min(1e-5)
    negative_scale = negative_error.detach().double().abs().mean().clamp_min(1e-5)
    reward = advantage.clamp(-5, 5) / 10 + .5
    positive_loss = positive_error.square().mean() / positive_scale
    negative_loss = negative_error.square().mean() / negative_scale
    return 5 * (reward * positive_loss + (1 - reward) * negative_loss)
