"""Joint flow policy sampling and clipped group-relative optimization."""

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


def merged_state(model, adapters):
    state = {}
    for name, value in model.state_dict().items():
        if any(name.startswith(key + '.') for key in adapters):
            continue
        state[name] = value.detach().cpu().contiguous()
    for name, layer in adapters.items():
        state[name + '.weight'] = (layer.base.weight.float() + layer.b @ layer.a).to(layer.base.weight.dtype).cpu()
        if layer.base.bias is not None:
            state[name + '.bias'] = layer.base.bias.detach().cpu().contiguous()
    return state


def flow_mean(sample, velocity, sigma, following, eta, sigma_max):
    """Flow-GRPO ODE-to-SDE drift (yifan123/flow_grpo, sd3_sde_with_logprob)."""
    dt = following - sigma
    diffusion = eta * math.sqrt(sigma / (1 - (sigma_max if sigma == 1 else sigma)))
    variance = diffusion * diffusion
    mean = sample.float() * (1 + variance * dt / (2 * sigma))
    mean = mean + velocity.float() * (1 + variance * (1 - sigma) / (2 * sigma)) * dt
    return mean, diffusion * math.sqrt(-dt)


def log_probability(value, mean, std):
    return (-.5 * ((value.detach().float() - mean.float()) / std).square()
            - math.log(std) - .5 * math.log(2 * math.pi)).mean()


def joint_probability(video, action, video_mean, action_mean, video_std, action_std):
    # Conditioned frame and padded action channels are not random variables.
    return torch.stack((log_probability(video[:, :, 1:], video_mean[:, :, 1:], video_std),
                        log_probability(action[..., :10], action_mean[..., :10], action_std)))


def advantages(rewards):
    return (rewards - rewards.mean()) / rewards.std(unbiased=False).clamp_min(.25)


def policy_loss(log_prob, old_log_prob, advantage, clip=.2):
    ratio = (log_prob - old_log_prob).exp()
    loss = -torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage).mean()
    return loss, ratio.detach()


def move(value, device):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device)
    if isinstance(value, dict):
        return {key: move(item, device) for key, item in value.items()}
    return value


class FlowSampler:
    def __init__(self, seed, eta, record_step, sigma_max, device='cuda'):
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.eta, self.record_step, self.sigma_max = eta, record_step, sigma_max
        self.record = None
        self.action = None
        self.origin = None

    def __call__(self, step, inputs, action, video_time, action_time, video_pred, action_pred, sigmas, recomputed=True):
        sv, nv, sa, na = sigmas
        if recomputed:
            self.origin = dict(inputs=dict(inputs), action=action, video_time=video_time, action_time=action_time)
        vm, vs = flow_mean(inputs['latents'], video_pred, sv, nv, self.eta, self.sigma_max)
        am, ast = flow_mean(action, action_pred, sa, na, self.eta, self.sigma_max)
        video = (vm + vs * torch.randn(vm.shape, generator=self.generator, device=vm.device)).to(video_pred.dtype)
        sampled_action = (am + ast * torch.randn(am.shape, generator=self.generator, device=am.device)).to(action_pred.dtype)
        if step == self.record_step:
            self.record = move(dict(**self.origin, video_state=inputs['latents'], action_state=action,
                                    video=video, sampled_action=sampled_action, sigmas=sigmas, recomputed=recomputed,
                                    log_prob=joint_probability(video, sampled_action, vm, am, vs, ast)), 'cpu')
        self.action = sampled_action[..., :10].detach()
        return video, sampled_action
