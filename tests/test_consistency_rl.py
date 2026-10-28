import torch
from torch import nn

from openwam.model.consistency.rl import (Adapter, flow_mean, joint_probability, policy_loss, advantages,
                                         merged_state, reference)


def test_flow_drift():
    x, v = torch.randn(2, 4), torch.randn(2, 4)
    mean, std = flow_mean(x, v, .8, .6, 0., .9)
    torch.testing.assert_close(mean, x - .2 * v)
    assert std == 0
    mean, std = flow_mean(x, v, 1., .9, .1, .9)
    assert torch.isfinite(mean).all() and std > 0


def test_masked_probability():
    video, action = torch.randn(1, 2, 3, 4, 4), torch.randn(1, 4, 80)
    vm, am = torch.zeros_like(video, requires_grad=True), torch.zeros_like(action, requires_grad=True)
    logp = joint_probability(video, action, vm, am, .2, .1)
    video[:,:,0] += 100
    action[...,10:] += 100
    torch.testing.assert_close(logp, joint_probability(video, action, vm, am, .2, .1))
    (-logp.mean()).backward()
    assert vm.grad[:,:,0].count_nonzero() == am.grad[...,10:].count_nonzero() == 0
    assert vm.grad[:,:,1:].count_nonzero() > 0 and am.grad[...,:10].count_nonzero() > 0


def test_policy_update():
    value = torch.tensor([-.4,-.6], requires_grad=True)
    loss, ratio = policy_loss(value, value.detach(), torch.tensor(1.))
    torch.testing.assert_close(ratio, torch.ones(2))
    loss.backward()
    assert (value.grad < 0).all()
    adv = advantages(torch.tensor([0., .05, 1., 1.05]))
    assert adv[:2].max() < 0 and adv[2:].min() > 0
    assert advantages(torch.ones(4)).count_nonzero() == 0


def test_adapter_export():
    model = nn.Sequential(Adapter(nn.Linear(5, 3), 2))
    adapter = model[0]
    x = torch.randn(4, 5)
    before = model(x).detach()
    with torch.no_grad():
        adapter.b.fill_(.2)
    with reference({'0':adapter}):
        torch.testing.assert_close(model(x), before)
    plain = nn.Sequential(nn.Linear(5, 3))
    plain.load_state_dict(merged_state(model, {'0':adapter}))
    torch.testing.assert_close(model(x), plain(x))
    model(x).sum().backward()
    assert adapter.a.grad is not None and adapter.b.grad is not None
    assert adapter.base.weight.grad is None


def test_cached_replay():
    from openwam.model.consistency.rl import FlowSampler
    video, action = torch.randn(1,2,3,4,4), torch.randn(1,4,80)
    time = torch.tensor([1000.])
    inputs = dict(latents=video, context=torch.zeros(1,2,4))
    vp, ap = .4 * video, .3 * action
    sampler = FlowSampler(123, .1, 1, .8, device='cpu')
    next_video, next_action = sampler(0, inputs, action, time, time, vp, ap, (1.,.8,1.,.8))
    sampler(1, dict(inputs,latents=next_video), next_action, time*.8, time*.8,
            vp, ap, (.8,.5,.8,.5), recomputed=False)
    record = sampler.record
    torch.testing.assert_close(record['inputs']['latents'], video)
    torch.testing.assert_close(record['video_state'], next_video)
    assert not record['recomputed']
    vm,vs = flow_mean(record['video_state'], .4*record['inputs']['latents'], .8,.5,.1,.8)
    am,ast = flow_mean(record['action_state'], .3*record['action'], .8,.5,.1,.8)
    replay = joint_probability(record['video'],record['sampled_action'],vm,am,vs,ast)
    torch.testing.assert_close(replay,record['log_prob'])
