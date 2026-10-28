import torch
from torch import nn

from openwam.model.consistency.rl import (Adapter, Capture, nft_loss, advantages,
                                         merged_state, reference)


def test_nft_direction():
    for advantage in [-1., 0., 1.]:
        prediction = torch.zeros(4, requires_grad=True)
        loss = nft_loss(torch.ones(4), prediction, torch.zeros(4), .5, torch.tensor(advantage))
        loss.backward()
        if advantage:
            assert (prediction.grad * advantage < 0).all()
        else:
            assert prediction.grad.count_nonzero() == 0


def test_nft_reference():
    noisy, clean = torch.randn(1, 3, 4), torch.randn(1, 3, 4)
    prediction = torch.randn_like(noisy, requires_grad=True)
    other = prediction.detach().clone().requires_grad_()
    sigma, advantage = .37, torch.tensor(1.4)
    loss = nft_loss(noisy, prediction, clean, sigma, advantage)
    positive = noisy - sigma * other
    negative = noisy - sigma * (2 * other.detach() - other)
    pos_weight = (positive-clean).detach().double().abs().mean().clamp_min(1e-5)
    neg_weight = (negative-clean).detach().double().abs().mean().clamp_min(1e-5)
    r = advantage.clamp(-5, 5) / 10 + .5
    expected = 5 * (r * ((positive-clean).square()/pos_weight).mean()
                    + (1-r) * ((negative-clean).square()/neg_weight).mean())
    loss.backward(); expected.backward()
    torch.testing.assert_close(loss, expected, check_dtype=False)
    torch.testing.assert_close(prediction.grad, other.grad)


def test_capture():
    class Scheduler:
        def flow_step(self, velocity, sigma, following, sample):
            return sample + (following-sigma)*velocity

    capture = Capture(Scheduler())
    video, action = torch.randn(1, 2, 3, 4, 4), torch.randn(1, 4, 80)
    vp, ap = torch.randn_like(video), torch.randn_like(action)
    time = torch.tensor([200.])
    assert capture(0, dict(latents=video), action, time, time, vp, ap, (.8,.5,.8,.5)) is None
    result_v, result_a = capture(1, dict(latents=video), action, time, time, vp, ap, (.2,0.,.2,0.))
    torch.testing.assert_close(result_v[:,:,1:], (video-.2*vp)[:,:,1:])
    torch.testing.assert_close(result_v[:,:,:1], video[:,:,:1])
    torch.testing.assert_close(result_a[...,:10], (action-.2*ap)[...,:10])
    assert result_a[...,10:].count_nonzero() == 0
    torch.testing.assert_close(capture.record['video'], result_v)
    torch.testing.assert_close(capture.action, result_a[...,:10])


def test_advantages():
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

