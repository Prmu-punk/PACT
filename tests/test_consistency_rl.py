import torch
from torch import nn

from openwam.model.consistency.rl import (Adapter, Capture, nft_loss, advantages,
                                         reference)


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


def test_exploration():
    class Scheduler:
        def flow_step(self, velocity, sigma, following, sample):
            return sample + (following-sigma)*velocity

    video = torch.ones(1, 2, 3, 100, 100)
    action = torch.ones(1, 1000, 80)
    vp, ap = torch.zeros_like(video), torch.zeros_like(action)
    time = torch.tensor([500.])
    outputs = []
    for seed in [42, 42, 43]:
        capture = Capture(Scheduler(), seed=seed, eta=.1)
        v, a = capture(0, dict(latents=video), action, time, time, vp, ap, (.5,.3,.5,.3))
        torch.testing.assert_close(v[:, :, :1], video[:, :, :1])
        assert a[..., 10:].count_nonzero() == 0
        assert abs(float(v[:, :, 1:].mean())-.998) < .001
        assert abs(float(v[:, :, 1:].var())-.002) < .0001
        outputs.append(v)
        final_v, final_a = capture(1, dict(latents=v), a, time, time, vp, ap, (.3,0.,.3,0.))
        torch.testing.assert_close(final_v, v)
        torch.testing.assert_close(final_a, a)
        torch.testing.assert_close(capture.record['video'], final_v)
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
    assert not torch.equal(outputs[0], outputs[2])


def test_adapter_reload(tmp_path):
    base = nn.Linear(5, 3).bfloat16()
    model = nn.Sequential(Adapter(base, 2))
    adapter = model[0]
    x = torch.randn(4, 5).bfloat16()
    before = model(x).detach()
    with torch.no_grad():
        adapter.b.fill_(.00001)
    with reference({'0':adapter}):
        torch.testing.assert_close(model(x), before)
    torch.save(model.state_dict(), tmp_path / 'weights.pt')
    other = nn.Sequential(Adapter(nn.Linear(5,3).bfloat16(),2))
    other.load_state_dict(torch.load(tmp_path / 'weights.pt',weights_only=True))
    torch.testing.assert_close(other(x), model(x), rtol=0, atol=0)
    model(x).sum().backward()
    assert adapter.a.grad is not None and adapter.b.grad is not None
    assert adapter.base.weight.grad is None


def test_adapter_deploy(tmp_path, monkeypatch):
    import copy
    from omegaconf import OmegaConf
    from openwam.deploy import model_loader
    from openwam.model.consistency.rl import add_adapters

    base = nn.Module()
    base.video_backbone = nn.Module()
    base.video_backbone.dit = nn.Module()
    base.video_backbone.dit.q = nn.Linear(5, 3).bfloat16()
    base.action_backbone = nn.Module()
    base.action_backbone.v = nn.Linear(5, 3).bfloat16()
    trained = copy.deepcopy(base)
    adapters = add_adapters(trained, rank=2)
    with torch.no_grad():
        for layer in adapters.values():
            layer.b.normal_(std=.001)
    state = {n:p for n,p in trained.named_parameters() if p.requires_grad}
    torch.save(dict(adapters=state), tmp_path / 'checkpoint_latest.pt')
    OmegaConf.save(OmegaConf.create(dict(adapter=dict(checkpoint='/alpha/base.safetensors',rank=2))), tmp_path / 'config.yaml')
    load = model_loader.load_from_checkpoint_dir
    cfg = OmegaConf.create(dict(training=dict(mixed_precision='bf16')))
    calls = []
    def load_base(directory, device, name):
        calls.append((directory,device,name))
        return cfg, base
    monkeypatch.setattr(model_loader, 'load_from_checkpoint_dir', load_base)
    returned, model = load(str(tmp_path), device='cpu')
    assert calls == [('/alpha','cpu','base.safetensors')]
    assert returned is cfg and not model.training
    value = torch.randn(4,5).bfloat16()
    for name in adapters:
        torch.testing.assert_close(model.get_submodule(name)(value), trained.get_submodule(name)(value), rtol=0, atol=0)
        assert model.get_submodule(name).a.dtype == torch.float32
    assert not any(p.requires_grad for p in model.parameters())
