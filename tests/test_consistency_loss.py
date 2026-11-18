from types import SimpleNamespace

import pytest
import torch
from torch import nn

from openwam.model.consistency.loss import ConsistencyLoss
from openwam.model.consistency.geolam import GeoLAMFDM, GeoLAMIDM
from openwam.model.architectures.base import BaseWAMArchitecture
from openwam.model.video_backbone.encoder.wan22_vae import WanVideoVAEEncoder
from openwam.model.video_backbone.wan.models.vae import WanVideoVAE


@pytest.mark.parametrize('action_dim', [10, 20])
def test_joint_teacher_backward(action_dim):
    from scripts.consistency.train import losses

    torch.manual_seed(42)
    kwargs = dict(feature_dim=8, state_dim=16, num_tokens=4, heads=2, state_depth=1, action_dim=action_dim)
    models = dict(idm=GeoLAMIDM(**kwargs, idm_depth=1, query_depth=1),
                  fdm=GeoLAMFDM(**kwargs, fdm_depth=1, self_attn_every=1))
    # The residual head starts at zero, so upstream FDM gradients only appear
    # after it learns. Use a nonzero head to test that established training path.
    nn.init.normal_(models['fdm'].feature_head[-1].weight, std=0.02)
    batch = dict(current=torch.randn(2, 4, 8), future=torch.randn(2, 4, 8),
                 actions=torch.randn(2, 4, action_dim))
    received = []

    def capture_actions(module, inputs):
        received.append(inputs[1])

    handle = models['fdm'].register_forward_pre_hook(capture_actions)
    values = losses(models, batch)
    handle.remove()
    with torch.no_grad():
        expected_actions = models['idm'](batch['current'], batch['future']).actions
    torch.testing.assert_close(received[0], expected_actions)
    assert received[0].requires_grad

    # FDM supervision must reach IDM even without the action-regression loss.
    idm_weight = models['idm'].action_head[-1].weight
    fdm_gradient, = torch.autograd.grad(values['fdm'], idm_weight, retain_graph=True)
    assert torch.isfinite(fdm_gradient).all() and fdm_gradient.abs().sum() > 0

    parameters = [p for model in models.values() for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1e-3)
    tracked = [idm_weight, models['fdm'].feature_head[-1].weight]
    before = [p.detach().clone() for p in tracked]
    (0.3 * values['idm'] + 0.7 * values['fdm']).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
    optimizer.step()
    assert all(not torch.equal(p, original) for p, original in zip(tracked, before))


@pytest.mark.parametrize('name', ['idm', 'fdm'])
def test_single_teacher_backward(name):
    from scripts.consistency.train import losses

    kwargs = dict(feature_dim=8, state_dim=16, num_tokens=4, heads=2, state_depth=1)
    model = (GeoLAMIDM(**kwargs, idm_depth=1, query_depth=1) if name == 'idm'
             else GeoLAMFDM(**kwargs, fdm_depth=1, self_attn_every=1))
    batch = dict(current=torch.randn(2, 4, 8), future=torch.randn(2, 4, 8), actions=torch.randn(2, 4, 10))
    received = []

    def capture_actions(module, inputs):
        received.append(inputs[1])

    handle = model.register_forward_pre_hook(capture_actions)
    values = losses({name: model}, batch)
    handle.remove()
    assert set(values) == {name}
    if name == 'fdm':
        torch.testing.assert_close(received[0], batch['actions'])
    values[name].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)


def test_teacher_microbatch_preserves_loss_and_gradients_with_padding():
    from copy import deepcopy
    from scripts.consistency.train import backward_losses
    from openwam.model.consistency.data import transition_batch

    torch.manual_seed(73)
    kwargs = dict(feature_dim=8, state_dim=16, num_tokens=4, heads=2, state_depth=1, action_dim=20)
    models = dict(idm=GeoLAMIDM(**kwargs, idm_depth=1, query_depth=1),
                  fdm=GeoLAMFDM(**kwargs, fdm_depth=1, self_attn_every=1))
    nn.init.normal_(models['fdm'].feature_head[-1].weight, std=0.02)
    chunked = deepcopy(models)
    features = torch.randn(5, 9, 4, 8)
    actions = torch.randn(5, 32, 20)
    video_mask = torch.arange(9)[None] <= torch.tensor([5, 1, 7, 8, 3])[:, None]
    transitions = transition_batch(features, actions, torch.ones_like(actions, dtype=torch.bool), video_mask)
    weights = dict(idm=0.3, fdm=0.7)
    expected = backward_losses(models, transitions, weights)
    actual = backward_losses(chunked, transitions, weights, micro_batch_size=2)
    for name in models:
        torch.testing.assert_close(actual[name], expected[name])
        for reference, parameter in zip(models[name].parameters(), chunked[name].parameters()):
            torch.testing.assert_close(parameter.grad, reference.grad, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize('action_dim', [10, 20])
def test_teacher_config(tmp_path, action_dim):
    from omegaconf import OmegaConf

    kwargs = dict(feature_dim=48, state_dim=16, num_tokens=4, heads=2, state_depth=1)
    if action_dim == 20:
        kwargs['action_dim'] = action_dim
    idm = GeoLAMIDM(**kwargs, idm_depth=1, query_depth=1)
    fdm = GeoLAMFDM(**kwargs, fdm_depth=1, self_attn_every=1)
    path = tmp_path / "teacher.pt"
    torch.save({
        "args": dict(**kwargs, idm_depth=1, query_depth=1, fdm_depth=1, fdm_self_attn_every=1,
                     feature_backend="patch", feature_model_path=None, feature_image_size=8),
        "models": {"idm": idm.state_dict(), "fdm": fdm.state_dict()},
    }, path)
    loss = ConsistencyLoss(OmegaConf.create({"checkpoint": str(path), "lambda_idm": 1, "lambda_fdm": 1}), "cpu")
    assert not any(p.requires_grad for p in loss.parameters())
    assert loss.lambda_idm == loss.lambda_fdm == 1
    assert loss.idm.action_dim == loss.fdm.action_dim == action_dim


class _Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(3, 3, 1)

    def decode(self, video, scale):
        return self.conv(video).sin()


class _Features(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 1)

    def encode_pixels(self, pixels):
        return self.conv(pixels).flatten(2).transpose(1, 2)


def _vae():
    vae = WanVideoVAE.__new__(WanVideoVAE)
    nn.Module.__init__(vae)
    vae.model = _Decoder()
    vae.scale = None
    vae.z_dim = 3
    vae.upsampling_factor = 1
    return vae


@pytest.mark.parametrize('no_grad', [True, False])
def test_frozen_decoder_gradients(no_grad):
    arch = nn.Module()
    arch.video_backbone = nn.Module()
    arch.video_backbone.vae = _vae()
    arch.video_backbone.video_encoder = WanVideoVAEEncoder(arch.video_backbone.vae)
    names = ['video_backbone.vae', 'video_backbone.video_encoder']
    assert BaseWAMArchitecture.freeze_modules(arch, names, no_grad=no_grad) == names
    video = torch.randn(2, 3, 9, 2, 2, requires_grad=True)
    decoded = arch.video_backbone.video_encoder.batch_decode(video)
    assert decoded.requires_grad is not no_grad
    if not no_grad:
        decoded.square().sum().backward()
        assert video.grad.abs().sum() > 0
        assert torch.isfinite(video.grad).all()
    assert all(not p.requires_grad and p.grad is None for p in arch.parameters())
    assert all(not m.training for m in arch.video_backbone.vae.modules())


def test_decode_batch_parity():
    vae = _vae()
    video = torch.randn(3, 3, 9, 2, 2, requires_grad=True)
    old = vae.decode(video, device='cpu', tiled=False)
    old_grad = torch.autograd.grad(old.square().sum(), video)[0]
    new = vae.batch_decode(video, device='cpu')
    new_grad = torch.autograd.grad(new.square().sum(), video)[0]
    torch.testing.assert_close(new, old)
    torch.testing.assert_close(new_grad, old_grad)


def test_condition_encoder():
    from unittest.mock import patch
    from PIL import Image
    from openwam.model.video_backbone import wan_backbone as module
    from openwam.model.video_backbone.wan.variants.ti2v import TI2VVariant

    backbone = SimpleNamespace(
        device="cpu", dtype=torch.float32, train_prompt_cache=None,
        _height_division_factor=16, _width_division_factor=16,
        _time_division_factor=4, _time_division_remainder=1,
        temporal_compression=4, _tokenizer=None, text_encoder=None,
        vae=None, video_encoder=None, _variant=TI2VVariant(),
    )
    frames = [[Image.new("RGB", (32, 32)) for _ in range(9)] for _ in range(2)]
    calls = []

    def encode(video, **kwargs):
        calls.append(tuple(video.shape))
        return video[:, :, ::4]

    with patch.object(module.wan_encode, "encode_text", return_value=(None, None)), \
         patch.object(module.wan_encode, "encode_video", side_effect=encode):
        for mask in [torch.tensor([True, False]), torch.tensor([True, True]), torch.tensor([False, False])]:
            calls.clear()
            inputs = module.WanBase.preprocess_input_for_train(
                backbone, frames=frames, text=["move"] * 2,
                ref_images=[[clip[0]] for clip in frames], condition_only=mask)
            assert inputs["input_latents"].shape == (2, 3, 3, 32, 32)
            assert inputs["first_frame_latents"].shape == (2, 3, 1, 32, 32)
            assert sum(batch for batch, _, length, _, _ in calls if length == 1) == int(mask.sum())
            assert sum(batch for batch, _, length, _, _ in calls if length == 9) == int((~mask).sum())


@pytest.mark.parametrize('chunk_size', [1, 2, 4])
@pytest.mark.parametrize('action_dim', [10, 20])
def test_chunk_loss_parity(chunk_size, action_dim):
    torch.manual_seed(42)
    loss = ConsistencyLoss.__new__(ConsistencyLoss)
    nn.Module.__init__(loss)
    loss.stop_gradient = False
    loss.idm_threshold = loss.fdm_threshold = 0.0
    kwargs = dict(feature_dim=8, state_dim=16, num_tokens=4, heads=2, state_depth=1, action_dim=action_dim)
    loss.idm = GeoLAMIDM(**kwargs, idm_depth=1, query_depth=1)
    loss.fdm = GeoLAMFDM(**kwargs, fdm_depth=1, self_attn_every=1)
    nn.init.normal_(loss.fdm.feature_head[-1].weight, std=0.02)
    loss.encoder = _Features()
    loss.requires_grad_(False).eval()
    arch = nn.Module()
    backbone = arch.video_backbone = nn.Module()
    backbone.vae = _vae()
    backbone.video_encoder = WanVideoVAEEncoder(backbone.vae)
    backbone.dtype = torch.float32
    BaseWAMArchitecture.freeze_modules(
        arch, ['video_backbone.vae', 'video_backbone.video_encoder'], no_grad=False,
    )
    video = torch.randn(5, 3, 9, 2, 2, requires_grad=True)
    actions = torch.randn(5, 32, 80, requires_grad=True)
    first = torch.rand(5, 3, 2, 2)
    action_mask = torch.ones_like(actions, dtype=torch.bool)
    video_mask = torch.ones(5, 9, dtype=torch.bool)
    action_mask[-1, 16:] = False
    video_mask[-2, 5:] = False
    loss.feature_batch_size = len(video)
    loss.teacher_batch_size = 1000
    expected = loss(backbone, video, actions, first, action_mask, video_mask)
    for teacher_loss in expected:
        grads = torch.autograd.grad(teacher_loss, (video, actions), retain_graph=True)
        assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)
    expected_grads = torch.autograd.grad(sum(expected), (video, actions))
    loss.feature_batch_size = chunk_size
    loss.teacher_batch_size = 7
    actual = loss(backbone, video, actions, first, action_mask, video_mask)
    actual_grads = torch.autograd.grad(sum(actual), (video, actions))
    torch.testing.assert_close(torch.stack(actual), torch.stack(expected))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-6, rtol=1e-4)
        assert torch.isfinite(actual_grad).all()
        assert actual_grad.abs().sum() > 0
    assert actual_grads[0][:, :, 0].count_nonzero() == 0
    active_dims = list(range(10)) + (list(range(34, 44)) if action_dim == 20 else [])
    inactive_dims = [i for i in range(80) if i not in active_dims]
    assert actual_grads[1][..., inactive_dims].count_nonzero() == 0
    assert (actual_grads[1][..., active_dims].abs().sum((0, 1)) > 0).all()
    assert all(p.grad is None for p in loss.parameters())
    assert all(not p.requires_grad and p.grad is None for p in backbone.parameters())

    loss.stop_gradient = True
    stopped = loss(backbone, video, actions, first, action_mask, video_mask)
    for actual, original in zip(stopped, expected):
        torch.testing.assert_close(actual, original)
    for index, teacher_loss in enumerate(stopped):
        grads = torch.autograd.grad(teacher_loss, (video, actions), retain_graph=True, allow_unused=True)
        blocked, active = grads[index], grads[1 - index]
        assert blocked is None or blocked.count_nonzero() == 0
        assert active is not None and torch.isfinite(active).all() and active.abs().sum() > 0


@pytest.mark.parametrize('chunk_size', [1, 3])
@pytest.mark.parametrize('action_dim', [10, 20])
def test_both_consistency_losses_route_through_video(monkeypatch, chunk_size, action_dim):
    from openwam.model.consistency import loss as module

    torch.manual_seed(42)
    loss = ConsistencyLoss.__new__(ConsistencyLoss)
    nn.Module.__init__(loss)
    loss.stop_gradient = True
    loss.idm_threshold = loss.fdm_threshold = 0.0
    loss.feature_batch_size = chunk_size
    loss.teacher_batch_size = chunk_size
    kwargs = dict(feature_dim=8, state_dim=16, num_tokens=4, heads=2,
                  state_depth=1, action_dim=action_dim)
    loss.idm = GeoLAMIDM(**kwargs, idm_depth=1, query_depth=1)
    loss.fdm = GeoLAMFDM(**kwargs, fdm_depth=1, self_attn_every=1)
    nn.init.normal_(loss.fdm.feature_head[-1].weight, std=0.02)
    loss.encoder = _Features()
    loss.requires_grad_(False).eval()
    backbone = nn.Module()
    backbone.vae = _vae().requires_grad_(False).eval()
    backbone.video_encoder = WanVideoVAEEncoder(backbone.vae)
    backbone.dtype = torch.float32

    # Disjoint frames distinguish gradients to the current and future inputs.
    monkeypatch.setattr(module, 'transition_batch', lambda z, a, *_: {
        'current': z[:, 1], 'future': z[:, 2], 'actions': a[:, :4],
    })
    video = torch.randn(3, 3, 9, 2, 2, requires_grad=True)
    actions = torch.randn(3, 32, 80, requires_grad=True)
    first = torch.rand(3, 3, 2, 2)
    action_mask = torch.ones_like(actions, dtype=torch.bool)
    video_mask = torch.ones(3, 9, dtype=torch.bool)
    original = loss(backbone, video, actions, first, action_mask, video_mask)

    loss.idm_detach_video = False
    loss.idm_detach_action = True
    routed = loss(backbone, video, actions, first, action_mask, video_mask)
    torch.testing.assert_close(torch.stack(routed), torch.stack(original))
    for objective in routed:
        video_grad, action_grad = torch.autograd.grad(
            objective, (video, actions), retain_graph=True, allow_unused=True,
        )
        assert video_grad is not None and torch.isfinite(video_grad).all()
        assert video_grad[:, :, 1].abs().sum() > 0
        assert video_grad[:, :, 2].abs().sum() > 0
        assert action_grad is None or action_grad.count_nonzero() == 0
    assert all(not p.requires_grad and p.grad is None for p in loss.parameters())
    assert all(not p.requires_grad and p.grad is None for p in backbone.parameters())

    # FDM-only action routing: detach both observation features while keeping
    # the FDM action input differentiable.
    loss.stop_gradient = False
    loss.fdm_detach_video = True
    detached = loss(backbone, video, actions, first, action_mask, video_mask)
    fdm_video_grad, fdm_action_grad = torch.autograd.grad(
        detached[1], (video, actions), allow_unused=True,
    )
    assert fdm_video_grad is None or fdm_video_grad.count_nonzero() == 0
    assert fdm_action_grad is not None and torch.isfinite(fdm_action_grad).all()
    assert fdm_action_grad.abs().sum() > 0


@pytest.mark.parametrize('threshold', [1., 5.])
@pytest.mark.parametrize('chunk_size', [1, 2])
def test_loss_threshold(monkeypatch, threshold, chunk_size):
    from openwam.model.consistency import loss as module

    class IDM(nn.Module):
        action_dim = 10

        def forward(self, current, future):
            return SimpleNamespace(actions=((current + future) * 0).expand(-1, 4, 10))

    class FDM(nn.Module):
        def forward(self, current, action):
            return SimpleNamespace(predicted_features=current + action.mean((1, 2))[:, None, None] * 0)

    current = torch.zeros(2, 1, 1, requires_grad=True)
    future = torch.tensor([.5, 2.]).reshape(2, 1, 1).requires_grad_()
    actions = future.detach().expand(-1, 4, 10).clone().requires_grad_()
    monkeypatch.setattr(module, 'transition_batch', lambda *args: dict(current=current, future=future, actions=actions))
    loss = ConsistencyLoss.__new__(ConsistencyLoss)
    nn.Module.__init__(loss)
    loss.idm, loss.fdm, loss.encoder = IDM(), FDM(), _Features()
    loss.stop_gradient = True
    loss.idm_threshold = loss.fdm_threshold = threshold
    loss.feature_batch_size, loss.teacher_batch_size = 1, chunk_size
    vae = _vae()
    backbone = SimpleNamespace(vae=vae, video_encoder=WanVideoVAEEncoder(vae), dtype=torch.float32)
    idm, fdm = loss(backbone, torch.randn(1, 3, 9, 2, 2), torch.zeros(1, 32, 80),
                    torch.zeros(1, 3, 2, 2), torch.ones(1, 32, 80, dtype=torch.bool),
                    torch.ones(1, 9, dtype=torch.bool))
    expected = 1.5 if threshold == 1. else 0.
    assert idm.item() == fdm.item() == expected
    assert loss.metrics['idm_raw'].item() == loss.metrics['fdm_raw'].item() == 2.125
    assert loss.metrics['idm_active'].item() == loss.metrics['fdm_active'].item() == (.5 if threshold == 1. else 0.)
    idm_grad, blocked_video = torch.autograd.grad(idm, (actions, future), allow_unused=True, retain_graph=True)
    fdm_grad, blocked_action = torch.autograd.grad(fdm, (future, actions), allow_unused=True)
    assert blocked_video is None or blocked_video.count_nonzero() == 0
    assert blocked_action is None or blocked_action.count_nonzero() == 0
    assert idm_grad[0].count_nonzero() == fdm_grad[0].count_nonzero() == 0
    torch.testing.assert_close(idm_grad[1], torch.full_like(idm_grad[1], .05 if threshold == 1. else 0.))
    torch.testing.assert_close(fdm_grad[1], torch.full_like(fdm_grad[1], 2. if threshold == 1. else 0.))


@pytest.mark.parametrize('interval,steps', [(400, [3]), (2, [2, 3]), (3, [3]), (0, [3])])
@pytest.mark.parametrize('baseline', [False, True])
@pytest.mark.parametrize('max_steps', [None, 3])
@pytest.mark.parametrize('save_best_state', [None, False])
def test_checkpoint_schedule(monkeypatch, tmp_path, interval, steps, baseline, max_steps, save_best_state):
    from contextlib import nullcontext
    from omegaconf import OmegaConf
    from openwam.train import openwam_trainer as module

    trainer = module.OpenWAMTrainer.__new__(module.OpenWAMTrainer)
    trainer.cfg = OmegaConf.create({'training': {
        'num_epochs': 1, 'max_steps': max_steps, 'batch_size': 1,
        'gradient_accumulation_steps': 1, 'validation_steps': interval,
        'save_full_states_for_resume': True,
    }})
    if save_best_state is not None:
        trainer.cfg.training.save_best_full_state = save_best_state
    parameter = nn.Parameter(torch.ones(()))
    trainer.architecture = nn.Linear(1, 1)
    trainer.dataset = [0, 1, 2]
    trainer.consistency = None if baseline else object()
    if baseline:
        trainer.cfg.rollout_dataset_dir = str(tmp_path)
    trainer.policy = None
    trainer._run_seed = None
    trainer.accelerator = SimpleNamespace(
        num_processes=1, is_main_process=True, sync_gradients=True,
        accumulate=lambda _: nullcontext(), backward=lambda loss: loss.backward(),
    )
    trainer.build_optimizer = lambda: torch.optim.SGD([parameter], lr=.01)
    trainer.build_dataloader = lambda _: trainer.dataset
    trainer.build_validation_dataloader = lambda: None
    trainer.build_lr_scheduler = lambda *args, **kw: None
    trainer.setup_output_dir = lambda *args: (str(tmp_path), None)
    trainer._load_best_validation_loss = lambda _: float('inf')
    trainer.prepare_accelerate = lambda *args: args
    trainer.compute_loss = lambda _: {'total': parameter.square()}
    trainer.validate = lambda *args: {'loss': 1., 'loss_fm': 1.}
    trainer.log_step = lambda **kw: None
    monkeypatch.setattr(module, 'init_wandb', lambda _: None)
    monkeypatch.setattr(module, 'reduce_step_metrics', lambda acc, losses, norm: losses)
    saved, states = [], []
    monkeypatch.setattr(module, 'save_weights', lambda acc, arch, path, step, tag: saved.append((tag, step)))
    monkeypatch.setattr(module, 'save_full_state',
                        lambda acc, path, step, opt, epoch, *, tag, **kw: states.append((tag, step)))
    trainer.train()
    if baseline:
        steps = [step for step in steps if interval and step % interval == 0]
    assert [step for tag, step in saved if tag == 'latest'] == steps
    assert [step for tag, step in states if tag == 'latest'] == steps
    best_steps = [interval] if 0 < interval <= 3 else []
    assert [step for tag, step in saved if tag == 'best'] == best_steps
    assert [step for tag, step in states if tag == 'best'] == (best_steps if save_best_state is None else [])


def test_ema_selection(monkeypatch, tmp_path):
    from contextlib import nullcontext
    from omegaconf import OmegaConf
    from openwam.train import openwam_trainer as module

    trainer = module.OpenWAMTrainer.__new__(module.OpenWAMTrainer)
    trainer.cfg = OmegaConf.create({'training': {
        'num_epochs': 1, 'batch_size': 1, 'gradient_accumulation_steps': 1,
        'validation_steps': 1, 'ema_decay': .999, 'save_full_states_for_resume': False,
    }})
    trainer.architecture = nn.Linear(1, 1, bias=False)
    parameter = trainer.architecture.weight
    parameter.data.fill_(1)
    trainer.dataset = [0, 1, 2]
    trainer.consistency, trainer.policy, trainer._run_seed = object(), None, None
    trainer.accelerator = SimpleNamespace(
        num_processes=1, is_main_process=True, sync_gradients=True, optimizer_step_was_skipped=False,
        accumulate=lambda _: nullcontext(), backward=lambda loss: loss.backward(), unwrap_model=lambda m: m,
    )
    trainer.build_optimizer = lambda: torch.optim.SGD([parameter], lr=.1)
    trainer.build_dataloader = lambda _: trainer.dataset
    trainer.build_validation_dataloader = lambda: None
    trainer.build_lr_scheduler = lambda *args, **kw: None
    trainer.setup_output_dir = lambda *args: (str(tmp_path), None)
    trainer._load_best_validation_loss = lambda _: float('inf')
    trainer.prepare_accelerate = lambda *args: args
    trainer.compute_loss = lambda _: {'total': parameter.square().sum()}
    seen = []

    def validate(*args):
        seen.append(parameter.item())
        index = len(seen) - 1
        return {'loss': [3., 2., 1.][index], 'loss_fm': [3., 4., 2.][index]}

    trainer.validate, trainer.log_step = validate, lambda **kw: None
    monkeypatch.setattr(module, 'init_wandb', lambda _: None)
    monkeypatch.setattr(module, 'reduce_step_metrics', lambda acc, losses, norm: losses)
    saved = []
    monkeypatch.setattr(module, 'save_weights',
                        lambda acc, arch, path, step, tag: saved.append((tag, step, parameter.item())))
    trainer.train()
    expected, average = [], 1.
    for step in range(1, 4):
        average = .999 * average + .001 * .8 ** step
        expected.append(average)
    assert seen == pytest.approx(expected)
    assert [v for tag, _, v in saved if tag == 'latest'] == pytest.approx([.8, .64, .512])
    assert [(tag, step) for tag, step, _ in saved if tag == 'best'] == [('best', 1), ('best', 3)]
    assert [v for tag, _, v in saved if tag == 'best'] == pytest.approx([expected[0], expected[2]])
    assert parameter.item() == pytest.approx(.512)


@pytest.mark.parametrize('source', ['noise', 'interpolated'])
@pytest.mark.parametrize('success', [True, False])
def test_validation_fm(tmp_path, source, success):
    import math
    from contextlib import nullcontext
    from omegaconf import OmegaConf
    from openwam.train.openwam_trainer import OpenWAMTrainer

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = []

        def prepare_inputs(self, batch):
            return {'samples': batch}

        def compute_loss(self, samples, consistency, **kwargs):
            self.calls.append((samples, consistency))
            if consistency is None:
                assert all('consistency_only' not in s and s['success'] for s in samples)
                assert all(s['video'] == [0, 1] for s in samples)
                value = sum(s['action'] for s in samples) / len(samples)
                return {'loss': value * 1.1, 'loss_video': value, 'loss_action': value * .1}
            if source == 'noise':
                assert all(s['consistency_only'] == (s['action'] != 5) for s in samples)
            return {'loss': 99., 'loss_video': 0., 'loss_action': 0., 'loss_idm': 40., 'loss_fdm': 59.}

    samples = [dict(video=[0, 1], action=v, success=success and v % 2 == 1) for v in range(1, 6)]
    if source == 'noise':
        samples[0]['consistency_only'] = True
        samples[4]['consistency_only'] = False
    trainer = OpenWAMTrainer.__new__(OpenWAMTrainer)
    trainer.cfg = OmegaConf.create({'project': {'seed': 42}, 'training': {'validation_generation_samples': 0}})
    trainer.architecture = Model().train()
    trainer.val_dataset = samples
    trainer.consistency = SimpleNamespace(source=source)
    trainer.lambda_video = trainer.lambda_action = 1.
    trainer._rank = 0
    trainer.accelerator = SimpleNamespace(
        device='cpu', is_main_process=True, process_index=0, num_processes=1,
        unwrap_model=lambda m: m, autocast=nullcontext, reduce=lambda x, **kw: x,
    )
    metrics = trainer.validate([samples[:2], samples[2:]], str(tmp_path), 1)
    assert metrics['loss'] == 99.
    assert metrics['loss_idm'] == 40.
    assert metrics['loss_fdm'] == 59.
    assert metrics['fm_samples'] == (3 if success else 0)
    if success:
        assert metrics['loss_video'] == pytest.approx(3.)
        assert metrics['loss_action'] == pytest.approx(.3)
        assert metrics['loss_fm'] == pytest.approx(3.3)
    else:
        assert math.isnan(metrics['loss_fm'])
    assert 'consistency_only' not in samples[1]
    assert trainer.architecture.training


@pytest.mark.parametrize('consistency,baseline', [(True, False), (False, True), (False, False)])
def test_best_metric(tmp_path, consistency, baseline):
    import json
    from omegaconf import OmegaConf
    from openwam.train.openwam_trainer import OpenWAMTrainer

    trainer = OpenWAMTrainer.__new__(OpenWAMTrainer)
    trainer.consistency = object() if consistency else None
    trainer.cfg = OmegaConf.create({'rollout_dataset_dir': 'data'} if baseline else {})
    path = tmp_path / 'validation_metrics.jsonl'
    path.write_text(json.dumps({'loss': .01, 'loss_video': 0., 'loss_action': 0.}) + '\n')
    expected = float('inf') if consistency or baseline else .01
    assert trainer._load_best_validation_loss(str(tmp_path)) == expected
    with path.open('a') as handle:
        for row in [{'loss': 4., 'loss_fm': .8}, {'loss': 3., 'loss_fm': 1.2}]:
            handle.write(json.dumps(row) + '\n')
    assert trainer._load_best_validation_loss(str(tmp_path)) == (.8 if consistency or baseline else .01)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA required'))])
def test_prompt_cache(device):
    from openwam.model.video_backbone.wan.encode import encode_text

    calls = []

    def tokenize(prompts, **kwargs):
        ids = torch.tensor([[len(p), 1, 0] for p in prompts])
        return ids, ids.ne(0).long()

    def encoder(ids, mask):
        calls.append(len(ids))
        return ids.float()[..., None].expand(-1, -1, 4).clone()

    cache = {}
    kwargs = dict(tokenizer=tokenize, text_encoder=encoder, device=device)
    prompts = ['left', 'right', 'left']
    expected = encode_text(prompts, **kwargs)
    actual = encode_text(prompts, cache=cache, **kwargs)
    reordered = encode_text(['right', 'left'], cache=cache, **kwargs)
    assert calls == [3, 2]
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e)
    for a, e in zip(reordered, expected):
        torch.testing.assert_close(a, e[[1, 0]])
    encode_text(['new', 'left'], cache=cache, **kwargs)
    assert calls == [3, 2, 1]
    prompts = [f'variant_{i}' for i in range(200)] + ['left', 'left']
    expected = encode_text(prompts, **kwargs)
    actual = encode_text(prompts, cache=cache, **kwargs)
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e)
    assert len(cache) == 128
    assert 'left' in cache
    assert 'right' not in cache
    assert all(t.device.type == 'cpu' and t.grad_fn is None for entry in cache.values() for t in entry)
    expected = encode_text(['right', 'left'], **kwargs)
    actual = encode_text(['right', 'left'], cache=cache, **kwargs)
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e)
