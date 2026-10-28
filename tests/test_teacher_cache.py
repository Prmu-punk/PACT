from types import SimpleNamespace
from pathlib import Path

import json
import numpy as np
import pytest
import torch

from openwam.train.teacher_cache import CACHE_SCHEMA, TeacherCache, cache_slot, sample_draw, teacher_clean_predictions


def test_ten_slots_without_replacement_and_reproducible_noise():
    for index in range(20):
        assert sorted(cache_slot(42, 0, index, epoch) for epoch in range(10)) == list(range(10))
    args = (42, 0, 12, 3, (2, 3, 2, 2), (4, 3), [0, 1000], 1000)
    first, second = sample_draw(*args), sample_draw(*args)
    assert first[0] == second[0]
    assert torch.equal(first[1], second[1]) and torch.equal(first[2], second[2])
    next_cycle = sample_draw(42, 1, *args[2:])
    assert not torch.equal(first[1], next_cycle[1])


def test_teacher_clock_and_clean_prediction_sign():
    video, action = torch.randn(2, 2, 3, 2, 2), torch.randn(2, 4, 3)
    vn, an = torch.randn_like(video), torch.randn_like(action)
    scheduler = SimpleNamespace(sigmas=torch.tensor([0.25, 0.75]), num_train_timesteps=1000)

    class PerfectTeacher:
        video_backbone = SimpleNamespace(scheduler=scheduler)
        action_backbone = SimpleNamespace(scheduler=scheduler)

        def __call__(self, noisy_action, time, *, latents, bridge_direction, **kwargs):
            direction = int(bridge_direction[0])
            sigma = scheduler.sigmas[ids[:, direction]]
            assert torch.equal(time, (1 - sigma) * 1000)
            if direction == 0:
                torch.testing.assert_close(latents[:, :, 1:], ((1 - sigma[:, None, None, None, None]) * video
                                           + sigma[:, None, None, None, None] * vn)[:, :, 1:])
                return video - vn, an - action
            torch.testing.assert_close(noisy_action, (1 - sigma[:, None, None]) * action + sigma[:, None, None] * an)
            return vn - video, action - an

    ids = torch.tensor([[0, 1], [1, 0]])
    inputs = {"input_latents": video, "actions": action, "first_frame_latents": video[:, :, :1]}
    vt, at = teacher_clean_predictions(PerfectTeacher(), inputs, vn, an, ids)
    torch.testing.assert_close(vt.float(), video[:, :, 1:], atol=0.015, rtol=0.01)
    torch.testing.assert_close(at.float(), action, atol=0.015, rtol=0.01)


def test_cache_roundtrip_and_reject_wrong_cycle(tmp_path):
    shapes = {"video": (2, 10, 2, 2, 2, 2), "action": (2, 10, 4, 3), "timesteps": (2, 10, 2)}
    specs = {name: {"file": name, "dtype": "int16" if name == "timesteps" else "uint16", "shape": shape}
             for name, shape in shapes.items()}
    arrays = {name: np.memmap(tmp_path / name, mode="w+", dtype=spec["dtype"], shape=spec["shape"])
              for name, spec in specs.items()}
    for index in range(2):
        for slot in range(10):
            ids, _, _ = sample_draw(42, 0, index, slot, (2, 3, 2, 2), (4, 3), [0, 1000], 1000)
            arrays["timesteps"][index, slot] = ids
            for name in ("video", "action"):
                arrays[name][index, slot] = torch.full(shapes[name][2:], float(slot), dtype=torch.bfloat16).view(torch.uint16).numpy()
    for array in arrays.values():
        array.flush()
    schedule = {"video_bounds": [0, 1000], "action_steps": 1000}
    metadata = dict(schema=CACHE_SCHEMA, status="ready", cycle=0, seed=42, dataset_signature="test",
                    schedule=schedule, torch_version=torch.__version__, arrays=specs,
                    video_noise_shape=[2, 3, 2, 2], action_noise_shape=[4, 3])
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    cache = TeacherCache(tmp_path, cycle=0, signature="test", schedule=schedule)
    seen = []
    for epoch in range(10):
        batch = cache.batch([1, 0], epoch, "cpu")
        slot = cache_slot(42, 0, 1, epoch)
        assert batch["video"][0].float().mean() == slot
        _, noise, _ = sample_draw(42, 0, 1, slot, (2, 3, 2, 2), (4, 3), [0, 1000], 1000)
        assert torch.equal(batch["video_noise"][0], noise)
        seen.append(slot)
    assert len(set(seen)) == 10
    with pytest.raises(ValueError, match="exhausted"):
        cache.batch([0], 10, "cpu")
    with pytest.raises(ValueError, match="mismatched"):
        TeacherCache(tmp_path, cycle=1, signature="test", schedule=schedule)


def test_policy_loss_masks_clean_sign_and_gradients():
    from openwam.model.architectures.base import BaseWAMArchitecture
    from tests.test_flow_match_loss import _MockScheduler

    class Student(torch.nn.Module):
        compute_loss = BaseWAMArchitecture.compute_loss
        _compute_video_loss = BaseWAMArchitecture._compute_video_loss
        _compute_action_loss = BaseWAMArchitecture._compute_action_loss
        bridge_mode = "joint"
        dtype, device = torch.float32, torch.device("cpu")

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.2))
            self.video_backbone = SimpleNamespace(scheduler=_MockScheduler())
            self.action_backbone = SimpleNamespace(scheduler=_MockScheduler())

        def forward(self, actions, times, *, latents, **kwargs):
            assert "teacher_targets" not in kwargs and "bridge_direction" not in kwargs
            return self.weight.expand_as(latents), self.weight.expand_as(actions)

    torch.manual_seed(3)
    student = Student()
    v, a = torch.randn(2, 2, 3, 2, 2), torch.randn(2, 4, 3)
    vn, an = torch.randn_like(v), torch.randn_like(a)
    tv, ta = torch.randn_like(v[:, :, 1:]).requires_grad_(), torch.randn_like(a).requires_grad_()
    ids = torch.tensor([[100, 200], [800, 700]])
    vpad = torch.tensor([[False, True], [False, False]])
    apad = torch.zeros_like(a, dtype=torch.bool)
    apad[0, 2:] = True
    apad[1, :, 2] = True
    targets = dict(timestep_ids=ids, video_noise=vn, action_noise=an, video=tv, action=ta)
    inputs = dict(input_latents=v, first_frame_latents=v[:, :, :1], actions=a,
                  video_is_pad=vpad, action_is_pad=apad, teacher_targets=targets)
    result = student.compute_loss(**inputs, lambda_align_video=0.7, lambda_align_action=1.3)
    sv = student.video_backbone.scheduler.sigmas[ids[:, 0]][:, None, None, None, None]
    sa = student.action_backbone.scheduler.sigmas[ids[:, 1]][:, None, None]
    clean_v = ((1 - sv) * v + sv * vn - sv * student.weight)[:, :, 1:]
    clean_a = (1 - sa) * a + sa * an - sa * student.weight
    ve = (clean_v - tv.detach()).square().mean((1, 3, 4))
    ae = (clean_a - ta.detach()).square()
    lv = ((ve * ~vpad).sum(1) / (~vpad).sum(1)).mean()
    la = ((ae * ~apad).sum((1, 2)) / (~apad).sum((1, 2))).mean()
    torch.testing.assert_close(result["loss_align_video"], lv.detach())
    torch.testing.assert_close(result["loss_align_action"], la.detach())
    torch.testing.assert_close(result["loss"], result["loss_video"] + result["loss_action"] + 0.7 * lv + 1.3 * la)
    result["loss"].backward()
    assert student.weight.grad is not None and torch.isfinite(student.weight.grad) and student.weight.grad != 0
    assert tv.grad is None and ta.grad is None
    targets["video"] = tv.detach().clone()
    targets["video"][0, :, 1] = 1e6
    targets["action"] = ta.detach().clone().masked_fill(apad, 1e6)
    masked = student.compute_loss(**inputs)
    torch.testing.assert_close(masked["loss_align_video"], result["loss_align_video"])
    torch.testing.assert_close(masked["loss_align_action"], result["loss_align_action"])


def test_policy_launcher_retains_total_horizon_and_model(tmp_path):
    from omegaconf import OmegaConf
    from scripts.train_policy import load_config, resume_epoch

    teacher = tmp_path / "teacher"
    teacher.mkdir()
    cfg = OmegaConf.create(dict(model=dict(architecture=dict(bridge_mode="bidirectional_bridge")),
                                training=dict(batch_size=64, learning_rate=1e-4)))
    OmegaConf.save(cfg, teacher / "config.yaml")
    args = SimpleNamespace(output=str(tmp_path / "student"), resume=False, teacher=str(teacher / "step6000.safetensors"),
                           epochs=23, batch_size=32, learning_rate=None, cache=str(tmp_path / "cache"),
                           align_video=1.0, align_action=1.0, gpus="2,3,4,5,6,7")
    cfg = load_config(args)
    assert cfg.model.architecture.bridge_mode == "joint" and cfg.training.num_epochs == 23
    run = Path(args.output)
    run.mkdir()
    OmegaConf.save(cfg, run / "config.yaml")
    state_dir = run / "accel_state_latest"
    state_dir.mkdir()
    (state_dir / "trainer_state.json").write_text(json.dumps(dict(global_step=1000, batches_per_epoch=100)))
    assert resume_epoch(run) == 10
    args.resume = True
    resumed = load_config(args)
    assert resumed.training.num_epochs == 23 and resumed.training.finetune_ckpt_path is None
    assert resumed.training.resume_ckpt_path == str(run)
    args.epochs = 30
    with pytest.raises(ValueError, match="horizon"):
        load_config(args)


def test_launcher_refreshes_after_ten_epochs_without_changing_horizon(tmp_path, monkeypatch):
    import scripts.train_policy as launcher
    from omegaconf import OmegaConf

    cache = tmp_path / "cache"
    cache.mkdir()
    metadata = dict(schema=CACHE_SCHEMA, status="ready", cycle=0, checkpoint="/teacher", seed=42)
    (cache / "metadata.json").write_text(json.dumps(metadata))
    cfg = OmegaConf.create(dict(training=dict(num_epochs=23, policy=dict(cache=str(cache), teacher="/teacher", seed=42))))
    epoch, events = [0], []
    monkeypatch.setattr(launcher, "load_config", lambda args: cfg)
    monkeypatch.setattr(launcher, "resume_epoch", lambda output: epoch[0])
    monkeypatch.setattr(launcher.sys, "argv", ["train_policy.py", "--output", str(tmp_path / "student")])

    def run(command, **kwargs):
        if "scripts/cache_teacher.py" in command:
            cycle = int(command[command.index("--cycle") + 1])
            events.append(("cache", cycle))
            metadata["cycle"] = cycle
            (cache / "metadata.json").write_text(json.dumps(metadata))
        else:
            events.append(("train", epoch[0], "--resume" in command))
            epoch[0] = min((epoch[0] // 10 + 1) * 10, 23)
    monkeypatch.setattr(launcher.subprocess, "run", run)
    launcher.main()
    assert events == [("train", 0, False), ("cache", 1), ("train", 10, True),
                      ("cache", 2), ("train", 20, True)]
    assert cfg.training.num_epochs == 23


def test_full_checkpoint_keeps_epoch_mapping(tmp_path):
    from openwam.train.utils.checkpointing import save_full_state
    from scripts.train_policy import resume_epoch

    accelerator = SimpleNamespace(is_main_process=True, wait_for_everyone=lambda: None,
                                  save_state=lambda path: (Path(path) / "model").write_text("test"))
    save_full_state(accelerator, str(tmp_path), 101, 101, 0, tag="latest", extra_state={"batches_per_epoch": 101})
    assert resume_epoch(tmp_path) == 1
    save_full_state(accelerator, str(tmp_path), 1010, 1010, 9, tag="latest", extra_state={"batches_per_epoch": 101})
    assert resume_epoch(tmp_path) == 10
    assert not (tmp_path / "accel_state_latest.tmp").exists()


def test_policy_validation_uses_joint_generation_and_restores_schedulers(tmp_path):
    from omegaconf import OmegaConf
    from PIL import Image
    from openwam.model.action_backbone.scheduler import ActionScheduler
    from openwam.train.openwam_trainer import OpenWAMTrainer

    frames = [Image.new("RGB", (16, 16)) for _ in range(3)]
    sample = dict(video=frames, prompt="task", action=torch.zeros(4, 3))

    class Architecture:
        training, bridge_mode = True, "joint"
        video_backbone = SimpleNamespace(scheduler=ActionScheduler(), shift_video=5.0, decode_video=lambda *a, **kw: frames)
        action_backbone = SimpleNamespace(scheduler=ActionScheduler(), shift_action=5.0)

        def eval(self):
            self.training = False

        def train(self):
            self.training = True

        def prepare_inputs(self, batch):
            return dict(input_latents=torch.zeros(1, 2, 2, 2, 2), proprio=torch.zeros(1, 3))

        def generate(self, schedule, prompt, **kwargs):
            assert kwargs["num_frames"] == 3 and kwargs["action_num_frames"] == 5
            assert "actions" not in kwargs and "input_video_latents" not in kwargs
            assert len(schedule) == 3
            return dict(video=frames, actions=np.zeros((4, 3)))

        def init_training_schedulers(self, steps):
            self.video_backbone.scheduler.set_timesteps(steps, training=True)
            self.action_backbone.scheduler.set_timesteps(steps, training=True)

    trainer = object.__new__(OpenWAMTrainer)
    trainer.architecture = Architecture()
    trainer.val_dataset = [sample]
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda arch: arch, device="cpu", process_index=0,
                                         num_processes=1, is_main_process=True, reduce=lambda x, **kw: x)
    trainer.cfg = OmegaConf.create(dict(project=dict(seed=42), training=dict(validation_generation_samples=1, validation_inference_steps=2)))
    trainer._unnormalize_validation_action = lambda i, a: a
    trainer._save_validation_video = lambda *args: None
    result = trainer.validate([], str(tmp_path), 1)
    assert result["action_l2"] == 0 and trainer.architecture.training
    assert len(trainer.architecture.action_backbone.scheduler.timesteps) == 1000
    assert trainer.architecture.action_backbone.scheduler.training
