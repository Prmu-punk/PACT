import numpy as np
import torch

from openwam.model.consistency.contrastive import (
    ContrastiveTeacher, DistanceWeights, TeacherConfig, distance_weight, select_candidates, weighted_nce,
)
from openwam.model.consistency.contrastive.data import TaskBatchSampler, latent_transitions


def small_teacher():
    return ContrastiveTeacher(TeacherConfig(channels=2, height=4, width=4, dim=16, projection_dim=8,
                                            heads=2, encoder_depth=1, fdm_depth=1, idm_depth=1,
                                            query_depth=1, negative_chunk=2))


def test_weighted_nce_limits_and_gradients():
    positive = torch.tensor([0.4, 0.4], requires_grad=True)
    negative = torch.tensor([[0.3, 0.2], [0.3, 0.2]], requires_grad=True)
    weights = torch.tensor([[1., 0.], [.01, 0.]], requires_grad=True)
    loss, active = weighted_nce(positive, negative, weights)
    expected = torch.nn.functional.cross_entropy(torch.tensor([[4., 3.]]), torch.tensor([0]))
    torch.testing.assert_close(loss[0], expected)
    loss.sum().backward()
    assert active.all() and weights.grad is None
    assert negative.grad[0, 0] > negative.grad[1, 0] > 0
    assert torch.equal(negative.grad[:, 1], torch.zeros(2))
    empty, active = weighted_nce(positive, negative, torch.zeros(2, 2))
    assert not active.any() and torch.equal(empty, torch.zeros(2))
    assert distance_weight(torch.tensor(0.)).item() == 0
    torch.testing.assert_close(distance_weight(torch.tensor(1.)), torch.tensor(.5))


def test_distance_uses_ordered_actions_and_preserves_gripper_difference():
    weights = DistanceWeights(channels=2)
    action = torch.zeros(1, 16, 20)
    action[0, :, 0] = torch.arange(16) / 16
    future = torch.zeros(1, 2, 4, 4)
    other = action[:, None].repeat(1, 3, 1, 1)
    other[:, 1] = action.flip(1)
    other[:, 2, 0, 9] = 1
    wa, wz = weights(action, other, future, future[:, None].repeat(1, 3, 1, 1, 1))
    assert wa[0, 0] == 0 and wa[0, 1] > 0
    torch.testing.assert_close(wa[0, 2], torch.tensor(.5))
    assert torch.equal(wz, torch.zeros_like(wz))
    assert not wa.requires_grad


def test_wan_alignment_padding_and_unified_actions():
    z = torch.arange(3.).reshape(1, 1, 3, 1, 1)
    action = torch.arange(32.).reshape(1, 32, 1).expand(1, 32, 80).clone()
    mask = torch.zeros_like(action, dtype=torch.bool)
    mask[..., :10] = True
    mask[..., 34:44] = True
    video_mask = torch.ones(1, 9, dtype=torch.bool)
    result = latent_transitions(z, action, mask, video_mask)
    assert result["valid"].all()
    torch.testing.assert_close(result["actions"][0, 0, :, 0], torch.arange(16.))
    torch.testing.assert_close(result["actions"][0, 1, :, 0], torch.arange(16., 32.))
    assert result["current"][0, 1].item() == 1 and result["future"][0, 1].item() == 2
    video_mask[0, 6] = False  # invalid prefix, even though endpoint is valid
    result = latent_transitions(z, action, mask, video_mask)
    assert result["valid"].tolist() == [[True, False]]


def test_cache_pixel_preprocessing_matches_wam_encoder():
    from PIL import Image

    from openwam.model.consistency.contrastive.data import PixelWindows
    from openwam.model.video_backbone.encoder.wan22_vae import WanVideoVAEEncoder

    pixels = np.arange(256, dtype=np.uint8).reshape(16, 16, 1).repeat(3, axis=-1)
    sample = {"video": [Image.fromarray(pixels)], "action": torch.zeros(32, 20),
              "action_mask": torch.ones(32, 20, dtype=torch.bool), "video_mask": torch.ones(1, dtype=torch.bool),
              "episode_index": 0, "start_frame": 0}
    vae = torch.nn.Linear(1, 1).to(torch.bfloat16)
    vae.z_dim, vae.upsampling_factor = 48, 16
    encoder = WanVideoVAEEncoder(vae)
    cached = PixelWindows([sample], [0], [0], 0)[0]["pixels"]
    expected = encoder.preprocess_video(sample["video"]).squeeze(0)
    assert cached.dtype == torch.bfloat16
    torch.testing.assert_close(cached, expected, rtol=0, atol=0)


def test_candidates_exclude_self_overlap_and_role():
    batch = {"current": torch.randn(6, 2, 4, 4), "role": torch.tensor([0, 0, 0, 0, 1, 0]),
             "meta": torch.tensor([[0, 0, 0], [0, 32, 0], [0, 33, 0], [1, 0, 0], [2, 0, 0], [3, 0, 1]])}
    candidates, valid = select_candidates(batch, torch.tensor([0]), count=4, same_task=3,
                                          generator=torch.Generator().manual_seed(42))
    assert set(candidates[valid].tolist()) == {2, 3, 5}
    duplicate = {key: torch.cat((value, value[3:4])) for key, value in batch.items()}
    ids, valid = select_candidates(duplicate, torch.tensor([0]), count=6, same_task=5)
    assert set(ids[valid].tolist()) == {2, 3, 5}


def test_action_swap_scores_equal_explicit_fixed_current_scoring():
    torch.manual_seed(8)
    teacher = small_teacher()
    batch = {"current": torch.randn(3, 2, 4, 4), "future": torch.randn(3, 2, 4, 4),
             "actions": torch.randn(3, 16, 20), "role": torch.tensor([0, 0, 1])}
    anchors, candidates = torch.tensor([0]), torch.tensor([[1, 2]])
    scores = teacher(batch, anchors, candidates)
    explicit = teacher.score_transition(batch["current"][:1].expand(2, -1, -1, -1), batch["actions"][1:],
                                         batch["future"][:1].expand(2, -1, -1, -1), 0)
    torch.testing.assert_close(scores["f_action"][0], explicit["fdm"])
    sum(value.sum() for value in scores.values()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in teacher.parameters())


def test_frozen_teacher_preserves_input_gradients():
    teacher = small_teacher().frozen()
    current = torch.randn(2, 2, 4, 4, requires_grad=True)
    future = torch.randn(2, 2, 4, 4, requires_grad=True)
    actions = torch.randn(2, 16, 20, requires_grad=True)
    score = teacher.score_transition(current.detach(), actions.detach(), future, 0)["fdm"].sum()
    score.backward()
    assert future.grad.abs().sum() > 0 and current.grad is None and actions.grad is None
    future.grad = None
    score = teacher.score_transition(current.detach(), actions, future.detach(), 0)["idm"].sum()
    score.backward()
    assert actions.grad.abs().sum() > 0 and future.grad is None
    assert all(p.grad is None for p in teacher.parameters())


def test_generated_chunk_contrastive_loss_scores_both_transitions(tmp_path):
    from openwam.model.consistency.contrastive_loss import ContrastiveConsistencyLoss

    teacher = ContrastiveTeacher(TeacherConfig(
        channels=48, height=24, width=20, dim=16, projection_dim=8, heads=2,
        encoder_depth=1, fdm_depth=1, idm_depth=1, query_depth=1,
    ))
    weights = DistanceWeights(channels=48)
    checkpoint = tmp_path / "teacher.pt"
    torch.save({
        "format": "openwam_contrastive_v1",
        "model_config": teacher.specification(),
        "model": teacher.state_dict(),
        "distance_weights": weights.state_dict(),
    }, checkpoint)
    loss = ContrastiveConsistencyLoss({
        "checkpoint": str(checkpoint),
        "lambda_idm": .05,
        "lambda_fdm": .05,
        "score_thresholds": {"fdm": [.8, .8], "idm": [.9, .9]},
        "score_temperature": .1,
        "teacher_batch_size": 1,
        "sigma_min": .1,
        "sigma_max": .4,
    }, torch.device("cpu"))
    # WAM emits bf16 clean estimates, whereas the frozen checkpoint is fp32.
    # The loss must cast without detaching so gradients still reach both WAM
    # streams.
    assert next(loss.teacher.parameters()).dtype == torch.float32
    video = torch.randn(2, 48, 3, 24, 20, dtype=torch.bfloat16, requires_grad=True)
    actions = torch.randn(2, 32, 80, dtype=torch.bfloat16, requires_grad=True)
    action_masks = torch.ones_like(actions, dtype=torch.bool)
    video_masks = torch.ones(2, 9, dtype=torch.bool)
    idm, fdm = loss(None, video, actions, None, action_masks, video_masks)
    assert torch.isfinite(idm) and torch.isfinite(fdm)
    (idm + fdm).backward()
    assert video.grad is not None and actions.grad is not None
    assert video.grad[:, :, 1:].abs().sum() > 0
    assert actions.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in loss.teacher.parameters())
    assert 0 <= float(loss.metrics["contrastive_weight"]) <= 1

    # SG must preserve scores and their weights, while routing each teacher
    # objective exclusively to its intended WAM output modality.
    loss.stop_gradient = True
    idm_sg, fdm_sg = loss(None, video, actions, None, action_masks, video_masks)
    torch.testing.assert_close(idm_sg, idm)
    torch.testing.assert_close(fdm_sg, fdm)
    vf, af = torch.autograd.grad(fdm_sg, (video, actions), retain_graph=True, allow_unused=True)
    vi, ai = torch.autograd.grad(idm_sg, (video, actions), allow_unused=True)
    assert vf[:, :, 1].abs().sum() > 0 and vf[:, :, 2].abs().sum() > 0
    assert af is None and vi is None
    assert ai[:, :16].abs().sum() > 0 and ai[:, 16:].abs().sum() > 0
    assert all(parameter.grad is None for parameter in loss.teacher.parameters())


def test_generated_chunk_validity_ignores_masked_unified_action_slots():
    from openwam.model.consistency.contrastive_loss import ContrastiveConsistencyLoss, EEF20_FROM_UNIFIED80

    action_masks = torch.zeros(2, 32, 80, dtype=torch.bool)
    action_masks[..., list(EEF20_FROM_UNIFIED80)] = True
    video_masks = torch.ones(2, 9, dtype=torch.bool)

    valid = ContrastiveConsistencyLoss._transition_valid(action_masks, video_masks)
    assert valid.tolist() == [[True, True], [True, True]]

    # A masked EEF element invalidates only its corresponding transition;
    # unrelated unified embodiment slots remain irrelevant.
    action_masks[1, 16, 0] = False
    valid = ContrastiveConsistencyLoss._transition_valid(action_masks, video_masks)
    assert valid.tolist() == [[True, True], [True, False]]


def test_sampler_distributed_and_resume_identity():
    class Data:
        task_indices = {i: list(range(i * 10, (i + 1) * 10)) for i in range(4)}
        valid = np.ones((40, 2), dtype=bool)

        def __len__(self):
            return 40

    data = Data()
    whole = list(TaskBatchSampler(data, 8, 2, steps=5))
    left = list(TaskBatchSampler(data, 8, 2, steps=5, rank=0, world=2))
    right = list(TaskBatchSampler(data, 8, 2, steps=5, rank=1, world=2))
    assert whole == [a + b for a, b in zip(left, right)]
    assert whole[3:] == list(TaskBatchSampler(data, 8, 2, steps=5, start_step=3))


def test_training_resume_matches_continuation_on_cpu(tmp_path):
    import json
    import shutil

    from openwam.model.consistency.contrastive.training import calibrate, train_teacher

    cache = tmp_path / "cache"
    rng = np.random.default_rng(42)
    shards = []
    for split in ("train", "val"):
        for task in range(2):
            relative = f"{split}/{task}"
            path = cache / relative
            path.mkdir(parents=True)
            np.save(path / "latents.npy", rng.normal(size=(8, 2, 3, 4, 4)).astype("float16"))
            np.save(path / "actions.npy", rng.normal(size=(8, 32, 20)).astype("float32"))
            np.save(path / "valid.npy", np.ones((8, 2), dtype=bool))
            np.save(path / "meta.npy", np.array([[task * 100 + i, 0, task] for i in range(8)]))
            shards.append({"path": relative, "count": 8, "task": task, "split": split})
    (cache / "manifest.json").write_text(json.dumps({"shards": shards, "identity_key": "synthetic", "diagnostic": True}))
    config = {
        "cache_dir": str(cache), "output_dir": str(tmp_path / "resumed"),
        "model": small_teacher().specification(), "negatives": {"count": 2, "same_task": 1},
        "calibration": {"batches": 2, "quantile": .1},
        "training": {"seed": 42, "global_batch_size": 4, "tasks_per_batch": 2, "workers": 0, "epochs": 2,
                     "learning_rate": .0003, "betas": [.9, .95], "weight_decay": .01, "warmup_ratio": .05,
                     "temperature": .1, "max_grad_norm": 1., "log_every": 10, "validate_every": 4,
                     "validation_batches": 2, "save_every": 4, "patience": 5},
    }
    device = torch.device("cpu")
    calibrate(config, device)
    train_teacher(config, device, stop_after_steps=2)
    checkpoint = tmp_path / "resumed/checkpoint_latest.pt"
    train_teacher(config, device, resume=checkpoint, stop_after_steps=2)
    config = dict(config, output_dir=str(tmp_path / "continuous"))
    (tmp_path / "continuous").mkdir()
    shutil.copyfile(tmp_path / "resumed/distance_stats.pt", tmp_path / "continuous/distance_stats.pt")
    train_teacher(config, device, stop_after_steps=4)
    resumed = torch.load(checkpoint, weights_only=False)
    continuous = torch.load(tmp_path / "continuous/checkpoint_latest.pt", weights_only=False)
    assert resumed["global_step"] == continuous["global_step"] == 4
    assert resumed["scheduler"] == continuous["scheduler"]
    for key in resumed["model"]:
        torch.testing.assert_close(resumed["model"][key], continuous["model"][key], rtol=0, atol=1e-7)
