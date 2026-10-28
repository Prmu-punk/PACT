"""Tests for checkpoint discovery / resume-position helpers.

Pure filesystem + integer logic — no GPU, no real Accelerator (a tiny fake covers
the save/load_full_state metadata round-trip and the atomic completion marker).
"""

from pathlib import Path

import pytest

from openwam.train.utils.checkpointing import (
    compute_resume_position,
    find_latest_accel_state,
    find_latest_weights,
    load_full_state,
    save_full_state,
    verify_resume_normalization_stats,
)


def _make_accel_state(root: Path, *, marker: bool) -> Path:
    d = root / "accel_state_latest"
    d.mkdir()
    if marker:
        (d / "trainer_state.json").write_text("{}")
    return d


# --- find_latest_weights ---


def test_find_latest_weights_returns_latest_artifact(tmp_path):
    (tmp_path / "checkpoint_latest.safetensors").write_text("x")
    assert find_latest_weights(str(tmp_path)).endswith("checkpoint_latest.safetensors")


def test_find_latest_weights_requires_artifact(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_latest_weights(str(tmp_path))


# --- find_latest_accel_state (marker = trainer_state.json) ---


def test_find_latest_accel_state_requires_marker(tmp_path):
    _make_accel_state(tmp_path, marker=False)
    assert find_latest_accel_state(str(tmp_path)) is None


def test_find_latest_accel_state_returns_latest_state(tmp_path):
    _make_accel_state(tmp_path, marker=True)
    assert find_latest_accel_state(str(tmp_path)).endswith("accel_state_latest")


def test_find_latest_accel_state_none_when_empty(tmp_path):
    assert find_latest_accel_state(str(tmp_path)) is None


# --- compute_resume_position (grad_accum alignment / off-by fix) ---


def test_resume_position_grad_accum_1_is_identity():
    # grad_accum=1: aligned == global_step always (zero regression vs. pre-fix behaviour).
    assert compute_resume_position(25, 10, 1) == (2, 5, 25)


def test_resume_position_floors_skip_and_pulls_back_global_step():
    # gs=10, bpe=100, grad_accum=4: skip 10 -> 8, aligned 10 -> 8 (no re-train, step matched).
    assert compute_resume_position(10, 100, 4) == (0, 8, 8)


def test_resume_position_alignment_across_epoch():
    # gs=16, bpe=10, grad_accum=4: start=1, skip 6 -> 4, aligned = 1*10 + 4 = 14.
    assert compute_resume_position(16, 10, 4) == (1, 4, 14)


def test_resume_position_already_aligned_unchanged():
    # gs=12, bpe=100, grad_accum=4: skip 12 already a multiple of 4 -> unchanged.
    assert compute_resume_position(12, 100, 4) == (0, 12, 12)


# --- save/load_full_state metadata round-trip + atomic completion marker ---


class _FakeAccelerator:
    is_main_process = True

    def wait_for_everyone(self):
        pass

    def save_state(self, state_dir):
        import os

        os.makedirs(state_dir, exist_ok=True)  # stand-in for the sharded state write

    def load_state(self, state_dir):
        pass


def test_full_state_meta_round_trip(tmp_path):
    acc = _FakeAccelerator()
    save_full_state(acc, str(tmp_path), global_step=42, opt_step=10, epoch=3, tag="latest")
    state_dir = tmp_path / "accel_state_latest"
    assert (state_dir / "trainer_state.json").is_file()  # atomic completion marker present
    assert load_full_state(acc, str(state_dir)) == {"global_step": 42, "opt_step": 10, "epoch": 3}


# --- verify_resume_normalization_stats ---


def test_verify_resume_normalization_stats_noop_without_dataset_path(tmp_path):
    class _Dataset:
        normalization_stats_path = None

    verify_resume_normalization_stats(str(tmp_path), _Dataset())


def test_verify_resume_normalization_stats_missing_checkpoint_artifact(tmp_path):
    import numpy as np

    src = tmp_path / "dataset_stats.npy"
    np.save(src, {"eef": {"min": np.zeros(2)}})
    (tmp_path / "run").mkdir()

    class _Dataset:
        normalization_stats_path = str(src)

    with pytest.raises(FileNotFoundError, match="finetune_ckpt_path"):
        verify_resume_normalization_stats(str(tmp_path / "run"), _Dataset())


def test_verify_resume_normalization_stats_mismatch(tmp_path):
    import numpy as np

    src = tmp_path / "dataset_stats.npy"
    dst_dir = tmp_path / "run"
    dst_dir.mkdir()
    np.save(src, {"eef": {"min": np.zeros(2, dtype=np.float32)}})
    np.save(dst_dir / "normalization_stats.npy", {"eef": {"min": np.ones(2, dtype=np.float32)}})

    class _Dataset:
        normalization_stats_path = str(src)

    with pytest.raises(ValueError, match="finetune_ckpt_path"):
        verify_resume_normalization_stats(str(dst_dir), _Dataset())


def test_verify_resume_normalization_stats_match(tmp_path):
    import numpy as np

    payload = {"eef": {"min": np.arange(3, dtype=np.float32), "max": np.arange(3, dtype=np.float32) + 1}}
    src = tmp_path / "dataset_stats.npy"
    dst_dir = tmp_path / "run"
    dst_dir.mkdir()
    np.save(src, payload)
    np.save(dst_dir / "normalization_stats.npy", payload)

    class _Dataset:
        normalization_stats_path = str(src)

    verify_resume_normalization_stats(str(dst_dir), _Dataset())


def test_verify_resume_normalization_stats_rejects_allclose_only_match(tmp_path):
    import numpy as np

    src = tmp_path / "dataset_stats.npy"
    dst_dir = tmp_path / "run"
    dst_dir.mkdir()
    np.save(src, {"eef": {"min": np.ones(2, dtype=np.float32)}})
    # np.allclose accepts this delta at values near 1, but strict resume must not.
    np.save(
        dst_dir / "normalization_stats.npy",
        {"eef": {"min": np.ones(2, dtype=np.float32) + np.float32(1e-6)}},
    )

    class _Dataset:
        normalization_stats_path = str(src)

    with pytest.raises(ValueError, match="finetune_ckpt_path"):
        verify_resume_normalization_stats(str(dst_dir), _Dataset())


def test_verify_resume_normalization_stats_accepts_legacy_reduced_checkpoint(tmp_path):
    import numpy as np

    transform = {
        "mean": np.zeros(3, dtype=np.float32),
        "std": np.ones(3, dtype=np.float32),
        "min": -np.ones(3, dtype=np.float32),
        "max": np.ones(3, dtype=np.float32),
        "q01": -np.ones(3, dtype=np.float32),
        "q99": np.ones(3, dtype=np.float32),
    }
    full = {
        "eef": {
            **transform,
            "q50": [0.0, 0.0, 0.0],
            "action_rows": 100,
            "state_rows": 100,
            "gripper_convention": "minus1_closed_plus1_open",
            "representation": "absolute_eef10",
        }
    }
    src = tmp_path / "dataset_stats.npy"
    dst_dir = tmp_path / "run"
    dst_dir.mkdir()
    np.save(src, full)
    np.save(dst_dir / "normalization_stats.npy", {"eef": transform})

    class _Dataset:
        normalization_stats_path = str(src)

    verify_resume_normalization_stats(str(dst_dir), _Dataset())


def test_verify_resume_normalization_stats_rejects_shared_semantic_mismatch(tmp_path):
    import numpy as np

    transform = {
        "mean": np.zeros(2, dtype=np.float32),
        "std": np.ones(2, dtype=np.float32),
        "min": -np.ones(2, dtype=np.float32),
        "max": np.ones(2, dtype=np.float32),
        "q01": -np.ones(2, dtype=np.float32),
        "q99": np.ones(2, dtype=np.float32),
    }
    src = tmp_path / "dataset_stats.npy"
    dst_dir = tmp_path / "run"
    dst_dir.mkdir()
    np.save(src, {"eef": {**transform, "gripper_convention": "minus1_closed_plus1_open"}})
    np.save(
        dst_dir / "normalization_stats.npy",
        {"eef": {**transform, "gripper_convention": "plus1_closed_minus1_open"}},
    )

    class _Dataset:
        normalization_stats_path = str(src)

    with pytest.raises(ValueError, match="finetune_ckpt_path"):
        verify_resume_normalization_stats(str(dst_dir), _Dataset())


def test_setup_output_dir_verifies_stats_before_reusing_resume_run(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from omegaconf import OmegaConf

    import openwam.train.openwam_trainer as trainer_module

    run_dir = tmp_path / "run"
    state_dir = run_dir / "accel_state_latest"
    state_dir.mkdir(parents=True)
    (state_dir / "trainer_state.json").write_text("{}")

    calls = []
    monkeypatch.setattr(
        trainer_module,
        "verify_resume_normalization_stats",
        lambda output_dir, dataset: calls.append((output_dir, dataset)),
    )
    trainer = object.__new__(trainer_module.OpenWAMTrainer)
    trainer.cfg = OmegaConf.create({"training": {"output_path": str(tmp_path / "unused")}})
    trainer.accelerator = SimpleNamespace(is_main_process=True)
    trainer.dataset = object()

    output_path, resume_state_dir = trainer.setup_output_dir(debug=False, resume_path=str(run_dir))

    assert output_path == str(run_dir)
    assert resume_state_dir == str(state_dir)
    assert calls == [(str(run_dir), trainer.dataset)]
