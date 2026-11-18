"""Episode persistence and action chunk handling without a simulator dependency."""

import json
import random
import sys
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.robotwin import eval_policy_wrapper as wrapper


class UnStableError(Exception):
    pass


class FakeEnv:
    eval_video_path = None
    render_freq = 0
    step_lim = 5

    def __init__(self, *, fail_seed=None, fail_close_seed=None, reject_seeds=()):
        self.fail_seed = fail_seed
        self.fail_close_seed = fail_close_seed
        self.reject_seeds = reject_seeds
        self.setups = []
        self.observations = 0
        self.rollout = False

    def setup_demo(self, now_ep_num, seed, **kwargs):
        self.seed = seed
        np.random.seed(seed)
        self.setups.append((now_ep_num, seed))
        self.take_action_cnt = 0
        self.eval_success = False
        self.rollout = False

    def play_once(self):
        self.plan_success = self.seed not in self.reject_seeds
        return {"info": {"seed": self.seed}}

    def check_success(self):
        return True

    def set_instruction(self, instruction):
        self.instruction = instruction
        self.rollout = True

    def get_obs(self):
        self.observations += 1
        return {"seed": self.seed}

    def close_env(self, **kwargs):
        if self.rollout and self.seed == self.fail_close_seed:
            raise RuntimeError("close stuck")


class FakeModel:
    def __init__(self):
        self.pending = deque()

    def should_request_observation(self):
        return not self.pending

    def reset(self):
        self.pending.clear()


def evaluate_step(env, model, observation):
    if env.seed == env.fail_seed:
        raise RuntimeError("action stuck")
    if not model.pending:
        assert observation is not None
        model.pending.extend(range(3))
    model.pending.popleft()
    env.take_action_cnt += 1
    env.eval_success = env.seed % 2 == 0 and env.take_action_cnt == env.step_lim


def install(tmp_path, monkeypatch, *, skip=True):
    progress = tmp_path / "progress.json"
    monkeypatch.setenv("ROBOTWIN_PROGRESS_FILE", str(progress))
    monkeypatch.setattr(wrapper.faulthandler, "dump_traceback_later", lambda *a, **k: None)
    monkeypatch.setattr(wrapper.faulthandler, "cancel_dump_traceback_later", lambda: None)
    module = SimpleNamespace(
        np=np,
        UnStableError=UnStableError,
        eval_function_decorator=lambda policy, name: evaluate_step if name == "eval" else lambda model: model.reset(),
        generate_episode_descriptions=lambda task, infos, count: [
            {"unseen": [f"instruction-{infos[0]['seed']}-{i}" for i in range(5)]}
        ],
    )
    wrapper._install_resumable_eval(module, {"skip_get_obs_within_replan": skip})
    return module, progress


def run(module, env, count=3, mode="demo_clean"):
    return module.eval_policy(
        "move_stapler_pad", env,
        {"task_name": "move_stapler_pad", "task_config": mode, "ckpt_setting": "test",
         "policy_name": "fake", "render_freq": 0, "clear_cache_freq": 10},
        FakeModel(), 100000, test_num=count, instruction_type="unseen",
    )


def test_resume_keeps_completed_episodes_and_retries_same_seed(tmp_path, monkeypatch):
    module, path = install(tmp_path, monkeypatch)
    env = FakeEnv(fail_seed=100002)
    with pytest.raises(RuntimeError, match="action stuck"):
        run(module, env)
    stopped = json.loads(path.read_text())
    assert stopped["test_count"] == 2
    assert stopped["success_count"] == 1
    assert stopped["next_seed"] == stopped["active_seed"] == 100002
    assert stopped["next_episode_id"] == stopped["active_episode_id"] == 2
    assert stopped["stage"] == "action"
    assert len(stopped["episodes"]) == 2
    assert not hasattr(env, "_openwam_progress")

    env = FakeEnv()
    assert run(module, env) == (100003, 2)
    assert env.setups == [(2, 100002), (2, 100002)]
    finished = json.loads(path.read_text())
    assert finished["episodes"][:2] == stopped["episodes"]
    assert finished["status"] == "complete"
    assert [row["seed"] for row in finished["episodes"]] == [100000, 100001, 100002]

    path.unlink()
    run(module, FakeEnv())
    assert json.loads(path.read_text())["episodes"] == finished["episodes"]


def test_episode_result_saved_before_close_failure(tmp_path, monkeypatch):
    module, path = install(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="close stuck"):
        run(module, FakeEnv(fail_close_seed=100000), count=2)
    stopped = json.loads(path.read_text())
    assert stopped["test_count"] == stopped["success_count"] == 1
    assert stopped["next_seed"] == 100001
    assert stopped["status"] == "closing_episode"
    assert stopped["stage"] == "closing"

    env = FakeEnv()
    assert run(module, env, count=2) == (100002, 1)
    assert env.setups == [(1, 100001), (1, 100001)]


def test_resume_keeps_instruction_from_python_random_generation(tmp_path, monkeypatch):
    module, path = install(tmp_path, monkeypatch)
    language_rng = random.Random(42)
    generated = []

    def descriptions(task, infos, count):
        choices = [f"generation-{len(generated)}-{i}" for i in range(20)]
        language_rng.shuffle(choices)
        generated.append(choices[:count])
        return [{"unseen": generated[-1]}]

    module.generate_episode_descriptions = descriptions
    with pytest.raises(RuntimeError, match="action stuck"):
        run(module, FakeEnv(fail_seed=100000), count=1)
    interrupted = json.loads(path.read_text())
    instruction = interrupted["active_instruction"]
    assert instruction in generated[0]
    assert interrupted["active_seed"] == interrupted["next_seed"] == 100000
    assert interrupted["active_episode_id"] == interrupted["next_episode_id"] == 0

    env = FakeEnv()
    run(module, env, count=1)
    finished = json.loads(path.read_text())
    assert instruction not in generated[1]
    assert env.instruction == instruction
    assert finished["episodes"][0]["instruction"] == instruction
    assert finished["active_instruction"] is None


@pytest.mark.parametrize("identity_key", ["active_seed", "active_episode_id"])
def test_stale_instruction_is_not_reused_for_another_episode(tmp_path, monkeypatch, identity_key):
    module, path = install(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="action stuck"):
        run(module, FakeEnv(fail_seed=100000), count=1)
    interrupted = json.loads(path.read_text())
    interrupted["active_instruction"] = "stale instruction"
    interrupted[identity_key] += 1
    path.write_text(json.dumps(interrupted))

    env = FakeEnv()
    run(module, env, count=1)
    assert env.instruction != "stale instruction"


@pytest.mark.parametrize("skip, mode, expected", [
    (True, "demo_clean", 2), (False, "demo_clean", 5), ("false", "demo_clean", 5),
    (True, "demo_randomized", 5),
])
def test_action_chunks_only_observe_when_requested(tmp_path, monkeypatch, skip, mode, expected):
    module, path = install(tmp_path, monkeypatch, skip=skip)
    env = FakeEnv()
    run(module, env, count=1, mode=mode)
    assert env.observations == expected
    assert env.take_action_cnt == 5
    assert json.loads(path.read_text())["test_count"] == 1


def test_expert_rejected_seed_is_skipped_without_policy_failure(tmp_path, monkeypatch):
    module, path = install(tmp_path, monkeypatch)
    assert run(module, FakeEnv(reject_seeds={100000}), count=1) == (100002, 0)
    result = json.loads(path.read_text())
    assert result["test_count"] == 1
    assert result["episodes"][0]["seed"] == 100001


def test_completed_progress_returns_without_replaying(tmp_path, monkeypatch):
    module, path = install(tmp_path, monkeypatch)
    run(module, FakeEnv(), count=1)
    env = FakeEnv()
    assert run(module, env, count=1) == (100001, 1)
    assert env.setups == []


def test_expert_infrastructure_error_keeps_seed_and_counters(tmp_path, monkeypatch):
    module, path = install(tmp_path, monkeypatch)
    env = FakeEnv()

    def fail():
        raise RuntimeError("planner failed")

    monkeypatch.setattr(env, "play_once", fail)
    with pytest.raises(RuntimeError, match="planner failed"):
        run(module, env, count=1)
    progress = json.loads(path.read_text())
    assert progress["test_count"] == progress["success_count"] == 0
    assert progress["next_seed"] == 100000
    assert progress["stage"] == "expert.play"


@pytest.mark.parametrize("error, plan_success", [
    (AssertionError("target_pose cannot be None for move action."), True),
    (TypeError("'NoneType' object is not subscriptable"), True),
    (IndexError("list index out of range"), False),
])
def test_resume_skips_infeasible_expert_seed_without_counting_failure(tmp_path, monkeypatch, error, plan_success):
    module, path = install(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="action stuck"):
        run(module, FakeEnv(fail_seed=100001), count=2)
    stopped = json.loads(path.read_text())
    env = FakeEnv()
    play_once = env.play_once

    def play():
        if env.seed == 100001:
            env.plan_success = plan_success
            raise error
        return play_once()

    monkeypatch.setattr(env, "play_once", play)
    assert run(module, env, count=2) == (100003, 2)
    completed = json.loads(path.read_text())
    assert completed["status"] == "complete"
    assert completed["episodes"][:1] == stopped["episodes"]
    assert [episode["seed"] for episode in completed["episodes"]] == [100000, 100002]
    assert env.setups == [(1, 100001), (1, 100002), (1, 100002)]


@pytest.mark.parametrize("error", [
    AssertionError("invalid simulator state"),
    TypeError("unexpected argument"),
    IndexError("list index out of range"),
    RuntimeError("CUDA out of memory"),
])
def test_unrelated_expert_error_keeps_seed_and_counters(tmp_path, monkeypatch, error):
    module, path = install(tmp_path, monkeypatch)
    env = FakeEnv()

    def play():
        env.plan_success = True
        raise error

    monkeypatch.setattr(env, "play_once", play)
    with pytest.raises(type(error), match=str(error)):
        run(module, env, count=1)
    stopped = json.loads(path.read_text())
    assert stopped["test_count"] == stopped["success_count"] == 0
    assert stopped["episodes"] == []
    assert stopped["next_seed"] == 100000
    assert stopped["stage"] == "expert.play"


@pytest.mark.parametrize("method, stage", [
    ("setup_demo", "expert.setup"),
    ("close_env", "expert.closing"),
    ("get_obs", "get_obs"),
])
def test_planning_error_message_outside_expert_play_is_not_skipped(tmp_path, monkeypatch, method, stage):
    module, path = install(tmp_path, monkeypatch)
    env = FakeEnv()

    def fail(*args, **kwargs):
        raise AssertionError("target_pose cannot be None for move action.")

    monkeypatch.setattr(env, method, fail)
    with pytest.raises(AssertionError, match="target_pose cannot be None"):
        run(module, env, count=1)
    stopped = json.loads(path.read_text())
    assert stopped["test_count"] == stopped["success_count"] == 0
    assert stopped["next_seed"] == 100000
    assert stopped["stage"] == stage


@pytest.mark.parametrize("mode, expected", [("demo_clean", 2), ("demo_randomized", 5)])
def test_manifest_eval_honors_observation_skip_config(tmp_path, monkeypatch, mode, expected):
    from benchmarks.utils.eval_manifest import seal_manifest, write_manifest

    module, _ = install(tmp_path, monkeypatch)
    manifest = seal_manifest({
        "benchmark": "robotwin", "task": "move_stapler_pad", "mode": mode,
        "entries": [{"episode": 0, "seed": 100000, "instructions": {"unseen": "move stapler"}}],
    })
    path = write_manifest(tmp_path / "manifest.json", manifest)
    for key, value in {
        "ROBOTWIN_EPISODE_MANIFEST": path,
        "ROBOTWIN_MANIFEST_HASH": manifest["manifest_hash"],
        "ROBOTWIN_EPISODE_START": 0,
        "ROBOTWIN_TOTAL_EPISODES": 1,
        "ROBOTWIN_EPISODE_COUNT": 1,
        "ROBOTWIN_INSTRUCTION_TYPE": "unseen",
        "ROBOTWIN_LABTASKER_RESULT": tmp_path / "result.json",
    }.items():
        monkeypatch.setenv(key, str(value))
    monkeypatch.setitem(sys.modules, "fake", SimpleNamespace())
    monkeypatch.setattr(wrapper, "_canonicalize_torch_cuda", lambda seed: None)
    wrapper._install_eval(module, {"skip_get_obs_within_replan": True})
    env = FakeEnv()
    assert run(module, env, count=1, mode=mode) == (100001, 1)
    assert env.observations == expected


def test_ray_guard_uses_private_shader_copy_and_keeps_other_shaders(tmp_path, monkeypatch):
    import gc
    from pathlib import Path
    from types import ModuleType

    source = tmp_path / "sapien" / "vulkan_shader" / "rt"
    source.mkdir(parents=True)
    raygen = "void main() {\n      traceRayEXT(tlas, 0);\n}\n"
    (source / "camera.rgen").write_text(raygen)
    (source / "ray.glsl").write_text("struct Ray {};\n")
    selected = []
    sapien = ModuleType("sapien")
    sapien.__file__ = str(tmp_path / "sapien" / "__init__.py")
    render = ModuleType("sapien.render")
    render.set_camera_shader_dir = selected.append
    sapien.render = render
    monkeypatch.setitem(sys.modules, "sapien", sapien)
    monkeypatch.setitem(sys.modules, "sapien.render", render)

    wrapper._install_ray_direction_guard()
    gc.collect()
    render.set_camera_shader_dir("rt")
    private = Path(selected[-1])
    assert private != source
    assert (source / "camera.rgen").read_text() == raygen
    patched = (private / "camera.rgen").read_text()
    assert patched.index("if (all(equal(ray.direction, vec3(0.0))))") < patched.index("traceRayEXT")
    assert (private / "ray.glsl").read_bytes() == (source / "ray.glsl").read_bytes()
    render.set_camera_shader_dir("default")
    render.set_camera_shader_dir(str(source))
    assert selected[-2:] == ["default", str(source)]
