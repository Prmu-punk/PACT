"""Progress watchdog and subprocess lifetime regressions (no simulator required)."""

import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.robotwin import dynamic_eval as manager


def progress(**updates):
    value = {
        "format": "robotwin_eval_progress_v1", "task_name": "task_a",
        "task_config": "demo_clean", "ckpt_setting": "test", "target_test_count": 10,
        "status": "running", "test_count": 2, "success_count": 1,
        "active_seed": 100002, "next_seed": 100002, "next_episode_id": 2,
    }
    value.update(updates)
    return value


def setup_manager(tmp_path, monkeypatch, script, tasks="task_a\n"):
    evaluator = tmp_path / "eval.sh"
    evaluator.write_text(script)
    task_file = tmp_path / "tasks.txt"
    task_file.write_text(tasks)
    args = SimpleNamespace(
        report=None,
        ckpt_dir=tmp_path, tasks_file=task_file, log_root=tmp_path / "logs",
        resume_log_dir=[], mode="demo_clean", name="test", worker=["0:8890"],
        slots_per_worker=1, timeout_seconds=0.2, host="127.0.0.1", robotwin_test_num=10,
        max_retries=1, poll_seconds=0.02,
    )
    monkeypatch.setattr(manager, "SINGLE_EVAL", evaluator)
    monkeypatch.setattr(manager, "parse_args", lambda: args)
    monkeypatch.setenv("ROBOTWIN_PATH", str(tmp_path))
    monkeypatch.setenv("ROBOTWIN_PYTHON", sys.executable)
    return args


def test_monotonic_progress_ignores_old_file_and_later_log_noise(tmp_path):
    log = tmp_path / "task.log"
    log.write_text("startup")
    path = tmp_path / "task.progress.json"
    data = progress()
    path.write_text(json.dumps(data))
    slot = manager.Slot("0", "8890", 0, last_progress=100.0,
                        progress_signature=manager.file_signature(path),
                        log_signature=manager.file_signature(log))
    manager.observe_progress(slot, log, path, data, 101.0)
    assert not slot.progress_seen and slot.last_progress == 100.0
    log.write_text("startup still running")
    manager.observe_progress(slot, log, path, data, 102.0)
    assert slot.last_progress == 102.0
    path.write_text(json.dumps(progress(stage="take_action")))
    manager.observe_progress(slot, log, path, data, 103.0)
    assert slot.progress_seen and slot.last_progress == 103.0
    log.write_text("a native library repeats warnings without advancing the main thread")
    manager.observe_progress(slot, log, path, data, 200.0)
    assert slot.last_progress == 103.0


def test_completion_requires_full_target_and_current_attempt(tmp_path):
    path = tmp_path / "task_a_demo_clean.log"
    path.write_text("Success rate: 1/1\nData has been saved to x\n")
    assert not manager.completed_in([tmp_path], "task_a", "demo_clean", "test", 10)
    path.write_text("Success rate: \x1b[32m7/10\x1b[0m\nData has been saved to x\n")
    assert manager.completed_in([tmp_path], "task_a", "demo_clean", "test", 10)
    with path.open("a") as f:
        f.write(manager.ATTEMPT_MARKER + "attempt=2\nworker failed\n")
    assert not manager.completed_in([tmp_path], "task_a", "demo_clean", "test", 10)
    state = tmp_path / "task_a_demo_clean.progress.json"
    state.write_text(json.dumps(progress(status="complete", test_count=10)))
    assert manager.completed_in([tmp_path], "task_a", "demo_clean", "test", 10)
    assert not manager.completed_in([tmp_path], "task_a", "demo_clean", "other_ckpt", 10)
    state.write_text(json.dumps(progress(status="running", test_count=9)))
    assert not manager.completed_in([tmp_path], "task_a", "demo_clean", "test", 10)


def test_retry_limit_appends_logs_and_continues_other_tasks(tmp_path, monkeypatch):
    args = setup_manager(tmp_path, monkeypatch, "echo failed-worker-$1\nexit 7\n", "task_a\ntask_b\n")
    args.log_root.mkdir()
    log = args.log_root / "task_a_demo_clean.log"
    log.write_text("old attempt retained\n")
    assert manager.main() == 1
    for task in ("task_a", "task_b"):
        text = (args.log_root / f"{task}_demo_clean.log").read_text()
        assert text.count(manager.ATTEMPT_MARKER) == 2
        assert text.count("END rc=7 complete=0") == 2
    assert log.read_text().startswith("old attempt retained\n")


def test_timeout_preserves_seed_and_does_not_count_infra_failure(tmp_path, monkeypatch):
    script = f"exec {shlex.quote(sys.executable)} - <<'WORKER'\n" + r'''
import json, os, pathlib, time
path = pathlib.Path(os.environ["ROBOTWIN_PROGRESS_FILE"])
data = json.loads(path.read_text()) if path.exists() else {
    "format": "robotwin_eval_progress_v1", "task_name": "task_a",
    "task_config": "demo_clean", "ckpt_setting": "test", "target_test_count": 10,
    "status": "running", "test_count": 2, "success_count": 1,
    "active_seed": 100002, "next_seed": 100002, "next_episode_id": 2,
    "stage": "take_action"
}
path.write_text(json.dumps(data))
while True:
    print("warning without progress", flush=True)
    time.sleep(0.02)
WORKER
'''
    args = setup_manager(tmp_path, monkeypatch, script)
    assert manager.main() == 1
    path = args.log_root / "task_a_demo_clean.progress.json"
    data = json.loads(path.read_text())
    assert (data["test_count"], data["success_count"], data["next_seed"], data["next_episode_id"]) == (2, 1, 100002, 2)
    text = (args.log_root / "task_a_demo_clean.log").read_text()
    assert text.count(manager.ATTEMPT_MARKER) == 2
    assert text.count("timeout=1") == 2


def test_nonzero_exit_cannot_reuse_old_done_marker(tmp_path, monkeypatch):
    args = setup_manager(tmp_path, monkeypatch, "echo crashed\nexit 9\n")
    args.max_retries = 0
    args.log_root.mkdir()
    (args.log_root / "task_a_demo_clean.log").write_text(
        "Success rate: 4/10\nData has been saved to old\n"
    )
    (args.log_root / "task_a_demo_clean.progress.json").write_text(json.dumps(progress()))
    assert manager.main() == 1



@pytest.mark.parametrize("exit_code", [0, 9])
def test_current_exit_code_and_complete_progress(tmp_path, monkeypatch, exit_code):
    data = progress(status="complete", test_count=10)
    script = f"exec {shlex.quote(sys.executable)} - <<'WORKER'\n" + (
        "import os, pathlib, sys\n"
        f"pathlib.Path(os.environ['ROBOTWIN_PROGRESS_FILE']).write_text({json.dumps(data)!r})\n"
        f"sys.exit({exit_code})\nWORKER\n"
    )
    args = setup_manager(tmp_path, monkeypatch, script)
    args.max_retries = 0
    assert manager.main() == (0 if exit_code == 0 else 1)


def wait_until(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    pytest.fail("subprocess did not reach expected state")


def test_kills_child_even_after_group_leader_has_exited(tmp_path):
    ready = tmp_path / "child.pid"
    child_code = (
        "import os, signal, time, pathlib; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"pathlib.Path({str(ready)!r}).write_text(str(os.getpid())); "
        "time.sleep(60)"
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {child_code!r}])"],
        start_new_session=True,
    )
    child_pid = None
    try:
        parent.wait(timeout=5)
        wait_until(ready.exists)
        child_pid = int(ready.read_text())
        manager.terminate_process(parent, grace_seconds=0.1)
        stat_path = Path(f"/proc/{child_pid}/stat")
        wait_until(lambda: not stat_path.exists() or stat_path.read_text().split()[2] == "Z")
    finally:
        if child_pid is not None:
            try:
                os.kill(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_sigterm_stops_manager_without_launching_pending_task(tmp_path, monkeypatch):
    args = setup_manager(tmp_path, monkeypatch, "echo worker-ready\nexec sleep 60\n", "task_a\ntask_b\n")
    cmd = [sys.executable, "-c", (
        "import sys; from pathlib import Path; from benchmarks.robotwin import dynamic_eval as m; "
        f"m.SINGLE_EVAL=Path({str(manager.SINGLE_EVAL)!r}); sys.exit(m.main())"
    ), "--mode", args.mode, "--name", args.name, "--ckpt-dir", str(args.ckpt_dir),
        "--tasks-file", str(args.tasks_file), "--log-root", str(args.log_root),
        "--worker", "0:8890", "--poll-seconds", "0.02"]
    proc = subprocess.Popen(cmd, cwd=manager.SCRIPT_DIR.parent.parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        log = args.log_root / "task_a_demo_clean.log"
        wait_until(lambda: log.exists() and "worker-ready" in log.read_text())
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=5) == 128 + signal.SIGTERM
        assert not (args.log_root / "task_b_demo_clean.log").exists()
        assert log.read_text().count(manager.ATTEMPT_MARKER) == 1
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate()

