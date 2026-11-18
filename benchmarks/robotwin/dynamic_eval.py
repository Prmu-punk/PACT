#!/usr/bin/env python3
"""FastWAM-style dynamic task manager for the OpenWAM RoboTwin adapter."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
SINGLE_EVAL = SCRIPT_DIR / "single_eval.sh"
DONE_MARKER = "Data has been saved to"
ATTEMPT_MARKER = "[fastwam-manager] BEGIN "
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
RATE_RE = re.compile(r"Success rate:\s*(\d+)/(\d+)")


@dataclass
class Slot:
    gpu: str
    port: str
    index: int
    task: str | None = None
    process: subprocess.Popen[str] | None = None
    log_fp: object | None = None
    attempt: int = 0
    log_offset: int = 0
    last_progress: float = 0.0
    log_signature: tuple[int, int, int] | None = None
    progress_signature: tuple[int, int, int] | None = None
    progress_seen: bool = False


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, metavar="RUN_DIR", help="Print per-task progress without starting workers.")
    p.add_argument("--mode", choices=("demo_clean", "demo_randomized"))
    p.add_argument("--name")
    p.add_argument("--ckpt-dir", type=Path)
    p.add_argument("--tasks-file", type=Path)
    p.add_argument("--log-root", type=Path)
    p.add_argument("--resume-log-dir", action="append", default=[], type=Path)
    p.add_argument("--worker", action="append", metavar="GPU:PORT")
    p.add_argument("--slots-per-worker", type=int, default=1)
    p.add_argument("--timeout-seconds", type=float, default=600.0)
    p.add_argument("--host", default=os.environ.get("ROBOTWIN_POLICY_HOST", "127.0.0.1"))
    p.add_argument("--robotwin-test-num", type=int, default=int(os.environ.get("ROBOTWIN_TEST_NUM", "10")))
    p.add_argument("--max-retries", type=int, default=1)
    p.add_argument("--poll-seconds", type=float, default=2.0)
    args = p.parse_args()
    if args.report is None:
        missing = [key for key in ("mode", "name", "ckpt_dir", "tasks_file", "log_root", "worker")
                   if getattr(args, key) is None]
        if missing:
            p.error("required for evaluation: " + ", ".join("--" + key.replace("_", "-") for key in missing))
    return args


def read_tasks(path: Path) -> list[str]:
    tasks = [line.split("#", 1)[0].strip() for line in path.read_text().splitlines()]
    tasks = [task for task in tasks if task]
    if not tasks or len(set(tasks)) != len(tasks):
        raise SystemExit(f"invalid or duplicate task list: {path}")
    return tasks


def read_progress(path: Path, task: str, mode: str, name: str, target: int) -> dict | None:
    try:
        progress = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if not isinstance(progress, dict) or any(progress.get(key) != value for key, value in {
        "format": "robotwin_eval_progress_v1", "task_name": task, "task_config": mode,
        "ckpt_setting": name, "target_test_count": target,
    }.items()):
        return None
    return progress


def progress_complete(progress: dict | None, target: int) -> bool:
    if progress is None:
        return False
    count, successes = progress.get("test_count"), progress.get("success_count")
    return (
        progress.get("status") == "complete" and count == target
        and isinstance(successes, int) and 0 <= successes <= target
    )


def report_run(root: Path) -> int:
    run = json.loads((root / "run.json").read_text())
    tasks = read_tasks(root / "logs" / "tasks.txt")
    target = run["episodes_per_task"]
    successes = completed = finished_tasks = 0
    print(f"{run['label']} | {run['mode']} | checkpoint step {run['checkpoint_step']}")
    print(f"{'task':30s}  成功  失败  完成回合  成功率  状态")
    for task in tasks:
        path = root / "logs" / f"{task}_{run['mode']}.progress.json"
        progress = None
        for attempt in range(3):
            progress = read_progress(path, task, run["mode"], run["label"], target)
            if progress is not None:
                break
            if attempt < 2:
                time.sleep(0.01)
        success = progress["success_count"] if progress else 0
        count = progress["test_count"] if progress else 0
        done = progress_complete(progress, target)
        if done:
            status = "已完成"
        elif progress is None:
            status = "等待"
        else:
            signature = file_signature(path)
            age = time.time() - signature[1] / 1e9 if signature else 0
            status = "待收尾" if count == target else "未完成"
            if age > run.get("no_progress_timeout_seconds", 600):
                status = f"无进展 {age / 60:.0f} 分钟"
        rate = f"{100 * success / count:.1f}%" if count else "--"
        print(f"{task:30s}  {success:4d}  {count - success:4d}  {count:2d}/{target:<3d}  {rate:>6s}  {status}")
        successes += success
        completed += count
        finished_tasks += int(done)
    print(f"\n已完成任务: {finished_tasks}/{len(tasks)} | 已完成回合: {completed}/{len(tasks) * target}")
    rate = f"{100 * successes / completed:.2f}%" if completed else "--"
    print(f"当前成功率（仅已完成回合）: {successes}/{completed} = {rate}")
    print(f"成功: {successes} | 失败: {completed - successes}")
    return 0


def log_complete(text: str, target: int) -> bool:
    rates = RATE_RE.findall(ANSI_RE.sub("", text))
    return bool(DONE_MARKER in text and rates and int(rates[-1][1]) == target)


def completed_in(log_dirs: list[Path], task: str, mode: str, name: str, target: int) -> bool:
    for directory in log_dirs:
        progress_path = directory / f"{task}_{mode}.progress.json"
        if progress_path.exists():
            if progress_complete(read_progress(progress_path, task, mode, name, target), target):
                return True
            continue
        path = directory / f"{task}_{mode}.log"
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if ATTEMPT_MARKER in text:
            text = text.rsplit(ATTEMPT_MARKER, 1)[1]
            if "[fastwam-manager] END rc=0 complete=1" not in text:
                continue
        if log_complete(text, target):
            return True
    return False


def file_signature(path: Path) -> tuple[int, int, int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_ino, stat.st_mtime_ns, stat.st_size


def observe_progress(slot: Slot, log_path: Path, progress_path: Path, progress: dict | None, now: float) -> None:
    signature = file_signature(progress_path)
    if progress is not None and signature != slot.progress_signature:
        slot.progress_seen = True
        slot.last_progress = now
    slot.progress_signature = signature
    signature = file_signature(log_path)
    if not slot.progress_seen and signature != slot.log_signature:
        slot.last_progress = now
    slot.log_signature = signature


def parse_worker(value: str) -> tuple[str, str]:
    try:
        gpu, port = value.split(":", 1)
        int(gpu)
        if not 1 <= int(port) <= 65535:
            raise ValueError
    except ValueError as exc:
        raise SystemExit(f"invalid --worker {value!r}; expected GPU:PORT") from exc
    return gpu, port


def terminate_process(process: subprocess.Popen[str], grace_seconds: float = 30.0) -> None:
    # The shell can exit before its simulator: the process group remains ours.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.poll()
        return
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        process.poll()
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def main() -> int:
    args = parse_args()
    if args.report is not None:
        return report_run(args.report)
    if not args.ckpt_dir.is_dir():
        raise SystemExit(f"checkpoint directory not found: {args.ckpt_dir}")
    if not SINGLE_EVAL.is_file():
        raise SystemExit(f"missing evaluator: {SINGLE_EVAL}")
    if min(args.slots_per_worker, args.timeout_seconds, args.robotwin_test_num, args.poll_seconds) <= 0:
        raise SystemExit("slot, timeout, episode and polling values must be positive")
    if args.max_retries < 0:
        raise SystemExit("--max-retries cannot be negative")
    args.log_root.mkdir(parents=True, exist_ok=True)
    tasks = read_tasks(args.tasks_file)
    specs = [parse_worker(value) for value in args.worker]
    slots = [Slot(gpu, port, i) for i, (gpu, port) in enumerate(
        spec for spec in specs for _ in range(args.slots_per_worker)
    )]
    log_dirs = [args.log_root, *args.resume_log_dir]
    pending = [task for task in tasks if not completed_in(
        log_dirs, task, args.mode, args.name, args.robotwin_test_num
    )]
    print(
        f"[fastwam-manager] tasks={len(tasks)} recovered={len(tasks) - len(pending)} pending={len(pending)} "
        f"slots={','.join(f'{s.gpu}:{s.port}' for s in slots)}",
        flush=True,
    )
    args.log_root.joinpath("tasks.txt").write_text("\n".join(tasks) + "\n")
    if not pending:
        print("[fastwam-manager] all tasks already complete", flush=True)
        return 0

    env_base = os.environ.copy()
    for required in ("ROBOTWIN_PATH", "ROBOTWIN_PYTHON"):
        if not env_base.get(required):
            raise SystemExit(f"{required} must be set")
    env_base.update({
        "ROBOTWIN_TEST_NUM": str(args.robotwin_test_num),
        "ROBOTWIN_POLICY_HOST": args.host,
        "PYTHONUNBUFFERED": "1",
    })
    stopping_signal = 0

    def stop_all(signum: int, _frame: object) -> None:
        nonlocal stopping_signal
        stopping_signal = signum

    previous_handlers = {sig: signal.signal(sig, stop_all) for sig in (signal.SIGINT, signal.SIGTERM)}
    next_index = 0
    attempts: dict[str, int] = {}
    failures: list[str] = []

    def close_slot(slot: Slot) -> None:
        if slot.process is not None:
            terminate_process(slot.process)
        if slot.log_fp is not None:
            slot.log_fp.close()
            slot.log_fp = None
        slot.process = None
        slot.task = None

    def launch(slot: Slot, task: str) -> None:
        if stopping_signal:
            return
        log_path = args.log_root / f"{task}_{args.mode}.log"
        progress_path = args.log_root / f"{task}_{args.mode}.progress.json"
        log_fp = log_path.open("a", encoding="utf-8")
        slot.log_offset = log_fp.tell()
        env = env_base.copy()
        env.update({"ROBOTWIN_PORT": slot.port, "ROBOTWIN_PROGRESS_FILE": str(progress_path.resolve())})
        attempt = attempts.get(task, 0) + 1
        attempts[task] = attempt
        slot.task, slot.attempt, slot.log_fp = task, attempt, log_fp
        log_fp.write(f"\n{ATTEMPT_MARKER}attempt={attempt} time={time.time()}\n")
        log_fp.flush()
        slot.log_signature = file_signature(log_path)
        slot.progress_signature = file_signature(progress_path)
        slot.progress_seen = False
        slot.last_progress = time.monotonic()
        cmd = ["bash", str(SINGLE_EVAL), task, args.mode, args.name, slot.gpu, slot.port, args.host]
        slot.process = subprocess.Popen(
            cmd, cwd=str(SCRIPT_DIR.parent.parent), env=env, stdout=log_fp,
            stderr=subprocess.STDOUT, start_new_session=True, text=True,
        )
        print(
            f"[fastwam-manager] launch task={task} gpu={slot.gpu} port={slot.port} "
            f"slot={slot.index} attempt={attempt} pid={slot.process.pid}", flush=True,
        )

    try:
        while not stopping_signal and (next_index < len(pending) or any(s.process is not None for s in slots)):
            for slot in slots:
                if stopping_signal:
                    break
                if slot.process is None:
                    if next_index < len(pending):
                        task = pending[next_index]
                        next_index += 1
                        launch(slot, task)
                    continue

                process, task = slot.process, slot.task
                log_path = args.log_root / f"{task}_{args.mode}.log"
                progress_path = args.log_root / f"{task}_{args.mode}.progress.json"
                progress = read_progress(progress_path, task, args.mode, args.name, args.robotwin_test_num)
                timed_out = False
                if process.poll() is None:
                    observe_progress(slot, log_path, progress_path, progress, time.monotonic())
                    if time.monotonic() - slot.last_progress > args.timeout_seconds:
                        print(
                            f"[fastwam-manager] timeout task={task} slot={slot.index} "
                            f"stage={progress.get('stage') if progress else 'startup'} "
                            f"seed={progress.get('active_seed') if progress else None}", flush=True,
                        )
                        timed_out = True
                        terminate_process(process)
                        slot.process = None
                    else:
                        continue

                rc = process.poll()
                progress = read_progress(progress_path, task, args.mode, args.name, args.robotwin_test_num)
                with log_path.open("rb") as log_file:
                    log_file.seek(slot.log_offset)
                    text = log_file.read().decode("utf-8", errors="replace")
                finished = not timed_out and rc == 0 and (
                    progress_complete(progress, args.robotwin_test_num)
                    if progress_path.exists() else log_complete(text, args.robotwin_test_num)
                )
                slot.log_fp.write(f"\n[fastwam-manager] END rc={rc} complete={int(finished)} timeout={int(timed_out)}\n")
                slot.log_fp.flush()
                close_slot(slot)
                if finished:
                    print(f"[fastwam-manager] done task={task} rc={rc}", flush=True)
                elif attempts[task] <= args.max_retries:
                    print(f"[fastwam-manager] retry task={task} rc={rc}; resume same unfinished episode", flush=True)
                    pending.insert(next_index, task)
                else:
                    failures.append(task)
                    print(f"[fastwam-manager] incomplete task={task} rc={rc}; no policy failure recorded", flush=True)
            if not stopping_signal:
                time.sleep(args.poll_seconds)
    finally:
        for slot in slots:
            close_slot(slot)
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)

    if stopping_signal:
        return 128 + stopping_signal
    if failures:
        print(f"[fastwam-manager] incomplete tasks: {' '.join(failures)}", file=sys.stderr, flush=True)
        return 1
    print("[fastwam-manager] all queued tasks complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
