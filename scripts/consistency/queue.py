import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/consistency/ood/ablation_1ep"
PYTHON = "/workspace/zxf/env/miniconda3/envs/fastwam_robotwin/bin/python"
NAMES = ("baseline", "idm", "fdm", "both")
PROXY = "http://10.127.48.11:3128"


def running(name):
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            args = (entry / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if str(RUN).encode() in args and b"--config-name" in args:
            if args[args.index(b"--config-name") + 1] == name.encode():
                return True
    return False


def checkpoint(name):
    cfg = yaml.safe_load((RUN / f"{name}.yaml").read_text())
    manifest = json.loads((ROOT / cfg["dataloader"]["dataset_dir"] / "manifest.json").read_text())
    windows = sum(max(0, e["steps"] - 3) for e in manifest["episodes"] if e["split"] == "train")
    steps = math.ceil(windows / (4 * cfg["training"]["batch_size"]))
    for directory in sorted((RUN / name).glob("20*"), reverse=True):
        state = directory / "accel_state_latest/trainer_state.json"
        best = directory / "checkpoint_best.safetensors"
        if state.exists() and best.exists() and json.loads(state.read_text())["global_step"] == steps:
            return best
    return None


def inspect(name, stage):
    tag = f"{stage}_{name}"
    index = NAMES.index(name)
    gpus = ("0,1,2,3" if name in ("baseline", "fdm") else "4,5,6,7") if stage == "train" else f"{index * 2},{index * 2 + 1}"
    cfg = yaml.safe_load((RUN / f"{name}.yaml").read_text())
    weights = cfg.get("consistency", {})
    context = (
        f"确保当前正在拉起的训练/测试正常运行。你负责的任务是 {tag}，仅使用物理 GPU {gpus}，tmux 窗口 train:{tag}。\n"
        "先阅读 /workspace/ly/COLLABORATION_PRINCIPLES.md。工作目录 /workspace/ly/OpenWAM。\n"
        "完整调度：baseline 已在0–3卡完成；当前训练阶段0–3卡运行仅FDM，4–7卡先运行仅IDM，"
        "IDM停止后接着运行IDM+FDM（both）。四组全部完成后切换评测：0–1卡baseline、2–3卡IDM、"
        "4–5卡FDM、6–7卡both。这是阶段计划，其他任务的实际运行状态请从进程和queue.json核实。\n"
        f"本任务训练配置 {RUN / (name + '.yaml')}；训练原始日志 {RUN / (name + '.log')}；"
        f"任务入口日志 {RUN / (tag + '.log')}；退出码文件 {RUN / (tag + '.exit')}（正常应为0）。\n"
        f"本组训练参数：每卡BS={cfg['training']['batch_size']}，workers={cfg['training']['dataset_num_workers']}，"
        f"1 epoch共{cfg['training']['validation_steps']} step；IDM权重={weights.get('lambda_idm', 0)}，"
        f"FDM权重={weights.get('lambda_fdm', 0)}。四组均从OpenWAM-alpha初始化；失败样本不算FM，"
        "teacher组仍纳入失败样本。不改batch、loss权重、训练时长、数据划分或模型结构。\n"
        f"评测配置 {RUN / ('eval_' + name) / 'config.yaml'}（刚启动时可能尚未生成）；"
        f"输出 {RUN / ('eval_' + name) / 'round_001'}；评测端口{19052 + index * 10}、{19053 + index * 10}。"
        "使用本轮完整1 epoch的checkpoint_best；与之前相同的4个base task及train/val场景，"
        "train每场景12次、val每场景4次，共832 episodes；不要使用test split或旧6 epoch的checkpoint。\n"
        "检查要求：先核对物理GPU/PID/命令和配置，再检查日志。训练须在所有rank推进至少5个step，"
        "loss为有限数，无OOM、NCCL timeout或异常退出，W&B成功连接。权重为0的loss可能仍有日志值，"
        "不能仅据此判定参与优化。评测须确认两个worker各完成至少一个episode、checkpoint和端口匹配，"
        "并继续观察episode计数增长；进程存在或GPU占用不等于正常运行。\n"
        "允许修复本任务的启动/环境/端口问题；停止或重启前核实进程归属，仅操作分配给你的卡和任务。"
        "不得杀其他任务，不得同时重启正常运行的任务；无法在既定参数下修复就报告明确原因。"
        "每次启动命令都export http_proxy=http://10.127.48.11:3128和"
        "https_proxy=http://10.127.48.11:3128，localhost通信绕过代理。\n"
        f"调度由scripts/consistency/queue.py管理，状态{RUN / 'queue.json'}；不要修改调度状态、"
        "另建调度或递归启动Codex。完成检查后报告GPU、PID、实际step/episode进度、错误和修复情况，"
        "保留训练/评测后台运行。\n"
    )
    (RUN / f"{tag}_prompt.txt").write_text(context)
    with (RUN / f"{tag}_codex.log").open("a") as log:
        child = subprocess.Popen(
            ["/root/.local/bin/codex", "--no-daemon", "-a", "never", "-s", "danger-full-access",
             "exec", "-C", str(ROOT), "-o", str(RUN / f"{tag}_check.txt"),
             "确保当前正在拉起的训练/测试正常运行"],
            cwd=ROOT, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        child.stdin.write(context.encode())
        child.stdin.close()


def launch(name, stage):
    tag = f"{stage}_{name}"
    command = shlex.join([PYTHON, str(Path(__file__).resolve()), "--stage", stage, "--name", name])
    shell = f"export http_proxy={PROXY}; export https_proxy={PROXY}; exec {command}"
    subprocess.run(["tmux", "new-window", "-d", "-t", "train:", "-n", tag, "-c", str(ROOT), shell], check=True)
    inspect(name, stage)
    print(f"Started {tag}", flush=True)


def execute(name, stage):
    tag = f"{stage}_{name}"
    if stage == "train":
        command = ["bash", str(RUN / f"{name}.sh")]
    else:
        best = checkpoint(name)
        if best is None:
            raise RuntimeError(f"{name} has no completed epoch checkpoint")
        index = NAMES.index(name)
        folder = RUN / f"eval_{name}"
        folder.mkdir(exist_ok=True)
        cfg = yaml.safe_load((ROOT / "outputs/consistency/ood/eval_trainval_baseline/config.yaml").read_text())
        cfg.update(output_dir=str(folder), rollout_gpus=f"{index * 2},{index * 2 + 1}",
                   workers_per_gpu=1, port=19052 + index * 10, policy_checkpoint=str(best))
        (folder / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        command = [PYTHON, str(ROOT / "scripts/consistency/pipeline.py"),
                   "--config", str(folder / "config.yaml"), "--stage", "rollout", "--checkpoint", str(best)]
    with (RUN / f"{tag}.log").open("a") as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    (RUN / f"{tag}.exit").write_text(str(result.returncode))
    sys.exit(result.returncode)


def monitor():
    with (RUN / "queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = RUN / "queue.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        while True:
            if not state.get("fdm"):
                launch("fdm", "train")
                state["fdm"] = True
                state_path.write_text(json.dumps(state, indent=2))
            if not state.get("both") and not running("idm"):
                launch("both", "train")
                state["both"] = True
                state_path.write_text(json.dumps(state, indent=2))
            complete = all(not running(n) and checkpoint(n) is not None for n in NAMES)
            finished = all((RUN / f"train_{n}.exit").exists() and
                           (RUN / f"train_{n}.exit").read_text() == "0" for n in ("fdm", "both"))
            if complete and finished:
                for name in NAMES:
                    key = f"eval_{name}"
                    if not state.get(key):
                        launch(name, "eval")
                        state[key] = True
                        state_path.write_text(json.dumps(state, indent=2))
                print("All four evaluations launched", flush=True)
                return
            time.sleep(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("watch", "train", "eval"), default="watch")
    parser.add_argument("--name", choices=NAMES)
    args = parser.parse_args()
    os.environ.update(http_proxy=PROXY, https_proxy=PROXY, NO_PROXY="localhost,127.0.0.1",
                      PYTHONPATH=str(ROOT), PYTHONUNBUFFERED="1")
    os.chdir(ROOT)
    if args.stage == "watch":
        monitor()
    else:
        execute(args.name, args.stage)
