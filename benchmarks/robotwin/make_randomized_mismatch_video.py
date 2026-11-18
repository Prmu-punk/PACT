#!/usr/bin/env python3
"""Build a WAM-prediction / RoboTwin-rollout comparison video."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path


ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
RATE_RE = re.compile(r"Success rate:\s*(\d+)/(\d+).*current seed:\s*(\d+)")


def episode_for_seed(log_path: Path, seed: int) -> tuple[int, str]:
    lines = ANSI_RE.sub("", log_path.read_text(errors="ignore")).splitlines()
    status = None
    rows: list[tuple[str, int]] = []
    for line in lines:
        stripped = line.strip()
        if stripped in {"Success!", "Fail!"}:
            status = "success" if stripped == "Success!" else "failure"
        match = RATE_RE.search(stripped)
        if match and status is not None:
            rows.append((status, int(match.group(3))))
    for episode, (result, row_seed) in enumerate(rows):
        if row_seed == seed:
            return episode, result
    # A rollout can terminate after writing its MP4 but before the evaluator
    # flushes the final success-rate line (for example on a simulator-side
    # stop).  The visualizer is still valid for the explicitly forced
    # one-episode seed, so use episode zero in that case.
    if any(f"start seed={seed}" in line for line in lines):
        return 0, "unknown"
    raise ValueError(f"seed {seed} not found in {log_path} (found {[s for _, s in rows]})")


def newest_rollout_dir(root: Path, task: str, label: str) -> Path:
    base = root / task / "openwam2robotwin_interface" / "demo_randomized" / label
    candidates = [path for path in base.iterdir() if path.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"no rollout directory under {base}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def concat_chunks(chunks: list[Path], output: Path) -> None:
    manifest = output.with_suffix(".concat.txt")
    manifest.write_text("\n".join(f"file '{path}'" for path in chunks) + "\n")
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                "-i", str(manifest), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                str(output),
            ],
            check=True,
        )
    finally:
        manifest.unlink(missing_ok=True)


def side_by_side(generated: Path, rollout: Path, output: Path) -> None:
    def duration(path: Path) -> float:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=nw=1:nk=1", str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return float(result.stdout.strip())

    generated_duration = duration(generated)
    rollout_duration = duration(rollout)
    if generated_duration <= 0 or rollout_duration <= 0:
        raise ValueError("cannot align videos with non-positive duration")
    # Each WAM chunk is a short visualization of one action horizon, so its
    # encoded duration is shorter than the simulator rollout.  Stretch the
    # generated stream to the rollout duration before stacking; otherwise
    # `shortest=1` silently truncates the real execution video.
    stretch = rollout_duration / generated_duration
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(generated), "-i", str(rollout),
            "-filter_complex",
            # Normalize height and align the generated timeline to rollout.
            f"[0:v]setpts={stretch:.9f}*PTS,fps=10,scale=-2:240,setsar=1[left];"
            "[1:v]fps=10,scale=-2:240,setsar=1[right];"
            "[left][right]hstack=inputs=2:shortest=1[v]",
            "-map", "[v]", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(output),
        ],
        check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--eval-log", type=Path, required=True)
    parser.add_argument("--generated-root", type=Path, required=True)
    parser.add_argument("--rollout-root", type=Path, required=True)
    parser.add_argument("--rollout-label", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    episode, result = episode_for_seed(args.eval_log, args.seed)
    # The RoboTwin client resets once before the episode and once when it sees
    # the task instruction on the first observation, so recorded server
    # episodes are the odd-numbered directories.
    generated_dir = args.generated_root / args.task / f"episode_{2 * episode + 1:03d}"
    chunks = sorted(generated_dir.glob("chunk_*.mp4"))
    if not chunks:
        raise FileNotFoundError(f"no generated chunks under {generated_dir}")
    rollout_dir = newest_rollout_dir(args.rollout_root, args.task, args.rollout_label)
    rollout = rollout_dir / f"episode{episode}.mp4"
    if not rollout.is_file():
        raise FileNotFoundError(f"missing rollout video {rollout}")

    output_dir = args.output_root / f"{args.task}_seed{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    generated = output_dir / "wam_generated.mp4"
    comparison = output_dir / "side_by_side.mp4"
    concat_chunks(chunks, generated)
    side_by_side(generated, rollout, comparison)
    (output_dir / "metadata.json").write_text(
        json.dumps(
            {
                "task": args.task,
                "seed": args.seed,
                "episode": episode,
                "consistency_result": result,
                "generated_video": str(generated),
                "rollout_video": str(rollout),
                "side_by_side_video": str(comparison),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"VISUAL_DONE task={args.task} seed={args.seed} episode={episode} output={comparison}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
