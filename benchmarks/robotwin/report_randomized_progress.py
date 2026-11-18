#!/usr/bin/env python3
"""Report per-task randomized RoboTwin evaluation progress."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
RATE_RE = re.compile(r"Success rate:\s*(\d+)/(\d+)\s*=>\s*[\d.]+%")


def collect(root: Path, prefix: str) -> dict[str, tuple[int, int]]:
    results: dict[str, tuple[int, int]] = {}
    for log_path in root.glob(f"{prefix}_*/*_demo_randomized.log"):
        text = ANSI_RE.sub("", log_path.read_text(errors="ignore"))
        # A result is counted only after RoboTwin confirms the output was saved.
        if "Data has been saved" not in text:
            continue
        matches = RATE_RE.findall(text)
        if not matches:
            continue
        success, total = map(int, matches[-1])
        task = log_path.name[: -len("_demo_randomized.log")]
        results[task] = (success, total - success)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-root",
        type=Path,
        default=Path("/workspace/ly/OpenWAM/outputs/consistency/robotwin_clean50"),
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("/workspace/ly/OpenWAM/outputs/consistency/robotwin_clean50/randomized_20261106"),
    )
    args = parser.parse_args()

    task_file = args.run_dir / "randomized.tasks"
    tasks = [line.strip() for line in task_file.read_text().splitlines() if line.strip()]

    baseline = collect(
        args.experiment_root / "baseline/2026-11-04_08-21-35/robotwin_eval_logs",
        "baseline_randomized",
    )
    consistency = collect(
        args.experiment_root / "sg/2026-11-03_08-25-28/robotwin_eval_logs",
        "consistency_randomized",
    )

    print(f"{'task':30s} {'baseline':>18s} {'consistency':>18s}")
    print("-" * 72)
    for task in tasks:
        values = []
        for results in (baseline, consistency):
            if task in results:
                success, failure = results[task]
                values.append(f"{success} success / {failure} fail")
            else:
                values.append("--")
        print(f"{task:30s} {values[0]:>18s} {values[1]:>18s}")

    print("-" * 72)
    for name, results in (("baseline", baseline), ("consistency", consistency)):
        success = sum(pair[0] for pair in results.values())
        failure = sum(pair[1] for pair in results.values())
        total = success + failure
        rate = 100 * success / total if total else 0.0
        print(f"{name:30s} {len(results)}/50 tasks, {success} success / {failure} fail = {rate:.1f}%")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
