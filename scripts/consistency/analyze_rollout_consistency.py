#!/usr/bin/env python3
"""Aggregate rollout GeoLAM losses against RoboTwin success labels."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np


def _corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return {"pearson_r": None, "pearson_p": None, "spearman_r": None, "spearman_p": None}
    from scipy.stats import pearsonr, spearmanr
    p = pearsonr(x, y); s = spearmanr(x, y)
    return {"pearson_r": float(p.statistic), "pearson_p": float(p.pvalue),
            "spearman_r": float(s.statistic), "spearman_p": float(s.pvalue)}


def _auc_lower_is_better(loss, success):
    from scipy.stats import rankdata
    loss, success = np.asarray(loss, float), np.asarray(success, int)
    pos, neg = success == 1, success == 0
    if not pos.any() or not neg.any(): return None
    # AUC of -loss: probability that a random success has lower loss than a failure.
    ranks = rankdata(loss, method="average")
    u = ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2
    return float(1.0 - u / (pos.sum() * neg.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics-root", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for path in sorted(args.metrics_root.glob("**/episodes.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            row = json.loads(line)
            row["metrics_file"] = str(path)
            for name in ("idm_raw", "fdm_raw", "total_raw"):
                summary = row.get(name) or {}
                row[name + "_mean"] = summary.get("mean")
                row[name + "_median"] = summary.get("median")
            records.append(row)
    records.sort(key=lambda r: (r.get("task", ""), int(r.get("episode", 0)), int(r.get("seed", 0))))
    if not records:
        raise SystemExit(f"no episode metrics found under {args.metrics_root}")
    usable = [r for r in records if all(r.get(k) is not None for k in ("idm_raw_mean", "fdm_raw_mean", "total_raw_mean"))]
    for r in usable:
        r["success_int"] = int(bool(r["success"]))
    fields = ["task", "episode", "seed", "success", "success_int", "chunk_count",
              "idm_raw_mean", "fdm_raw_mean", "total_raw_mean", "idm_raw_median", "fdm_raw_median", "total_raw_median", "metrics_file"]
    with (args.output_dir / "episode_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows({k: r.get(k) for k in fields} for r in records)

    success = np.asarray([r["success_int"] for r in usable], int)
    stats = {"n_records": len(records), "n_usable": len(usable), "successes": int(success.sum()),
             "failures": int(len(success) - success.sum()), "success_rate": float(success.mean()), "metrics": {}}
    for name in ("idm_raw_mean", "fdm_raw_mean", "total_raw_mean"):
        loss = np.asarray([r[name] for r in usable], float)
        # Negative correlation is the expected direction when low loss predicts success.
        stats["metrics"][name] = {**_corr(loss, success), "auc_low_loss": _auc_lower_is_better(loss, success),
                                   "overall_mean": float(loss.mean()),
                                   "success_mean": float(loss[success == 1].mean()) if (success == 1).any() else None,
                                   "failure_mean": float(loss[success == 0].mean()) if (success == 0).any() else None}
        stats["metrics"][name]["quantile_bins"] = []
        edges = np.quantile(loss, [0, .25, .5, .75, 1])
        for i in range(4):
            mask = (loss >= edges[i]) & ((loss <= edges[i + 1]) if i == 3 else (loss < edges[i + 1]))
            stats["metrics"][name]["quantile_bins"].append({"bin": i + 1, "n": int(mask.sum()), "loss_lo": float(edges[i]), "loss_hi": float(edges[i + 1]), "success_rate": float(success[mask].mean()) if mask.any() else None})

    # Task-centered correlation removes the large task-difficulty confounder.
    for name in ("idm_raw_mean", "fdm_raw_mean", "total_raw_mean"):
        x, y = [], []
        for task in sorted({r["task"] for r in usable}):
            subset = [r for r in usable if r["task"] == task]
            if len(subset) < 2: continue
            lx = np.asarray([r[name] for r in subset], float); sy = np.asarray([r["success_int"] for r in subset], float)
            x.extend(lx - lx.mean()); y.extend(sy - sy.mean())
        stats["metrics"][name]["within_task"] = _corr(x, y) if len(x) >= 2 else {}

    # A scale-free secondary score: average the two component percentile scores
    # (higher means lower loss).  This avoids letting FDM's numerically larger
    # MSE dominate the raw IDM+FDM sum.
    from scipy.stats import rankdata
    idm = np.asarray([r["idm_raw_mean"] for r in usable], float)
    fdm = np.asarray([r["fdm_raw_mean"] for r in usable], float)
    denom = max(1, len(usable) - 1)
    balanced = ((len(usable) - rankdata(idm)) + (len(usable) - rankdata(fdm))) / (2 * denom)
    balanced_corr = _corr(balanced, success)
    stats["metrics"]["balanced_rank_score"] = {
        **balanced_corr,
        "higher_is_better": True,
        "overall_mean": float(balanced.mean()),
        "success_mean": float(balanced[success == 1].mean()) if (success == 1).any() else None,
        "failure_mean": float(balanced[success == 0].mean()) if (success == 0).any() else None,
    }

    tasks = []
    for task in sorted({r["task"] for r in usable}):
        subset = [r for r in usable if r["task"] == task]
        tasks.append({"task": task, "n": len(subset), "success_rate": float(np.mean([r["success_int"] for r in subset])),
                      "idm_raw_mean": float(np.mean([r["idm_raw_mean"] for r in subset])),
                      "fdm_raw_mean": float(np.mean([r["fdm_raw_mean"] for r in subset])),
                      "total_raw_mean": float(np.mean([r["total_raw_mean"] for r in subset]))})
    stats["tasks"] = tasks
    (args.output_dir / "statistics.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (args.output_dir / "task_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tasks[0]) if tasks else ["task"]); w.writeheader(); w.writerows(tasks)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(19, 10), constrained_layout=True)
    labels = ["failure", "success"]
    for ax, name, title in zip(axes[0], ("total_raw_mean", "idm_raw_mean", "fdm_raw_mean"), ("Total GeoLAM loss", "IDM raw MSE", "FDM raw MSE")):
        data = [[r[name] for r in usable if r["success_int"] == s] for s in (0, 1)]
        try:
            ax.boxplot(data, tick_labels=labels, showmeans=True)
        except TypeError:  # Matplotlib < 3.9
            ax.boxplot(data, labels=labels, showmeans=True)
        ax.set_title(title); ax.set_ylabel("loss"); ax.grid(alpha=.25, axis="y")
    loss = np.asarray([r["total_raw_mean"] for r in usable], float)
    rng = np.random.default_rng(0)
    axes[1, 0].scatter(loss, success + rng.uniform(-.035, .035, len(success)), alpha=.35, s=16)
    q = np.quantile(loss, np.linspace(0, 1, 11)); centers=[]; rates=[]
    for lo, hi in zip(q[:-1], q[1:]):
        mask = (loss >= lo) & (loss <= hi if hi == q[-1] else loss < hi)
        if mask.any(): centers.append(float(loss[mask].mean())); rates.append(float(success[mask].mean()))
    axes[1, 0].plot(centers, rates, "o-", color="black", label="decile success rate"); axes[1, 0].set_xlabel("total loss (lower is better)"); axes[1, 0].set_ylabel("success rate"); axes[1, 0].set_ylim(-.05, 1.05); axes[1, 0].grid(alpha=.25); axes[1, 0].legend()
    # Scale-free balanced component score (higher means lower IDM/FDM rank).
    from scipy.stats import rankdata
    balanced = ((len(loss) - rankdata(np.asarray([r["idm_raw_mean"] for r in usable]))) +
                (len(loss) - rankdata(np.asarray([r["fdm_raw_mean"] for r in usable])))) / (2 * max(1, len(loss) - 1))
    axes[1, 1].scatter(balanced, success + rng.uniform(-.035, .035, len(success)), alpha=.35, s=16)
    axes[1, 1].set_xlabel("balanced rank score (higher is better)"); axes[1, 1].set_ylabel("success"); axes[1, 1].set_yticks([0, 1]); axes[1, 1].grid(alpha=.25)
    if tasks:
        tx = [r["total_raw_mean"] for r in tasks]; ty = [r["success_rate"] for r in tasks]
        axes[1, 2].scatter(tx, ty, s=24, alpha=.75); axes[1, 2].set_xlabel("task mean total loss"); axes[1, 2].set_ylabel("task success rate"); axes[1, 2].set_ylim(-.05, 1.05); axes[1, 2].grid(alpha=.25)
    axes[1, 2].set_title("Task-level relationship")
    fig.suptitle(f"FM-only rollout consistency vs success (n={len(usable)})")
    fig.savefig(args.output_dir / "rollout_consistency_correlation.png", dpi=180)
    print(json.dumps({"n": len(usable), "success_rate": stats["success_rate"], "total": stats["metrics"]["total_raw_mean"]}, indent=2))

if __name__ == "__main__": main()
