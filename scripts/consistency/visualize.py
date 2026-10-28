from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.consistency.evaluate import SUITES, feature_metrics, summarize


def plots(output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks = [json.loads(path.read_text()) for path in sorted(output.glob("task_*.json"))]
    assert tasks and {task["task_index"] for task in tasks} == set(range(len(tasks))), "task files must be contiguous"
    summary = summarize(output)
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    folder = output / "visuals"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    colors = ("#2878b5", "#e58b25", "#369873", "#ad62a8")
    values = {method: np.array([row["metrics"][f"{method}/cosine_mean"] for row in summary["tasks"]])
              for method in ("wam", "idm", "fdm")}
    improvement = values["wam"] - values["idm"]
    indices = [int(np.argmax(improvement)), int(np.argmin(improvement)),
               int(np.argmin(np.abs(improvement - np.median(improvement))))]
    selection = []
    labels = ("largest_improvement" if improvement.max() > 0 else "smallest_regression",
              "largest_regression" if improvement.min() < 0 else "smallest_improvement", "median_change")
    for label, index in zip(labels, indices):
        chunks = tasks[index]["chunks"]
        changes = [np.mean(chunk["metrics"]["wam"]["cosine_mean"]) - np.mean(chunk["metrics"]["idm"]["cosine_mean"])
                   for chunk in chunks]
        center = int(np.argmin(np.abs(np.asarray(changes) - improvement[index])))
        start = max(0, min(center - 1, len(chunks) - 3))
        selection.append(dict(label=label, task_index=tasks[index]["task_index"], task=tasks[index]["task"],
                              improvement=float(improvement[index]), center_chunk=center,
                              chunks=list(range(start, min(start + 3, len(chunks))))))
    (folder / "selection.json").write_text(json.dumps(selection, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), layout="constrained")
    for ax, xkey, ykey, title in zip(axes, ("wam", "wam"), ("idm", "fdm"),
                                    ("A. IDM execution vs WAM execution", "B. Recursive FDM rollout vs WAM execution")):
        x, y = values[xkey], values[ykey]
        limit = max(x.max(), y.max()) * 1.12
        ax.plot([0, limit], [0, limit], "--", color="#999999", linewidth=1, label="Equal error")
        for suite_index, suite in enumerate(SUITES):
            mask = np.array([task["suite"] == suite for task in tasks])
            ax.scatter(x[mask], y[mask], c=colors[suite_index], s=48, alpha=0.85, label=suite)
        ax.set(xlim=(0, limit), ylim=(0, limit), title=title,
               xlabel="WAM predicted-video / executed-video error",
               ylabel="IDM action execution error" if ykey == "idm" else "FDM predicted-feature error")
        ax.set_aspect("equal")
        ax.text(0.04, 0.96, f"Below line = {ykey.upper()} better\n{int((y < x).sum())}/{len(tasks)} tasks below line\n"
                f"Task means: {x.mean():.4f} → {y.mean():.4f}", transform=ax.transAxes, va="top",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.9))
        ax.grid(alpha=0.18)
    for item in selection:
        i = item["task_index"]
        axes[0].annotate(f"T{i:02d}", (values["wam"][i], values["idm"][i]), xytext=(5, -10), textcoords="offset points")
    axes[1].legend(loc="lower right", fontsize=8)
    metadata_path = output / "evaluation_meta.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        title = metadata.get("title")
    else:
        title = "OpenWAM-alpha / LIBERO: 40 tasks × 1 initial state"
    fig.suptitle(f"{title}\nDINOv3 patch cosine distance ↓; each dot = one task; head/wrist equally weighted", fontsize=13)
    fig.savefig(folder / "overview.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    horizons = list(range(4, 33, 4))
    for row, region in enumerate(("head", "wrist")):
        for col, methods in enumerate((("wam", "idm"), ("wam", "fdm"))):
            ax = axes[row, col]
            for method, color in zip(methods, ("#888888", "#2878b5")):
                y = [summary["by_horizon"][str(h)][f"{method}/cosine_{region}"] for h in horizons]
                label = {"wam": "WAM actions vs predicted video", "idm": "IDM actions vs predicted video",
                         "fdm": "FDM (recursive rollout from real initial feature)"}[method]
                ax.plot(horizons, y, marker="o", color=color, label=label)
            ax.set(title=f"{'WAM / IDM execution' if col == 0 else 'WAM / FDM rollout'} — {region} camera",
                   xlabel="Target timestep within WAM chunk", ylabel="Patch cosine distance ↓", xticks=horizons, ylim=(0, None))
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)
    fig.suptitle("Task-balanced mean at matched target timestamps\nFDM starts from real o₀ and recursively rolls out WAM actions", fontsize=13)
    fig.savefig(folder / "horizons.png", dpi=160)
    plt.close(fig)
    return selection


def replay(output, engine, models, encoder, dataset):
    import imageio.v2 as imageio
    import matplotlib
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageDraw, ImageFont
    from openwam.dataloader.utils.libero_conversion import axis_angle_to_rot6d

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    while len(list(output.glob("task_*.json"))) < 40:
        print(f"VISUAL_WAIT completed={len(list(output.glob('task_*.json')))} / 40", flush=True)
        time.sleep(30)
    selection = plots(output)
    folder = output / "visuals"
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    checks = []
    device = next(models["fdm"].parameters()).device

    def encode(images):
        return encoder([Image.fromarray(image) for image in images])

    def panel(predicted, actual, branch, title, scores):
        canvas = Image.new("RGB", (960, 432), "#151a22")
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 4), title, font=font, fill="white")
        for col, (frame, label) in enumerate(zip((predicted, actual, branch),
                ("WAM predicted video", f"WAM execution | d={scores[0]:.3f}", f"IDM execution | d={scores[1]:.3f}"))):
            draw.text((col * 320 + 7, 26), label, font=font, fill="white")
            canvas.paste(Image.fromarray(frame), (col * 320, 48))
        return np.asarray(canvas)

    with torch.inference_mode():
        for item in selection:
            task = json.loads((output / f"task_{item['task_index']:02d}.json").read_text())
            frames, contacts = [], []
            check = dict(task_index=task["task_index"], metric_error=0.0, image_hashes_match=True)
            for chunk_index, chunk in enumerate(task["chunks"]):
                selected = chunk_index in item["chunks"]
                if not selected:
                    continue
                cache = np.load(output / "predictions" / f"task_{task['task_index']:02d}_step_{chunk['start_step']:04d}.npz")
                current = {"image": cache["current"]}
                actual, branch = {"frames": cache["actual"]}, {"frames": cache["idm"]}
                assert hashlib.sha256(current["image"].tobytes()).hexdigest() == chunk["input_hash"]
                if selected:
                    latents = torch.load(output / "predictions" / f"task_{task['task_index']:02d}_step_{chunk['start_step']:04d}.pt",
                                         map_location=device, weights_only=True)
                    generated = engine.architecture.video_backbone.decode_video(latents, tiled=False)
                actions = np.asarray(chunk["wam_actions"], dtype=np.float32)
                assert hashlib.sha256(actual["frames"].tobytes()).hexdigest() == chunk["actual_hash"]
                if selected:
                    n = len(actions) // 4
                    predicted = np.stack([np.asarray(frame) for frame in generated])[1:n + 1]
                    assert hashlib.sha256(predicted.tobytes()).hexdigest() == chunk["predicted_hash"]
                    assert hashlib.sha256(branch["frames"].tobytes()).hexdigest() == chunk["idm_hash"]
                    raw = np.concatenate((actions[:, :3], axis_angle_to_rot6d(actions[:, 3:6]), -actions[:, 6:7]), axis=-1)
                    normalized = torch.from_numpy(dataset._normalize_array(raw)).to(device).reshape(n, 4, 10)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        real_z = encode(np.concatenate((current["image"][None], actual["frames"])))
                        predicted_z = encode(predicted)
                        branch_z = encode(branch["frames"])
                        fdm_steps = []
                        fdm_current = real_z[:1]
                        for action_chunk in normalized.split(1, dim=0):
                            fdm_current = models["fdm"](fdm_current, action_chunk).predicted_features
                            fdm_steps.append(fdm_current)
                        fdm_z = torch.cat(fdm_steps, dim=0)
                    for name, a, b in (("fdm", fdm_z, real_z[1:]),
                                       ("wam", predicted_z, real_z[1:]), ("idm", branch_z, predicted_z)):
                        values = feature_metrics(a, b)
                        error = max(float(np.max(np.abs(np.asarray(values[key]) - chunk["metrics"][name][key]))) for key in values)
                        assert error < 1e-4, (name, error)
                        check["metric_error"] = max(check["metric_error"], error)
                    for j in range(n):
                        title = f"T{task['task_index']:02d} | {item['label']} | chunk {chunk_index} | step {chunk['frame_steps'][j]} | IDM resets each chunk"
                        frame = panel(predicted[j], actual["frames"][j], branch["frames"][j], title,
                                      [chunk["metrics"][name]["cosine_mean"][j] for name in ("wam", "idm")])
                        frames.append(frame)
                        if chunk_index == item["center_chunk"] and j in (1, 3, 7):
                            contacts.append(frame)
                    if chunk_index == item["center_chunk"]:
                        heat = (1 - F.cosine_similarity(fdm_z.float(), real_z[1:].float(), dim=-1)).reshape(n, 16, 16).cpu().numpy()
                        heat[:, 10] = np.nan
                        heat[:, 11:, 8:] = np.nan
                        positions = [j for j in (0, 2, 4, 7) if j < n]
                        fig, axes = plt.subplots(2, len(positions), figsize=(3 * len(positions), 7), squeeze=False, layout="constrained")
                        for col, j in enumerate(positions):
                            image = actual["frames"][j]
                            axes[0, col].imshow(image)
                            axes[1, col].imshow(image)
                            im = axes[1, col].imshow(np.ma.masked_invalid(heat[j]), extent=(-0.5, 319.5, 383.5, -0.5),
                                                    interpolation="nearest", cmap="magma", vmin=0, vmax=0.5, alpha=0.7)
                            axes[0, col].set_title(f"Real target: step {chunk['frame_steps'][j]}")
                            axes[1, col].set_title("FDM patch error overlay")
                            for ax in axes[:, col]:
                                ax.set_xlim(-0.5, 319.5)
                                ax.set_ylim(383.5, -0.5)
                                ax.axis("off")
                        fig.colorbar(im, ax=axes[1].tolist(), shrink=0.8, label="DINO patch cosine distance (clipped at 0.5)")
                        fig.suptitle(f"T{task['task_index']:02d} / {item['label']} — FDM FEATURE errors, not generated RGB\n"
                                     "Each target uses its own real preceding observation + 4 executed actions; padding/boundary excluded", fontsize=11)
                        fig.savefig(folder / f"{item['label']}_fdm.png", dpi=140)
                        plt.close(fig)
            imageio.mimsave(folder / f"{item['label']}.mp4", frames, fps=5, macro_block_size=16, codec="libx264", quality=7)
            Image.fromarray(np.concatenate(contacts, axis=0)).save(folder / f"{item['label']}_frames.jpg", quality=92)
            checks.append(check)
            print(f"VISUAL_DONE {item['label']} task={task['task_index']} checks={check}", flush=True)
    (folder / "replay_checks.json").write_text(json.dumps(checks, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/consistency/rollout_40")
    plots(parser.parse_args().output)
