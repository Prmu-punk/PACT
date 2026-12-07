import glob, json, os
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path("/workspace/ly/OpenWAM/ccfa-workfiles/analysis/diagnostic_clean2rand_vs_rand50")
EEF20_IDX = list(range(0, 10)) + list(range(34, 44))

def load_buf_stats(dirs, name, max_files=None):
    files = []
    for d in dirs:
        files.extend(sorted(glob.glob(os.path.join(d, "*.pt"))))
    if max_files:
        files = files[:max_files]
    comb, fdm, idm, pend = [], [], [], []
    sva, sav, shh, pa, wv, wa = [], [], [], [], [], []
    act_motion = []
    for f in files:
        g = torch.load(f, map_location="cpu", weights_only=False)
        if "comb_lift" in g: comb.append(g["comb_lift"].float().numpy())
        if "fdm_lift" in g: fdm.append(g["fdm_lift"].float().numpy())
        if "idm_lift" in g: idm.append(g["idm_lift"].float().numpy())
        if "p_end" in g: pend.append(g["p_end"].float().numpy())
        if "cf_s_va" in g: sva.append(g["cf_s_va"].float().numpy())
        if "cf_s_av" in g: sav.append(g["cf_s_av"].float().numpy())
        if "cf_s_hh" in g: shh.append(g["cf_s_hh"].float().numpy())
        if "route_target_a_wins" in g: pa.append(g["route_target_a_wins"].float().numpy())
        if "w_video" in g: wv.append(g["w_video"].float().numpy())
        if "w_action" in g: wa.append(g["w_action"].float().numpy())
        if "action_latents" in g:
            a = g["action_latents"].float()[:, :32, EEF20_IDX].numpy()  # (K, 32, 20)
            # displacement from step 0
            disp = np.linalg.norm(a - a[:, 0:1, :], axis=-1).mean(axis=-1)  # (K,)
            act_motion.append(disp)
    res = {"name": name, "n_groups": len(files)}
    for k, arr in [("comb", comb), ("fdm", fdm), ("idm", idm), ("pend", pend),
                   ("sva", sva), ("sav", sav), ("shh", shh), ("pa", pa),
                   ("wv", wv), ("wa", wa), ("act_motion", act_motion)]:
        if arr:
            res[k] = np.stack(arr, axis=0)  # (N, K)
    return res

r50 = load_buf_stats([
    "/tmp/wam_rl_offline_runs/asym_loss_gate_buf01_norbm_mix16/buf_0",
    "/tmp/wam_rl_offline_runs/asym_loss_gate_buf01_norbm_mix16/buf_1",
], "randomized50 (127/160)")

c2r = load_buf_stats([
    "/tmp/wam_rl_offline_runs/rounds_clean2random_mix16_global_std_4gpu_2026-11-28_20-38-47/r1_step0",
    "/tmp/wam_rl_offline_runs/rounds_clean2random_mix16_global_std_4gpu_2026-11-28_20-38-47/r1_step1",
], "clean2random (42/160)")

summary = {}
for tag, d in [("rand50", r50), ("clean2rand", c2r)]:
    s = {"n_groups": d["n_groups"]}
    for k in ["comb", "fdm", "idm", "pend", "sva", "sav", "shh", "pa", "wv", "act_motion"]:
        if k in d:
            x = d[k].ravel()
            s[k] = {
                "mean": round(float(x.mean()), 4),
                "std": round(float(x.std()), 4),
                "q05": round(float(np.quantile(x, 0.05)), 4),
                "q25": round(float(np.quantile(x, 0.25)), 4),
                "q50": round(float(np.quantile(x, 0.50)), 4),
                "q75": round(float(np.quantile(x, 0.75)), 4),
                "q95": round(float(np.quantile(x, 0.95)), 4),
                "frac_neg": round(float((x < 0).mean()), 4),
            }
    if "comb" in d:
        c = d["comb"]
        s["comb_group_std_mean"] = round(float(c.std(axis=1).mean()), 4)
        s["comb_all_neg_groups_frac"] = round(float((c.max(axis=1) < 0).mean()), 4)
        s["comb_max_lt_005_groups_frac"] = round(float((c.max(axis=1) < 0.05).mean()), 4)
        if "act_motion" in d:
            s["corr_comb_motion"] = round(float(np.corrcoef(c.ravel(), d["act_motion"].ravel())[0, 1]), 4)
        if "pend" in d:
            s["corr_comb_pend"] = round(float(np.corrcoef(c.ravel(), d["pend"].ravel())[0, 1]), 4)
            # within-group corr
            wg = [np.corrcoef(c[i], d["pend"][i])[0, 1] for i in range(len(c)) if c[i].std()>1e-6 and d["pend"][i].std()>1e-6]
            s["within_group_corr_comb_pend"] = round(float(np.nanmean(wg)), 4)
            # top-1 by comb_lift: what is its p_end?
            top_c = np.argmax(c, axis=1)
            s["top1_comb_mean_pend"] = round(float(d["pend"][np.arange(len(c)), top_c].mean()), 4)
            s["mean_pend"] = round(float(d["pend"].mean()), 4)
            s["top1_comb_pend_gain"] = round(s["top1_comb_mean_pend"] - s["mean_pend"], 4)
    if "shh" in d and "sva" in d and "sav" in d:
        shh, sva, sav, wv, pa = d["shh"], d["sva"], d["sav"], d["wv"], d["pa"]
        # Consistent-but-wrong: high w_cons (>0.7), but BOTH sva and sav below median
        med_va, med_av = np.median(sva), np.median(sav)
        hi_w = wv > 0.7
        both_low = (sva < med_va) & (sav < med_av)
        s["frac_high_wcons"] = round(float(hi_w.mean()), 4)
        s["frac_consistent_but_wrong_among_high_w"] = round(float((hi_w & both_low).sum() / max(1, hi_w.sum())), 4)
        s["corr_shh_sva"] = round(float(np.corrcoef(shh.ravel(), sva.ravel())[0, 1]), 4)
        s["corr_shh_sav"] = round(float(np.corrcoef(shh.ravel(), sav.ravel())[0, 1]), 4)
        s["corr_sva_sav"] = round(float(np.corrcoef(sva.ravel(), sav.ravel())[0, 1]), 4)
        # Check group-centered correlations
        shh_c = (shh - shh.mean(1, keepdims=True)).ravel()
        sva_c = (sva - sva.mean(1, keepdims=True)).ravel()
        sav_c = (sav - sav.mean(1, keepdims=True)).ravel()
        s["within_corr_shh_sva"] = round(float(np.corrcoef(shh_c, sva_c)[0, 1]), 4)
        s["within_corr_shh_sav"] = round(float(np.corrcoef(shh_c, sav_c)[0, 1]), 4)
        # Among high w_cons (>0.7), what is mean p_a and std(p_a)?
        s["high_w_pa_std"] = round(float(pa[hi_w].std()), 4)
        s["low_w_pa_std"] = round(float(pa[wv < 0.3].std()), 4)
    summary[tag] = s

(OUT_DIR / "diagnostic_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))

# Plot 2x3 diagnostic figure
fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=130)

# 1. comb_lift distribution: rand50 vs clean2random
ax = axes[0, 0]
ax.hist(r50["comb"].ravel(), bins=80, range=(-0.2, 0.5), density=True, alpha=0.55, label=f"rand50 (mean={r50['comb'].mean():.3f})")
ax.hist(c2r["comb"].ravel(), bins=80, range=(-0.2, 0.5), density=True, alpha=0.55, label=f"clean2rand (mean={c2r['comb'].mean():.3f})")
ax.axvline(0, color="k", ls="--", lw=1)
ax.set_title("1. comb_lift (w_comb raw) Distribution")
ax.set_xlabel("comb_lift")
ax.legend(fontsize=8)

# 2. p_end distribution: rand50 vs clean2random
ax = axes[0, 1]
ax.hist(r50["pend"].ravel(), bins=60, range=(0, 1), density=True, alpha=0.55, label=f"rand50 (mean={r50['pend'].mean():.3f})")
ax.hist(c2r["pend"].ravel(), bins=60, range=(0, 1), density=True, alpha=0.55, label=f"clean2rand (mean={c2r['pend'].mean():.3f})")
ax.set_title("2. Robometer p_end Distribution")
ax.set_xlabel("p_end")
ax.legend(fontsize=8)

# 3. w_cons (normalized) distribution on rand50 + simulated group-norm on clean2random
ax = axes[0, 2]
c2r_c = c2r["comb"] - c2r["comb"].mean(1, keepdims=True)
c2r_w = np.clip(0.5 + 0.5 * c2r_c / (2.0 * c2r_c.std()), 0, 1)
ax.hist(r50["wv"].ravel(), bins=50, range=(0, 1), density=True, alpha=0.55, label="rand50 w_cons")
ax.hist(c2r_w.ravel(), bins=50, range=(0, 1), density=True, alpha=0.55, label="clean2rand w_cons (group-norm)")
ax.axvline(0.5, color="k", ls="--", lw=1)
ax.set_title("3. Group-Normalized w_cons (Notice Identical Shape!)")
ax.set_xlabel("w_cons")
ax.legend(fontsize=8)

# 4. p_a distribution on rand50 (total vs |p_a - 0.5|)
ax = axes[1, 0]
ax.hist(r50["pa"].ravel(), bins=60, range=(0, 1), density=True, alpha=0.7, color="tab:green", label="p_a = sigmoid((S_av-S_va)/sigma)")
ax.axvline(0.5, color="k", ls="--", lw=1)
ax.set_title("4. Advantage p_a Distribution (rand50)")
ax.set_xlabel("p_a (0=Video better, 1=Action better)")
ax.legend(fontsize=8)

# 5. S_va vs S_av vs S_hh distributions on rand50
ax = axes[1, 1]
ax.hist(r50["sva"].ravel(), bins=70, range=(-0.15, 0.45), density=True, alpha=0.45, label=f"S(v^,a*) mean={r50['sva'].mean():.3f}")
ax.hist(r50["sav"].ravel(), bins=70, range=(-0.15, 0.45), density=True, alpha=0.45, label=f"S(v*,a^) mean={r50['sav'].mean():.3f}")
ax.hist(r50["shh"].ravel(), bins=70, range=(-0.15, 0.45), density=True, alpha=0.45, label=f"S(v^,a^) mean={r50['shh'].mean():.3f}")
ax.set_title("5. 2x2 Counterfactual Scores (rand50)")
ax.set_xlabel("Teacher comb_lift")
ax.legend(fontsize=8)

# 6. Action motion vs comb_lift (binned curve) on rand50 vs clean2rand
ax = axes[1, 2]
for lbl, d, col in [("rand50", r50, "tab:blue"), ("clean2rand", c2r, "tab:orange")]:
    m = d["act_motion"].ravel()
    c = d["comb"].ravel()
    qs = np.quantile(m, np.linspace(0, 1, 16))
    xs, ys = [], []
    for i in range(len(qs)-1):
        mask = (m >= qs[i]) & (m <= qs[i+1])
        if mask.sum() > 10:
            xs.append(m[mask].mean()); ys.append(c[mask].mean())
    ax.plot(xs, ys, marker="o", label=lbl, color=col)
ax.set_title("6. Action Motion Magnitude vs comb_lift")
ax.set_xlabel("Mean EEF20 displacement from t=0")
ax.set_ylabel("Mean comb_lift")
ax.legend(fontsize=8)

plt.tight_layout()
out_png = OUT_DIR / "fig_diagnostic_curves.png"
plt.savefig(out_png)
print("Saved figure:", out_png)
