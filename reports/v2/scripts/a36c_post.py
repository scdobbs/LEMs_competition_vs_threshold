#!/usr/bin/env python3
"""Addendum 36, paste a36-3: the tables, the prediction check and the figure of report section 9.

Prediction check (written before the run; not a pass or fail): Hergarten (2020, p. 369) argues Pelletier's fix replaces d by w, so
the channels should be about as steep as plain AD on a grid of spacing w. For each grid: the median w on the measured channel cells
(lidar D8 area >= 1e4 m2 in the study area), plain AD's ratio at d = that w from the log-log line through plain AD's four ratios, and
R4's ratio.
Outputs <run>/post/tables_a36c.md, tables_a36c.json; reports/v2/figures/a36/fig2_channel_cells_a4_smoothed.png. usage: a36c_post.py
"""
from __future__ import annotations

import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a35_pubstyle as ps  # noqa: E402
from a36_common import F2_AT_1M, F2_VARIATION, FIG_DIR, SPACINGS, dump, json_ready, load_grid, load_json, out_path  # noqa: E402
from a36_figs import WINDOW  # noqa: E402
from a36_tables import fmt  # noqa: E402

NAMES = {"R1": "R1: no smoothing, exponent m, c = 0.01 (the a36-2 D∞ row)", "R2": "R2: smoothing, exponent m, c = 0.01", "R3": "R3: no smoothing, exponent p = 2m, c = 0.01",
         "R4": "R4 (primary): smoothing, exponent p = 2m, c = 0.01", "R4_c005": "R4 at c = 0.005"}


def main() -> None:
    T = load_json(out_path("post", "tables.json"))
    S = {d: load_json(out_path("fit", f"dx{d}_a4s.json")) for d in SPACINGS}
    B = {d: load_json(out_path("fit", f"dx{d}_a4dinf.json")) for d in SPACINGS}
    plain = {d: T["rows"]["plain"]["ratio"][str(d)] for d in SPACINGS}
    sl, ic = np.polyfit(np.log(SPACINGS), np.log([plain[d] for d in SPACINGS]), 1)
    rows = {}
    for run in NAMES:
        q = {d: (B[d]["runs"]["A4D_c010"] if run == "R1" else S[d]["runs"][run]) for d in SPACINGS}
        ratio = {d: q[d]["steepness"]["ratio"] for d in SPACINGS}
        var = max(ratio.values()) / min(ratio.values())
        rows[run] = {"ratio": ratio, "max_over_min": var, "varies_lt_20pct": bool(var < F2_VARIATION), "log_slope": math.log(ratio[8] / ratio[1]) / math.log(8), "ratio_over_plain_1m": ratio[1] / plain[1],
                     "max_abs_m_1m": q[1]["vs_plain"]["max_abs_m"], "relief_1m": q[1]["relief_m"], "gradient_ratio_1m": q[1]["gradient_ratio"],
                     "F2": bool(var < F2_VARIATION and F2_AT_1M[0] <= ratio[1] <= F2_AT_1M[1]), "label": {d: q[d]["label"] for d in SPACINGS},
                     "valley": {d: {"n": q[d]["n_valley_w_gt_d"], "share": q[d]["share_valley_w_gt_d"], "w_median": q[d]["w_valley_quantiles_m"][2]} for d in SPACINGS},
                     "n_nonpositive": {d: q[d]["steepness"]["n_nonpositive"] for d in SPACINGS}, "on_network": {d: q[d]["steepness"]["on_network"]["ratio"] for d in SPACINGS},
                     "w_on_ks_cells": {d: q[d].get("w_on_ks_cells") for d in SPACINGS}}
    L = ["| run | δ = 1 m | 2 m | 4 m | 8 m | largest ÷ smallest | at 1 m: ratio ÷ plain AD's | at 1 m: largest elevation difference from plain AD (m) | relief at 1 m (m) | hillslope gradient ÷ lidar at 1 m | cells labeled channel at 1 m | F-2 | verdict |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for run in NAMES:
        r = rows[run]
        L.append(f"| {NAMES[run]} | " + " | ".join(fmt(r["ratio"][d]) for d in SPACINGS) + f" | {fmt(r['max_over_min'])} | {fmt(r['ratio_over_plain_1m'])} | {fmt(r['max_abs_m_1m'])} | {fmt(r['relief_1m'])} | "
                 f"{fmt(r['gradient_ratio_1m'])} | {100 * r['label'][1]['share_labeled']:.2f} % | {'holds' if r['F2'] else 'fails'} | partition |")
    L.append("| For reference: plain AD | " + " | ".join(fmt(plain[d]) for d in SPACINGS) + f" | {fmt(max(plain.values()) / min(plain.values()))} | 1.00 | 0 | {fmt(T['rows']['plain']['relief_1m'])} | {fmt(T['rows']['plain']['gradient_ratio_1m'])} | | fails | diverges |")
    L += ["", "| run | δ (m) | cells labeled valley, share of the study area | share of the split network's cells that are labeled | share of the labeled cells on the split network | valley cells with w > δ (count, share of valley cells) | median valley w (m) |",
          "|---|---|---|---|---|---|---|"]
    for run in NAMES:
        for d in SPACINGS:
            lb, wd = rows[run]["label"][d], rows[run]["valley"][d]
            L.append(f"| {NAMES[run]} | {d} | {100 * lb['share_labeled']:.2f} % ({lb['n_labeled']:,} of {lb['n_poly']:,}) | {lb['share_of_network_labeled']:.2f} | {lb['share_of_labeled_on_network']:.2f} | "
                     f"{wd['n']:,} ({100 * wd['share']:.2f} %) | {wd['w_median']:.3f} |")
    # the prediction check
    pred = {}
    L += ["", "| run | δ (m) | measured channel cells labeled valley | median w on the measured channel cells (m) | plain AD's ratio at δ = that w | median w, valley-labeled channel cells only (m) | plain AD's ratio at δ = that w | the run's ratio |",
          "|---|---|---|---|---|---|---|---|"]
    for run in ("R4", "R4_c005", "R2"):
        pred[run] = {}
        for d in SPACINGS:
            wk = rows[run]["w_on_ks_cells"][d]
            pa = float(np.exp(ic + sl * math.log(wk["median_all"])))
            pv = float(np.exp(ic + sl * math.log(wk["median_valley_only"]))) if wk["median_valley_only"] else None
            pred[run][d] = {"w_median_all": wk["median_all"], "plain_at_w_all": pa, "w_median_valley": wk["median_valley_only"], "plain_at_w_valley": pv, "ratio": rows[run]["ratio"][d],
                            "share_labeled": wk["share_labeled_valley"]}
            L.append(f"| {NAMES[run]} | {d} | {100 * wk['share_labeled_valley']:.0f} % | {wk['median_all']:.2f} | {fmt(pa)} | {wk['median_valley_only']:.2f} | {fmt(pv)} | {fmt(rows[run]['ratio'][d])} |")
    L += ["", "| run | on the split network's cells only: 1 m | 2 m | 4 m | 8 m | cells with S ≤ 0 dropped: 1 m | 2 m | 4 m | 8 m |", "|---|---|---|---|---|---|---|---|---|"]
    for run in NAMES:
        r = rows[run]
        L.append(f"| {NAMES[run]} | " + " | ".join(fmt(r["on_network"][d]) for d in SPACINGS) + " | " + " | ".join(f"{r['n_nonpositive'][d]:,}" for d in SPACINGS) + " |")
    with open(out_path("post", "tables_a36c.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    extra = {d: {"f_quantiles": S[d]["f_quantiles"], "dinf_vs_d8": S[d]["dinf_vs_d8_area_on_ks_cells"]} for d in SPACINGS}
    print("plain AD fit: ratio =", math.exp(ic), "x d^", sl)
    print(extra)
    print(load_json(out_path("dinf", "smooth.json")))
    # the figure: R1 beside R4, the same 400 m window
    from a23_common import hillshade
    from matplotlib.colors import to_rgba
    ps.apply()
    G = load_grid(1)
    z = np.load(out_path("fit", "dx1_a4s_labels.npz"))
    shape = tuple(int(v) for v in z["shape"])
    r0, r1, c0, c1 = WINDOW
    hs = hillshade(G["Z"], 1.0)[r0:r1, c0:c1]
    fig, axes = plt.subplots(1, 2, figsize=(ps.W2 * 0.68, 7.0 * ps.CM))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.86, wspace=0.04)
    win = {}
    for ax, key, run, title, letter in zip(axes, ("unsmoothed", "smoothed"), ("R1", "R4"), ("Pelletier (2010), D∞, lidar as it is", "Pelletier (2010), D∞, lidar smoothed first"), "AB", strict=True):
        lab = np.unpackbits(z[key])[: shape[0] * shape[1]].reshape(shape).astype(bool)[r0:r1, c0:c1]
        ax.imshow(hs, cmap="gray", vmin=-0.6, vmax=1.15, interpolation="nearest")
        ov = np.zeros(lab.shape + (4,))
        ov[lab] = to_rgba("#009E73", 1.0)
        ax.imshow(ov, interpolation="nearest")
        share = rows[run]["label"][1]["share_labeled"]
        ax.set_title(f"{title}\nvalley cells: {100 * share:.1f} % of study-area cells ({100 * lab.mean():.1f} % here)", fontsize=ps.PT_LABEL, pad=3, linespacing=1.15)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_linewidth(ps.LW_AXIS)
        ax.text(0.02, 0.98, letter, transform=ax.transAxes, fontsize=ps.PT_PANEL, fontweight="bold", va="top", ha="left", bbox={"fc": "w", "ec": "none", "pad": 1.2})
        win[run] = float(lab.mean())
    axes[0].plot([20, 120], [382, 382], color="k", lw=1.5, solid_capstyle="butt")
    axes[0].text(70, 376, "100 m", ha="center", va="bottom", fontsize=ps.PT_TICK, bbox={"fc": "w", "ec": "none", "pad": 0.8})
    fig.suptitle("Which cells does Pelletier's valley test label once the lidar is smoothed?", fontsize=ps.PT_AXIS, x=0.01, ha="left", y=0.985)
    files = ps.save(fig, FIG_DIR, os.path.dirname(out_path("pub", "x")), "fig2_channel_cells_a4_smoothed")
    dump(json_ready({"rows": rows, "prediction": pred, "plain_fit": {"slope": float(sl), "coefficient": float(math.exp(ic))}, "extra": extra, "window_share": win, "files": files}), out_path("post", "tables_a36c.json"))


if __name__ == "__main__":
    main()
