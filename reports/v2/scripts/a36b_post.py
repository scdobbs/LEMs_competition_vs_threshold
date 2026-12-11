#!/usr/bin/env python3
"""Addendum 36, follow-up a36-2: the tables and the figure for Pelletier's fix with D-infinity areas beside the D8 rows.

Tables (to <run>/post/tables_a36b.md and .json): Table 1's columns for the two D-infinity rows and the two D8 rows; the section 3.5
table for both routers. Figure: fig2_channel_cells_dinf.png, Figure 2 with panel A redrawn from the D-infinity valley cells (the same
400 m window; panels B and C unchanged). usage: a36b_post.py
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

NAMES = {"A4D_c010": "A4 Pelletier (2010), D∞, c = 0.01", "A4D_c005": "A4 Pelletier (2010), D∞, c = 0.005",
         "A4_c010": "A4 Pelletier (2010), D8 (not Pelletier's router), c = 0.01", "A4_c005": "A4 Pelletier (2010), D8 (not Pelletier's router), c = 0.005"}


def main() -> None:
    T = load_json(out_path("post", "tables.json"))
    R = {d: load_json(out_path("fit", f"dx{d}_a4dinf.json")) for d in SPACINGS}
    plain1 = T["rows"]["plain"]["ratio"]["1"]
    rows = {}
    for run in ("A4D_c010", "A4D_c005"):
        q = {d: R[d]["runs"][run] for d in SPACINGS}
        ratio = {d: q[d]["steepness"]["ratio"] for d in SPACINGS}
        var = max(ratio.values()) / min(ratio.values())
        rows[run] = {"ratio": ratio, "max_over_min": var, "log_slope": math.log(ratio[8] / ratio[1]) / math.log(8), "ratio_over_plain_1m": ratio[1] / plain1,
                     "max_abs_m_1m": q[1]["vs_plain"]["max_abs_m"], "relief_1m": q[1]["relief_m"], "gradient_ratio_1m": q[1]["gradient_ratio"],
                     "F2": bool(var < F2_VARIATION and F2_AT_1M[0] <= ratio[1] <= F2_AT_1M[1]), "label": {d: q[d]["label"] for d in SPACINGS},
                     "valley": {d: {"n": q[d]["n_valley_w_gt_d"], "share": q[d]["share_valley_w_gt_d"], "w_q": q[d]["w_valley_quantiles_m"]} for d in SPACINGS},
                     "n_nonpositive": {d: q[d]["steepness"]["n_nonpositive"] for d in SPACINGS}, "on_network": {d: q[d]["steepness"]["on_network"]["ratio"] for d in SPACINGS}}
    for run in ("A4_c010", "A4_c005"):
        r = T["rows"][run]
        rows[run] = {"ratio": {d: r["ratio"][str(d)] for d in SPACINGS}, "max_over_min": r["F2"]["max_over_min"], "log_slope": r["F2"]["log_slope_1_to_8"], "ratio_over_plain_1m": r["vs_plain_1m"]["ratio_over_plain"],
                     "max_abs_m_1m": r["vs_plain_1m"]["max_abs_m"], "relief_1m": r["relief_1m"], "gradient_ratio_1m": r["gradient_ratio_1m"], "F2": r["F2"]["converges"],
                     "label": {d: r["label"][str(d)] for d in SPACINGS}, "valley": {d: {"n": r["valley_w_gt_d"][str(d)]["n"], "share": r["valley_w_gt_d"][str(d)]["share"], "w_q": r["valley_w_gt_d"][str(d)]["w_quantiles"]} for d in SPACINGS},
                     "n_nonpositive": {d: r["n_nonpositive"][str(d)] for d in SPACINGS}, "on_network": {d: r["ratio_on_network"][str(d)] for d in SPACINGS}}
    L = ["| run | δ = 1 m | 2 m | 4 m | 8 m | largest ÷ smallest | at 1 m: ratio ÷ plain AD's | at 1 m: largest elevation difference from plain AD (m) | relief at 1 m (m) | hillslope gradient ÷ lidar at 1 m | cells labeled channel at 1 m | F-2 | verdict |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for run in NAMES:
        r = rows[run]
        L.append(f"| {NAMES[run]} | " + " | ".join(fmt(r["ratio"][d]) for d in SPACINGS) + f" | {fmt(r['max_over_min'])} | {fmt(r['ratio_over_plain_1m'])} | {fmt(r['max_abs_m_1m'])} | {fmt(r['relief_1m'])} | "
                 f"{fmt(r['gradient_ratio_1m'])} | {100 * r['label'][1]['share_labeled']:.2f} % | {'holds' if r['F2'] else 'fails'} | partition |")
    L += ["", "| run | δ (m) | cells labeled valley, share of the study area | share of the split network's cells that are labeled | share of the labeled cells on the split network | valley cells with w > δ (count, share of valley cells) | median valley w (m) |",
          "|---|---|---|---|---|---|---|"]
    for run in NAMES:
        for d in SPACINGS:
            lb, wd = rows[run]["label"][d], rows[run]["valley"][d]
            L.append(f"| {NAMES[run]} | {d} | {100 * lb['share_labeled']:.2f} % ({lb['n_labeled']:,} of {lb['n_poly']:,}) | {lb['share_of_network_labeled']:.2f} | {lb['share_of_labeled_on_network']:.2f} | "
                     f"{wd['n']:,} ({100 * wd['share']:.2f} %) | {wd['w_q'][2]:.3f} |")
    L += ["", "| run | on the split network's cells only: 1 m | 2 m | 4 m | 8 m | cells with S ≤ 0 dropped: 1 m | 2 m | 4 m | 8 m |", "|---|---|---|---|---|---|---|---|---|"]
    for run in NAMES:
        r = rows[run]
        L.append(f"| {NAMES[run]} | " + " | ".join(fmt(r["on_network"][d]) for d in SPACINGS) + " | " + " | ".join(f"{r['n_nonpositive'][d]:,}" for d in SPACINGS) + " |")
    extra = {d: {"f_quantiles": R[d]["f_quantiles"], "dinf_vs_d8": R[d]["dinf_vs_d8_area_on_ks_cells"], "share_of_ks_cells_labeled": R[d]["runs"]["A4D_c010"]["label"]["share_of_ks_cells_labeled"]} for d in SPACINGS}
    with open(out_path("post", "tables_a36b.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(extra)
    # the figure
    from a23_common import hillshade
    from matplotlib.colors import to_rgba
    ps.apply()
    G = load_grid(1)
    z = np.load(out_path("fit", "dx1_labels.npz"))
    zd = np.load(out_path("fit", "dx1_a4dinf_labels.npz"))
    shape = tuple(int(v) for v in z["shape"])

    def bits(arr):
        return np.unpackbits(arr)[: shape[0] * shape[1]].reshape(shape).astype(bool)

    r0, r1, c0, c1 = WINDOW
    hs = hillshade(G["Z"], 1.0)[r0:r1, c0:c1]
    panels = [(bits(zd["valley"]), "Pelletier (2010), D∞: valley cells", "#009E73", rows["A4D_c010"]["label"][1]["share_labeled"]),
              (bits(z["A5_5000"]), "Hergarten (2020): A ≥ 5,000 m²", "0.0", T["rows"]["A5_5000"]["label"]["1"]["share_labeled"]),
              (bits(z["split"]), "Split model: channel network", "#0072B2", T["rows"]["split"]["label"]["1"]["share_labeled"])]
    fig, axes = plt.subplots(1, 3, figsize=(ps.W2, 7.0 * ps.CM))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.86, wspace=0.04)
    win = {}
    for ax, (lab, title, col, share), letter in zip(axes, panels, "ABC", strict=True):
        lab = lab[r0:r1, c0:c1]
        ax.imshow(hs, cmap="gray", vmin=-0.6, vmax=1.15, interpolation="nearest")
        ov = np.zeros(lab.shape + (4,))
        ov[lab] = to_rgba(col, 1.0)
        ax.imshow(ov, interpolation="nearest")
        ax.set_title(f"{title}\n{100 * share:.1f} % of study-area cells ({100 * lab.mean():.1f} % here)", fontsize=ps.PT_LABEL, pad=3, linespacing=1.15)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_linewidth(ps.LW_AXIS)
        ax.text(0.02, 0.98, letter, transform=ax.transAxes, fontsize=ps.PT_PANEL, fontweight="bold", va="top", ha="left", bbox={"fc": "w", "ec": "none", "pad": 1.2})
        win[letter] = float(lab.mean())
    axes[0].plot([20, 120], [382, 382], color="k", lw=1.5, solid_capstyle="butt")
    axes[0].text(70, 376, "100 m", ha="center", va="bottom", fontsize=ps.PT_TICK, bbox={"fc": "w", "ec": "none", "pad": 0.8})
    fig.suptitle("Which cells do the fixes treat as channel?", fontsize=ps.PT_AXIS, x=0.01, ha="left", y=0.985)
    files = ps.save(fig, FIG_DIR, os.path.dirname(out_path("pub", "x")), "fig2_channel_cells_dinf")
    dump(json_ready({"rows": rows, "extra": extra, "window_share": win, "files": files, "dinf": load_json(out_path("dinf", "dinf.json"))}), out_path("post", "tables_a36b.json"))


if __name__ == "__main__":
    main()
