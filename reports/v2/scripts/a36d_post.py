#!/usr/bin/env python3
"""Addendum 36, paste a36-4: the tables, the Hergarten check, the prediction checks and the figure of report section 10.

Hergarten check (not a pass or fail): on the valley-labeled measured channel cells, the median w, S1's ratio at d = that w from the
log-log line through S1's four ratios (flagged where w < 1 m, an extrapolation), and S2's ratio.
Outputs <run>/post/tables_a36d.md, tables_a36d.json; reports/v2/figures/a36/fig2_channel_cells_a4_final.png. usage: a36d_post.py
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

NAMES = {"S0": "S0: the smoothed lidar itself (no solve)", "S1": "S1: plain AD on the smoothed routing", "S2": "S2 (primary): Pelletier, D∞, p = 2m, c = 0.01",
         "S3": "S3: as S2, D8 area in the incision coefficient", "S2_c005": "S2 at c = 0.005"}


def fit_line(r: dict) -> tuple[float, float]:
    sl, ic = np.polyfit(np.log(SPACINGS), np.log([r[d] for d in SPACINGS]), 1)
    return float(sl), float(ic)


def main() -> None:
    T = load_json(out_path("post", "tables.json"))
    S = {d: load_json(out_path("fit", f"dx{d}_a4f.json")) for d in SPACINGS}
    plain = {d: T["rows"]["plain"]["ratio"][str(d)] for d in SPACINGS}
    rows = {}
    for run in NAMES:
        q = {d: S[d]["runs"][run] for d in SPACINGS}
        ratio = {d: q[d]["steepness"]["ratio"] for d in SPACINGS}
        var = max(ratio.values()) / min(ratio.values())
        rows[run] = {"ratio": ratio, "max_over_min": var, "varies_lt_20pct": bool(var < F2_VARIATION), "log_slope": fit_line(ratio)[0],
                     "ratio_over_S1_1m": ratio[1] / S[1]["runs"]["S1"]["steepness"]["ratio"], "max_abs_m_1m": q[1].get("vs_S1", {}).get("max_abs_m"), "relief_1m": q[1]["relief_m"],
                     "gradient_ratio_1m": q[1]["gradient_ratio"], "F2": bool(var < F2_VARIATION and F2_AT_1M[0] <= ratio[1] <= F2_AT_1M[1]),
                     "n_nonpositive": {d: q[d]["steepness"]["n_nonpositive"] for d in SPACINGS}, "n_cells": {d: q[d]["steepness"]["n_cells"] for d in SPACINGS},
                     "ratio_median": {d: q[d]["steepness"]["ratio_median"] for d in SPACINGS}, "on_network": {d: q[d]["steepness"]["on_network"]["ratio"] for d in SPACINGS},
                     "on_valley": {d: q[d]["on_valley_ks_cells"]["ratio"] for d in SPACINGS}, "off_valley": {d: q[d]["off_valley_ks_cells"]["ratio"] for d in SPACINGS},
                     "n_on_valley": {d: q[d]["on_valley_ks_cells"]["n_cells"] for d in SPACINGS},
                     "w": {d: q[d].get("w_on_valley_ks_cells") for d in SPACINGS}, "wide": {d: (q[d].get("n_valley_w_gt_d"), q[d].get("share_valley_w_gt_d")) for d in SPACINGS},
                     "solve": {d: q[d].get("solve") for d in SPACINGS}}
    L = ["| row | δ = 1 m | 2 m | 4 m | 8 m | largest ÷ smallest | at 1 m: ratio ÷ S1's | at 1 m: largest elevation difference from S1 (m) | relief at 1 m (m) | hillslope gradient ÷ lidar at 1 m | F-2 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for run in NAMES:
        r = rows[run]
        L.append(f"| {NAMES[run]} | " + " | ".join(fmt(r["ratio"][d]) for d in SPACINGS) + f" | {fmt(r['max_over_min'])} | {fmt(r['ratio_over_S1_1m'])} | {fmt(r['max_abs_m_1m']) if r['max_abs_m_1m'] is not None else ''} | "
                 f"{fmt(r['relief_1m'])} | {fmt(r['gradient_ratio_1m'])} | {'holds' if r['F2'] else 'fails'} |")
    L.append("| For reference: plain AD on the lidar's routing (section 3.1) | " + " | ".join(fmt(plain[d]) for d in SPACINGS) + f" | {fmt(max(plain.values()) / min(plain.values()))} | | | "
             f"{fmt(T['rows']['plain']['relief_1m'])} | {fmt(T['rows']['plain']['gradient_ratio_1m'])} | fails |")
    # the checks
    L += ["", "| row | median form of the ratio: 1 m | 2 m | 4 m | 8 m | on the split network's cells only: 1 m | 2 m | 4 m | 8 m | cells with S ≤ 0 dropped: 1 m | 2 m | 4 m | 8 m |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for run in NAMES:
        r = rows[run]
        L.append(f"| {NAMES[run]} | " + " | ".join(fmt(r["ratio_median"][d]) for d in SPACINGS) + " | " + " | ".join(fmt(r["on_network"][d]) for d in SPACINGS) + " | "
                 + " | ".join(f"{r['n_nonpositive'][d]:,}" for d in SPACINGS) + " |")
    L += ["", "| δ (m) | measured channel cells (smoothed D8 area ≥ 1e4 m²) | the lidar routing's count | share that are also lidar-routing channel cells | share on the split network | cells raised by the fill by more than 1 cm | largest fill (m) | "
          "area reaching the held cells ÷ domain area | D∞ ÷ D8 area on the measured channel cells: median | 5th percentile | 95th percentile |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in SPACINGS:
        s, c, a = S[d], S[d]["routing_check"], S[d]["dinf_over_d8_area_on_ks_cells"]
        L.append(f"| {d} | {s['n_ks_cells']:,} | {s['n_ks_cells_lidar_routing']:,} | {s['share_of_ks_cells_also_lidar_ks_cells']:.3f} | {s['share_of_ks_cells_on_network']:.3f} | {c['n_filled_gt_1cm']:,} | {c['fill_max_m']:.2f} | "
                 f"{1 + c['area_budget_rel']:.6f} | {a['median']:.3f} | {a['p05']:.4f} | {a['p95']:.2f} |")
    # the overlap
    L += ["", "| δ (m) | cells labeled valley, share of the study area | (a) labeled cells on a net_C cell | (a) within the tolerance | (b) net_C cells that are labeled | (b) within the tolerance | tolerance (m) | "
          "all study-area cells within the tolerance of net_C | labeled cells within 3 m of a road | all study-area cells within 3 m of a road | measured channel cells that are labeled | labeled cells within the tolerance of a measured channel cell |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in SPACINGS:
        lb = S[d]["label"]
        L.append(f"| {d} | {100 * lb['share_labeled']:.2f} % ({lb['n_labeled']:,} of {lb['n_poly']:,}) | {lb['share_of_labeled_on_network']:.3f} | {lb['share_of_labeled_within_tol_of_network']:.3f} | {lb['share_of_network_labeled']:.3f} | "
                 f"{lb['share_of_network_within_tol_of_labeled']:.3f} | {lb['tolerance_m']:.0f} | {lb['share_of_all_cells_within_tol_of_network']:.3f} | {lb['share_of_labeled_within_3m_of_road']:.3f} | "
                 f"{lb['share_of_all_cells_within_3m_of_road']:.3f} | {lb['share_of_own_channel_cells_labeled']:.3f} | {lb['share_of_labeled_within_tol_of_own_channel_cells']:.3f} |")
    # the Hergarten check
    s1 = rows["S1"]["ratio"]
    sl, ic = fit_line(s1)
    slv, icv = fit_line(rows["S1"]["on_valley"])
    herg = {}
    L += ["", "| row | δ (m) | valley-labeled measured channel cells | median w on them (m) | S1's ratio at δ = that w, line through S1's four ratios | the same from S1 on the valley-labeled cells only | the row's ratio, all measured cells | "
          "the row's ratio, valley-labeled cells only | extrapolated below 1 m |", "|---|---|---|---|---|---|---|---|---|"]
    for run in ("S2", "S3", "S2_c005"):
        herg[run] = {}
        for d in SPACINGS:
            w = rows[run]["w"][d]
            wm = w["median"]
            pa, pv = math.exp(ic + sl * math.log(wm)), math.exp(icv + slv * math.log(wm))
            herg[run][d] = {"n": w["n"], "w_median": wm, "S1_at_w": pa, "S1_valley_at_w": pv, "ratio": rows[run]["ratio"][d], "ratio_valley": rows[run]["on_valley"][d], "extrapolated": bool(wm < 1.0)}
            L.append(f"| {NAMES[run]} | {d} | {w['n']:,} of {rows[run]['n_cells'][d]:,} | {wm:.2f} | {fmt(pa)} | {fmt(pv)} | {fmt(rows[run]['ratio'][d])} | {fmt(rows[run]['on_valley'][d])} | {'yes' if wm < 1.0 else 'no'} |")
    L += ["", "| row | valley-labeled measured cells only: 1 m | 2 m | 4 m | 8 m | the other measured cells: 1 m | 2 m | 4 m | 8 m | valley cells with w > δ (count; share of valley cells): 1 m | 2 m | 4 m | 8 m |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for run in NAMES:
        r = rows[run]
        L.append(f"| {NAMES[run]} | " + " | ".join(fmt(r["on_valley"][d]) for d in SPACINGS) + " | " + " | ".join(fmt(r["off_valley"][d]) for d in SPACINGS) + " | "
                 + " | ".join((f"{r['wide'][d][0]:,}; {100 * r['wide'][d][1]:.2f} %" if r["wide"][d][0] is not None else "") for d in SPACINGS) + " |")
    # the predictions
    psl, _ = fit_line(plain)
    s2, s3 = rows["S2"]["ratio"], rows["S3"]["ratio"]
    lab = {d: S[d]["label"] for d in SPACINGS}
    pred = {"i": {"S1_slope": sl, "S1_max_over_min": rows["S1"]["max_over_min"], "plain_slope": psl, "plain_max_over_min": max(plain.values()) / min(plain.values()), "held": bool(rows["S1"]["max_over_min"] >= F2_VARIATION and sl < 0)},
            "ii": {"max_over_min": rows["S2"]["max_over_min"], "min_ratio": min(s2.values()), "held": bool(rows["S2"]["max_over_min"] < 1.2 and min(s2.values()) > 1.2)},
            "iii": {d: {"S2": herg["S2"][d]["ratio"], "S2_valley": herg["S2"][d]["ratio_valley"], "S1_at_w": herg["S2"][d]["S1_at_w"], "S2_over_S1_at_w": herg["S2"][d]["ratio"] / herg["S2"][d]["S1_at_w"],
                        "S2_valley_over_S1_valley_at_w": herg["S2"][d]["ratio_valley"] / herg["S2"][d]["S1_valley_at_w"]} for d in SPACINGS},
            "iv": {"S3_over_S2": {d: s3[d] / s2[d] for d in SPACINGS}, "held": bool(all(abs(s3[d] / s2[d] - 1) < 0.2 for d in SPACINGS))},
            "v": {d: {"exact": lab[d]["share_of_labeled_on_network"], "tol": lab[d]["share_of_labeled_within_tol_of_network"]} for d in SPACINGS}}
    pred["v"]["held_at_1m"] = bool(pred["v"][1]["tol"] > 2 * pred["v"][1]["exact"] and pred["v"][1]["tol"] < 0.5)
    with open(out_path("post", "tables_a36d.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("S1 fit: ratio =", math.exp(ic), "x d^", sl, "; on valley-labeled cells:", math.exp(icv), "x d^", slv)
    print("predictions:", json_ready(pred))
    print("solves:", {run: {d: rows[run]["solve"][d] for d in SPACINGS} for run in NAMES if run != "S0"})
    # is the D-infinity area beside the D8 line? the largest D-infinity area within 1 cell and within max(3 m, one cell) of each measured channel cell
    from scipy.ndimage import maximum_filter
    from a36_common import KS_A_MIN
    beside = {}
    for d in SPACINGS:
        Gd = load_grid(d)
        zz = np.load(out_path("fit", f"dx{d}_a4f_arrays.npz"))
        A8 = zz["A_d8"].astype(float)
        Ad = np.load(out_path("dinf", f"dx{d}_As.npy"))
        big = Gd["poly"] & Gd["valid"] & (A8 >= KS_A_MIN) & ~Gd["fixed"]
        Af = np.where(np.isfinite(Ad), Ad, 0.0)
        k1, k3 = maximum_filter(Af, size=3), maximum_filter(Af, size=2 * int(round(max(3.0, d) / d)) + 1)
        beside[d] = {"median_same_cell": float(np.median(Af[big] / A8[big])), "median_within_1_cell": float(np.median(k1[big] / A8[big])), "median_within_tol": float(np.median(k3[big] / A8[big])),
                     "share_within_tol_ge_half": float((k3[big] / A8[big] >= 0.5).mean())}
    print("D-inf area beside the D8 line:", beside)
    # the figure: S2's labels at 1 m on the smoothed hillshade, the split network and the roads
    from a23_common import hillshade
    from matplotlib.colors import to_rgba
    ps.apply()
    G = load_grid(1)
    z = np.load(out_path("fit", "dx1_a4f_arrays.npz"))
    shape = tuple(int(v) for v in z["shape"])
    r0, r1, c0, c1 = WINDOW
    hs = hillshade(z["Zf"].astype(float), 1.0)[r0:r1, c0:c1]
    lb = np.unpackbits(z["valley"])[: shape[0] * shape[1]].reshape(shape).astype(bool)[r0:r1, c0:c1]
    net = G["net_C"][r0:r1, c0:c1]
    rd = G["a23"]["road_dist"][r0:r1, c0:c1]
    road = np.isfinite(rd) & (rd <= 0.5)
    fig, ax = plt.subplots(1, 1, figsize=(ps.W1 * 1.25, ps.W1 * 1.25 + 1.6 * ps.CM))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.07, top=0.90)
    ax.imshow(hs, cmap="gray", vmin=-0.6, vmax=1.15, interpolation="nearest")
    ov = np.zeros(lb.shape + (4,))
    ov[road] = to_rgba("#8a8a8a", 1.0)
    ov[lb] = to_rgba("#009E73", 1.0)
    ov[net] = to_rgba("k", 1.0)
    ax.imshow(ov, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(ps.LW_AXIS)
    ax.plot([20, 120], [382, 382], color="k", lw=1.5, solid_capstyle="butt")
    ax.text(70, 376, "100 m", ha="center", va="bottom", fontsize=ps.PT_TICK, bbox={"fc": "w", "ec": "none", "pad": 0.8})
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc="#009E73", ec="none", label="valley cells (Pelletier's test, S2)"), Patch(fc="k", ec="none", label="split network (net_C)"), Patch(fc="#8a8a8a", ec="none", label="road cells (Addendum 23)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, frameon=False, fontsize=ps.PT_TICK, handlelength=1.2, columnspacing=1.0)
    fig.suptitle("On the smoothed lidar, are Pelletier's valley cells\nthe channel network?", fontsize=ps.PT_AXIS, x=0.01, ha="left", y=0.985)
    files = ps.save(fig, FIG_DIR, os.path.dirname(out_path("pub", "x")), "fig2_channel_cells_a4_final")
    win = {"labeled_share": float(lb.mean()), "road_share": float(road.mean()), "net_share": float(net.mean()), "labeled_on_net": float((lb & net).sum() / max(lb.sum(), 1))}
    print("window:", win)
    dump(json_ready({"rows": rows, "hergarten": herg, "S1_fit": {"slope": sl, "coefficient": math.exp(ic), "valley_slope": slv, "valley_coefficient": math.exp(icv)}, "predictions": pred, "dinf_beside_d8": beside,
                     "grids": {d: {k: v for k, v in S[d].items() if k != "runs"} for d in SPACINGS}, "window": win, "files": files}), out_path("post", "tables_a36d.json"))


if __name__ == "__main__":
    main()
