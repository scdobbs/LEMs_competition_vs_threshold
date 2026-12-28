#!/usr/bin/env python3
"""Addendum 40 (paste a40-1): tables, readings and the two figures from a40_measure.py's record.

  tables -> <run>/post/tables.json, tables.md, per_hollow.md   (the readings W-1, L-1, F-1, F-2 by the paste's fixed rules)
  figs   -> reports/v2/figures/a40/fig1_hollow_size_vs_grid.png, fig2_where_AD_puts_hollows.png (PDFs and grayscale previews in
            <run>/pub/). Style: a35_pubstyle.py. The Figure 2 window is the 300 m window with the most mapped heads (first in
            row-major order among ties), chosen before anything is drawn.
usage: a40_post.py tables|figs
"""
from __future__ import annotations

import os
import sys
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a40_measure import DROP, REACH_SHARE, SPACINGS, c36, dump, json_ready, load_json, out_path, rpath  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a40")
WINDOW_M = 300


def q3(v: Any) -> dict[str, Any]:
    v = np.array([np.nan if x is None else x for x in v], dtype=float)
    ok = np.isfinite(v)
    if not ok.any():
        return {"median": None, "q25": None, "q75": None, "n": 0}
    a, b, c = np.percentile(v[ok], [25, 50, 75])
    return {"median": float(b), "q25": float(a), "q75": float(c), "n": int(ok.sum()), "n_zero": int((v[ok] == 0).sum())}


def fmt(s: dict[str, Any], nd: int = 1, scale: float = 1.0) -> str:
    if s["median"] is None:
        return "none"
    return f"{s['median'] * scale:.{nd}f} ({s['q25'] * scale:.{nd}f} to {s['q75'] * scale:.{nd}f})"


def col(M: dict[str, Any], key: str, name: str, keep: np.ndarray) -> np.ndarray:
    return np.array([np.nan if r[name] is None else r[name] for r in M["surfaces"][key]["per_hollow"]], dtype=float)[keep]


def exponents(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """W: (n hollows, 4 grids). p over the four grids (hollows with W > 0 on all four) and the 1 to 2 m step alone."""
    ok = np.all(np.isfinite(W) & (W > 0), axis=1)
    lx = np.log(np.array(SPACINGS, dtype=float))
    p = np.array([np.polyfit(lx, np.log(w), 1)[0] for w in W[ok]])
    ok2 = np.all(np.isfinite(W[:, :2]) & (W[:, :2] > 0), axis=1)
    p12 = np.log2(W[ok2, 1] / W[ok2, 0])
    return p, p12


def summarize(M: dict[str, Any], prefix: str, keep: np.ndarray, ul: str) -> dict[str, Any]:
    out: dict[str, Any] = {"by_grid": {}}
    for k in ("t1", "t2"):
        W = np.stack([col(M, f"{prefix}_{d}", f"W_{k}", keep) for d in SPACINGS], axis=1)
        p, p12 = exponents(W)
        out[f"p_{k}"] = q3(p)
        out[f"p12_{k}"] = q3(p12)
    for d in SPACINGS:
        key = f"{prefix}_{d}"
        S = M["surfaces"][key]
        g: dict[str, Any] = {}
        cell = 1.0 if S["kind"] == "curvature_11m_window" else float(d)
        for k in ("t1", "t2"):
            w = col(M, key, f"W_{k}", keep)
            g[f"W_{k}"] = q3(w)
            g[f"W_{k}_cells"] = q3(w / cell)
            g[f"W_{k}_positive_only"] = q3(w[w > 0])
            g[f"W_{k}_at_end"] = int(np.nansum(col(M, key, f"W_{k}_at_end", keep)))
            sm = col(M, key, f"W_{k}_s_max", keep)
            g[f"W_{k}_largest_area_cell_over_15m_from_centre"] = int((np.abs(sm) > 15).sum())
            g[f"W_{k}_abs_offset"] = q3(np.abs(sm))
            g[f"W_{k}_transects_with_left_out_samples"] = int((col(M, key, f"W_{k}_left_out", keep) > 0).sum())
            wn = col(M, key, f"Wnear_{k}", keep)
            g[f"Wnear_{k}"] = q3(wn)
            g[f"Wnear_{k}_cells"] = q3(wn / cell)
        for nm in ("L", "L4"):
            g[nm] = q3(col(M, key, nm, keep))
            sh = col(M, key, f"{nm}_share", keep)
            g[f"{nm}_share"] = q3(sh)
            g[f"{nm}_reach_divide"] = int((sh >= REACH_SHARE).sum())
        if "shares" in S:
            g["share_UL"] = S["shares"][ul]["share_positive"]
            g["share_hill_out"] = S["shares"]["hill_out"]["share_positive"]
            g["share_ratio"] = S["shares"][f"ratio_{ul}_over_hill_out"]
        g["share_all"] = S["share_positive_all_included"]
        out["by_grid"][str(d)] = g
    out["n"] = int(keep.sum())
    return out


def readings(P: dict[str, Any], traced_t1: float, traced_t2: float) -> dict[str, Any]:
    n = P["n"]
    out: dict[str, Any] = {}
    for k, tr in (("t1", traced_t1), ("t2", traced_t2)):
        p = P[f"p_{k}"]["median"]
        wc = [P["by_grid"][str(d)][f"W_{k}_cells"]["median"] for d in SPACINGS]
        if p is None:
            w1 = "MIXED (no hollow with W > 0 on all four grids, so no p)"
        elif p >= 0.7 and all(w <= 2 for w in wc):
            w1 = "GRID-SET"
        elif p <= 0.3 and wc[0] >= 3 and wc[1] >= 3:
            w1 = "PHYSICAL"
        else:
            w1 = "MIXED"
        wm = P["by_grid"]["1"][f"W_{k}"]["median"]
        out[k] = {"W1": w1, "median_p": p, "n_p": P[f"p_{k}"]["n"], "median_W_cells": wc, "F2_holds": bool(wm > 0 and max(wm / tr, tr / wm) <= 1.5), "F2_W_1m": wm, "F2_traced": tr,
                  "F2_factor": (max(wm / tr, tr / wm) if wm > 0 else None)}
    for nm in ("L", "L4"):
        med = [P["by_grid"][str(d)][nm]["median"] for d in SPACINGS]
        reach = [P["by_grid"][str(d)][f"{nm}_reach_divide"] for d in SPACINGS]
        ratio = (max(med) / min(med)) if min(med) > 0 else float("inf")
        if any(r > n / 2 for r in reach):
            l1 = "UNREADABLE"
        elif ratio <= 1.25:
            l1 = "PHYSICAL"
        elif ratio >= 2:
            l1 = "GRID-SET"
        else:
            l1 = "MIXED"
        out[nm] = {"L1": l1, "medians_m": med, "ratio_max_over_min": ratio, "reach_divide": reach, "n": n}
    r1 = P["by_grid"]["1"].get("share_ratio")
    out["F1"] = {"holds": bool(r1 is not None and r1 >= 2), "ratio_1m": r1, "ratios": [P["by_grid"][str(d)].get("share_ratio") for d in SPACINGS]}
    return out


def tables() -> None:
    M = load_json(out_path("measure", "measure.json"))
    geo = M["geometry"]
    ids = np.array([g["pick_id"] for g in geo])
    keeps = {"all": np.ones(ids.size, dtype=bool), "no28": ids != DROP}
    T: dict[str, Any] = {"traced": {}, "sets": {}}
    for nm, keep in keeps.items():
        tr1 = np.array([g["traced_W_t1"] for g in geo])[keep]
        tr2 = np.array([g["traced_W_t2"] for g in geo])[keep]
        T["traced"][nm] = {"t1": q3(tr1), "t2": q3(tr2), "L_div": q3(np.array([g["L_div"] for g in geo])[keep]), "s_up": q3(np.array([g["s_up"] for g in geo])[keep]),
                           "a28_fill_width": q3(np.array([g["a28_fill_width_m"] for g in geo])[keep]), "t1_holds_head": int(np.array([g["traced_t1_holds_head"] for g in geo])[keep].sum()),
                           "t2_holds_axis": int(np.array([g["traced_t2_holds_axis"] for g in geo])[keep].sum()), "axis_in_polygon": int(np.array([g["axis_in_polygon"] for g in geo])[keep].sum())}
        ul = "UL" if nm == "all" else "UL_no28"
        S = {}
        for prefix in ("AD", "ADfit", "ADsm", "AD11"):
            if any(M["surfaces"].get(f"{prefix}_{d}", {}).get("missing", f"{prefix}_{d}" not in M["surfaces"]) for d in SPACINGS):
                continue
            S[prefix] = summarize(M, prefix, keep, ul)
            S[prefix]["readings"] = readings(S[prefix], T["traced"][nm]["t1"]["median"], T["traced"][nm]["t2"]["median"])
        # the lidar through the 11 m window: one row
        L = {}
        for k in ("t1", "t2"):
            L[f"W_{k}"] = q3(col(M, "LID11", f"W_{k}", keep))
        for nm2 in ("L", "L4"):
            L[nm2] = q3(col(M, "LID11", nm2, keep))
            L[f"{nm2}_reach_divide"] = int((col(M, "LID11", f"{nm2}_share", keep) >= REACH_SHARE).sum())
            L[f"{nm2}_share"] = q3(col(M, "LID11", f"{nm2}_share", keep))
        sh = M["surfaces"]["LID11"]["shares"]
        L |= {"share_UL": sh[ul]["share_positive"], "share_hill_out": sh["hill_out"]["share_positive"], "share_ratio": sh[f"ratio_{ul}_over_hill_out"], "share_all": M["surfaces"]["LID11"]["share_positive_all_included"]}
        S["LID11"] = L
        S["split"] = {str(d): {m: {"share_hillslope": M["surfaces"][f"{m}_{d}"]["share_positive_hillslope"], "share_UL": M["surfaces"][f"{m}_{d}"]["shares"][ul]["share_positive"], "n_UL_1m_cells": M["surfaces"][f"{m}_{d}"]["shares"][ul]["n_1m_cells"],
                                   "share_hill_out": M["surfaces"][f"{m}_{d}"]["shares"]["hill_out"]["share_positive"], "laplacian_median": M["surfaces"][f"{m}_{d}"]["laplacian_median_hillslope"]} for m in ("NS", "LS")} for d in SPACINGS}
        T["sets"][nm] = S
    T["grids"] = M["grids"]
    T["fit"] = {str(d): M["surfaces"][f"ADfit_{d}"].get("fit") for d in SPACINGS}
    T["by_area"] = {str(d): M["surfaces"][f"AD_{d}"]["share_positive_by_area"] for d in SPACINGS}
    dump(json_ready(T), out_path("post", "tables.json"))

    md: list[str] = []

    def table_by_grid(S: dict[str, Any], title: str, shares: bool = True, cells_of: str = "grid") -> None:
        md.append(f"**{title}**\n")
        hdr = ["Grid spacing (m)", "W, transect 1 (m)", "in cells", "W = 0 (count)", "W, transect 2 (m)", "in cells", "W = 0 (count)", "L (m)", "L ÷ distance to the divide", "Reach the divide (count)", "L, 4 m distance (m)", "Reach the divide, 4 m (count)"]
        if shares:
            hdr += ["Positive share, upper hollows", "Positive share, hillslope outside", "Ratio"]
        md.append("| " + " | ".join(hdr) + " |")
        md.append("|" + "---|" * len(hdr))
        for d in SPACINGS:
            g = S["by_grid"][str(d)]
            row = [str(d), fmt(g["W_t1"], 2), fmt(g["W_t1_cells"], 2), str(g["W_t1"]["n_zero"]), fmt(g["W_t2"], 2), fmt(g["W_t2_cells"], 2), str(g["W_t2"]["n_zero"]), fmt(g["L"], 0), fmt(g["L_share"], 2), str(g["L_reach_divide"]),
                   fmt(g["L4"], 0), str(g["L4_reach_divide"])]
            if shares:
                row += [f"{g['share_UL']:.3f}", f"{g['share_hill_out']:.3f}", f"{g['share_ratio']:.2f}"]
            md.append("| " + " | ".join(row) + " |")
        md.append("")
        md.append(f"Grid exponent p of W: transect 1 median {fmt(S['p_t1'], 2)}, n = {S['p_t1']['n']}; transect 2 {fmt(S['p_t2'], 2)}, n = {S['p_t2']['n']}. The 1 to 2 m step alone: transect 1 {fmt(S['p12_t1'], 2)}, n = {S['p12_t1']['n']}; "
                  f"transect 2 {fmt(S['p12_t2'], 2)}, n = {S['p12_t2']['n']}.\n")

    for nm, lab in (("all", "all 67 hollows"), ("no28", "66 hollows, without hollow 28")):
        S = T["sets"][nm]
        tr = T["traced"][nm]
        md.append(f"### {lab}\n")
        md.append(f"Traced hollow width: transect 1 median {fmt(tr['t1'], 1)} m; transect 2 {fmt(tr['t2'], 1)} m (Addendum 28 fill width, median {tr['a28_fill_width']['median']:.1f} m). Distance from the head line to the divide along the axis: "
                  f"{fmt(tr['L_div'], 0)} m; to the upper end of the traced hollow: {fmt(tr['s_up'], 0)} m. Transect 1 runs through the traced polygon at the head in {tr['t1_holds_head']} hollows; transect 2 at the axis in {tr['t2_holds_axis']}; "
                  f"the axis passes through the traced polygon in {tr['axis_in_polygon']}.\n")
        table_by_grid(S["AD"], "Plain AD at field values (primary). Median (middle half).")
        R = S["AD"]["readings"]
        md.append("Readings by the fixed rules: " + "; ".join([f"W-1 (transect 1) {R['t1']['W1']}", f"W-1 on transect 2 {R['t2']['W1']}", f"L-1 {R['L']['L1']} (ratio of grid medians {R['L']['ratio_max_over_min']:.2f}; with the 4 m distance {R['L4']['L1']}, {R['L4']['ratio_max_over_min']:.2f})",
                                                                f"F-1 {'holds' if R['F1']['holds'] else 'fails'} (ratio {R['F1']['ratio_1m']:.2f} at 1 m)",
                                                                f"F-2 {'holds' if R['t1']['F2_holds'] else 'fails'} (W {R['t1']['F2_W_1m']:.2f} m against {R['t1']['F2_traced']:.1f} m; transect 2: {'holds' if R['t2']['F2_holds'] else 'fails'}, {R['t2']['F2_W_1m']:.2f} m against {R['t2']['F2_traced']:.1f} m)"]) + ".\n")
        md.append("**Sensitivity of W (not a reading): the largest-area cell taken within 15 m of the transect's center.** Median (middle half), in cells.\n")
        md.append("| Grid spacing (m) | Transect 1 (m) | in cells | Transect 2 (m) | in cells | Largest-area cell over 15 m from the center, transect 1 (count) | transect 2 (count) | Run reaches the transect's end, transect 1 (count) | transect 2 (count) |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        for d in SPACINGS:
            g = S["AD"]["by_grid"][str(d)]
            md.append(f"| {d} | {fmt(g['Wnear_t1'], 2)} | {fmt(g['Wnear_t1_cells'], 2)} | {fmt(g['Wnear_t2'], 2)} | {fmt(g['Wnear_t2_cells'], 2)} | {g['W_t1_largest_area_cell_over_15m_from_centre']} | {g['W_t2_largest_area_cell_over_15m_from_centre']} | {g['W_t1_at_end']} | {g['W_t2_at_end']} |")
        md.append("")
        md.append("**Split controls, hillslope cells only (measure 7).** Share of cells with a positive five-point Laplacian.\n")
        md.append("| Grid spacing (m) | Nonlinear split, upper hollows | Nonlinear split, hillslope outside | Nonlinear split, all hillslope cells | Linear split, upper hollows | Linear split, all hillslope cells |")
        md.append("|---|---|---|---|---|---|")
        for d in SPACINGS:
            s = S["split"][str(d)]
            md.append(f"| {d} | {s['NS']['share_UL']:.4f} | {s['NS']['share_hill_out']:.4f} | {s['NS']['share_hillslope']:.4f} | {s['LS']['share_UL']:.4f} | {s['LS']['share_hillslope']:.4f} |")
        md.append("")
        if "ADfit" in S:
            table_by_grid(S["ADfit"], "Report only, not read: the fitted AD surfaces (Addendum 23 at 1 m; Addendum 26 Part B at 2, 4, 8 m).")
        if "ADsm" in S:
            table_by_grid(S["ADsm"], "Routing check, report only: plain AD on the smoothed lidar's own D8 (Addendum 36 report section 10, row S1).")
        if "AD11" in S:
            md.append("**Measure 6, descriptive: 11 m curvature window on the 1 m lattice.** W cannot be narrower than the window allows; do not compare with the table above. \"In cells\" is in 1 m cells.\n")
            L = S["LID11"]
            md.append(f"Real landscape (1 m lidar): W transect 1 {fmt(L['W_t1'], 1)} m ({L['W_t1']['n_zero']} zero); transect 2 {fmt(L['W_t2'], 1)} m ({L['W_t2']['n_zero']} zero); L {fmt(L['L'], 0)} m, {fmt(L['L_share'], 2)} of the distance to the divide, "
                      f"{L['L_reach_divide']} reach the divide; positive share in the upper hollows {L['share_UL']:.3f}, outside {L['share_hill_out']:.3f}, ratio {L['share_ratio']:.2f}.\n")
            table_by_grid(S["AD11"], "Plain AD surfaces brought to 1 m (bilinear), same window. First column: the grid the surface was solved on.")
    md.append("### Checks\n")
    md.append("| Grid spacing (m) | Cells counted | Held cells left out | Edge cells left out | Laplacian > 0 against incision > U: cells that disagree | Share | Largest residual ÷ U | Sign changed by the float32 copy (share) |")
    md.append("|---|---|---|---|---|---|---|---|")
    for d in SPACINGS:
        g = T["grids"][str(d)]
        md.append(f"| {d} | {g['n_included']:,} | {g['n_held']} | {g['n_edge']:,} | {g['n_disagree']} | {g['share_disagree']:.1e} | {g['max_abs_residual_over_U']:.1e} | {g['float32_sign_disagree_share']:.1e} |")
    md.append("")
    md.append("Share of counted cells with a positive Laplacian on the plain AD surface, by the grid's own drainage area:\n")
    md.append("| Grid spacing (m) | All cells | Under 100 m² | 100 to 1,000 m² | 1,000 to 10,000 m² | Over 10,000 m² |")
    md.append("|---|---|---|---|---|---|")
    for d in SPACINGS:
        b = T["by_area"][str(d)]
        md.append(f"| {d} | {T['sets']['all']['AD']['by_grid'][str(d)]['share_all']:.3f} | " + " | ".join("none" if b[k] is None else f"{b[k]:.3f}" for k in ("under_100", "100_1000", "1000_10000", "over_10000")) + " |")
    md.append("")
    with open(out_path("post", "tables.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    # per-hollow table
    ph = ["| Hollow | Distance to divide (m) | Traced width T1 (m) | Traced width T2 (m) | W T1 at 1, 2, 4, 8 m (m) | p (T1) | W T2 at 1, 2, 4, 8 m (m) | L at 1, 2, 4, 8 m (m) | L with 4 m distance (m) |", "|---|---|---|---|---|---|---|---|---|"]
    allk = keeps["all"]
    W1 = np.stack([col(M, f"AD_{d}", "W_t1", allk) for d in SPACINGS], axis=1)
    W2 = np.stack([col(M, f"AD_{d}", "W_t2", allk) for d in SPACINGS], axis=1)
    L8 = np.stack([col(M, f"AD_{d}", "L", allk) for d in SPACINGS], axis=1)
    L4 = np.stack([col(M, f"AD_{d}", "L4", allk) for d in SPACINGS], axis=1)
    lx = np.log(np.array(SPACINGS, dtype=float))
    for i, g in enumerate(geo):
        p = f"{np.polyfit(lx, np.log(W1[i]), 1)[0]:.2f}" if np.all(W1[i] > 0) else "none"
        ph.append(f"| {g['pick_id']} | {g['L_div']:.0f} | {g['traced_W_t1']:.1f} | {g['traced_W_t2']:.1f} | " + ", ".join(f"{w:.2f}" for w in W1[i]) + f" | {p} | " + ", ".join(f"{w:.2f}" for w in W2[i]) + " | "
                  + ", ".join(f"{v:.0f}" for v in L8[i]) + " | " + ", ".join(f"{v:.0f}" for v in L4[i]) + " |")
    with open(out_path("post", "per_hollow.md"), "w") as f:
        f.write("\n".join(ph) + "\n")
    print("\n".join(md), flush=True)


def figs() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import a35_pubstyle as ps
    import matplotlib.pyplot as plt
    from a17_common import hillshade
    font = ps.apply()
    os.makedirs(FIG_DIR, exist_ok=True)
    pdf_dir = os.path.dirname(out_path("pub", "x"))
    M = load_json(out_path("measure", "measure.json"))
    T = load_json(out_path("post", "tables.json"))
    S = T["sets"]["all"]["AD"]
    tr = T["traced"]["all"]
    rec: dict[str, Any] = {"font": font}
    c_ad = ps.COLOR["AD"]
    x = np.array(SPACINGS, dtype=float)

    # ---- Figure 1
    fig = plt.figure(figsize=(ps.W2, 8.0 * ps.CM))
    ax = fig.add_axes([0.075, 0.14, 0.40, 0.70])
    floor = 0.4
    for k, off, filled, lab in (("t1", 1.0, True, "AD model, transect 1 (at the mapped head)"), ("t2", 1.09, False, "AD model, transect 2 (mid-hollow)")):
        med = np.array([S["by_grid"][str(d)][f"W_{k}"]["median"] for d in SPACINGS])
        lo = np.array([S["by_grid"][str(d)][f"W_{k}"]["q25"] for d in SPACINGS])
        hi = np.array([S["by_grid"][str(d)][f"W_{k}"]["q75"] for d in SPACINGS])
        medp, lop, hip = np.maximum(med, floor), np.maximum(lo, floor), np.maximum(hi, floor)
        ax.errorbar(x * off, medp, yerr=[medp - lop, hip - medp], ecolor=c_ad, elinewidth=ps.LW_WHISKER, capsize=ps.CAP, capthick=ps.LW_WHISKER, ls="none", zorder=4)
        ax.plot(x * off, medp, ls="-" if filled else "--", lw=ps.LW_DATA, color=c_ad, marker="^", ms=5, mfc=c_ad if filled else "w", mec=c_ad, mew=0.9, zorder=5, label=lab)
        rec[f"fig1_W_{k}"] = {"median": med.tolist(), "q25": lo.tolist(), "q75": hi.tolist(), "drawn_floor_m": floor, "any_at_floor": bool((lo < floor).any())}
    xx = np.array([0.8, 10.0])
    ax.plot(xx, xx, color="0.5", lw=ps.LW_AXIS, ls=":", zorder=2)
    ax.text(5.6, 4.6, "one cell", color="0.4", fontsize=ps.PT_TICK, rotation=33, ha="center", va="top")
    for k, ls in (("t1", "-"), ("t2", "--")):
        ax.axhline(tr[k]["median"], color="0.0", lw=ps.LW_AXIS, ls=ls, zorder=2)
    ax.text(0.83, max(tr["t1"]["median"], tr["t2"]["median"]) * 1.1, f"traced hollows: {tr['t1']['median']:.0f} m on transect 1 (solid), {tr['t2']['median']:.0f} m on transect 2 (dashed)", fontsize=ps.PT_TICK, ha="left", va="bottom")
    ps.log_axes(ax, plain_x=(1, 2, 4, 8))
    ax.set_xlim(0.8, 10.0)
    ax.set_ylim(floor, 150.0)
    ax.set_xlabel("Grid spacing (m)")
    ax.set_ylabel("Width of the positive zone, W (m)")
    ax.legend(loc="lower right", frameon=False, handlelength=2.4)
    ps.panel_letter(ax, "a", dx=-0.17)
    ax2 = fig.add_axes([0.575, 0.14, 0.40, 0.70])
    for nm, off, filled, lab in (("L", 1.0, True, "AD model, positive cell within 8 m"), ("L4", 1.09, False, "AD model, positive cell within 4 m")):
        med = np.array([S["by_grid"][str(d)][nm]["median"] for d in SPACINGS])
        lo = np.array([S["by_grid"][str(d)][nm]["q25"] for d in SPACINGS])
        hi = np.array([S["by_grid"][str(d)][nm]["q75"] for d in SPACINGS])
        ax2.errorbar(x * off, med, yerr=[med - lo, hi - med], ecolor=c_ad, elinewidth=ps.LW_WHISKER, capsize=ps.CAP, capthick=ps.LW_WHISKER, ls="none", zorder=4)
        ax2.plot(x * off, med, ls="-" if filled else "--", lw=ps.LW_DATA, color=c_ad, marker="^", ms=5, mfc=c_ad if filled else "w", mec=c_ad, mew=0.9, zorder=5, label=lab)
        rec[f"fig1_{nm}"] = {"median": med.tolist(), "q25": lo.tolist(), "q75": hi.tolist()}
    ax2.axhline(tr["L_div"]["median"], color="0.0", lw=ps.LW_AXIS, zorder=2)
    ax2.text(9.8, tr["L_div"]["median"] * 1.01, f"median distance to the divide: {tr['L_div']['median']:.0f} m", fontsize=ps.PT_TICK, ha="right", va="bottom")
    ax2.set_xscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    ax2.xaxis.set_major_locator(FixedLocator([1, 2, 4, 8]))
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_xlim(0.8, 10.0)
    ax2.set_ylim(0, max(tr["L_div"]["q75"], max(S["by_grid"][str(d)]["L"]["q75"] for d in SPACINGS)) * 1.45)
    ax2.set_xlabel("Grid spacing (m)")
    ax2.set_ylabel("Length of the positive zone above the head line, L (m)")
    ax2.legend(loc="upper right", frameon=False, handlelength=2.4)
    ps.panel_letter(ax2, "b", dx=-0.17)
    fig.text(0.075, 0.955, "Does AD's hollow keep its size as the grid changes?", fontsize=ps.PT_AXIS, ha="left", va="top")
    rec["fig1"] = ps.save(fig, FIG_DIR, pdf_dir, "fig1_hollow_size_vs_grid")
    plt.close(fig)

    # ---- Figure 2
    G = {d: c36.load_grid(d) for d in SPACINGS}
    dom = G[1]["a23"]
    ny, nx = dom["shape"]
    x0, y1 = dom["x0"], dom["y1"]
    geo = M["geometry"]
    hr = np.array([int(np.floor(y1 - g["head_xy"][1])) for g in geo])
    hc = np.array([int(np.floor(g["head_xy"][0] - x0)) for g in geo])
    cnt = np.zeros((ny, nx), dtype=np.int32)
    np.add.at(cnt, (hr, hc), 1)
    cs = np.pad(cnt.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    w = WINDOW_M
    win = cs[w:, w:] - cs[:-w, w:] - cs[w:, :-w] + cs[:-w, :-w]                 # windows wholly inside the 1 m lattice
    full = np.pad(dom["domain"].astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    inside = (full[w:, w:] - full[:-w, w:] - full[w:, :-w] + full[:-w, :-w]) == w * w
    win = np.where(inside, win, -1)
    r0, c0 = np.unravel_index(int(np.argmax(win)), win.shape)
    n_heads = int(win[r0, c0])
    rec["fig2_window"] = {"row0": int(r0), "col0": int(c0), "size_m": w, "n_heads": n_heads, "n_windows_tied": int((win == n_heads).sum()), "x_min": float(x0 + c0), "y_max": float(y1 - r0), "rule": "most mapped heads; windows wholly inside the domain; first in row-major order among ties"}
    pad = 2
    hsd = hillshade(dom["Z"][r0 - pad:r0 + w + pad, c0 - pad:c0 + w + pad], 1.0)[pad:-pad, pad:-pad]
    masks = np.load(out_path("measure", "masks.npz"))
    fz = np.load(rpath("A28_RUN", "bracket", "field.npz"))
    ext = [x0 + c0, x0 + c0 + w, y1 - r0 - w, y1 - r0]
    rr, cc = np.indices((w, w))
    xc, yc = x0 + c0 + cc + 0.5, y1 - r0 - rr - 0.5
    fig = plt.figure(figsize=(ps.W2, ps.W2 * 1.04))
    from matplotlib.colors import to_rgba
    for i, d in enumerate(SPACINGS):
        ax = fig.add_axes([0.01 + 0.495 * (i % 2), 0.485 - 0.475 * (i // 2), 0.485, 0.465])
        ax.imshow(hsd, cmap="gray", vmin=0.0, vmax=1.0, extent=ext, interpolation="nearest")
        shape = G[d]["Z"].shape
        pos = np.unpackbits(masks[f"AD_{d}"])[: shape[0] * shape[1]].reshape(shape).astype(bool)
        rd = np.clip(np.floor((G[d]["y1"] - yc) / d).astype(int), 0, shape[0] - 1)
        cd = np.clip(np.floor((xc - G[d]["x0"]) / d).astype(int), 0, shape[1] - 1)
        p1 = pos[rd, cd]
        rgba = np.zeros((w, w, 4))
        rgba[p1] = to_rgba(c_ad, 0.75)
        ax.imshow(rgba, extent=ext, interpolation="nearest", zorder=3)
        for g in geo:
            hx, hy = g["head_xy"]
            if not (ext[0] - 80 <= hx <= ext[1] + 80 and ext[2] - 80 <= hy <= ext[3] + 80):
                continue
            ring = fz[f"ring_{g['pick_id']}"]
            ax.plot(ring[:, 0], ring[:, 1], color="#0072B2", lw=0.7, zorder=4)
            ux, uy = g["t1_dir"]
            ax.plot([hx - 60 * ux, hx + 60 * ux], [hy - 60 * uy, hy + 60 * uy], color="#F0E442", lw=0.6, zorder=5)
            ax.plot([hx], [hy], ls="none", marker="o", ms=3.0, mfc="w", mec="k", mew=0.6, zorder=6)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(ps.LW_AXIS)
        ax.text(0.02, 0.975, f"{'abcd'[i]}", transform=ax.transAxes, fontsize=ps.PT_PANEL, fontweight="bold", ha="left", va="top", bbox={"fc": "w", "ec": "none", "pad": 1.5, "alpha": 0.85}, zorder=8)
        ax.text(0.075, 0.972, f"{d} m grid: {p1.mean():.0%} of the window positive", transform=ax.transAxes, fontsize=ps.PT_LABEL, ha="left", va="top", bbox={"fc": "w", "ec": "none", "pad": 1.5, "alpha": 0.85}, zorder=8)
        rec[f"fig2_share_positive_{d}"] = float(p1.mean())
        if i == 2:
            xb, yb = ext[0] + 12, ext[2] + 14
            ax.plot([xb, xb + 50], [yb, yb], color="k", lw=1.6, zorder=8, solid_capstyle="butt")
            ax.text(xb + 25, yb + 4, "50 m", fontsize=ps.PT_TICK, ha="center", va="bottom", bbox={"fc": "w", "ec": "none", "pad": 1.0, "alpha": 0.85}, zorder=8)
    h = [plt.Line2D([], [], ls="none", marker="s", ms=5, mfc=to_rgba(c_ad, 0.75), mec="none", label="AD model: Laplacian > 0"), plt.Line2D([], [], color="#0072B2", lw=0.9, label="traced hollows"),
         plt.Line2D([], [], ls="none", marker="o", ms=3.5, mfc="w", mec="k", mew=0.6, label="mapped heads"), plt.Line2D([], [], color="#F0E442", lw=0.9, label="transect 1")]
    fig.legend(handles=h, loc="upper right", bbox_to_anchor=(0.995, 0.999), ncol=4, frameon=False, handletextpad=0.4, columnspacing=1.2)
    fig.text(0.01, 0.992, "Where does AD put its hollows?", fontsize=ps.PT_AXIS, ha="left", va="top")
    rec["fig2"] = ps.save(fig, FIG_DIR, pdf_dir, "fig2_where_AD_puts_hollows")
    plt.close(fig)
    dump(json_ready(rec), out_path("post", "figs.json"))
    print(rec, flush=True)


if __name__ == "__main__":
    {"tables": tables, "figs": figs}[sys.argv[1]]()
