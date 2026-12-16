#!/usr/bin/env python3
"""Addendum 37, directive section 3: Table 1 (and the supporting tables) and Figures 1 and 2 from <run>/measure/dx*.json.

  tables   <run>/post/tables.json, tables.md: Table 1 (one row per run), Table 2 (checks on the steepness measure), Table 3 (hillslope
           gradient / lidar and the channel-cell and clipped shares at every grid), Table 4 (the continuation record), the readings
           F-2 and F-5 (directive section 5, fixed in a37_common before any result).
  figs     reports/v2/figures/a37/fig1_steepness_vs_grid.png  "Does Hergarten's fix converge with nonlinear creep?"
           reports/v2/figures/a37/fig2_hillslopes.png         "Which models get the hillslopes right?"
           PDFs and grayscale previews go to <run>/pub/ (no PDFs in the repo). Style: a35_pubstyle.py.
usage: a37_post.py tables|figs [suffix]     (paste a37-3: suffix _a37_3 writes tables_a37_3.* and fig*_a37_3.png; the first report's files stay)
"""
from __future__ import annotations

import math
import os
import sys
from typing import Any

import numpy as np

from a37_common import F2_AT_1M, F2_VARIATION, F5_TOL, FIG_DIR, LIDAR_SPREAD, MODELS, REUSED, S_C, SPACINGS, dump, json_ready, load_json, out_path

SUFFIX = sys.argv[2] if len(sys.argv) > 2 else ""
ORDER = ["H5000", "H10000", "NSmin", "plain", "A5_5000", "A5_10000", "split"]      # NS (net_C as it is) was dropped by paste a37-2


def fmt(x: float | None, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return ""
    if abs(x) >= 100:
        return f"{x:,.0f}"
    if abs(x) >= 10:
        return f"{x:.1f}"
    return f"{x:.{nd}f}"


def pct(x: float | None) -> str:
    return "" if x is None else (f"{100 * x:.2f} %" if x >= 1e-4 or x == 0 else f"{100 * x:.4f} %")


def tables() -> None:
    Mx = {d: load_json(out_path("measure", f"dx{d}.json")) for d in SPACINGS}
    rows: dict[str, Any] = {}
    for key in ORDER + ["lidar"]:
        per = {d: Mx[d]["rows"].get(key) for d in SPACINGS}
        if all(v is None for v in per.values()):
            continue
        have = [d for d in SPACINGS if per[d] is not None]
        name = per[have[0]]["name"]
        new = key in MODELS
        sc = {d: per[d].get("S_c") for d in have} if new else {}
        at_target = {d: (not new) or (per[d] is not None and abs(per[d]["S_c"] - S_C) < 1e-12) for d in SPACINGS}
        ratio = {d: per[d]["steepness"].get("ratio") for d in have}
        row: dict[str, Any] = {"name": name, "new": new, "role": MODELS[key]["role"] if new else ("reference" if key == "lidar" else "reused from Addendum 36, not rerun"), "ratio": ratio, "S_c": sc, "at_target": at_target,
                               "all_at_target": bool(all(at_target.values())), "ratio_median": {d: per[d]["steepness"].get("ratio_median") for d in have},
                               "ratio_on_network": {d: per[d]["steepness"]["on_network"]["ratio"] for d in have},
                               "n_dropped": {d: [per[d]["steepness"]["n_nonpositive"], per[d]["steepness"]["n_cells"]] for d in have},
                               "gradient_ratio": {d: per[d]["gradient_ratio"] for d in have}, "relief": {d: per[d]["relief_m"] for d in have}, "ladder": {d: per[d].get("ladder") for d in have}}
        if len(have) == 4 and all(v is not None for v in ratio.values()):
            r = [ratio[d] for d in SPACINGS]
            var = max(r) / min(r)
            row["F2"] = {"max_over_min": var, "varies_lt_20pct": bool(var < F2_VARIATION), "at_1m_within_20pct": bool(F2_AT_1M[0] <= ratio[1] <= F2_AT_1M[1]),
                         "holds": bool(var < F2_VARIATION and F2_AT_1M[0] <= ratio[1] <= F2_AT_1M[1]), "within_lidar_spread": bool(all(LIDAR_SPREAD[0] <= v <= LIDAR_SPREAD[1] for v in r)),
                         "log_slope_1_to_8": math.log(ratio[8] / ratio[1]) / math.log(8.0), "evaluated_at_target_S_c": row["all_at_target"]}
        q1 = per.get(1)
        if q1 is not None:
            g, c = q1["gradient_ratio"], q1.get("crest_ratio")
            row["at_1m"] = {"relief_m": q1["relief_m"], "gradient_ratio": g, "crest_ratio": c, "crest_ci68_ratio": q1.get("crest_ci68_ratio"), "n_crest": q1.get("n_crest"), "few_crests": q1.get("few_crests"),
                            "S_c": q1.get("S_c"), "F5": None if key == "lidar" else {"gradient_within_10pct": bool(abs(g - 1) <= F5_TOL), "curvature_within_10pct": bool(c is not None and abs(c - 1) <= F5_TOL),
                                                                                    "holds": bool(abs(g - 1) <= F5_TOL and c is not None and abs(c - 1) <= F5_TOL), "evaluated_at_target_S_c": bool(at_target[1])}}
        if new:
            row["clip"] = {d: per[d]["clip"] for d in have}
            row["solve"] = {d: {q: per[d][q] for q in ("status", "verdict_last", "rel_residual", "mass_rel_error", "n_iter_total", "solve_wall_s", "steps", "n_channel", "n_channel_under_A_min", "n_removed_min_area")} for d in have}
        lab = {d: per[d].get("label") for d in have if per[d].get("label")}
        if lab:
            row["label"] = lab
        rows[key] = row
    T = {"rows": rows, "order": [k for k in ORDER if k in rows], "S_c": S_C, "F2_variation": F2_VARIATION, "F2_at_1m": F2_AT_1M, "F5_tol": F5_TOL, "lidar_spread": LIDAR_SPREAD}
    # expectation 3: the primary against the controls at 1 m
    cmp_: dict[str, Any] = {}
    for ctl in ("NSmin",):
        if "H5000" in rows and ctl in rows and "at_1m" in rows["H5000"] and "at_1m" in rows[ctl]:
            a, b = rows["H5000"]["at_1m"], rows[ctl]["at_1m"]
            cmp_[ctl] = {q: (a[q] / b[q] if (a[q] and b[q]) else None) for q in ("relief_m", "gradient_ratio", "crest_ratio")} | {"control_S_c": b["S_c"], "primary_S_c": a["S_c"]}
    T["primary_over_control_1m"] = cmp_
    dump(json_ready(T), out_path("post", f"tables{SUFFIX}.json"))

    L: list[str] = []

    def cell_ratio(row: dict, d: int) -> str:
        v = row["ratio"].get(d)
        if v is None:
            return "not reached"
        return fmt(v) + ("" if row["at_target"][d] else f" (S_c {row['S_c'][d]:.3g})")

    L.append("**Table 1.**\n")
    L.append("| run | role | δ = 1 m | 2 m | 4 m | 8 m | largest ÷ smallest | F-2 | within the lidar's spread (0.92 to 1.12) | relief at 1 m (m) | hillslope gradient ÷ lidar at 1 m | crest curvature ÷ lidar at 1 m | F-5 | cells at the clip at 1 m, excluding those beside a channel or held cell (all cells) | last accepted S_c where a grid stopped early |")
    L.append("|" + "---|" * 15)
    for key in T["order"] + ["lidar"]:
        r = rows[key]
        f2 = r.get("F2")
        a1 = r.get("at_1m") or {}
        f5 = a1.get("F5")
        early = "; ".join(f"{d} m: {r['S_c'][d]:.3g}" for d in SPACINGS if r["new"] and d in r["S_c"] and not r["at_target"][d])
        clip1 = r.get("clip", {}).get(1)
        cur = "too few crests" + (f" ({a1.get('n_crest')} cells)" if a1.get("n_crest") is not None else "") if a1.get("few_crests") else fmt(a1.get("crest_ratio"))
        note2 = "" if (f2 is None or f2["evaluated_at_target_S_c"]) else " (not all grids at S_c 0.50)"
        L.append(f"| {r['name']} | {r['role']} | " + " | ".join(cell_ratio(r, d) for d in SPACINGS) + f" | {fmt(f2['max_over_min']) if f2 else ''} | "
                 + ("" if key == "lidar" or f2 is None else ("holds" if f2["holds"] else "fails") + note2) + f" | {'' if key == 'lidar' or f2 is None else ('yes' if f2['within_lidar_spread'] else 'no')} | {fmt(a1.get('relief_m'))} | {fmt(a1.get('gradient_ratio'))} | {cur} | "
                 + ("" if not f5 else ("holds" if f5["holds"] else "fails") + ("" if f5["evaluated_at_target_S_c"] else f" (at S_c {a1['S_c']:.3g})")) + f" | {(pct(clip1['share_excluding']) + ' (' + pct(clip1['share_all']) + ')') if clip1 else ''} | {early} |")
    L.append("\n**Table 2.**\n")
    L.append("| run | on the split network's cells only: 1 m | 2 m | 4 m | 8 m | median of S·A^m ÷ k_s: 1 m | 2 m | 4 m | 8 m | cells with S ≤ 0 dropped: 1 m | 2 m | 4 m | 8 m |")
    L.append("|" + "---|" * 13)
    for key in T["order"]:
        r = rows[key]
        L.append(f"| {r['name']} | " + " | ".join(fmt(r["ratio_on_network"].get(d)) for d in SPACINGS) + " | " + " | ".join(fmt(r["ratio_median"].get(d)) for d in SPACINGS) + " | "
                 + " | ".join((f"{r['n_dropped'][d][0]:,} of {r['n_dropped'][d][1]:,}" if d in r["n_dropped"] else "") for d in SPACINGS) + " |")
    L.append("\n**Table 3.**\n")
    L.append("| run | hillslope gradient ÷ lidar: 1 m | 2 m | 4 m | 8 m | study-area cells with A ≥ A_c: 1 m | 2 m | 4 m | 8 m | at the clip, excluding cells beside a channel or held cell (all cells): 1 m | 2 m | 4 m | 8 m |")
    L.append("|" + "---|" * 13)
    for key in T["order"]:
        r = rows[key]
        lab, clip = r.get("label", {}), r.get("clip", {})
        L.append(f"| {r['name']} | " + " | ".join(fmt(r["gradient_ratio"].get(d)) + ("" if r["at_target"][d] or d not in r["gradient_ratio"] else f" (S_c {r['S_c'][d]:.3g})") for d in SPACINGS) + " | "
                 + " | ".join((pct(lab[d]["share_labeled"]) if d in lab else "") for d in SPACINGS) + " | "
                 + " | ".join((f"{pct(clip[d]['share_excluding'])} ({pct(clip[d]['share_all'])})" if d in clip else "") for d in SPACINGS) + " |")
    L.append("\n**Table 4.**\n")
    L.append("| run | δ (m) | ladder | S_c step | rung aimed at (step halvings) | verdict | Newton stop | iterations | relative residual | mass-balance error | at the clip, excluding (all) | wall time (s) |")
    L.append("|" + "---|" * 12)
    for key in [k for k in T["order"] if rows[k]["new"]]:
        r = rows[key]
        for d in SPACINGS:
            for s in r.get("solve", {}).get(d, {}).get("steps", []):
                L.append(f"| {r['name']} | {d} | {'first' if rows[key]['ladder'][d] == 1 else 'a37-2'} | {s['S_c']:.4g} | {'' if s.get('target') is None else format(s['target'], '.4g') + ' (' + str(s['halvings']) + ')'} | {s['verdict'].replace('_', ' and ') if s['verdict'] == 'accepted_flagged' else s['verdict']} | {s['stop_reason'].replace('_', ' ')} | {s['n_iter']} | {s['rel_residual']:.1e} | {s['mass_rel_error']:+.1e} | "
                         f"{pct(s['clip_excluding'])} ({pct(s['clip_all'])}) | {s['wall_s']:,.0f} |")
    # ---- paste a37-2: both ladders, and the starting surfaces' gradients
    def last_acc(sub: str, model: str, d: int) -> dict[str, Any] | None:
        pth = out_path(sub, f"{model}_dx{d}.json")
        if not os.path.exists(pth):
            return None
        r = load_json(pth)
        acc = [q for q in r["steps"] if q["verdict"] != "failed"]
        fail = [q for q in r["steps"] if q["verdict"] == "failed"]
        return {"status": r["status"], "last_accepted_S_c": acc[-1]["S_c"] if acc else None, "reached": bool(r.get("reached_target")), "n_solves": len(r["steps"]), "n_failed": len(fail),
                "n_iter": int(sum(q["n_iter"] for q in r["steps"])), "wall_s": float(sum(q["wall_s"] for q in r["steps"])), "first_rung": (r.get("rungs") or [None])[0], "failed_rung": r.get("failed_rung")}

    both = {m_: {d: {"first": last_acc("solve", m_, d), "a37_2": last_acc("solve2", m_, d)} for d in SPACINGS} for m_ in ("H5000", "H10000", "NS", "NSmin")}
    start = {m_: {d: (load_json(out_path("start", f"{m_}_dx{d}.json"))["start_gradient"] if os.path.exists(out_path("start", f"{m_}_dx{d}.json")) else None) for d in SPACINGS} for m_ in ("H5000", "H10000", "NS", "NSmin")}
    T["both_ladders"], T["start_gradient"] = both, start
    dump(json_ready(T), out_path("post", f"tables{SUFFIX}.json"))

    def la(q: dict[str, Any] | None) -> str:
        if q is None:
            return "not run"
        if q["reached"]:
            return "0.50"
        w = {"stopped_failed_step": "stopped", "stopped_by_guard": "stopped by the cost guard", "running": "not finished"}.get(q["status"], q["status"])
        return (f"{q['last_accepted_S_c']:.3g}" if q["last_accepted_S_c"] else "none") + f" ({w})"

    L.append("\n**Table 5.**\n")
    L.append("| run | δ (m) | last accepted S_c, first ladder | last accepted S_c, a37-2 ladder | first rung of the a37-2 ladder | solves (not accepted) on the a37-2 ladder | Newton iterations | wall time (s) |")
    L.append("|" + "---|" * 8)
    for m_ in ("H5000", "H10000", "NS", "NSmin"):
        for d in SPACINGS:
            b2 = both[m_][d]["a37_2"]
            L.append(f"| {MODELS[m_]['plain']} | {d} | {la(both[m_][d]['first'])} | {'dropped' if m_ == 'NS' else la(b2)} | {'' if not b2 or not b2['first_rung'] else format(b2['first_rung'], '.3f')} | "
                     f"{'' if not b2 else str(b2['n_solves']) + ' (' + str(b2['n_failed']) + ')'} | {'' if not b2 else b2['n_iter']} | {'' if not b2 else format(b2['wall_s'], ',.0f')} |")
    L.append("\n**Table 6.**\n")
    L.append("| starting surface | δ (m) | largest gradient, all cells | 99.9th percentile, all cells | largest, excluding cells beside a channel or held cell | 99.9th percentile, excluding |")
    L.append("|" + "---|" * 6)
    sname = {"H5000": "Hergarten's fix with linear diffusion, A_c = 5,000 m²", "H10000": "Hergarten's fix with linear diffusion, A_c = 10,000 m²", "NS": "Linear split model on the lidar's network as it is (dropped control's start)",
             "NSmin": "Linear split model on the lidar's network less its cells under A_min"}
    for m_ in ("H5000", "H10000", "NS", "NSmin"):
        for d in SPACINGS:
            g = start[m_][d]
            if g:
                L.append(f"| {sname[m_]} | {d} | {g['all']['max']:.3f} | {g['all']['p999']:.3f} | {g['excluding']['max']:.3f} | {g['excluding']['p999']:.3f} |")
    open(out_path("post", f"tables{SUFFIX}.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(json_ready(T["primary_over_control_1m"]))


# ----------------------------------------------------------------------------- figures

def figs() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import a35_pubstyle as ps
    font = ps.apply()
    os.makedirs(FIG_DIR, exist_ok=True)
    pdf_dir = os.path.dirname(out_path("pub", "x"))
    T = load_json(out_path("post", f"tables{SUFFIX}.json"))
    R = T["rows"]
    sp = [str(d) for d in SPACINGS]
    # key: (color, linestyle, marker, label). Color = the model family, solid = nonlinear creep, dashed = linear diffusion
    style = {"plain": ("#D55E00", "--", "^", "Plain AD"),
             "A5_5000": ("0.0", "--", "X", "Hergarten's fix, linear diffusion"),
             "H5000": ("0.0", "-", "X", "Hergarten's fix, nonlinear creep"),
             "split": ("#0072B2", "--", "o", "Linear split model"),
             "NSmin": ("#0072B2", "-", "o", "Nonlinear split model")}
    rec: dict[str, Any] = {"font": font}

    # ---- Figure 1: (a) every run, log axis; (b) the runs near 1, linear axis
    fig = plt.figure(figsize=(ps.W2, 9.6 * ps.CM))
    axa = fig.add_axes([0.075, 0.30, 0.38, 0.60])
    axb = fig.add_axes([0.565, 0.30, 0.42, 0.60])
    ps.log_axes(axa, plain_x=(1, 2, 4, 8))
    axb.set_xscale("log")
    axb.set_xticks(list(SPACINGS))
    axb.set_xticklabels([str(d) for d in SPACINGS])
    axb.minorticks_off()
    handles = []
    partial = False
    for ax in (axa, axb):
        ax.axhspan(0.8, 1.2, color="0.92", zorder=0, lw=0)
        ax.axhline(1.0, color="0.6", lw=ps.LW_AXIS, zorder=1)
        for key, (c, ls, mk, lab) in style.items():
            if key not in R or (ax is axb and key == "plain"):
                continue
            r = R[key]
            ds = [d for d in sp if r["ratio"].get(d) is not None]
            full = [d for d in ds if r["at_target"][d]]
            early = [d for d in ds if not r["at_target"][d]]
            (h,) = ax.plot([int(d) for d in full], [r["ratio"][d] for d in full], ls=ls, color=c, lw=ps.LW_DATA, marker=mk, ms=4.4, mfc=c if ls == "-" else "w", mec=c, mew=0.8, zorder=5 if key == "H5000" else 4, label=lab)
            if ax is axa:
                handles.append(h)
            if early:
                partial = True
                ax.plot([int(d) for d in early], [r["ratio"][d] for d in early], ls="none", marker=mk, ms=5.2, mfc="0.65", mec=c, mew=0.8, zorder=6)
                if ax is axb:
                    for d in early:
                        ax.annotate(f"S$_c$ {r['S_c'][d]:.3g}", (int(d), r["ratio"][d]), xytext=(7, -9), textcoords="offset points", fontsize=ps.PT_TICK - 0.5, color=c)
        lid = R["lidar"]
        (h,) = ax.plot(SPACINGS, [lid["ratio"][d] for d in sp], ls="none", marker="_", ms=8, mew=1.3, color="0.45", zorder=3, label="Lidar, measured the same way")
        ax.set_xlim(0.85, 9.5)
        ax.set_xlabel("Grid spacing δ (m)")
    handles.append(h)
    axb.set_ylim(0.78, 1.34)
    axa.set_ylabel("Channel steepness ÷ U/K₀")
    axa.set_title("Does Hergarten's fix converge with nonlinear creep?", fontsize=ps.PT_AXIS, loc="left", pad=4)
    axb.set_title("The same, without plain AD", fontsize=ps.PT_TICK + 0.5, loc="left", pad=4)
    axb.text(9.3, 0.805, "shaded: within 20 % of 1", fontsize=ps.PT_TICK, color="0.35", va="bottom", ha="right")
    if partial:
        handles.append(plt.Line2D([], [], ls="none", marker="X", ms=5.2, mfc="0.65", mec="0.0", mew=0.8, label="Gray marker: stopped by the cost limit before S$_c$ = 0.50, at the S$_c$ shown"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=ps.PT_TICK, handlelength=3.2, labelspacing=0.5, ncol=3, columnspacing=1.6)
    rec["fig1"] = ps.save(fig, FIG_DIR, pdf_dir, "fig1_steepness_vs_grid" + SUFFIX)
    plt.close(fig)

    # ---- Figure 2
    fig = plt.figure(figsize=(ps.W2, 8.6 * ps.CM))
    ax = fig.add_axes([0.075, 0.13, 0.47, 0.77])
    lo, hi = 1 - T["F5_tol"], 1 + T["F5_tol"]
    ax.add_patch(plt.Rectangle((lo, lo), hi - lo, hi - lo, fc="0.90", ec="none", zorder=0))
    ax.plot([1], [1], ls="none", marker="D", ms=5.5, mfc="0.0", mec="0.0", zorder=6)
    handles = [plt.Line2D([], [], ls="none", marker="D", ms=5.5, mfc="0.0", mec="0.0", label="Real landscape (lidar)")]
    xs, ys, nocurv = [1.0], [1.0], []
    for key, (c, ls, mk, lab) in style.items():
        if key not in R or "at_1m" not in R[key]:
            continue
        a1 = R[key]["at_1m"]
        g, cr = a1["gradient_ratio"], a1["crest_ratio"]
        early = R[key]["new"] and not R[key]["at_target"]["1"]
        lab2 = lab + (f"\n(stopped by the cost limit at S$_c$ {a1['S_c']:.3g})" if early else "")
        if cr is None:
            nocurv.append((key, g, c, mk, lab2))
            continue
        ci = a1.get("crest_ci68_ratio")
        if ci:
            ax.plot([g, g], ci, color=c, lw=ps.LW_WHISKER, zorder=4)
        ax.plot([g], [cr], ls="none", marker=mk, ms=5.5, mfc="0.65" if early else (c if ls == "-" else "w"), mec=c, mew=0.9, zorder=5)
        handles.append(plt.Line2D([], [], ls="none", marker=mk, ms=5.5, mfc="0.65" if early else (c if ls == "-" else "w"), mec=c, mew=0.9, label=lab2))
        xs.append(g)
        ys.append(cr)
        if ci:
            ys += list(ci)
    xmax = max(xs) * 1.12
    ax.set_xlim(min(0.8, min(xs) - 0.1), max(xmax, 1.3))
    y0, y1 = min(0.8, min(ys) - 0.08), max(1.2, max(ys) + 0.08)
    ax.set_ylim(y0, y1)
    for key, g, c, mk, lab2 in nocurv:
        inside = g <= ax.get_xlim()[1]
        x = g if inside else ax.get_xlim()[1]
        ax.annotate(f"{lab2}: gradient {g:.2f} × the lidar's,\ntoo few crests for a curvature value", (x, y0), xytext=(-6, 14), textcoords="offset points", ha="right", va="bottom", fontsize=ps.PT_TICK, color=c,
                    arrowprops={"arrowstyle": "->", "color": c, "lw": 0.6, "shrinkA": 0, "shrinkB": 0} if not inside else None)
        if inside:
            ax.plot([g], [y0], ls="none", marker=mk, ms=5.5, mfc="w", mec=c, mew=0.9, zorder=5, clip_on=False)
    ax.axvline(1.0, color="0.6", lw=ps.LW_AXIS, zorder=1)
    ax.axhline(1.0, color="0.6", lw=ps.LW_AXIS, zorder=1)
    ax.set_xlabel("Hillslope gradient ÷ the lidar's (1 m)")
    ax.set_ylabel("Crest curvature ÷ the lidar's (1 m)")
    ax.set_title("Which models get the hillslopes right?", fontsize=ps.PT_AXIS, loc="left", pad=4)
    ax.text(hi + 0.01, lo, "shaded: both within 10 %", fontsize=ps.PT_TICK, color="0.35", va="bottom", ha="left")
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.56, 0.56), frameon=False, fontsize=ps.PT_TICK, labelspacing=0.7)
    rec["fig2"] = ps.save(fig, FIG_DIR, pdf_dir, "fig2_hillslopes" + SUFFIX)
    plt.close(fig)
    dump(json_ready(rec), out_path("post", f"figs{SUFFIX}.json"))
    print(rec)


if __name__ == "__main__":
    _ = (np, REUSED)
    {"tables": tables, "figs": figs}[sys.argv[1]]()
