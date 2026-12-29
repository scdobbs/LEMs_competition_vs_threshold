#!/usr/bin/env python3
"""Addendum 43: the readings, the tables and the three figures, from <run>/measure/*.json, <run>/heads/heads.json and
<run>/grids/prediction.json. Nothing is solved or measured here.

Figure 1  TTV, against grid spacing, linear and nonlinear creep: (a) channel steepness / expected with the slope-limit
          prediction as a thin line; (b) median E with middle halves.
Figure 2  three sites x (relief, hillslope gradient, channel steepness), each divided by the lidar's or the expected value:
          the mixed model with linear and nonlinear creep on the 4 m grid, the two split models at 1 m (stored).
Figure 3  Figure B (a35g_pub.panel_b's steps) as a new file with the mixed model with nonlinear creep on its finest grid and the
          line area x slope2 = 876 m2.
Writes reports/v2/figures/a43/*.png (600 dpi), <run>/pub/ (PDFs, grayscale previews), <run>/post/{readings.json, tables.md}.
"""
from __future__ import annotations

import os
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a35_pubstyle as ps  # noqa: E402
from a43_common import (  # noqa: E402
    FIG_DIR,
    G1_MAX_SHARE,
    G2_RANGE,
    G3_MIN_RISE,
    G4_FACTOR,
    G5_RANGE,
    HEAD_C,
    READ_DX,
    SITE_NAME,
    SITES,
    SPACINGS,
    STORED_HEADS,
    dump,
    json_ready,
    load_json,
    out_path,
    rpath,
)

C_LIN, C_NL, C_LS, C_NS = ps.COLOR["AD"], "#E69F00", ps.COLOR["LS71"], ps.COLOR["NL71"]
NAME = {"linear": "Mixed model, linear creep", "nonlinear": "Mixed model, nonlinear creep", "LS": "Linear split model", "NL": "Nonlinear split model"}


def f2(x: Any, n: int = 2) -> str:
    return "n/a" if x is None else f"{x:,.{n}f}"


def at_target(row: dict[str, Any]) -> bool:
    return bool(row.get("nonlinear") and row["nonlinear"].get("at_target"))


def readings(M: dict[str, Any], H: dict[str, Any] | None) -> dict[str, Any]:
    R: dict[str, Any] = {}
    t = M["TTV"]["grids"]
    if at_target(t["1"]):
        s1, s2 = t["1"]["nonlinear"]["incision_share"], t["2"]["nonlinear"]["incision_share"]
        k1, k2 = t["1"]["nonlinear"]["study"]["steepness"]["ratio"], t["2"]["nonlinear"]["study"]["steepness"]["ratio"]
        R["G1"] = {"share_1m": s1, "share_2m": s2, "limit": G1_MAX_SHARE, "reading": "holds" if s1 <= G1_MAX_SHARE else "fails"}
        R["G2"] = {"steepness_1m": k1, "steepness_2m": k2, "range": list(G2_RANGE), "reading": "holds" if G2_RANGE[0] <= k1 <= G2_RANGE[1] else "fails"}
    else:
        st = t["1"]["nonlinear_run"]
        word = "PENDING" if st.get("state") == "running" else "UNREADABLE"
        R["G1"] = {"reading": word, "state": st}
        R["G2"] = {"reading": word, "state": st}
    for site in ("AP", "GM"):
        g = M[site]["grids"]
        ok8, ok4 = at_target(g["8"]), at_target(g[str(READ_DX)])
        q: dict[str, Any] = {}
        if ok8 and ok4:
            e8, e4 = g["8"]["nonlinear"]["study"]["E"]["median"], g["4"]["nonlinear"]["study"]["E"]["median"]
            q["G3"] = {"E_8m": e8, "E_4m": e4, "rise": e4 - e8, "limit": G3_MIN_RISE, "reading": "holds" if e4 - e8 >= G3_MIN_RISE else "fails"}
        else:
            q["G3"] = {"reading": "UNREADABLE", "S_c_reached": {d: g[d]["nonlinear_run"].get("last_accepted_S_c") for d in ("8", "4")}}
        if ok4:
            n = g["4"]["nonlinear"]
            rel, kst = n["relief_m"] / g["4"]["lidar"]["relief_m"], n["study"]["steepness"]["ratio"]
            pred = g["4"]["prediction"]["study"]["median"]
            q["G4"] = {"relief_ratio": rel, "steepness_ratio": kst, "factor": G4_FACTOR, "relief_half": bool(rel >= G4_FACTOR), "steepness_half": bool(kst >= G4_FACTOR),
                       "reading": "holds" if (rel >= G4_FACTOR and kst >= G4_FACTOR) else "fails"}
            q["G5"] = {"steepness_ratio": kst, "prediction": pred, "ratio": kst / pred, "range": list(G5_RANGE), "reading": "holds" if G5_RANGE[0] <= kst / pred <= G5_RANGE[1] else "fails"}
        else:
            q["G4"] = {"reading": "UNREADABLE"}
            q["G5"] = {"reading": "UNREADABLE"}
        R[site] = q
    n4 = t["4"]["nonlinear"]
    R["G5_TTV_seen_before"] = {"steepness_ratio": n4["study"]["steepness"]["ratio"], "prediction": t["4"]["prediction"]["study"]["median"],
                               "ratio": n4["study"]["steepness"]["ratio"] / t["4"]["prediction"]["study"]["median"]}
    if H and H.get("finest_nonlinear_grid"):
        d = str(H["finest_nonlinear_grid"])
        q = H["nonlinear"][d]
        R["H1"] = {"grid_m": int(d), "n_heads": q["n_heads"], "enclosed": q.get("enclosed"), "class": q.get("density_class"), "area": q.get("area_q"), "slope": q.get("slope_q")}
    return R


def tables(M: dict[str, Any], H: dict[str, Any] | None, R: dict[str, Any]) -> str:
    md: list[str] = []
    for site in SITES:
        g = M[site]["grids"]
        md += [f"**{SITE_NAME[site]}: measures 1 to 6.** Channel cells: study-area cells with D8 area of at least 10⁴ m², not held.\n",
               "| Grid (m) | Creep | S_c | Incision share | Mass closure | E, median (middle half) | Cells with E below 0; above 1 | Channel cells over 0.95 S_c: D8 slope; solver gradient | Slope-limit prediction | Channel steepness ÷ expected (lidar's) | "
               "Steepness ÷ prediction | Relief (m); lidar; ratio | Hillslope gradient ÷ lidar | Channel cells |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for d in SPACINGS[site]:
            row = g[str(d)]
            lid = row["lidar"]
            for key in ("linear", "nonlinear"):
                q = row.get(key)
                if q is None:
                    st = row["nonlinear_run"] if key == "nonlinear" else {"state": "not run"}
                    md.append(f"| {d} | {key} | | {st.get('state')}" + (f", lowest accepted S_c {st['last_accepted_S_c']:.3g}" if st.get("last_accepted_S_c") else "") + " | | | | | | | | | | |")
                    continue
                s = q["study"]
                pred = row["prediction"]["study"]["median"]
                lim = "n/a" if q["S_c"] is None else f"{s['at_limit_d8_slope']:.2f}; {s['at_limit_solver_gradient']:.2f}"
                sc = "none" if q["S_c"] is None else (f"{q['S_c']:.3f}" + ("" if q.get("at_target") else " (not the site's)"))
                md.append(f"| {d} | {key} | {sc} | {q['incision_share']:.3f} | {q['closure']:+.0e} | {s['E']['median']:.2f} ({s['E']['q25']:.2f} to {s['E']['q75']:.2f}) | {s['E_share_below_0']:.2f}; {s['E_share_above_1']:.2f} | {lim} | "
                          f"{pred:.2f} | {s['steepness']['ratio']:.2f} ({lid['study']['steepness'].get('ratio', float('nan')):.2f}) | {'n/a' if q['S_c'] is None else f2(s['steepness']['ratio'] / pred)} | "
                          f"{q['relief_m']:,.0f}; {lid['relief_m']:.0f}; {q['relief_m'] / lid['relief_m']:.2f} | {q['gradient'] / lid['gradient']:.2f} | {s['n_cells']:,} |")
        if "stored_1m" in M[site]:
            md += ["", "Split models at 1 m (stored): " + "; ".join(f"{NAME[k].lower()}: relief ÷ lidar {M[site]['stored_1m'][k]['relief_ratio']:.2f}, gradient ÷ lidar {M[site]['stored_1m'][k]['gradient_ratio']:.2f}, "
                                                                      f"steepness ÷ expected {M[site]['stored_1m'][k]['steepness_ratio']:.2f}" for k in ("LS", "NL")) + "."]
        md += ["", f"**{SITE_NAME[site]}: the nonlinear runs.**\n", "| Grid (m) | State | S_c reached | First rung | Solves (failed; flagged) | Newton iterations | Cells at the solver's clip | Core-hours |", "|---|---|---|---|---|---|---|---|"]
        for d in SPACINGS[site]:
            st = g[str(d)]["nonlinear_run"]
            if st.get("state") == "not run":
                md.append(f"| {d} | not run | | | | | | |")
            else:
                md.append(f"| {d} | {st['state']} | {f2(st.get('last_accepted_S_c'), 4)} | {f2(st.get('first_rung'), 2)} | {st['n_solves']} ({st['n_failed']}; {st['n_flagged']}) | {st['n_iter']} | "
                          f"{'n/a' if st.get('clip_share_all') is None else format(st['clip_share_all'], '.1%')} | {f2(st.get('core_h'), 2)} |")
        md.append("")
    if H:
        md += ["**Heads by the rule (area × slope² of at least 876 m² on 12 m blocks, unsnapped), Tennessee Valley.**\n",
               "| Surface | Grid (m) | Heads | Median area (m²) (middle half) | Median slope (middle half) | Median distance from the divide (m) (middle half) | F at 50 m | Share of the field heads' density enclosed by the contour through the median |",
               "|---|---|---|---|---|---|---|---|"]
        for k, val in STORED_HEADS.items():
            md.append(f"| {val[0]} (stored) | 1 | {val[1]} | {val[2]:,} | {val[3]:.2f} | {val[4]} | {val[5]:.2f} | |")
        for key, nm in (("nonlinear", "Mixed, nonlinear creep"), ("linear", "Mixed, linear creep"), ("lidar_grids", "Lidar of the grid")):
            for d in (1, 2, 4, 8):
                q = H[key].get(str(d))
                if not q:
                    continue
                if q.get("measured") is False:
                    md.append(f"| {nm} | {d} | {q['state']} | | | | | |")
                    continue
                if not q["n_heads"]:
                    md.append(f"| {nm} | {d} | 0 | | | | | |")
                    continue
                a, s, dd = q["area_q"], q["slope_q"], q["distance"]
                md.append(f"| {nm} | {d} | {q['n_heads']} | {a[1]:,.0f} ({a[0]:,.0f} to {a[2]:,.0f}) | {s[1]:.2f} ({s[0]:.2f} to {s[2]:.2f}) | {dd['median']:.0f} ({dd['q25']:.0f} to {dd['q75']:.0f}) | {q['F50']:.2f} | "
                          f"{q['enclosed']:.1%} ({q['density_class']}) |")
        md.append("")
    md += ["Readings: " + str(json_ready(R)), ""]
    return "\n".join(md)


# ----------------------------------------------------------------------------- figures

def fig1(M: dict[str, Any], pdf_dir: str) -> dict[str, str]:
    g = M["TTV"]["grids"]
    ds = [d for d in SPACINGS["TTV"]]
    fig, axes = plt.subplots(1, 2, figsize=(ps.W2, 7.4 * ps.CM))
    ax = axes[0]
    for key, col, mk, lab in (("linear", C_LIN, "^", "Linear creep"), ("nonlinear", C_NL, "v", "Nonlinear creep")):
        x = [d for d in ds if g[str(d)].get(key) and (key == "linear" or g[str(d)][key].get("at_target"))]
        y = [g[str(d)][key]["study"]["steepness"]["ratio"] for d in x]
        ax.plot(x, y, color=col, lw=ps.LW_DATA, marker=mk, ms=4.5, mec="w", mew=0.5, zorder=5)
        for xi, yi in zip(x, y, strict=True):
            ax.annotate(f"{yi:.3g}", (xi, yi), textcoords="offset points", xytext=(0, 5) if key == "linear" else (0, -5), ha="center", va="bottom" if key == "linear" else "top", fontsize=ps.PT_TICK, color="0.15")
        ax.annotate(lab, (x[-1], y[-1]), textcoords="offset points", xytext=(10, 2) if key == "linear" else (10, -2), ha="left", va="center", fontsize=ps.PT_LABEL, color=col)
    xp = ds
    yp = [g[str(d)]["prediction"]["study"]["median"] for d in xp]
    ax.plot(xp, yp, color="0.35", lw=0.5, zorder=3)
    ax.annotate("slope-limit prediction", (xp[0], yp[0]), textcoords="offset points", xytext=(0, 3), ha="left", va="bottom", fontsize=ps.PT_LABEL, color="0.35")
    ax.axhline(1.0, color="0.6", lw=0.5, ls=(0, (4, 2.5)), zorder=1)
    ax.annotate("expected (1)", (0.8, 1.0), textcoords="offset points", xytext=(0, 2), ha="left", va="bottom", fontsize=ps.PT_TICK, color="0.4")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.7, 40)
    ax.set_ylabel("Channel steepness ÷ expected")
    ax = axes[1]
    for key, col, mk, off in (("linear", C_LIN, "^", -0.02), ("nonlinear", C_NL, "v", 0.02)):
        x = [d for d in ds if g[str(d)].get(key) and (key == "linear" or g[str(d)][key].get("at_target"))]
        e = [g[str(d)][key]["study"]["E"] for d in x]
        xs = np.array(x) * 10 ** off
        ax.errorbar(xs, [q["median"] for q in e], yerr=[[q["median"] - q["q25"] for q in e], [q["q75"] - q["median"] for q in e]], color=col, ecolor=col, elinewidth=ps.LW_WHISKER, capsize=ps.CAP, capthick=ps.LW_WHISKER,
                    lw=ps.LW_DATA, marker=mk, ms=4.5, mec="w", mew=0.5, zorder=5)
        for xi, q in zip(xs, e, strict=True):
            ax.annotate(f"{q['median']:.2f}", (xi, q["median"]), textcoords="offset points", xytext=(5, -5), ha="left", va="top", fontsize=ps.PT_TICK, color="0.15")
    ax.axhline(0.0, color="0.6", lw=0.5, ls=(0, (4, 2.5)), zorder=1)
    ax.set_xscale("log")
    ax.set_ylabel("Share leaving a channel's catchment by creep, $\\mathit{E}$")
    for ax, letter in zip(axes, "AB", strict=True):
        ax.set_xticks(ds)
        ax.set_xticklabels([str(d) for d in ds])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlim(11.5, 0.7)
        ax.set_xlabel("Grid spacing (m), finer to the right")
        ps.panel_letter(ax, letter, dx=-0.17)
    fig.suptitle("Does nonlinear creep make the mixed model independent of the grid?", fontsize=ps.PT_PANEL, x=0.075, ha="left", y=0.985)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.135, top=0.88, wspace=0.26)
    out = ps.save(fig, FIG_DIR, pdf_dir, "fig1_does_nonlinear_creep_make_the_mixed_model_grid_independent")
    plt.close(fig)
    return out


def fig2(M: dict[str, Any], pdf_dir: str) -> dict[str, str]:
    cols = (("relief", "Relief ÷ lidar"), ("gradient", "Hillslope gradient ÷ lidar"), ("steepness", "Channel steepness ÷ expected"))
    rows = (("linear", C_LIN, "^"), ("nonlinear", C_NL, "v"), ("LS", C_LS, "o"), ("NL", C_NS, "s"))
    fig, axes = plt.subplots(3, 3, figsize=(ps.W2, 10.5 * ps.CM), sharex="col")
    for i, site in enumerate(SITES):
        g = M[site]["grids"][str(READ_DX)]
        lid = g["lidar"]
        vals: dict[str, dict[str, float | None]] = {}
        for key in ("linear", "nonlinear"):
            q = g.get(key)
            okq = q is not None and (key == "linear" or q.get("at_target"))
            vals[key] = {"relief": q["relief_m"] / lid["relief_m"], "gradient": q["gradient"] / lid["gradient"], "steepness": q["study"]["steepness"]["ratio"]} if okq else {"relief": None, "gradient": None, "steepness": None}
        for key in ("LS", "NL"):
            s = M[site]["stored_1m"][key]
            vals[key] = {"relief": s["relief_ratio"], "gradient": s["gradient_ratio"], "steepness": s["steepness_ratio"]}
        for j, (ck, title) in enumerate(cols):
            ax = axes[i, j]
            ax.axvline(1.0, color="0.6", lw=0.5, ls=(0, (4, 2.5)), zorder=1)
            for r, (key, col, mk) in enumerate(rows):
                x = vals[key][ck]
                y = len(rows) - 1 - r
                if x is None:
                    ax.text(1.15, y, "S_c not reached", fontsize=ps.PT_TICK, color="0.3", va="center")
                    continue
                ax.plot([1.0, x], [y, y], color=col, lw=ps.LW_WHISKER, zorder=3)
                ax.plot([x], [y], ls="none", marker=mk, ms=5.0, mfc=col, mec="w", mew=0.5, zorder=5)
                ax.annotate(f"{x:.3g}", (max(x, 1.0), y), textcoords="offset points", xytext=(5, 0), ha="left", va="center", fontsize=ps.PT_TICK, color="0.15")
            ax.set_xscale("log")
            ax.set_ylim(-0.6, len(rows) - 0.4)
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels([{"linear": "Mixed, linear creep (4 m)", "nonlinear": "Mixed, nonlinear creep (4 m)", "LS": "Linear split (1 m)", "NL": "Nonlinear split (1 m)"}[k] for k, _c, _m in rows][::-1] if j == 0 else [])
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(False)
            if i == 0:
                ax.set_title(title, fontsize=ps.PT_AXIS, pad=4)
            if j == 0:
                ax.annotate(SITE_NAME[site], (0.0, 1.0), xycoords="axes fraction", textcoords="offset points", xytext=(-100, 4), ha="left", va="bottom", fontsize=ps.PT_AXIS, fontweight="bold")
            if i == 2:
                ax.set_xlabel("ratio (log scale); 1 = the real landscape")
    for j in range(3):
        lo = min(a.dataLim.x0 for a in axes[:, j])
        hi = max(a.dataLim.x1 for a in axes[:, j])
        axes[0, j].set_xlim(min(lo, 1.0) / 1.5, hi * 2.6)
    fig.suptitle("Does the mixed model fail at all three sites under both creep laws?", fontsize=ps.PT_PANEL, x=0.012, ha="left", y=0.99)
    fig.subplots_adjust(left=0.215, right=0.985, bottom=0.085, top=0.89, wspace=0.12, hspace=0.42)
    out = ps.save(fig, FIG_DIR, pdf_dir, "fig2_does_the_mixed_model_fail_at_all_three_sites")
    plt.close(fig)
    return out


def fig3(H: dict[str, Any], pdf_dir: str) -> dict[str, str]:
    from a27_common import table1
    from a35g_pub import B_FRACS, B_GREYS, HEADS
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from scipy.stats import gaussian_kde
    rec = load_json(rpath("A35_RUN", "a35e", "final.json"))["sets"]
    t1 = table1()
    fig, ax = plt.subplots(figsize=(ps.W1, 8.0 * ps.CM))
    gx, gy = np.linspace(np.log10(0.05), np.log10(10.0), 320), np.linspace(np.log10(100.0), np.log10(3.0e5), 320)
    kde = gaussian_kde(np.vstack([np.log10(t1["tan"]), np.log10(t1["A"])]))
    X, Y = np.meshgrid(gx, gy)
    D = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
    v = np.sort(D.ravel())[::-1]
    cum = np.cumsum(v) / v.sum()
    lev = [float(v[np.searchsorted(cum, f)]) for f in B_FRACS] + [float(v[0]) * 1.001]
    ax.contourf(10 ** X, 10 ** Y, D, levels=lev, colors=list(B_GREYS), zorder=1)
    ax.plot(t1["tan"], t1["A"], ls="none", marker="o", ms=2.0, mfc="0.25", mec="none", zorder=3)
    s_line = np.geomspace(0.1, 6.0, 50)
    ax.plot(s_line, HEAD_C / s_line ** 2, color="k", lw=0.5, ls=(0, (4, 2.5)), zorder=4)
    ax.text(0.155, 4.3e4, "$\\mathit{A}\\,\\mathit{S}^{2}$ = 876 m$^{2}$", color="k", ha="left", va="bottom", fontsize=ps.PT_LABEL, rotation=-52, rotation_mode="anchor", zorder=9)
    for code, base, is_open in HEADS:
        r = rec[code]
        ps.whisker_marker(ax, tuple(r["slope_q"]), tuple(r["area_q"]), base, is_open=is_open, color=ps.COLOR["LID_heads"] if code == "LID" else None, z=7 if code == "LID" else 8)
    d = H.get("finest_nonlinear_grid")
    if d:
        q = H["nonlinear"][str(d)]
        x, y = tuple(q["slope_q"]), tuple(q["area_q"])
        ax.errorbar(x[1], y[1], xerr=[[x[1] - x[0]], [x[2] - x[1]]], yerr=[[y[1] - y[0]], [y[2] - y[1]]], ecolor=C_NL, elinewidth=ps.LW_WHISKER, capsize=ps.CAP, capthick=ps.LW_WHISKER, ls="none", marker="none", zorder=9)
        ax.plot([x[1]], [y[1]], ls="none", marker="v", ms=5.6, mfc=C_NL, mec="k", mew=0.5, zorder=10)
        ax.annotate(f"Mixed, nonlinear\ncreep ({d} m grid)", (x[1], y[1]), textcoords="offset points", xytext=NL_LABEL_OFFSET, ha=NL_LABEL_HA, va="center", fontsize=ps.PT_LABEL, color="#9a6a00", linespacing=1.05, zorder=11)
    ps.log_axes(ax, plain_x=(0.2, 0.5, 1.0, 2.0, 5.0))
    ax.set_xlim(0.13, 5.0)
    ax.set_ylim(200.0, 6.0e4)
    ax.set_xlabel(r"Slope, $\mathit{S}$ (m m$^{-1}$)")
    ax.set_ylabel(r"Drainage area, $\mathit{A}$ (m$^{2}$)")
    f = ps.PT_LABEL
    ax.text(0.30, 7400.0, "Nonlinear split", color=ps.COLOR["NL71"], ha="right", va="center", fontsize=f, zorder=9)
    ax.text(0.33, 3700.0, "Real landscape", color=ps.COLOR["LID_heads"], ha="right", va="center", fontsize=f, zorder=9)
    ax.text(0.97, 900.0, "Linear split", color=ps.COLOR["LS71"], ha="right", va="top", fontsize=f, zorder=9)
    ax.text(1.42, 430.0, "Mixed, linear creep", color=ps.COLOR["AD"], ha="left", va="center", fontsize=f, zorder=9)
    ax.text(2.03, 2250.0, "Mixed, linear creep,\nPéclet rule", color=ps.COLOR["AD"], ha="center", va="bottom", fontsize=f, zorder=9, linespacing=1.05)
    hs = [Line2D([], [], ls="none", marker="o", ms=2.0, mfc="0.25", mec="none")] + [Patch(facecolor=c, edgecolor="none") for c in B_GREYS[::-1]]
    leg = ax.legend(hs, [f"field head ({t1['A'].size})", "50 % of field heads", "75 %", "95 %"], loc="upper right", frameon=False, fontsize=ps.PT_TICK, handlelength=1.2, handleheight=0.8, labelspacing=0.3, borderpad=0.1, borderaxespad=0.2,
                    handletextpad=0.5)
    leg.set_zorder(9)
    ax.set_title("Where do the models start their channels?", fontsize=ps.PT_PANEL, loc="left", pad=5)
    fig.subplots_adjust(left=0.155, right=0.975, bottom=0.13, top=0.92)
    out = ps.save(fig, FIG_DIR, pdf_dir, "fig3_where_do_the_models_start_their_channels")
    plt.close(fig)
    return out


NL_LABEL_OFFSET, NL_LABEL_HA = (-4, -26), "right"      # set after looking at the render


def main() -> None:
    font = ps.apply()
    os.makedirs(FIG_DIR, exist_ok=True)
    pdf_dir = os.path.dirname(out_path("pub", "x"))
    M = {s: load_json(out_path("measure", f"{s}.json")) for s in SITES}
    hp = out_path("heads", "heads.json")
    H = load_json(hp) if os.path.exists(hp) else None
    R = readings(M, H)
    dump(json_ready(R), out_path("post", "readings.json"))
    md = tables(M, H, R)
    with open(out_path("post", "tables.md"), "w") as fh:
        fh.write(md + "\n")
    print(md, flush=True)
    files = {"fig1": fig1(M, pdf_dir), "fig2": fig2(M, pdf_dir)}
    if H:
        files["fig3"] = fig3(H, pdf_dir)
    dump(json_ready({"font": font, "files": files}), out_path("post", "figures.json"))
    for val in files.values():
        print(val["png"], flush=True)


if __name__ == "__main__":
    main()
