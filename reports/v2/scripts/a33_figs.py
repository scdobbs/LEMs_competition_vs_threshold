#!/usr/bin/env python3
"""Addendum 33: the five figures of directive section 3 (titles are questions; captions "How to read" / "What it shows"; numbers in
the captions; the better direction said; maps on the 1 m hillshade lit from the north-west with a scale bar and a north arrow).
Captions to <A33 run>/post/captions.json. usage: a33_figs.py [--only 1 2 ...]
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a23_common import dump, load_json  # noqa: E402
from a29_common import TOL_M  # noqa: E402
from a33_common import DXS, FIG_DIR, PLAIN, out_path  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8, "figure.titlesize": 12})
CAPTIONS: dict[str, dict[str, str]] = {}
HEAD_C = "#e6550d"
NEW_C = "#1f78b4"
SHORT = {"OBS": "Real landscape,\narea × slope² rule (876 m²)", "OBS453": "Real landscape,\narea × slope² rule (453 m²)", "OBSR": "Real landscape,\nincision-to-diffusion rule",
         "AD1": "AD model,\nshare-of-uplift rule", "ADR": "AD model,\nincision-to-diffusion rule", "ADAS": "AD model,\narea × slope² rule (876 m²)",
         "SCF": "Linear split model,\nself-consistent, K and D held", "NL1": "Nonlinear split model,\none pass", "NLS": "Nonlinear split model, one pass,\nwith the minimum-area rule"}
for _dx in DXS:
    SHORT[f"AD1_dx{_dx}"] = f"AD model at {_dx} m,\nshare-of-uplift rule"
    SHORT[f"ADR_dx{_dx}"] = f"AD model at {_dx} m,\nincision-to-diffusion rule"


def one(s: str) -> str:
    return s.replace("\n", " ")


def save(fig, name: str, how: str, what: str, fontsize: float = 8.5, dpi: int = 160) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.text(0.01, -0.01, f"How to read: {how}\nWhat it shows: {what}", ha="left", va="top", fontsize=fontsize, wrap=True, transform=fig.transFigure)
    path = os.path.join(FIG_DIR, name)
    for sc in (1.0, 0.8, 0.6, 0.45):
        fig.savefig(path, dpi=int(dpi * sc), bbox_inches="tight", facecolor="white")
        if os.path.getsize(path) <= 5_000_000:
            break
    plt.close(fig)
    CAPTIONS[name] = {"how": how, "what": what}


def fig1() -> None:
    ru = load_json(out_path("heads", "rules.json"))
    z = np.load(out_path("heads", "ratio.npz"))
    inside = z["inside"]
    mr_all, r_all = z["MR_lidar"][inside], z["R_lidar"][inside]
    mh = np.array([q["MR"] for q in ru["per_head"]], dtype=float)
    mh = mh[~np.isnan(mh)]
    pc = ru["percentiles"]
    fin_all = mr_all[np.isfinite(mr_all)]
    lo = 10 ** np.floor(np.log10(max(min(np.nanmin(fin_all[fin_all > 0]), np.min(mh[mh > 0])), 1e-4)))
    hi = 10 ** np.ceil(np.log10(max(np.percentile(fin_all, 99.9), np.max(mh[np.isfinite(mh)]))))
    edges = np.geomspace(lo, hi, 61)

    def clip(v):
        v = np.asarray(v, dtype=float)
        return np.clip(np.where(np.isposinf(v), hi, v), lo, hi * 0.999)

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.6), sharex=True, gridspec_kw={"height_ratios": [1, 1.25]})
    ax = axes[0]
    ax.hist(clip(mh), bins=edges, color=HEAD_C, alpha=0.85, zorder=3)
    ax.plot(clip(mh), np.full(mh.size, -0.35), "|", color="k", ms=9, zorder=4, clip_on=False)
    ax.set_ylabel("mapped heads")
    ax.set_title("the 67 mapped heads (Steve's picks), on the lidar")
    ax = axes[1]
    ok_r = r_all[~np.isnan(r_all)]
    ax.hist(clip(mr_all[~np.isnan(mr_all)]), bins=edges, color="0.55", zorder=3, label="upstream maximum of the ratio (what the rule uses)")
    ax.hist(clip(ok_r), bins=edges, histtype="step", color="k", lw=1.1, zorder=4, label="the ratio at the block itself")
    ax.set_ylabel("12 m lidar blocks inside the study area")
    ax.set_title("every 12 m lidar block inside the M&D study area")
    ax.legend(loc="upper right")
    ax.set_xlabel("incision-to-diffusion ratio R = K A^m S / (D |∇²z|), with the AD model's fitted K and D at 1 m (logarithmic axis; values off the axis are drawn in the end bins)")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        ax.grid(color="0.93", zorder=0)
        ax.axvline(ru["R_cal"], color="k", lw=1.8, zorder=5)
        for k in ("p25", "p75"):
            ax.axvline(pc[k], color="k", lw=1.1, ls="--", zorder=5)
        for k in ("p5", "p95"):
            ax.axvline(min(pc[k], hi * 0.999), color="k", lw=1.0, ls=":", zorder=5)
    fig.suptitle("Where do the mapped heads sit in incision-to-diffusion ratio?", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    lb = ru["lidar_blocks_inside"]
    f1 = ru["fits"]["1"]
    how = ("The ratio R compares the AD model's incision term with its diffusion term at a place, both computed on the head rule's 12 m lidar blocks with the AD model's fitted K and D; a large R means incision "
           "dominates. Top: the upstream maximum of R at the block of each mapped head (orange bars; black ticks are the single heads). Bottom: the same quantity at every 12 m block inside the study area (grey), and R "
           "at the block itself (black outline). The solid vertical line is the calibrated threshold R_cal, the median over the mapped heads; dashed lines are the 25th and 75th percentiles and dotted lines the 5th and "
           "95th. A channel starts where the upstream maximum first reaches R_cal. The axis is logarithmic. Neither direction is better: the figure shows where the calibration sits.")
    what = (f"R_cal = {ru['R_cal']:.3g} (middle half {pc['p25']:.3g} to {pc['p75']:.3g}; 5th to 95th percentile {pc['p5']:.3g} to {pc['p95']:.3g}) from {ru['n_heads_defined']} of 67 heads"
            + (f"; heads with no value: {', '.join(str(x) for x in ru['heads_undefined'])}" if ru["heads_undefined"] else "; no head is without a value")
            + (f"; heads with an infinite value (zero curvature upstream): {', '.join(str(x) for x in ru['heads_infinite'])}" if ru["heads_infinite"] else "")
            + f". Of the {lb['n']:,} blocks inside the study area, {100 * lb['share_MR_at_least_R_cal']:.0f} % have an upstream maximum at or above R_cal; the median upstream maximum is {lb['MR']['median']:.3g} and the median "
            f"R at a block {lb['R']['median']:.3g}; {lb['n_R_undefined']:,} blocks have no R (no donor or an edge) and {lb['n_R_infinite']:,} have zero curvature. On the AD model's own 1 m surface the upstream maximum at "
            f"the same head blocks has a median of {f1['MR_at_heads_on_own_surface']['median']:.3g}, so R_cal is {f1['R_cal_over_own_median']:.2f} times it.")
    save(fig, "fig1_ratio_at_mapped_heads.png", how, what)


def fig2() -> None:
    sc = load_json(out_path("heads", "score.json"))
    df = pd.read_parquet(out_path("heads", "per_hollow.parquet"))
    order = ["AD1", "ADR", "ADAS", "SCF", "NL1", "NLS"]
    new = {"ADR", "ADAS"}
    rng = np.random.default_rng(33)
    piv = {m: g.set_index("pick_id").delta_m for m, g in df.groupby("model")}
    fig, ax = plt.subplots(figsize=(12.5, 0.8 * len(order) + 2.0))
    y = np.arange(len(order))[::-1].astype(float)
    lim = 300.0
    ax.axvspan(-TOL_M, TOL_M, color="#cfe8cf", zorder=0)
    ax.axvline(0, color="k", lw=0.8, zorder=1)
    for yi, k in zip(y, order, strict=True):
        v = np.asarray(piv[k], dtype=float)
        v = v[np.isfinite(v)]
        colour = NEW_C if k in new else "#4d4d4d"
        ax.scatter(np.clip(v, -lim + 4, lim - 4), yi + 0.08 + rng.uniform(-0.13, 0.13, v.size), s=14, color=colour, alpha=0.75, edgecolors="k", linewidths=0.25, zorder=3)
        ax.plot([np.percentile(v, 25), np.percentile(v, 75)], [yi - 0.19] * 2, color=colour, lw=3.2, zorder=4, solid_capstyle="butt")
        ax.plot([np.median(v)] * 2, [yi - 0.26, yi - 0.12], color="k", lw=2, zorder=5)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT[k] for k in order])
    ax.set_ylim(-0.6, len(order) - 0.5)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("Δ = the model's channel start minus the real landscape's start under the same rule, in the same hollow (m)\n← the model starts lower          the model starts higher →   (the green band, within 10 m, is best)")
    ax.grid(axis="x", color="0.92", zorder=0)
    ax.legend(handles=[Line2D([], [], marker="o", color="#4d4d4d", ls="none", ms=6, label="rows from stored output (Addenda 29 and 32)"), Line2D([], [], marker="o", color=NEW_C, ls="none", ms=6, label="new rows (this addendum)"),
                       Patch(color="#cfe8cf", label="within 10 m of the real landscape's start")], loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.17))
    ax.set_title("Where does each model start relative to the real landscape in the same hollow?")
    fig.tight_layout()
    md = sc["models"]
    rows = "; ".join(f"{one(SHORT[k])}: median {md[k]['delta']['median']:+.0f} m (middle half {md[k]['delta']['q25']:+.0f} to {md[k]['delta']['q75']:+.0f}), {md[k]['delta']['bands']['10']['within']} of {md[k]['delta']['n']} within 10 m, "
                     f"{md[k]['delta']['bands']['10']['above']} higher, {md[k]['delta']['bands']['10']['below']} lower" for k in order)
    save(fig, "fig2_delta_vs_real_landscape.png",
         "One row per model and head rule, one dot per hollow: how far the model's channel start is from the start that the same rule finds on the real lidar in the same hollow, so that the rule's own error cancels. "
         "Positive (right) means the model starts higher up the hollow. The thick bar under each row is the middle half and the black tick the median; the green band is within 10 m, which is best. The AD model has three "
         "rows: its share-of-uplift rule (channel where incision is at least half of uplift; compared with the real landscape under the area × slope² rule at 876 m², as in Addendum 29), the incision-to-diffusion rule "
         "calibrated at the mapped heads (compared with the real landscape under that same rule), and the split models' area × slope² rule at 876 m² (compared with the real landscape at 876 m²). The split-model rows use "
         f"the area × slope² rule at 876 m². The axis is linear; values beyond ±{lim:.0f} m are drawn at its edge. A start is a flow length above the head line when the channel reaches up into the hollow and a distance "
         "down the path otherwise, so Δ mixes the two where one start is above the line and the other below.",
         f"{rows}. Hollows where either surface has no channel within 300 m are left out (the counts say how many remain).")


def fig3() -> None:
    from a27_common import table1
    pts = pd.read_parquet(out_path("heads", "points.parquet"))
    bands = load_json(out_path("heads", "bands.json"))
    lo1, hi1 = bands["table1_band"]
    lo2, hi2 = bands["centred_band"]
    t1 = table1()
    rows = ["heads", "OBS", "OBSR", "AD1", "ADR", "ADAS"]
    panel = {"heads": "mapped heads alone", "OBS": "real landscape, area × slope² rule (876 m²)", "OBSR": "real landscape, incision-to-diffusion rule (new)", "AD1": "AD model, share-of-uplift rule",
             "ADR": "AD model, incision-to-diffusion rule (new)", "ADAS": "AD model, area × slope² rule at 876 m² (new)"}
    col = {"OBS": "#1b9e77", "OBSR": "#66c2a5", "AD1": "#d95f02", "ADR": "#1f78b4", "ADAS": "#7570b3"}
    s_flat = 0.005
    q_all = pts[pts.row.isin(rows)]
    okS = q_all.S[q_all.S >= s_flat]
    x_lo = min(0.03, float(min(okS.min(), t1["tan"].min())) * 0.8)
    x_hi = max(1.2, float(max(okS.max(), t1["tan"].max())) * 1.2)
    y_lo = min(100.0, float(np.nanmin(q_all.A)) * 0.8)
    y_hi = max(float(np.nanmax(q_all.A)), float(t1["A"].max())) * 1.5
    xs = np.geomspace(x_lo, x_hi, 100)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10.2), sharex=True, sharey=True)
    hq = pts[pts.row == "heads"]
    edge_note = []
    for ax, code in zip(axes.ravel(), rows, strict=True):
        ax.fill_between(xs, lo1 / xs ** 2, hi1 / xs ** 2, color="0.85", zorder=1, lw=0)
        for c_ in (lo1, hi1):
            ax.plot(xs, c_ / xs ** 2, color="0.35", lw=1.1, zorder=2)
        ax.scatter(t1["tan"], t1["A"], s=14, color="0.45", edgecolors="none", zorder=3)
        ax.scatter(np.where(hq.S >= s_flat, hq.S, x_lo * 1.08), hq.A, s=34, facecolors="none", edgecolors=HEAD_C, linewidths=1.2, zorder=4)
        if code != "heads":
            q = pts[(pts.row == code) & pts.has_start]
            zf = q.S < s_flat
            ax.scatter(q.S[~zf], q.A[~zf], s=22, color=col[code], edgecolors="k", linewidths=0.4, zorder=5)
            if zf.any():
                ax.scatter(np.full(int(zf.sum()), x_lo * 1.08), q.A[zf], s=26, marker="<", color=col[code], edgecolors="k", linewidths=0.4, zorder=5, clip_on=False)
                edge_note.append(f"{panel[code]} {int(zf.sum())}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)
        ax.grid(color="0.93", zorder=0)
        ax.set_title(panel[code])
    for ax in axes[1, :]:
        ax.set_xlabel("local slope (m/m; logarithmic axis)")
    for ax in axes[:, 0]:
        ax.set_ylabel("drainage area (m²; logarithmic axis)")
    leg = [Line2D([], [], marker="o", color="0.45", ls="none", ms=5, label="M&D (1989) Table 1, 63 field heads"), Line2D([], [], color="0.35", lw=1.1, label="M&D's band: constant area × slope² at Table 1's 5th and 95th percentiles"),
           Line2D([], [], marker="o", markerfacecolor="none", markeredgecolor=HEAD_C, markeredgewidth=1.2, ls="none", ms=7, label="the 67 mapped heads, on our lidar measurement"),
           Line2D([], [], marker="o", color="0.3", markeredgecolor="k", ls="none", ms=6, label="the panel's surface and rule: its channel start in each of the 67 hollows (filled, coloured)")]
    fig.suptitle("Do AD's heads fall where the field heads do under a fair rule?", y=0.995)
    fig.tight_layout(rect=(0, 0.06, 1, 0.98))
    fig.legend(handles=leg, loc="lower center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 0.0))
    R = bands["rows"]
    how = ("Each panel plots drainage area (up) against local slope (across) at channel heads, as M&D's (1992) Fig. 4 does; both axes are logarithmic. The same background is in every panel: grey dots are the 63 field "
           "heads of M&D's (1989) Table 1; the grey band is the range they define (lines of constant area × slope² through Table 1's 5th and 95th percentiles); orange open circles are the 67 mapped heads read on the 12 m "
           "lidar blocks. Filled coloured dots are the panel's own channel starts, one per hollow, read the same way on the lidar. Top row: the real landscape under the two rules. Bottom row: the AD model under its "
           "share-of-uplift rule, under the incision-to-diffusion rule calibrated at the mapped heads, and under the split models' area × slope² rule. Dots among the orange circles are starts where the field heads are, "
           "which is better; dots below and to the left are starts with too little area for their slope (too far upslope)."
           + (f" Starts on a flat of the filled surface (slope under 0.005) are drawn as triangles at the left edge ({'; '.join(edge_note)})." if edge_note else ""))
    what = (f"Inside M&D's Table 1 band ({lo1:,.0f} to {hi1:,.0f} m²): " + "; ".join(f"{panel[c]} {R[c]['table1']['inside']} of 67 ({R[c]['table1']['below']} below, {R[c]['table1']['above']} above)" for c in rows)
            + f". Inside the band of the same width centred on the mapped heads' median ({lo2:,.0f} to {hi2:,.0f} m²): "
            + "; ".join(f"{panel[c]} {R[c]['centred']['inside']} ({R[c]['centred']['below']} below, {R[c]['centred']['above']} above)" for c in rows) + ".")
    save(fig, "fig3_area_slope.png", how, what)


def fig4() -> None:
    mis = load_json(out_path("heads", "misfit.json"))
    groups = [("real landscape", ["OBS", "OBS453", "OBSR"], "#1b9e77"), ("AD model at 1 m", ["AD1", "ADR", "ADAS"], "#d95f02"),
              ("AD model at 2, 4, 8 m", [f"AD1_dx{d}" for d in DXS] + [f"ADR_dx{d}" for d in DXS], "#fdae6b"), ("split models", ["SCF", "NL1", "NLS"], "#7570b3")]
    codes = [c for _n, cs, _c in groups for c in cs]
    colours = [col for _n, cs, col in groups for _ in cs]
    y = np.arange(len(codes))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 0.36 * len(codes) + 2.2), sharey=True, gridspec_kw={"width_ratios": [1.6, 1]})
    rms = [mis[c]["seeds"]["primary"]["rms_m"] for c in codes]
    med = [mis[c]["seeds"]["primary"]["median_m"] for c in codes]
    nh = [mis[c]["seeds"]["n_model_heads"] for c in codes]
    ax = axes[0]
    ax.barh(y, rms, color=colours, zorder=3, height=0.7)
    ax.scatter(med, y, marker="D", s=22, color="k", zorder=4, label="median distance of the pairs")
    ax.axvline(mis["OBS"]["seeds"]["primary"]["rms_m"], color="#1b9e77", ls="--", lw=1.1, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels([one(SHORT[c]) for c in codes])
    ax.set_xlabel("root of the mean squared flow-path distance of the pairs (m)\nlower is better")
    ax.set_title("distance between the surface's heads and the mapped heads")
    ax.legend(loc="lower right")
    ax.grid(axis="x", color="0.92", zorder=0)
    ax = axes[1]
    ax.barh(y, nh, color=colours, zorder=3, height=0.7)
    ax.axvline(67, color="k", ls="--", lw=1.1, zorder=4)
    ax.set_xscale("log")
    ax.set_xlabel("heads inside the M&D study area\n(logarithmic axis; dashed line: the 67 mapped heads)")
    ax.set_title("number of heads the surface and rule make")
    ax.grid(axis="x", color="0.92", zorder=0)
    fig.suptitle("How far is each surface's set of heads from the mapped heads?", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    def row(c: str) -> str:
        a, o = mis[c]["seeds"]["primary"], mis[c]["seeds"]["other_direction"]
        src = "its own heads" if a["source"] == "model" else "the mapped heads"
        return (f"{one(SHORT[c])}: {mis[c]['seeds']['n_model_heads']:,} heads, paired from {src}, {a['n_pairs']:,} pairs ({a['n_no_partner']} without a partner), root {a['rms_m']:.0f} m, median {a['median_m']:.0f} m "
                f"(other direction: root {o['rms_m']:.0f} m)")
    how = ("One bar per surface and head rule, the real landscape on top. Left: every head of the larger set (the surface's heads or the 67 mapped heads) is paired with the nearest head of the other set, the distance "
           "measured along the lidar's flow paths (down from each head to where their paths first meet); the bar is the root of the mean squared distance over the pairs and the black diamond the median distance. Lower is "
           "better. The green dashed line is the real landscape under the area × slope² rule at 876 m². Right: how many heads the surface and rule make inside the M&D study area, on a logarithmic axis; the dashed line is "
           "the 67 mapped heads. A surface that makes far more heads than were mapped pays for each of them in the left panel, because its heads are then the set that is paired. Heads are the seeds of the rule; for the "
           "share-of-uplift rule and for the minimum-area row they are the upper ends of the channel cells.")
    what = "; ".join(row(c) for c in codes) + "."
    save(fig, "fig4_all_heads_misfit.png", how, what, fontsize=8.0)


def fig5() -> None:
    from a23_figs import hs_image
    from a24_common import load_box
    dom = load_box()
    ny, nx = dom["shape"]
    poly = dom["poly"] & dom["domain"]
    hs = np.where(dom["domain"], hs_image(dom["Z"]), np.nan)
    z = np.load(out_path("heads", "head_sets.npz"))
    sets = {k: (z[k] // nx, z[k] % nx) for k in z.files}
    mr, mc = sets["mapped"]
    W = 400
    # the two non-overlapping 400 m windows, on a 100 m lattice, that hold the most mapped heads (first by count, then north-west first)
    best: list[tuple[int, int, int]] = []
    cand = sorted(((int(np.sum((mr >= r0) & (mr < r0 + W) & (mc >= c0) & (mc < c0 + W))), r0, c0) for r0 in range(0, ny - W + 1, 100) for c0 in range(0, nx - W + 1, 100)), key=lambda t: (-t[0], t[1], t[2]))
    for n, r0, c0 in cand:
        if all(abs(r0 - b[1]) >= W or abs(c0 - b[2]) >= W for b in best):
            best.append((n, r0, c0))
        if len(best) == 2:
            break
    fig, axes = plt.subplots(2, 3, figsize=(18.0, 12.6))
    cols = [("the real landscape's heads", [("OBS", "^", "#1b9e77", 54, "real landscape, area × slope² rule (876 m²)"), ("OBSR", "s", "#00441b", 40, "real landscape, incision-to-diffusion rule")]),
            ("the AD model's heads, share-of-uplift rule", [("AD1", "o", "#d7191c", 1.5, "AD model, share-of-uplift rule")]),
            ("the AD model's heads, the two other rules", [("ADR", "s", "#1f78b4", 40, "AD model, incision-to-diffusion rule"), ("ADAS", "^", "#7b3294", 54, "AD model, area × slope² rule (876 m²)")])]
    counts = []
    for i, (_n, r0, c0) in enumerate(best):
        for j, (ttl, layers) in enumerate(cols):
            ax = axes[i, j]
            ax.imshow(hs[r0:r0 + W, c0:c0 + W], cmap="gray", vmin=0, vmax=1, interpolation="nearest", extent=(0, W, W, 0), zorder=1)
            ax.contour(np.arange(W) + 0.5, np.arange(W) + 0.5, poly[r0:r0 + W, c0:c0 + W].astype(float), levels=[0.5], colors="k", linewidths=1.4, zorder=3)
            for code, mk, colour, size, _lab in layers:
                rr, cc = sets[code]
                sel = (rr >= r0) & (rr < r0 + W) & (cc >= c0) & (cc < c0 + W)
                ax.scatter(cc[sel] - c0 + 0.5, rr[sel] - r0 + 0.5, marker=mk, s=size, color=colour, edgecolors="k" if size > 20 else "none", linewidths=0.5, zorder=5 if size > 20 else 4)
                counts.append((i, code, int(sel.sum())))
            sel = (mr >= r0) & (mr < r0 + W) & (mc >= c0) & (mc < c0 + W)
            ax.scatter(mc[sel] - c0 + 0.5, mr[sel] - r0 + 0.5, marker="o", s=120, facecolors="none", edgecolors="w", linewidths=4.0, zorder=6)
            ax.scatter(mc[sel] - c0 + 0.5, mr[sel] - r0 + 0.5, marker="o", s=120, facecolors="none", edgecolors=HEAD_C, linewidths=2.0, zorder=7)
            ax.plot([20, 120], [W - 18, W - 18], color="k", lw=4, zorder=9)
            ax.text(70, W - 26, "100 m", ha="center", va="bottom", fontsize=10, zorder=9, bbox={"facecolor": "w", "edgecolor": "none", "alpha": 0.7, "pad": 1})
            ax.annotate("N", xy=(W - 22, 14), xytext=(W - 22, 52), ha="center", va="center", fontsize=12, fontweight="bold", arrowprops={"arrowstyle": "-|>", "color": "k", "lw": 2}, zorder=9)
            ax.set_xlim(0, W)
            ax.set_ylim(W, 0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"window {i + 1}: {ttl}")
    leg = [Line2D([], [], marker="o", markerfacecolor="none", markeredgecolor=HEAD_C, markeredgewidth=2, ls="none", ms=10, label="mapped heads (Steve's picks)")]
    for _ttl, layers in cols:
        leg += [Line2D([], [], marker=mk, color=colour, markeredgecolor="k" if size > 20 else colour, ls="none", ms=8 if size > 20 else 4, label=lab) for _c, mk, colour, size, lab in layers]
    leg.append(Line2D([], [], color="k", lw=1.4, label="edge of the M&D study area"))
    fig.suptitle("What do the heads look like?", y=0.995)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98), h_pad=2.5)
    fig.legend(handles=leg, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    n_map = [int(np.sum((mr >= r0) & (mr < r0 + W) & (mc >= c0) & (mc < c0 + W))) for _n, r0, c0 in best]
    cnt = {(i, c): n for i, c, n in counts}
    how = ("Two 400 m windows of the 1 m lidar hillshade (light from the upper left, north up), one per row: the two windows that hold the most mapped heads. Orange rings are the mapped heads in every panel. Left: "
           "the heads the two rules find on the real landscape. Middle: the AD model's heads under its share-of-uplift rule (small red dots, the upper end of every connected set of channel cells). Right: the AD model's "
           "heads under the incision-to-diffusion rule calibrated at the mapped heads (blue squares) and under the area × slope² rule (purple triangles). Heads close to the orange rings, and few heads elsewhere, is better. Only heads "
           "inside the M&D study area (black line) are drawn and counted.")
    what = " ".join(f"Window {i + 1}: {n_map[i]} mapped heads; real landscape {cnt[(i, 'OBS')]} heads under the area × slope² rule and {cnt[(i, 'OBSR')]} under the incision-to-diffusion rule; AD model {cnt[(i, 'AD1')]:,} under "
                    f"the share-of-uplift rule, {cnt[(i, 'ADR')]} under the incision-to-diffusion rule and {cnt[(i, 'ADAS')]} under the area × slope² rule." for i in range(len(best)))
    save(fig, "fig5_heads_two_windows.png", how, what, fontsize=9, dpi=150)
    _ = PLAIN


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", type=int, nargs="*", default=[1, 2, 3, 4, 5])
    a = p.parse_args()
    figs = {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5}
    cap_path = out_path("post", "captions.json")
    if os.path.exists(cap_path):
        CAPTIONS.update(load_json(cap_path))
    for i in a.only:
        figs[i]()
        print(f"figure {i} done", flush=True)
    dump(CAPTIONS, cap_path)


if __name__ == "__main__":
    main()
