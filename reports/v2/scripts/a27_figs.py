#!/usr/bin/env python3
"""Addendum 27: the figures of directive section 6 (titles are questions; captions in two parts; numbers in the captions; linear axes
unless a log axis is stated; the better direction marked; maps on the 1 m hillshade lit from the north-west with roads, a scale bar
and a north arrow). Captions to <run>/post/captions.json. usage: a27_figs.py [--only 1,2,...]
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
from a24_common import load_box, table1_stats  # noqa: E402
from a24_figs import MAPPED_COLOUR, ROAD_GREY, hs_image  # noqa: E402
from a27_common import (  # noqa: E402
    BLOCKS,
    CK_RANGE,
    CLIP_RULES,
    FIG_DIR,
    H1_MEDIAN_MAX_M,
    MD_EQ10_B,
    MD_RANGE_T,
    SC_A1K,
    out_path,
    table1,
)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 7.5, "figure.titlesize": 12})
CAPTIONS: dict[str, dict[str, str]] = {}
COL = {"AD": "#d95f02", "AD_dx2": "#e08a3c", "AD_dx4": "#e8a96b", "AD_dx8": "#f0c9a0", "SC": "#1f78b4", "PF_C": "#7fb3d9", "NL1": "#1b7837", "obs12": "#6a3d9a", "obs_rule": "#555555"}
MK = {"AD": "s", "AD_dx2": "s", "AD_dx4": "s", "AD_dx8": "s", "SC": "o", "PF_C": "o", "NL1": "D", "obs12": "P", "obs_rule": "X"}
SHORT = {"AD": "AD model, fitted (1 m)", "AD_dx2": "AD model at 2 m", "AD_dx4": "AD model at 4 m", "AD_dx8": "AD model at 8 m", "SC": "Split model, self-consistent",
         "PF_C": "Split model as fitted\n(channels copied from the lidar; reference)", "NL1": "Nonlinear split model, one pass", "obs12": "Real landscape, 12 m method\n(reference)",
         "obs_rule": "Real landscape through the\nsame rule (reference, added)"}
PICK_C, T1_C = MAPPED_COLOUR, "#000000"


def save(fig, name: str, how: str, what: str) -> str:
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.text(0.01, -0.01, f"How to read: {how}\nWhat it shows: {what}", ha="left", va="top", fontsize=8.5, wrap=True, transform=fig.transFigure)
    path = os.path.join(FIG_DIR, name)
    for sc in (1.0, 0.8, 0.6, 0.45):
        fig.savefig(path, dpi=int(160 * sc), bbox_inches="tight", facecolor="white")
        if os.path.getsize(path) <= 5_000_000:
            break
    plt.close(fig)
    CAPTIONS[name] = {"how": how, "what": what}
    return path


def models_present(st: dict) -> list[str]:
    return [k for k in ("AD", "AD_dx2", "AD_dx4", "AD_dx8", "SC", "PF_C", "NL1", "obs12", "obs_rule") if k in st["models"]]


# ----------------------------------------------------------------------------- 1, 2: the scale

def fig1() -> None:
    sc = load_json(out_path("scale", "scale.json"))
    b = np.array(BLOCKS)
    q = [sc["per_block"][str(k)] for k in BLOCKS]
    q20 = [sc["per_block_reach20"][str(k)] for k in BLOCKS]
    t = sc["table1"]
    bs = sc["chosen"]["b_star"]
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.6))
    ax = axes[0]
    ax.plot(b, [v["score"] for v in q], "o-", color="k", label="slope over 10 m (the rule)")
    ax.plot(b, [v["score"] for v in q20], "s--", color="0.55", label="slope over 20 m (sensitivity)")
    ax.axvline(bs, color="#1f78b4", lw=1, ls=":")
    ax.set_ylabel("score (0 = M&D's measurements reproduced)\nlower is better ↓")
    ax.set_title("the score of the scale rule")
    ax.legend(loc="upper center")
    for ax, key, ref, lab, ttl in ((axes[1], "area_median", t["area_median"], "median source area at the heads (m²)", "1. median area"),
                                   (axes[2], "iqr_ratio_area", t["iqr_ratio_area"], "75th ÷ 25th percentile of area", "2. spread of area"),
                                   (axes[3], "b", MD_EQ10_B, "exponent b in A ∝ S^(−b)", "3. area–slope exponent"),
                                   (axes[4], "T_median", t["T_median"], "median area × slope² (m²)", "4. median area × slope²")):
        ax.plot(b, [v[key] for v in q], "o-", color="k")
        ax.plot(b, [v[key] for v in q20], "s--", color="0.55")
        if key == "b":
            lo = [v["b"] - v["b_ci68"][0] for v in q]
            hi = [v["b_ci68"][1] - v["b"] for v in q]
            ax.errorbar(b, [v["b"] for v in q], yerr=[lo, hi], fmt="none", ecolor="k", capsize=2)
        ax.axhline(ref, color=PICK_C, lw=1.5)
        ax.axvline(bs, color="#1f78b4", lw=1, ls=":")
        ax.set_ylabel(lab)
        ax.set_title(ttl, fontsize=10)
    for ax in axes:
        ax.set_xlabel("block size of the grid (m)")
        ax.set_xticks(b)
    fig.suptitle("Which grid scale reproduces M&D's own head measurements?", y=1.03)
    fig.tight_layout()
    c = sc["chosen"]
    rows = "; ".join(f"{k} m: score {sc['per_block'][str(k)]['score']:.2f} (area {sc['per_block'][str(k)]['area_median']:,.0f} m², spread {sc['per_block'][str(k)]['iqr_ratio_area']:.2f}, "
                     f"b {sc['per_block'][str(k)]['b']:.2f}, area × slope² {sc['per_block'][str(k)]['T_median']:,.0f} m²)" for k in BLOCKS)
    save(fig, "fig1_scale.png",
         "Each panel is plotted against the block size to which the 1 m lidar is averaged before routing. Left: the score of the directive's scale rule, the sum of three misfits to M&D Table 1 (median area, "
         "spread of area, area–slope exponent); lower is better. The four panels to the right are the items themselves, measured at Steve's 64 mapped heads with the M&D-style measurement (black, slope over 10 m; "
         "grey dashed, slope over 20 m), with M&D's own value as the orange line; item 4 is reported but is not part of the score. Bars on the exponent are the 68 % bootstrap interval over picks. "
         "The dotted blue line marks the chosen scale. All axes linear.",
         f"The chosen scale is {c['b_star']} m (score {c['score']:.2f}); 12 m scores {c['score_12']:.2f} ({'within' if c['twelve_within_10pct'] else 'not within'} 10 % of the best). M&D Table 1: median area "
         f"{t['area_median']:,.0f} m², spread {t['iqr_ratio_area']:.2f}, exponent 1.65, median area × slope² {t['T_median']:,.0f} m². By scale: {rows}. With the 20 m slope the chosen scale is "
         f"{sc['chosen_reach20']['b_star']} m.")


def fig2() -> None:
    sc = load_json(out_path("scale", "scale.json"))
    bs = sc["chosen"]["b_star"]
    pp = pd.read_parquet(out_path("scale", "picks.parquet"))
    pp = pp[pp.b == bs]
    t1 = table1()
    q = sc["per_block"][str(bs)]
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    ok = (pp.S > 0) & np.isfinite(pp.S)
    ax.scatter(t1["tan"], t1["A"], marker="o", s=30, facecolors="none", edgecolors=T1_C, label="M&D Table 1 (63 heads; Brunton slope, field area)")
    ax.scatter(pp.S[ok], pp.A[ok], marker="^", s=38, c=PICK_C, edgecolors="k", linewidths=0.4, label=f"mapped heads (Steve's picks) on the {bs} m grid")
    s = np.geomspace(0.1, 1.2, 50)
    ax.plot(s, 10 ** sc["table1"]["log10_a_ols"] * s ** (-sc["table1"]["b_ols"]), color=T1_C, lw=1.2, label="M&D eq. 10 slope (b = 1.65), through Table 1")
    ax.plot(s, 10 ** q["log10_a"] * s ** (-q["b"]), color=PICK_C, lw=1.2, ls="--", label="least-squares line through the picks")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("local valley slope at the head (log axis)")
    ax.set_ylabel("source area at the head, m² (log axis)")
    ax.set_title(f"Do the mapped heads follow M&D's area–slope relation at {bs} m?")
    ax.legend(loc="upper right")
    save(fig, "fig2_area_slope.png",
         "Each point is one channel head: its source area against the slope of the valley just above it, both on log axes. Open black circles are M&D's 63 field measurements (Table 1); orange triangles are "
         f"Steve's 64 mapped heads measured on the {bs} m grid with the M&D-style measurement (the largest-area cell within one cell of the pick; slope over the first 10 m of the path above it). The black "
         "line has the slope of M&D's equation 10; the dashed orange line is the least-squares fit to the picks.",
         f"The picks' exponent is {q['b']:.2f} (68 % {q['b_ci68'][0]:.2f} to {q['b_ci68'][1]:.2f}) against M&D's 1.65; their median area is {q['area_median']:,.0f} m² against 7,400 and their median slope "
         f"{q['S_median']:.2f} against {sc['table1']['tan_median']:.2f}; {64 - q['n_S_positive']} of the 64 picks have no positive slope on this grid and are not drawn. This is a calibration of our measurement "
         "to theirs, not an identity: the picks are not M&D's 63 heads and a lidar slope is not a Brunton reading.")


# ----------------------------------------------------------------------------- 3: self-consistent convergence

def fig3() -> None:
    sc = load_json(out_path("heads", "selfcons.json"))
    its = sc["iterations"]
    x = [0] + [q["iteration"] for q in its]
    st = sc["start"]
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    for ax, key, lab in ((axes[0], "n_mask", "channel cells in the mask (1 m cells)"), (axes[1], "mse_poly", "misfit inside the study area (m²)\nlower is better ↓"), (axes[2], "K_over_K0", "fitted K ÷ K₀")):
        y = [st[key]] + [q.get(key, np.nan) for q in its]
        ax.plot(x, y, "o-", color=COL["SC"])
        ax.plot([0], [st[key]], "o", color=COL["PF_C"], ms=9, label="start: channels copied from the lidar (Addendum 23)")
        if sc.get("used_iteration"):
            ax.axvline(sc["used_iteration"], color="k", lw=0.8, ls=":")
        ax.set_xlabel("iteration (0 = the start)")
        ax.set_ylabel(lab)
        ax.set_ylim(bottom=0)
        ax.set_xticks(range(0, len(x), 2))
    axes[2].axhline(1.0, color="0.5", lw=0.8)
    byit = load_json(out_path("heads", "starts.json")).get("SC_by_iteration", [])
    ax = axes[3]
    ax.plot([q["iteration"] for q in byit], [q["median"] for q in byit], "o-", color=COL["SC"])
    ax.axhline(0.0, color=PICK_C, lw=1.5)
    ax.set_xticks(range(0, len(x), 2))
    ax.set_xlabel("iteration")
    ax.set_ylabel("median distance from the mapped head to the\nchannel start (m; negative = downslope; 0 is better)")
    lo = min([q["median"] for q in byit] + [0.0])
    ax.set_ylim(lo * 1.15, 10)
    axes[0].legend(loc="lower right")
    fig.suptitle("Does the split model's own channel network settle?", y=1.03)
    fig.tight_layout()
    tab = "; ".join(f"{q['iteration']}: {q['n_mask']:,} cells, {q.get('n_heads', 0)} heads, change {q['change']:.1%}" + (f", K/K₀ {q['K_over_K0']:.2f}, D {q['D']:.4f}, misfit {q['mse_poly']:.0f} m²" if "K" in q else "")
                    for q in its)
    status = {"converged": "It converged", "cycle": f"It settled into a cycle of length {sc.get('cycle_length')}", "max_iter": "It neither converged nor repeated an earlier mask (no cycle), and the mask size did not drift:",
              "drift_no_channels": "It drifted towards no channels", "drift_channels_everywhere": "It drifted towards channels everywhere"}[sc["status"]]
    save(fig, "fig3_selfconsistent.png",
         "Each panel follows the self-consistent split model from one iteration to the next. An iteration takes the model's own surface, finds channel heads on it with the M&D-style rule at the chosen scale and "
         "threshold, runs channels downstream of them, re-fits K and D and solves again. Left: the size of the channel mask; middle: the misfit inside the M&D study area (lower is better); right: the fitted K "
         "over the measured K₀ (1 = the channel-profile value); far right: where the channels of that iteration start relative to the mapped heads (orange line = at the heads). Iteration 0 is the Addendum 23 split model whose channels were copied from the lidar. The dotted line marks the iteration used. Linear axes from zero.",
         f"{status} {sc['n_iterations']} iterations run (b* {sc['b_star']} m, C* {sc['C_star']:,.0f} m²). Start: {st['n_mask']:,} cells, K/K₀ {st['K_over_K0']:.2f}, D {st['D']:.4f}, misfit {st['mse_poly']:.0f} m². "
         f"By iteration: {tab}. Median signed distance of the channel starts by iteration (m): "
         + ", ".join(f"{q['iteration']}: {q['median']:.0f}" for q in byit) + ".")


# ----------------------------------------------------------------------------- 4-6: the comparisons

def _strip(ax, vals, y, colour, marker, rng):
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    ax.scatter(v, y + rng.uniform(-0.22, 0.22, v.size), s=13, color=colour, marker=marker, alpha=0.75, linewidths=0, zorder=3)
    if v.size:
        q25, q50, q75 = np.percentile(v, [25, 50, 75])
        ax.plot([q25, q75], [y, y], color="k", lw=3.2, solid_capstyle="butt", zorder=4)
        ax.plot([q50], [y], marker="|", color="w", ms=11, mew=2.2, zorder=5)
        ax.plot([q50], [y], marker="|", color="k", ms=14, mew=1.0, zorder=5)


def fig4() -> None:
    st = load_json(out_path("heads", "starts.json"))
    df = pd.read_parquet(out_path("heads", "per_pick.parquet"))
    keys = models_present(st)
    ideal = np.array(table1_stats([(a, b, c) for a, b, c in zip(table1()["tan"], table1()["A"], table1()["L"], strict=True)])["offset_signed_m"])
    rng = np.random.default_rng(27)
    fig, ax = plt.subplots(figsize=(11, 0.62 * (len(keys) + 1) + 1.6))
    ax.axvspan(-25, 25, color="#fde0c5", zorder=0, label="within 25 m of the mapped head")
    ax.axvline(0, color="k", lw=0.8)
    labels = []
    for i, k in enumerate(keys):
        y = len(keys) - i
        _strip(ax, df[df.model == k].signed_m, y, COL[k], MK[k], rng)
        labels.append(SHORT[k])
    _strip(ax, ideal, 0, "0.35", "o", rng)
    labels.append("Table 1 ideal (the scatter M&D's own\nheads have about one threshold)")
    ax.set_yticks(list(range(len(keys), -1, -1)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("signed distance along the hollow from the mapped head to the model's channel start (m)\n← channel starts too low (downslope of the head)        0 is better        channel starts too high (upslope) →")
    ax.set_title("How far up or down its hollow does each model start its channel?")
    ax.legend(loc="lower right")
    lo, hi = np.nanpercentile(df.signed_m, [0.5, 99.5])
    ax.set_xlim(min(lo, -150) - 10, max(hi, 150) + 10)
    ax.grid(axis="x", color="0.9", zorder=0)
    rows = "; ".join(f"{SHORT[k].replace(chr(10), ' ')}: median {st['models'][k]['median']:+.0f} m (middle half {st['models'][k]['q25']:+.0f} to {st['models'][k]['q75']:+.0f}), median |distance| "
                     f"{st['models'][k]['median_abs']:.0f} m, within 25 m {st['models'][k]['within25']:.2f}, within 50 m {st['models'][k]['within50']:.2f}, starts at the divide {st['models'][k]['n_at_divide']}, "
                     f"no channel {st['models'][k]['n_no_channel']}" for k in keys if st["models"][k]["median"] is not None)
    save(fig, "fig4_signed_distance.png",
         "One row per model, one dot per hollow (64 hollows, each read along the same axis on the ground). The horizontal position is the distance along the hollow from Steve's mapped head to the place where the "
         "model starts its channel: positive (right) means the model's channel starts upslope of the mapped head, negative (left) downslope; zero is a perfect match. The black bar is the middle half and the tick "
         "the median. The shaded band is ±25 m. The bottom row is the spread M&D's own 63 heads would show about a single threshold (the Table 1 ideal of Addendum 24), the best any threshold rule could do. "
         "Dots are jittered vertically only. Linear axis.",
         f"{rows}. The Table 1 ideal: median |distance| 21.7 m, 0.57 within 25 m, 0.92 within 50 m. Reading H-1 asks for a median |distance| of at most {H1_MEDIAN_MAX_M:.0f} m, at least 0.6 within 50 m and fewer "
         f"than 10 hollows starting at the divide or without a channel. Lateral tolerance {st['r_tol_m']:g} m.")


def fig5() -> None:
    st = load_json(out_path("heads", "starts.json"))
    df = pd.read_parquet(out_path("heads", "per_pick.parquet"))
    keys = models_present(st)
    pp = pd.read_parquet(out_path("scale", "picks.parquet"))
    Tp = pp[pp.b == st["b_star"]]["T"].to_numpy()
    t1 = table1()["T"]
    bins = np.geomspace(10, 1e5, 33)
    lo_edge = bins[0]
    ncol = 3
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13.5, 2.6 * nrow), sharex=True, sharey=True, squeeze=False)
    for ax, k in zip(axes.ravel(), keys, strict=False):
        v = df[df.model == k].T_start.to_numpy()
        v = np.clip(v[np.isfinite(v)], lo_edge * 1.01, bins[-1] * 0.99)
        ax.axvspan(*MD_RANGE_T, color="#e5f0e0", zorder=0)
        ax.hist(v, bins=bins, color=COL[k], alpha=0.85, zorder=2)
        ax.hist(np.clip(Tp, lo_edge * 1.01, None), bins=bins, histtype="step", color=PICK_C, lw=1.6, zorder=3)
        ax.hist(t1, bins=bins, histtype="step", color=T1_C, lw=1.1, ls="--", zorder=3)
        ax.set_xscale("log")
        ax.set_title(SHORT[k].replace("\n", " "), fontsize=9)
    for ax in axes.ravel()[len(keys):]:
        ax.set_visible(False)
    for ax in axes[-1, :]:
        ax.set_xlabel("area × slope² the M&D-style measurement gives\nat the channel start, m² (log axis)")
    for ax in axes[:, 0]:
        ax.set_ylabel("hollows")
    fig.legend(handles=[Patch(color="0.6", label="where the model starts its channels (filled)"), Line2D([], [], color=PICK_C, lw=1.6, label="at the mapped heads (Steve's picks)"),
                        Line2D([], [], color=T1_C, lw=1.1, ls="--", label="M&D Table 1 (field)"), Patch(color="#e5f0e0", label="M&D (1992) range, 500 to 4,000 m²")],
               loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("What would M&D have measured where each model starts its channels?", y=1.06)
    fig.tight_layout()
    rows = "; ".join(f"{SHORT[k].replace(chr(10), ' ')}: median {st['models'][k]['T']['median']:,.0f} m² ({st['models'][k]['T']['median_over_picks']:.2f} × the picks'), middle half "
                     f"{st['models'][k]['T']['q25']:,.0f} to {st['models'][k]['T']['q75']:,.0f}, Kolmogorov–Smirnov distance {st['models'][k]['T']['ks_D']:.2f} (p {st['models'][k]['T']['ks_p']:.1g}), "
                     f"in the 500–4,000 m² range {st['models'][k]['T']['share_in_md_range']:.2f}" for k in keys if "T" in st["models"][k])
    save(fig, "fig5_area_slope2_at_starts.png",
         "One panel per model. The filled histogram counts the 64 hollows by the area × slope² that the M&D-style measurement gives on the real lidar at the spot where that model starts its channel: 'if the "
         "channel started here, what would M&D have measured?'. The orange outline, the same in every panel, is that measurement at Steve's mapped heads; the dashed black outline is M&D's own Table 1. The green "
         "band is the range M&D (1992) report, 500 to 4,000 m². A model that starts its channels where the field does has a filled histogram lying on the orange outline. The x axis is logarithmic; values below "
         f"{lo_edge:g} m² (including zero) are drawn in the first bin.",
         f"At the mapped heads: median {st['picks']['T_median']:,.0f} m² (middle half {st['picks']['T_q25']:,.0f} to {st['picks']['T_q75']:,.0f}; {st['picks']['share_in_md_range']:.2f} in the M&D range); Table 1: "
         f"median {st['table1']['T_median']:,.0f} m². {rows}. The p-values are descriptive (n = 64 each, the same hollows).")


def fig6() -> None:
    st = load_json(out_path("heads", "starts.json"))
    df = pd.read_parquet(out_path("heads", "per_pick.parquet"))
    keys = models_present(st)
    t1 = table1()
    rng = np.random.default_rng(28)
    Lp = df[df.model == keys[0]].L_pick_m.to_numpy()
    fig, ax = plt.subplots(figsize=(11, 0.62 * (len(keys) + 2) + 1.4))
    ax.axvspan(100, 170, color="#e5f0e0", zorder=0, label="M&D Table 1, middle half (100 to 170 m)")
    ax.axvline(120, color="k", lw=0.8, ls="--", label="M&D Table 1 median (120 m)")
    labels = []
    n = len(keys) + 1
    _strip(ax, t1["L"], n, "0.35", "o", rng)
    labels.append("M&D Table 1 (field, 63 heads)")
    _strip(ax, Lp, n - 1, PICK_C, "^", rng)
    labels.append("mapped heads (Steve's picks)")
    for i, k in enumerate(keys):
        _strip(ax, df[df.model == k].L_start_m, n - 2 - i, COL[k], MK[k], rng)
        labels.append(SHORT[k])
    ax.set_yticks(list(range(n, n - 2 - len(keys), -1)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("source-basin length: distance along the hollow from the divide to the channel start (m)")
    ax.set_xlim(left=0)
    ax.set_title("How long is the unchanneled valley above each model's channel start?")
    ax.legend(loc="lower right")
    ax.grid(axis="x", color="0.9", zorder=0)
    rows = "; ".join(f"{SHORT[k].replace(chr(10), ' ')}: median {st['models'][k]['L']['median']:.0f} m (middle half {st['models'][k]['L']['q25']:.0f} to {st['models'][k]['L']['q75']:.0f})" for k in keys if "L" in st["models"][k])
    save(fig, "fig6_source_basin_length.png",
         "One row per set, one dot per hollow: the length of the valley between the divide and the place where a channel starts, measured along the hollow's axis. The top row is M&D's field measurement (Table 1), "
         "the second Steve's mapped heads on the lidar, then each model. The black bar is the middle half and the tick the median; the green band and dashed line are Table 1's middle half and median. A model "
         "whose channels start where the field heads are lies on the second row. This quantity needs no drainage area and no slope. Linear axis from zero.",
         f"M&D Table 1: median 120 m (100 to 170). Mapped heads: median {st['picks']['L_median']:.0f} m (middle half {st['picks']['L_q25']:.0f} to {st['picks']['L_q75']:.0f}). {rows}.")


# ----------------------------------------------------------------------------- 7: the map

def fig7() -> None:
    from scipy.ndimage import uniform_filter
    dom = load_box()
    st = load_json(out_path("heads", "starts.json"))
    df = pd.read_parquet(out_path("heads", "per_pick.parquet"))
    az = np.load(out_path("heads", "axes.npz"))
    keys = [k for k in models_present(st) if k in ("AD", "SC", "PF_C", "NL1", "obs12")]
    pk = dom["picks"]
    ny, nx = dom["shape"]
    W = 400
    cnt = np.zeros((ny, nx))
    cnt[pk["row"], pk["col"]] = 1
    dens = uniform_filter(cnt, size=W, mode="constant") * W * W
    inside = uniform_filter((dom["domain"] & dom["poly"]).astype(float), size=W, mode="constant")
    dens[inside < 0.6] = -1
    wins = []
    d = dens.copy()
    d[: W // 2, :] = d[-W // 2:, :] = -1
    d[:, : W // 2] = d[:, -W // 2:] = -1
    for _ in range(3):
        r, c = np.unravel_index(int(np.argmax(d)), d.shape)
        wins.append((r - W // 2, c - W // 2, int(round(d[r, c]))))
        d[max(r - W, 0): r + W, max(c - W, 0): c + W] = -1
    hs = hs_image(dom["Z"])
    road = dom["road_dist"] <= 0.5
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.3))
    for ax, (r0, c0, _n) in zip(axes, wins, strict=True):
        ax.imshow(hs[r0:r0 + W, c0:c0 + W], cmap="gray", vmin=0, vmax=1, extent=(c0, c0 + W, r0 + W, r0), interpolation="nearest")
        rr, cc = np.nonzero(road[r0:r0 + W, c0:c0 + W])
        ax.scatter(cc + c0 + 0.5, rr + r0 + 0.5, s=0.6, color=ROAD_GREY, marker="s", linewidths=0, zorder=2)
        for i, pid in enumerate(pk["id"].tolist()):
            cells = az[f"cells_{pid}"]
            if not ((cells[:, 0] >= r0) & (cells[:, 0] < r0 + W) & (cells[:, 1] >= c0) & (cells[:, 1] < c0 + W)).any():
                continue
            ax.plot(cells[:, 1] + 0.5, cells[:, 0] + 0.5, color="#ffff66", lw=0.9, zorder=3)
            for k in keys:
                q = df[(df.model == k) & (df.pick_id == pid)].iloc[0]
                if q.row >= 0:
                    ax.scatter([q.col + 0.5], [q.row + 0.5], marker=MK[k], s=46, color=COL[k], edgecolors="k", linewidths=0.5, zorder=5)
            ax.scatter([pk["col"][i] + 0.5], [pk["row"][i] + 0.5], marker="^", s=70, color=PICK_C, edgecolors="k", linewidths=0.7, zorder=6)
        ax.set_xlim(c0, c0 + W)
        ax.set_ylim(r0 + W, r0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.plot([c0 + 20, c0 + 120], [r0 + W - 18, r0 + W - 18], color="k", lw=3, zorder=8)
        ax.text(c0 + 70, r0 + W - 24, "100 m", ha="center", va="bottom", fontsize=9, zorder=8, bbox={"facecolor": "w", "alpha": 0.7, "edgecolor": "none", "pad": 1})
        ax.annotate("N", xy=(c0 + W - 22, r0 + 14), xytext=(c0 + W - 22, r0 + 58), ha="center", va="center", fontsize=10, fontweight="bold", arrowprops={"arrowstyle": "-|>", "color": "k", "lw": 1.6}, zorder=8,
                    bbox={"facecolor": "w", "alpha": 0.7, "edgecolor": "none", "pad": 1})
        ax.set_title(f"window at {dom['x0'] + c0:.0f} E, {dom['y1'] - r0 - W:.0f} N (lower left; EPSG:6339)")
    leg = [Line2D([], [], marker="^", color=PICK_C, markeredgecolor="k", ls="none", ms=9, label="mapped heads (Steve's picks)"), Line2D([], [], color="#ffff66", lw=1.5, label="hollow axis (divide to 300 m below the head)")]
    leg += [Line2D([], [], marker=MK[k], color=COL[k], markeredgecolor="k", ls="none", ms=7, label="channel start: " + SHORT[k].replace("\n", " ")) for k in keys]
    leg += [Line2D([], [], color=ROAD_GREY, lw=1.5, label="roads (TIGER)")]
    fig.legend(handles=leg, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Where on the ground does each model start its channels? (three 400 m × 400 m windows of the 1 m lidar hillshade, lit from the north-west)", y=0.98)
    fig.tight_layout(rect=(0, 0.09, 1, 0.97))
    save(fig, "fig7_map.png",
         "Three windows of the 1 m lidar hillshade (light from the upper left), each 400 m on a side, chosen as the three non-overlapping windows inside the study area holding the most mapped heads. Orange "
         "triangles are Steve's mapped heads; the thin yellow line through each is its hollow axis, from the divide to 300 m below the head. Along each axis, one marker per model shows where that model starts "
         "its channel (legend). A marker on the triangle is a match; a marker up the yellow line towards the ridge is a channel that starts too high. Roads are grey. North is up. Above a head the axis follows single D8 directions on the smoothed surface, hence the straight segments.",
         f"The windows hold {', '.join(str(w[2]) for w in wins)} mapped heads. The numbers for all 64 hollows are in figures 4 to 6 and the per-pick table.")


# ----------------------------------------------------------------------------- 8: Part A

def fig8() -> None:
    nl = load_json(out_path("parta", "nonlinear.json"))
    cr = load_json(out_path("parta", "crest.json"))
    sp = load_json(out_path("parta", "spacing.json"))
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    # A1
    ax = axes[0, 0]
    cap1 = []
    for sc, c, mk in ((SC_A1K[0], "#1b7837", "o"), (SC_A1K[1], "#762a83", "s")):
        r = nl["A1_carried"][f"{sc:.6g}"]
        lit = nl["A1"][f"{sc:.6g}"]
        d = pd.DataFrame(r["rows"])
        ok = d.outcome == "converged"
        ax.plot(d.K_over_K0[ok], d.mse_poly[ok], mk + "-", color=c, ms=4, label=f"S_c = {sc:.3f}, carried start: steady solution")
        other = d.converged.astype(bool) & ~ok
        if other.any():
            ax.plot(d.K_over_K0[other], d.mse_poly[other], mk, color=c, ms=4, mfc="w", label=f"S_c = {sc:.3f}, carried start: solved, 1 % or more at the clip")
        dl = pd.DataFrame(lit["rows"])
        bad = ~dl.converged.astype(bool)
        ax.plot(dl.K_over_K0[bad], dl.mse_poly[bad], "x", color=c, ms=7, mew=1.6, label=f"S_c = {sc:.3f}, start as written: Newton did not converge")
        pv, pn = r["parabola_converged"], r["parabola_newton_converged"]
        if pv.get("vertex") is not None:
            ax.axvline(pv["vertex"], color=c, lw=1, ls=":")
        cap1.append(f"S_c {sc:.3f}: with the start as written {lit['n_not_converged']} of {lit['n_evaluations_new']} evaluations did not converge and no step was taken; with the carried start the ladder reached "
                    f"{r['reached']['down']:g} and {r['reached']['up']:g} ({r['n_not_converged']} of {r['n_evaluations_new']} not converged), best K/K₀ {pv['vertex']:.3f} by the parabola through the three best steady points "
                    f"({', '.join(f'{x:g}' for x in pv['points_x'])}; {'bracketed' if pv.get('bracketed') else 'extrapolated beyond them'}) and {pn['vertex']:.3f} through the three best solved points "
                    f"({', '.join(f'{x:g}' for x in pn['points_x'])})")
    ax.axvspan(*CK_RANGE, color="#eeeeee", zorder=0, label="reading C-K: 0.8 to 1.25")
    ax.axvline(1.0, color="k", lw=0.8)
    ax.set_xlabel("K ÷ K₀ (1 = the channel-profile value)")
    ax.set_ylabel("misfit inside the study area (m²)\nlower is better ↓")
    ax.set_title("A1. Does K stay at K₀ with nonlinear hillslopes?")
    ax.legend(loc="upper center", fontsize=6.5)
    # A2
    ax = axes[0, 1]
    cap2 = []
    for run, c, mk in (("A1", "#1b7837", "o"), ("A2", "#762a83", "s"), ("A3", "#e08214", "^")):
        d = pd.DataFrame(nl["A2"][run]["rows_new"])
        if len(d):
            d = d[d.converged.astype(bool)].sort_values("S_c")
            ax.plot(d.S_c, 100 * d.frac_clipped_interior, mk + "-", color=c, ms=3.5, label=f"{run}")
        cap2.append(f"run {run}: " + ", ".join(f"{float(k):.1%} rule: S_c {v['floor_S_c']:.3f}, misfit {v['floor_mse_poly']:.1f} m²{'' if v['resolved'] else ' (not bracketed)'}" for k, v in nl["A2"][run]["rules"].items()))
    for rule in CLIP_RULES:
        ax.axhline(100 * rule, color="k", lw=0.8, ls="--")
    ax.set_xlabel("critical slope S_c")
    ax.set_ylabel("interior hillslope cells at the clip (%)")
    ax.set_ylim(bottom=0)
    ax.set_title("A2. Where is the lowest S_c with a steady solution, under three clip rules?")
    ax.legend(loc="upper right", title="run (dashed lines: 0.5, 1, 2 %)")
    # A3
    ax = axes[1, 0]
    order = [k for k in ("obs", "A1", "A2", "A3", "linear_U35") if k in cr["per_surface"]]
    names = {"obs": "Real landscape\n(lidar)", "A1": "Nonlinear A1\n(U 65, D 0.0025)", "A2": "Nonlinear A2\n(U 65, D 0.0032)", "A3": "Nonlinear A3\n(U 35, D 0.0025)", "linear_U35": "Linear split,\nfield D, U 35"}
    meth = [("a_lidar_pixels", "11 m quadratic at the lidar's crest pixels", "#444444"), ("b_lidar_pixels", "Heimsath's 5 m Laplacian at the lidar's crest pixels", "#1f78b4"),
            ("a_own_crests", "11 m quadratic on the surface's own crests", "#e6550d")]
    xs = np.arange(len(order))
    for j, (m, lab, c) in enumerate(meth):
        ax.bar(xs + (j - 1) * 0.26, [cr["per_surface"][k][m]["median"] for k in order], width=0.25, color=c, label=lab)
    for i, k in enumerate(order):
        ud = cr["per_surface"][k].get("U_over_D")
        if ud:
            ax.plot([i - 0.42, i + 0.42], [ud, ud], color="k", lw=1.2, ls=":")
    ax.plot([], [], color="k", lw=1.2, ls=":", label="U/D of the model")
    ax.set_xticks(xs)
    ax.set_xticklabels([names[k] for k in order])
    ax.set_ylabel("crest curvature (m⁻¹), positive = convex")
    ax.set_ylim(0, 0.036)
    ax.set_title("A3. Is the crest match a window effect?")
    ax.legend(loc="upper left", fontsize=7)
    cap3 = "; ".join(f"{names[k].replace(chr(10), ' ')}: " + " / ".join(f"{cr['per_surface'][k][m]['median']:.4f}" for m, _l, _c in meth) for k in order)
    # A4
    ax = axes[1, 1]
    dxs = [1, 2, 4, 8]
    ax.plot(dxs, [sp["per_dx"][str(d)]["split_D_over_relief_D"] for d in dxs], "o-", color=COL["SC"], label="split model: fitted D ÷ that grid's relief D")
    ax.plot(dxs, [sp["per_dx"][str(d)]["AD_D_over_crest_D"] for d in dxs], "s-", color=COL["AD"], label="AD model: fitted D ÷ that grid's crest D")
    ax.plot(dxs, [sp["per_dx"][str(d)]["split_D_over_1m_relief_D"] for d in dxs], "o--", color=COL["SC"], alpha=0.45, label="split model ÷ the 1 m relief D (Addendum 26)")
    ax.plot(dxs, [sp["per_dx"][str(d)]["AD_D_over_1m_crest_D"] for d in dxs], "s--", color=COL["AD"], alpha=0.45, label="AD model ÷ the 1 m crest D")
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_xticks(dxs)
    ax.set_xlabel("grid spacing (m)")
    ax.set_ylabel("fitted D ÷ the D measured from the lidar's form (1 = agreement)")
    ax.set_ylim(bottom=0)
    ax.set_title("A4. Does the fitted D follow each grid's own measured D?")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.42), fontsize=7)
    cap4 = "; ".join(f"{d} m: split D ÷ relief D {sp['per_dx'][str(d)]['split_D_over_relief_D']:.2f} (relief D {sp['per_dx'][str(d)]['D_relief']['median']:.4f}), AD D ÷ crest D "
                     f"{sp['per_dx'][str(d)]['AD_D_over_crest_D']:.2f} (crest D {sp['per_dx'][str(d)]['D_crest']:.4f}, window {sp['per_dx'][str(d)]['window_m']} m)" for d in dxs)
    fig.suptitle("Four checks left from Addendum 26 (nonlinear split model and grid spacing)", y=1.0)
    fig.tight_layout()
    cw = cr["C_W"]
    save(fig, "fig8_part_a.png",
         "Top left (A1): misfit of the nonlinear split model against K ÷ K₀, stepped away from K₀ by continuation at two critical slopes; filled points are steady solutions and open points are solved with 1 % or more of "
         "interior cells at the slope clip, both from the added chain whose start is carried to the new channel elevations; crosses are the evaluations from the start as the directive wrote it, none of which "
         "converged; the dotted line is the minimum of the parabola through the three best steady points; the grey band is the reading's range; lower misfit is better. Top right (A2): the share of interior hillslope cells at the "
         "clip against S_c along each run's continuation chain; a rule's floor is where a curve crosses its dashed line; only solved evaluations of this addendum's chains are drawn (runs A2 and A3 stopped at 0.676). Bottom left (A3): crest curvature of five surfaces measured three ways; the dotted line "
         "is each model's U/D. Bottom right (A4): fitted D over the D measured from each grid's own block-mean lidar (solid) and over the 1 m value (faint dashed); 1 is agreement. All axes linear.",
         f"A1: {'; '.join(cap1)}; reading C-K {'holds' if nl['C_K']['holds'] else ('fails' if nl['C_K']['holds'] is not None else 'has no value')} with the start as written and {'holds' if nl['C_K_carried']['holds'] else 'fails'} with the carried start. A2: {'; '.join(cap2)}. A3 (11 m at lidar pixels / 5 m at lidar "
         f"pixels / 11 m on own crests, m⁻¹): {cap3}; reading C-W {'holds' if cw['holds'] else 'fails'} (A1: 5 m ÷ 11 m {cw['ratio_5m']:.2f}, own crests ÷ lidar pixels {cw['ratio_own']:.2f}; rule 1.5). A4: {cap4}.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", default="")
    a = p.parse_args()
    figs = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5, "6": fig6, "7": fig7, "8": fig8}
    only = [s for s in a.only.split(",") if s] or list(figs)
    cap_path = out_path("post", "captions.json")
    if os.path.exists(cap_path):
        CAPTIONS.update(load_json(cap_path))
    for k in only:
        figs[k]()
        print(f"figure {k} written", flush=True)
    dump(CAPTIONS, cap_path)


if __name__ == "__main__":
    main()
