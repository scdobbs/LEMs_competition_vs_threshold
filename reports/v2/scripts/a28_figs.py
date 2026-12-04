#!/usr/bin/env python3
"""Addendum 28: the figures of directive section 7 (titles are questions; captions in two parts; numbers in the captions; linear axes
unless a log axis is stated; the better direction marked; maps on the 1 m hillshade lit from the north-west with roads, a scale bar
and a north arrow). Captions to <run>/post/captions.json. usage: a28_figs.py [--only 1,2,...]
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
from a23_common import dump, load_domain, load_json  # noqa: E402
from a24_common import a16_table1_rows  # noqa: E402
from a24_figs import MAPPED_COLOUR, ROAD_GREY, hs_image  # noqa: E402
from a28_common import (  # noqa: E402
    B0_MIN,
    CLASS_PLAIN,
    FIG_DIR,
    MD_RANGE_T,
    MD_WIDTH_MEDIAN,
    MODELS,
    PLAIN,
    PRIMARY,
    TOL_M,
    out_path,
)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 7.5, "figure.titlesize": 12})
CAPTIONS: dict[str, dict[str, str]] = {}
CC = {1: "#d95f02", 2: "#1b9e77", 3: "#7570b3", 4: "#4d4d4d"}
HOLLOW_C, PATH_C = "#7a4a00", "#00c8ff"
SHORT = {"OBS": "Real landscape through the same rule\n(reference)", "AD1": "AD model, rule 1\n(incision at least half of uplift)", "AD2": "AD model, rule 2\n(incision exceeds its own diffusion)",
         "SC": "Linear split model, self-consistent\n(K, D re-fitted each pass)", "SCF": "Linear split model, self-consistent,\nK and D held", "NSC": "Nonlinear split model,\nself-consistent", "NSCL": "Nonlinear split model, self-consistent,\nslope-limit share not capped (added)",
         "NL1": "Nonlinear split model, one pass\n(reference)", "PF_C": "Split model as fitted (channels\ncopied from the lidar; reference)", "AD1_dx2": "AD model, rule 1, at 2 m",
         "AD1_dx4": "AD model, rule 1, at 4 m", "AD1_dx8": "AD model, rule 1, at 8 m"}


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


def load() -> tuple[dict, dict, pd.DataFrame, pd.DataFrame]:
    fld = load_json(out_path("bracket", "field.json"))
    tst = load_json(out_path("bracket", "test.json"))
    df = pd.read_parquet(out_path("bracket", "per_hollow.parquet"))
    f = pd.DataFrame(fld["per_hollow"]).set_index("pick_id")
    return fld, tst, df, f


def present(tst: dict) -> list[str]:
    return [k for k in MODELS if k in tst["models"]]


def flag(tst: dict, k: str) -> str:
    i = tst["info"].get(k, {})
    if k in ("SCF", "NSC", "NSCL") and not i.get("finished", True):
        return f" [run not finished: iteration {i.get('scored_iteration')}]"
    return ""


def flag_nl(tst: dict, k: str) -> str:
    """The same flag on a line of its own (panel titles)."""
    return flag(tst, k).replace(" [", "\n[")


def nsc_note(tst: dict) -> str:
    """One sentence for the captions when the nonlinear self-consistent runs stopped without a network of their own (so they have no row or panel)."""
    out = ""
    if tst["info"].get("NSC", {}).get("no_surface"):
        out += (" The nonlinear split model's self-consistent run has no row or panel: it stopped at its first pass because no critical slope on the allowed ladder gave a steady solution "
                "(section 4.2 of the report).")
    if tst["info"].get("NSCL", {}).get("no_surface"):
        out += (" An added variant that accepts any converged solve finished one pass, whose network is the one scored as 'Nonlinear split model, one pass', and stopped at the second, where no solve "
                "converged (section 4.3).")
    return out


# ----------------------------------------------------------------------------- 1: the map

def fig1() -> None:
    from scipy.ndimage import uniform_filter
    dom = load_domain()
    fld, _tst, _df, f = load()
    fz = np.load(out_path("bracket", "field.npz"))
    ny, nx = dom["shape"]
    W = 400
    cnt = np.zeros((ny, nx))
    cnt[f.row.to_numpy(), f.col.to_numpy()] = 1
    dens = uniform_filter(cnt, size=W, mode="constant") * W * W
    inside = uniform_filter((dom["domain"] & dom["poly"]).astype(float), size=W, mode="constant")
    dens[inside < 0.6] = -1
    d = dens.copy()
    d[: W // 2, :] = d[-W // 2:, :] = -1
    d[:, : W // 2] = d[:, -W // 2:] = -1
    wins = []
    for _ in range(3):
        r, c = np.unravel_index(int(np.argmax(d)), d.shape)
        wins.append((r - W // 2, c - W // 2, int(round(d[r, c]))))
        d[max(r - W, 0): r + W, max(c - W, 0): c + W] = -1
    hs = hs_image(dom["Z"])
    road = dom["road_dist"] <= 0.5
    upper = np.zeros((ny, nx), dtype=bool)
    for pid in f.index:
        upper.ravel()[fz[f"upper_{pid}"].astype(np.int64)] = True
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.5))
    shown = []
    for ax, (r0, c0, _n) in zip(axes, wins, strict=True):
        ax.imshow(hs[r0:r0 + W, c0:c0 + W], cmap="gray", vmin=0, vmax=1, extent=(c0, c0 + W, r0 + W, r0), interpolation="nearest")
        tint = np.zeros((W, W, 4))
        tint[upper[r0:r0 + W, c0:c0 + W]] = (1.0, 0.88, 0.30, 0.38)
        ax.imshow(tint, extent=(c0, c0 + W, r0 + W, r0), interpolation="nearest", zorder=2)
        rr, cc = np.nonzero(road[r0:r0 + W, c0:c0 + W])
        ax.scatter(cc + c0 + 0.5, rr + r0 + 0.5, s=0.6, color=ROAD_GREY, marker="s", linewidths=0, zorder=2)
        n_in = 0
        for pid in f.index:
            q = f.loc[pid]
            ring = fz[f"ring_{pid}"]
            rc = np.column_stack([dom["y1"] - ring[:, 1], ring[:, 0] - dom["x0"]])
            if not ((rc[:, 0] >= r0) & (rc[:, 0] < r0 + W) & (rc[:, 1] >= c0) & (rc[:, 1] < c0 + W)).any():
                continue
            ax.plot(rc[:, 1], rc[:, 0], color="w", lw=2.2, zorder=3)
            ax.plot(rc[:, 1], rc[:, 0], color=HOLLOW_C, lw=1.1, zorder=4)
            path = fz[f"path_{pid}"]
            ax.plot(path[:, 1] + 0.5, path[:, 0] + 0.5, color=PATH_C, lw=1.1, zorder=5)
            ax.scatter([q.toe_col + 0.5], [q.toe_row + 0.5], marker="x", s=46, color="k", linewidths=1.8, zorder=6)
            ax.scatter([q.col + 0.5], [q.row + 0.5], marker="^", s=64, color=MAPPED_COLOUR, edgecolors="k", linewidths=0.7, zorder=7)
            if r0 <= q.row < r0 + W and c0 <= q.col < c0 + W:
                n_in += 1
        shown.append(n_in)
        ax.set_xlim(c0, c0 + W)
        ax.set_ylim(r0 + W, r0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.plot([c0 + 20, c0 + 120], [r0 + W - 18, r0 + W - 18], color="k", lw=3, zorder=8)
        ax.text(c0 + 70, r0 + W - 24, "100 m", ha="center", va="bottom", fontsize=9, zorder=8, bbox={"facecolor": "w", "alpha": 0.7, "edgecolor": "none", "pad": 1})
        ax.annotate("N", xy=(c0 + W - 22, r0 + 14), xytext=(c0 + W - 22, r0 + 58), ha="center", va="center", fontsize=10, fontweight="bold", arrowprops={"arrowstyle": "-|>", "color": "k", "lw": 1.6}, zorder=8,
                    bbox={"facecolor": "w", "alpha": 0.7, "edgecolor": "none", "pad": 1})
        ax.set_title(f"window at {dom['x0'] + c0:.0f} E, {dom['y1'] - r0 - W:.0f} N (lower left; EPSG:6339)")
    leg = [Line2D([], [], marker="^", color=MAPPED_COLOUR, markeredgecolor="k", ls="none", ms=9, label="mapped heads (Steve's picks, version 2)"),
           Line2D([], [], color=HOLLOW_C, lw=1.5, label="colluvial hollows (Steve's tracing of M&D Fig. 3)"), Patch(color=(1.0, 0.88, 0.30, 0.6), label="upper hollow (drains to the mapped head)"),
           Line2D([], [], color=PATH_C, lw=1.5, label="downslope reference path (300 m)"), Line2D([], [], marker="x", color="k", ls="none", ms=8, mew=1.8, label="toe (the path leaves the deposit)"),
           Line2D([], [], color=ROAD_GREY, lw=1.5, label="roads (TIGER)")]
    fig.legend(handles=leg, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Where are the field brackets? (three 400 m × 400 m windows of the 1 m lidar hillshade, lit from the north-west)", y=0.98)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    s = fld["summary"]
    save(fig, "fig1_brackets_map.png",
         "Three windows of the 1 m lidar hillshade (light from the upper left), each 400 m on a side: the three non-overlapping windows inside the study area that hold the most mapped heads. Brown outlines are "
         "the colluvial hollows Steve traced from M&D's Fig. 3; orange triangles are his mapped channel heads. From each head the light-blue line runs 300 m down the valley; the black cross marks the toe, the "
         "last point of that line inside the deposit. The field bracket in a hollow is the stretch of light-blue line from the triangle to the cross. The yellow tint is the upper hollow: the part of the deposit "
         "whose water reaches the head. Roads are grey. North is up.",
         f"The windows hold {', '.join(str(n) for n in shown)} of the 67 mapped heads. Over all 67 hollows the toe lies a median {s['T_m']['median']:.0f} m below the head (middle half {s['T_m']['q25']:.0f} to "
         f"{s['T_m']['q75']:.0f} m) and the upper hollow reaches a median {s['upslope_extent_m']['median']:.0f} m above it ({s['upslope_extent_m']['q25']:.0f} to {s['upslope_extent_m']['q75']:.0f} m). In "
         f"{fld['counts']['T_zero']} hollows the head is at the deposit's lower end (toe distance zero).")


# ----------------------------------------------------------------------------- 2: the traced hollows against M&D

def _strip(ax, vals, y, colour, marker, rng):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    ax.scatter(v, y + rng.uniform(-0.18, 0.18, v.size), s=16, color=colour, marker=marker, alpha=0.75, edgecolors="k", linewidths=0.3, zorder=3)
    if v.size:
        ax.plot([np.percentile(v, 25), np.percentile(v, 75)], [y - 0.32, y - 0.32], color="k", lw=3, zorder=4)
        ax.plot([np.median(v)] * 2, [y - 0.42, y - 0.22], color="k", lw=2, zorder=5)


def fig2() -> None:
    fld, _tst, _df, f = load()
    rng = np.random.default_rng(28)
    import csv

    from a28_bracket import A16_TABLE1
    with open(A16_TABLE1) as fh:
        w1 = np.array([float(r["colluvial_fill_width_m"]) for r in csv.DictReader(fh)])
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.2), gridspec_kw={"width_ratios": [1.1, 1.1, 0.9]})
    ax = axes[0]
    _strip(ax, w1, 1, "0.45", "o", rng)
    _strip(ax, f.fill_width_m, 0, HOLLOW_C, "s", rng)
    ax.axvline(MD_WIDTH_MEDIAN, color="k", lw=0.8, ls="--")
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["M&D Table 1\n(field, 63 heads)", "traced hollows\n(67, at the mapped head)"])
    ax.set_ylim(-0.7, 1.5)
    ax.set_xlim(left=0)
    ax.set_xlabel("width of the colluvial fill at the channel head (m)")
    ax.set_title("Are the traced deposits as wide as M&D measured?")
    ax = axes[1]
    _strip(ax, f.upslope_extent_m, 1, "#b8860b", "o", rng)
    _strip(ax, f.T_m, 0, "k", "x", rng)
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["upslope extent of the\nhollow above the head", "toe distance T\nbelow the head"])
    ax.set_ylim(-0.7, 1.5)
    ax.set_xlim(left=0)
    ax.set_xlabel("distance from the mapped head (m)")
    ax.set_title("How far does each deposit reach above and below its head?")
    ax = axes[2]
    g = f[f.a27_axis_above_m.notna()]
    ax.scatter(g.a27_axis_above_m, g.upslope_extent_m, s=18, color="#b8860b", edgecolors="k", linewidths=0.3, zorder=3)
    lim = float(max(g.a27_axis_above_m.max(), g.upslope_extent_m.max())) * 1.05
    ax.plot([0, lim], [0, lim], color="k", lw=0.8, ls="--", zorder=2)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Addendum 27 axis length above the pick (m)")
    ax.set_ylabel("upslope extent of the traced hollow (m)")
    ax.set_title("Do the hollows reach above the Addendum 27 axes?")
    for a in axes:
        a.grid(color="0.9", zorder=0)
    fig.suptitle("Do the traced hollows look like M&D's deposits?", y=1.02)
    fig.tight_layout()
    s, c, F1 = fld["summary"], fld["counts"], fld["F1"]
    save(fig, "fig2_hollows_vs_md.png",
         "Left: one dot per channel head, the width of the colluvial fill at the head. Top row, M&D's field measurements (Table 1); bottom row, the traced hollows, measured across the valley through the mapped "
         "head. The black bar is the middle half and the tick the median; the dashed line is Table 1's median. Middle: one dot per hollow, how far the traced deposit reaches above the head (top row) and how far "
         "the toe lies below it (bottom row). Right: for heads 1 to 64, the upslope extent of the traced hollow against the length of the Addendum 27 hollow axis above the pick; points above the dashed 1:1 line "
         "are hollows that reach farther up than that axis did. All axes are linear, from zero.",
         f"Fill width at the head: traced hollows median {s['fill_width_m']['median']:.0f} m (middle half {s['fill_width_m']['q25']:.0f} to {s['fill_width_m']['q75']:.0f}); M&D Table 1 median "
         f"{fld['table1_width']['median']:.0f} m ({fld['table1_width']['q25']:.0f} to {fld['table1_width']['q75']:.0f}); ratio {F1['ratio']:.2f} (reading F-1 {'holds' if F1['holds'] else 'fails'}: within 0.67 to 1.5). "
         f"Upslope extent median {s['upslope_extent_m']['median']:.0f} m ({s['upslope_extent_m']['q25']:.0f} to {s['upslope_extent_m']['q75']:.0f}); toe distance T median {s['T_m']['median']:.0f} m "
         f"({s['T_m']['q25']:.0f} to {s['T_m']['q75']:.0f}), zero in {c['T_zero']} hollows and under 10 m in {c['T_under_10']}. The upslope extent exceeds the Addendum 27 axis length in "
         f"{c['extent_exceeds_a27_axis']} of {c['n_with_a27_axis']} hollows (axis median {s['a27_axis_above_m']['median']:.0f} m; extent median over the same heads {s['upslope_extent_m_heads_1_64']['median']:.0f} m).")


# ----------------------------------------------------------------------------- 3: the main figure

def fig3() -> None:
    _fld, tst, _df, _f = load()
    keys = present(tst)
    order = ["OBS"] + [k for k in PRIMARY if k in keys] + [k for k in keys if k not in PRIMARY and k != "OBS"]
    fig, ax = plt.subplots(figsize=(11.5, 0.62 * len(order) + 2.0))
    y = np.arange(len(order))[::-1]
    stack = (2, 3, 1, 4)
    for yi, k in zip(y, order, strict=True):
        left = 0.0
        for c in stack:
            v = tst["models"][k]["shares"][str(c)]
            ax.barh(yi, v, left=left, color=CC[c], edgecolor="w", height=0.72, zorder=3)
            left += v
    ax.axvline(B0_MIN, color="k", lw=1.4, ls="--", zorder=5)
    ax.axhline(y[0] - 0.5, color="0.4", lw=0.8)
    if len(order) > 1 + len([k for k in PRIMARY if k in keys]):
        ax.axhline(y[len([k for k in PRIMARY if k in keys])] - 0.5, color="0.4", lw=0.8, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT[k] + flag(tst, k) for k in order])
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of the 67 hollows  (green + purple = inside the field bracket; better is further right, past the dashed line at 0.6)")
    ax.legend(handles=[Patch(color=CC[2], label="at the mapped head (within 10 m)"), Patch(color=CC[3], label="within the fill (head to toe)"), Patch(color=CC[1], label="too high (channel up in the unchanneled hollow)"),
                       Patch(color=CC[4], label="retreated (below the toe, or no channel)"), Line2D([], [], color="k", ls="--", lw=1.4, label="0.6 of hollows inside the bracket")],
              loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.09))
    ax.set_title("Where does each model start its channels relative to the field bracket?")
    fig.tight_layout()
    rows = "; ".join(f"{PLAIN[k]}{flag(tst, k)}: {tst['models'][k]['counts']['1']} too high, {tst['models'][k]['counts']['2']} at the head, {tst['models'][k]['counts']['3']} within the fill, "
                     f"{tst['models'][k]['counts']['4']} retreated (inside the bracket {tst['models'][k]['share_23']:.2f})" for k in order)
    b0 = tst["readings"]["B0"]
    save(fig, "fig3_bracket_classes.png",
         "One bar per model, split by where the model's channel starts in each of the 67 hollows. From the left: green, at the mapped head (within 10 m); purple, within the colluvial fill between the head and "
         "the deposit's toe; orange, too high (the channel runs more than 10 m up into the unchanneled hollow above the head); dark grey, retreated (the channel starts below the toe, or there is none within "
         "300 m). Green plus purple is the share of hollows where the channel starts inside the field bracket; the dashed line is the 0.6 that the readings ask for. The top bar is the reference, the real "
         "landscape read through the same rule; the next rows are the models the readings are written for; below the dotted line are reference and sensitivity rows.",
         f"{rows}. Reading B-0 (the reference reaches 0.6) {'holds' if b0['holds'] else 'fails'} at {b0['share_23']:.2f}.{nsc_note(tst)}")


# ----------------------------------------------------------------------------- 4: position against the reach of the fill

def fig4() -> None:
    _fld, tst, df, _f = load()
    keys = [k for k in PRIMARY + ["NSCL"] if k in tst["models"]]
    fig, axes = plt.subplots(1, len(keys), figsize=(3.5 * len(keys), 4.6), sharex=True, sharey=True, squeeze=False)
    xmax = float(df.T_m.max()) * 1.05
    ylo, yhi = -320.0, 220.0  # p, + upslope
    for ax, k in zip(axes[0], keys, strict=True):
        g = df[df.model == k]
        xs = np.array([0, xmax])
        ax.fill_between(xs, TOL_M, yhi, color=CC[1], alpha=0.16, zorder=0)
        ax.fill_between(xs, -TOL_M, TOL_M, color=CC[2], alpha=0.22, zorder=0)
        ax.fill_between(xs, -(xs + TOL_M), -TOL_M, color=CC[3], alpha=0.20, zorder=0)
        ax.fill_between(xs, ylo, -(xs + TOL_M), color=CC[4], alpha=0.14, zorder=0)
        has = np.isfinite(g.p_m)
        ax.scatter(g.T_m[has], np.clip(g.p_m[has], ylo + 5, yhi - 5), s=20, c=[CC[c] for c in g["class"][has]], edgecolors="k", linewidths=0.4, zorder=3)
        if (~has).any():
            ax.scatter(g.T_m[~has], np.full(int((~has).sum()), ylo + 8), s=28, marker="v", c=CC[4], edgecolors="k", linewidths=0.4, zorder=3)
        ax.set_title(SHORT[k] + flag_nl(tst, k), fontsize=8)
        ax.set_xlim(0, xmax)
        ax.set_ylim(ylo, yhi)
        ax.set_xlabel("toe distance T: how far the fill\nreaches below the head (m)")
        ax.grid(color="0.92", zorder=0)
    ax0 = axes[0][0]
    ax0.set_ylabel("channel start relative to the mapped head (m)\n← downslope of the head (−)          upslope of the head (+) →")
    ax0.text(xmax * 0.97, 150, "too high", ha="right", va="center", fontsize=8, color=CC[1])
    ax0.text(xmax * 0.97, 0, "at the head", ha="right", va="center", fontsize=8, color=CC[2])
    ax0.text(xmax * 0.97, -95, "within the fill", ha="right", va="center", fontsize=8, color=CC[3])
    ax0.text(xmax * 0.45, -250, "retreated (below the toe)", ha="center", va="center", fontsize=8, color=CC[4])
    fig.suptitle("How far is each start from the head, against how far the fill reaches?", y=1.0)
    fig.tight_layout()
    rows = "; ".join(f"{PLAIN[k]}{flag(tst, k)}: median position {tst['models'][k]['p']['median']:+.0f} m (middle half {tst['models'][k]['p']['q25']:+.0f} to {tst['models'][k]['p']['q75']:+.0f}; + is upslope), "
                     f"median position ÷ T {tst['models'][k]['p_over_T']['median']:+.2f} over the {tst['models'][k]['p_over_T']['n']} hollows with T ≥ 10 m, {tst['models'][k]['n_no_p']} without a channel" for k in keys)
    save(fig, "fig4_position_vs_toe.png",
         "One panel per model, one dot per hollow. Across: the toe distance T, how far the colluvial fill reaches below the mapped head in that hollow. Up and down: where the model starts its channel, in metres "
         "from the mapped head; positive is upslope of the head (towards the top), negative is downslope. The coloured bands are the four classes: orange at the top, too high; the green strip, within 10 m of the "
         "head; the purple wedge, within the fill (it widens to the right because a longer fill gives more room); grey at the bottom, retreated below the toe. Dots are coloured by their class; a triangle on the "
         "bottom edge is a hollow with no channel within 300 m. Both axes are linear; positions beyond the plotted range are drawn at its edge.",
         f"{rows}. T is zero in {tst['n_T_zero']} hollows, where the purple wedge has no width.{nsc_note(tst)}")


# ----------------------------------------------------------------------------- 5: do the self-consistent networks settle?

def fig5() -> None:
    _fld, tst, _df, _f = load()
    runs = [k for k in ("SCF", "NSC", "NSCL") if k in tst["selfcons"] and k in tst["by_iteration"] and any("mse_poly" in q for q in tst["selfcons"][k]["iterations"])]
    if not runs:
        print("figure 5 skipped: no self-consistent run yet", flush=True)
        return
    fig, axes = plt.subplots(4, len(runs), figsize=(6.2 * len(runs), 9.6), sharex=True, squeeze=False)
    cap = []
    for j, k in enumerate(runs):
        rec = tst["selfcons"][k]
        its = [q for q in rec["iterations"] if "mse_poly" in q]
        x = np.array([q["iteration"] for q in its])
        n0, m0 = rec["start"]["n_mask"], rec["start"].get("mse_poly")
        ax = axes[0][j]
        ax.plot(np.r_[0, x], np.r_[n0, [q["n_mask"] for q in its]], "o-", color="k", ms=4)
        ax.set_ylabel("channel cells in the network")
        ax.set_ylim(0, 1.12 * max([q["n_mask"] for q in its] + [n0]))
        ax.set_title(SHORT[k].replace("\n", " ") + flag_nl(tst, k), fontsize=9)
        ax = axes[1][j]
        ax.plot(x, [q["mse_poly"] for q in its], "o-", color="k", ms=4)
        if m0 is not None:
            ax.plot([0], [m0], "o", color="k", ms=4)
        ax.set_ylabel("misfit inside the M&D area (m²)\n(lower is better)")
        ax.set_ylim(0, 1.12 * max([q["mse_poly"] for q in its] + [m0 or 0]))
        ax = axes[2][j]
        if k in ("NSC", "NSCL"):
            ax.plot(x, [q["S_c"] for q in its], "o-", color="k", ms=4)
            ax.axhline(rec["S_c_held"], color="0.5", lw=0.8, ls="--")
            ax.set_ylabel("critical slope S_c used\n(dashed: the held value)")
            ax.set_ylim(0.5, max(0.72, max([q["S_c"] for q in its] + [0.6]) * 1.03))
        else:
            ax.plot(x, [100 * q["change"] for q in its], "o-", color="k", ms=4)
            ax.axhline(0.5, color="0.5", lw=0.8, ls="--")
            ax.set_ylabel("network cells changed from\nthe previous pass (%)\n(dashed: 0.5 %)", fontsize=8)
            ax.set_ylim(bottom=0)
        ax = axes[3][j]
        bi = tst["by_iteration"][k]
        xb = np.array([q["iteration"] for q in bi])
        bottom = np.zeros(xb.size)
        for c in (2, 3, 1, 4):
            v = np.array([q["shares"][str(c)] for q in bi])
            ax.bar(xb, v, bottom=bottom, color=CC[c], width=0.85, zorder=3)
            bottom += v
        ax.axhline(B0_MIN, color="k", lw=1.2, ls="--", zorder=5)
        ax.set_ylim(0, 1)
        ax.set_ylabel("share of the 67 hollows by class")
        ax.set_xlabel("iteration (0 = the starting network)")
        ax.set_xlim(-0.6, max(20, int(xb.max())) + 0.6)
        ax.set_xticks(range(0, max(20, int(xb.max())) + 1, 2))
        ch = [q["change"] for q in its]
        cap.append(f"{PLAIN[k]}{flag(tst, k)}: { {'max_iter': 'did not settle', 'converged': 'settled', 'cycle': 'ended in a cycle'}.get(rec['status'], rec['status'])} after {len(rec['iterations'])} iterations" + (f" (cycle of length {rec['cycle_length']})" if rec.get("cycle_length") else "")
                   + f"; network {n0:,} cells at the start, {its[-1]['n_mask']:,} at the last iteration; cells changed per pass {100 * min(ch):.1f} to {100 * max(ch):.1f} % (last {100 * ch[-1]:.1f} %); misfit "
                   f"{min(q['mse_poly'] for q in its):.0f} to {max(q['mse_poly'] for q in its):.0f} m² (last {its[-1]['mse_poly']:.0f}); share inside the bracket per iteration {min(q['share_23'] for q in bi):.2f} to "
                   f"{max(q['share_23'] for q in bi):.2f}" + (f"; S_c used {min(q['S_c'] for q in its):.3f} to {max(q['S_c'] for q in its):.3f}" if k in ("NSC", "NSCL") else ""))
    for a in axes.ravel():
        a.grid(color="0.92", zorder=0)
    fig.legend(handles=[Patch(color=CC[2], label="at the mapped head"), Patch(color=CC[3], label="within the fill"), Patch(color=CC[1], label="too high"), Patch(color=CC[4], label="retreated"),
                        Line2D([], [], color="k", ls="--", lw=1.2, label="0.6 inside the bracket")], loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("Does each split model's own channel network settle?", y=1.0)
    fig.tight_layout(rect=(0, 0.03, 1, 0.99))
    # the caption describes only the columns the figure has (Addendum 29 housekeeping)
    has_lin, has_nl = any(k == "SCF" for k in runs), any(k in ("NSC", "NSCL") for k in runs)
    lead = "One column per self-consistent run" if len(runs) > 1 else "One self-consistent run"
    third = []
    if has_lin:
        third.append(("for the linear run, " if has_nl else "") + "the share of network cells that changed from the previous pass (a settled network is below the dashed 0.5 % line)")
    if has_nl:
        third.append(("for the nonlinear run, " if has_lin else "") + "the critical slope that gave a steady solution (the dashed line is the held value)")
    save(fig, "fig5_selfconsistent.png",
         f"{lead}; nothing is re-fitted between passes. Each pass finds the channel heads on the model's own surface and solves the model again on that network. Top: the number of "
         f"channel cells. Second: the misfit to the lidar inside the M&D study area. Third: {'; '.join(third)}. Bottom: the 67 hollows by class at each pass (green and purple are inside "
         "the field bracket; the dashed line is 0.6). A network that settles shows flat lines and bars that stop changing. All axes are linear.",
         ". ".join(cap) + ".")


# ----------------------------------------------------------------------------- 6: A S^2 at the starts

def fig6() -> None:
    _fld, tst, df, f = load()
    keys = present(tst)
    t1 = np.array([r[1] * r[0] ** 2 for r in a16_table1_rows()])
    heads = tst["heads"]
    Th = _heads_T()
    bins = np.geomspace(10, 1e5, 33)
    lo_edge = bins[0]
    ncol = 4
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(17, 3.0 * nrow), sharex=True, sharey=True, squeeze=False)
    for ax, k in zip(axes.ravel(), keys, strict=False):
        v = df[df.model == k].T_start.to_numpy()
        v = np.clip(v[np.isfinite(v)], lo_edge * 1.01, bins[-1] * 0.99)
        ax.axvspan(*MD_RANGE_T, color="#e5f0e0", zorder=0)
        ax.hist(v, bins=bins, color="0.55", alpha=0.9, zorder=2)
        ax.hist(np.clip(Th, lo_edge * 1.01, None), bins=bins, histtype="step", color=MAPPED_COLOUR, lw=1.6, zorder=3)
        ax.hist(t1, bins=bins, histtype="step", color="k", lw=1.1, ls="--", zorder=3)
        ax.set_xscale("log")
        ax.set_title(SHORT[k] + flag_nl(tst, k), fontsize=8)
    for ax in axes.ravel()[len(keys):]:
        ax.set_visible(False)
    for ax in axes[-1, :]:
        ax.set_xlabel("area × slope² the M&D-style measurement gives\nat the channel start, m² (log axis)")
    for ax in axes[:, 0]:
        ax.set_ylabel("hollows")
    fig.legend(handles=[Patch(color="0.55", label="where the model starts its channels (filled)"), Line2D([], [], color=MAPPED_COLOUR, lw=1.6, label="at the 67 mapped heads (Steve's picks)"),
                        Line2D([], [], color="k", lw=1.1, ls="--", label="M&D Table 1 (field)"), Patch(color="#e5f0e0", label="M&D (1992) range, 500 to 4,000 m²")],
               loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("What would M&D have measured where each model starts its channels?", y=1.05)
    fig.tight_layout()
    rows = "; ".join(f"{PLAIN[k]}{flag(tst, k)}: median {tst['models'][k]['AS2']['median']:,.0f} m² ({tst['models'][k]['AS2']['median_over_heads']:.2f} × the heads'), middle half "
                     f"{tst['models'][k]['AS2']['q25']:,.0f} to {tst['models'][k]['AS2']['q75']:,.0f}, Kolmogorov–Smirnov distance {tst['models'][k]['AS2']['ks_D']:.2f} (p {tst['models'][k]['AS2']['ks_p']:.1g}), "
                     f"in the 500–4,000 m² range {tst['models'][k]['AS2']['share_in_md_range']:.2f}" for k in keys if "AS2" in tst["models"][k])
    save(fig, "fig6_area_slope2_at_starts.png",
         "One panel per model. The filled histogram counts the 67 hollows by the area × slope² that the M&D-style measurement gives on the real lidar at the spot where that model starts its channel: 'if the "
         "channel started here, what would M&D have measured?'. The orange outline, the same in every panel, is that measurement at Steve's mapped heads; the dashed black outline is M&D's own Table 1. The green "
         "band is the range M&D (1992) report, 500 to 4,000 m². A model that starts its channels where the field does has a filled histogram lying on the orange outline. The x axis is logarithmic; values below "
         f"{lo_edge:g} m² (including zero) are drawn in the first bin.",
         f"At the 67 mapped heads: median {heads['AS2']['median']:,.0f} m² (middle half {heads['AS2']['q25']:,.0f} to {heads['AS2']['q75']:,.0f}; {heads['share_in_md_range']:.2f} in the M&D range); Table 1: median "
         f"{np.median(t1):,.0f} m². {rows}. The p-values are descriptive (the same 67 hollows in every panel).{nsc_note(tst)}")
    _ = f


def _heads_T() -> np.ndarray:
    return np.array(load_json(out_path("bracket", "heads_AS2.json"))["T"], dtype=float)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", default="")
    a = p.parse_args()
    figs = {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5, 6: fig6}
    sel = [int(v) for v in a.only.split(",") if v] or list(figs)
    cp = out_path("post", "captions.json")
    if os.path.exists(cp):
        CAPTIONS.update(load_json(cp))
    for i in sel:
        figs[i]()
        print(f"figure {i} done", flush=True)
    dump(CAPTIONS, cp)
    _ = CLASS_PLAIN


if __name__ == "__main__":
    main()
