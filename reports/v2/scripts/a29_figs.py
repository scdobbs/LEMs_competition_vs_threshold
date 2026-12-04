#!/usr/bin/env python3
"""Addendum 29: the figures of directive section 6 (titles are questions; captions in two parts; numbers in the captions; linear axes;
the better direction said; maps on the 1 m hillshade lit from the north-west with roads, a scale bar and a north arrow). Captions to
<run>/post/captions.json. usage: a29_figs.py [--only 1,2,...]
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
from a24_figs import MAPPED_COLOUR, ROAD_GREY, hs_image  # noqa: E402
from a28_common import unpack  # noqa: E402
from a29_common import (  # noqa: E402
    CLIP_RULE,
    FIG_DIR,
    H1_MARGIN,
    MODELS,
    N1_MAX_SC,
    PLAIN,
    PRIMARY,
    TOL_M,
    a28_path,
    network_mask,
    out_path,
)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 7.5, "figure.titlesize": 12})
CAPTIONS: dict[str, dict[str, str]] = {}
CC = {1: "#d95f02", 2: "#1b9e77", 3: "#7570b3", 4: "#4d4d4d"}
HOLLOW_C, PATH_C, LINE_C = "#7a4a00", "#00c8ff", "#e7298a"
UL_RGBA, STRIP_RGBA = (1.0, 0.88, 0.30, 0.45), (0.84, 0.10, 0.11, 0.55)
NET_C = {"N0": "#1b9e77", "N1": "#d95f02", "N2": "#7570b3"}
NET_PLAIN = {"N0": "the lidar's network (control)", "N1": "the model's own first-pass network", "N2": "the second-pass network of the added variant"}
ORDER = ["OBS"] + PRIMARY + [k for k in MODELS if k not in PRIMARY and k != "OBS"]
SHORT = {"OBS": "Real landscape through\nthe same rule", "AD1": "AD model", "SCF": "Linear split model,\nself-consistent, K and D held", "NL1": "Nonlinear split model,\none pass",
         "SC": "Linear split model, self-consistent,\nK and D re-fitted", "PF_C": "Split model as fitted\n(the lidar's network)", "AD1_dx2": "AD model at 2 m", "AD1_dx4": "AD model at 4 m",
         "AD1_dx8": "AD model at 8 m"}


UG_C = "#0b3d91"


def save(fig, name: str, how: str, what: str) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.text(0.01, -0.01, f"How to read: {how}\nWhat it shows: {what}", ha="left", va="top", fontsize=8.5, wrap=True, transform=fig.transFigure)
    path = os.path.join(FIG_DIR, name)
    for sc in (1.0, 0.8, 0.6, 0.45):
        fig.savefig(path, dpi=int(160 * sc), bbox_inches="tight", facecolor="white")
        if os.path.getsize(path) <= 5_000_000:
            break
    plt.close(fig)
    CAPTIONS[name] = {"how": how, "what": what}


def decor(ax, r0: int, c0: int, W: int) -> None:
    ax.set_xlim(c0, c0 + W)
    ax.set_ylim(r0 + W, r0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.plot([c0 + 12, c0 + 62], [r0 + W - 12, r0 + W - 12], color="k", lw=3, zorder=20)
    ax.text(c0 + 37, r0 + W - 17, "50 m", ha="center", va="bottom", fontsize=9, zorder=20, bbox={"facecolor": "w", "alpha": 0.75, "edgecolor": "none", "pad": 1})
    ax.annotate("N", xy=(c0 + W - 16, r0 + 10), xytext=(c0 + W - 16, r0 + 44), ha="center", va="center", fontsize=10, fontweight="bold", arrowprops={"arrowstyle": "-|>", "color": "k", "lw": 1.6}, zorder=20,
                bbox={"facecolor": "w", "alpha": 0.75, "edgecolor": "none", "pad": 1})


def tint(ax, mask: np.ndarray, r0: int, c0: int, W: int, rgba, z: float) -> None:
    im = np.zeros((W, W, 4))
    im[mask[r0:r0 + W, c0:c0 + W]] = rgba
    ax.imshow(im, extent=(c0, c0 + W, r0 + W, r0), interpolation="nearest", zorder=z)


def window_at(r: int, c: int, W: int, shape: tuple[int, int]) -> tuple[int, int]:
    return int(min(max(r - W // 2, 0), shape[0] - W)), int(min(max(c - W // 2, 0), shape[1] - W))


def field():
    f = pd.DataFrame(load_json(a28_path("bracket", "field.json"))["per_hollow"]).set_index("pick_id")
    return f, np.load(a28_path("bracket", "field.npz"))


def base_map(ax, dom, hs, f, fz, r0: int, c0: int, W: int, paths: bool = True) -> list[int]:
    ax.imshow(hs[r0:r0 + W, c0:c0 + W], cmap="gray", vmin=0, vmax=1, extent=(c0, c0 + W, r0 + W, r0), interpolation="nearest", zorder=1)
    rr, cc = np.nonzero(dom["road_dist"][r0:r0 + W, c0:c0 + W] <= 0.5)
    ax.scatter(cc + c0 + 0.5, rr + r0 + 0.5, s=1.2, color=ROAD_GREY, marker="s", linewidths=0, zorder=4)
    inside = []
    for pid in f.index:
        q = f.loc[pid]
        ring = fz[f"ring_{pid}"]
        rc = np.column_stack([dom["y1"] - ring[:, 1], ring[:, 0] - dom["x0"]])
        if not ((rc[:, 0] >= r0) & (rc[:, 0] < r0 + W) & (rc[:, 1] >= c0) & (rc[:, 1] < c0 + W)).any():
            continue
        inside.append(int(pid))
        ax.plot(rc[:, 1], rc[:, 0], color="w", lw=2.4, zorder=8)
        ax.plot(rc[:, 1], rc[:, 0], color=HOLLOW_C, lw=1.2, zorder=9)
        if paths:
            path = fz[f"path_{pid}"]
            ax.plot(path[:, 1] + 0.5, path[:, 0] + 0.5, color=PATH_C, lw=1.1, zorder=10)
            ax.scatter([q.toe_col + 0.5], [q.toe_row + 0.5], marker="x", s=46, color="k", linewidths=1.8, zorder=12)
        ax.scatter([q.col + 0.5], [q.row + 0.5], marker="^", s=64, color=MAPPED_COLOUR, edgecolors="k", linewidths=0.7, zorder=13)
    return inside


# ----------------------------------------------------------------------------- 1: the new upper hollow

def fig1() -> None:
    dom = load_domain()
    f, fz = field()
    geo = load_json(out_path("hollow", "geom.json"))
    gz = np.load(out_path("hollow", "geom.npz"))
    g = pd.DataFrame(geo["per_hollow"]).set_index("pick_id")
    ny, nx = dom["shape"]
    W = 300
    UL = np.zeros((ny, nx), dtype=bool)
    UG = np.zeros((ny, nx), dtype=bool)
    strip = np.zeros((ny, nx), dtype=bool)
    for pid in g.index:
        UL.ravel()[gz[f"UL_{pid}"].astype(np.int64)] = True
        UG.ravel()[gz[f"UG_{pid}"].astype(np.int64)] = True
        strip.ravel()[fz[f"upper_{pid}"].astype(np.int64)] = True
    centres = [28]
    for pid in geo["largest_gain"]:
        if pid in centres:
            continue
        if all(max(abs(f.row[pid] - f.row[q]), abs(f.col[pid] - f.col[q])) >= W for q in centres):
            centres.append(int(pid))
        if len(centres) == 3:
            break
    hs = hs_image(dom["Z"])
    fig, axes = plt.subplots(1, 4, figsize=(21, 6.4), gridspec_kw={"width_ratios": [1, 1, 1, 0.95]})
    W0 = W
    Ws = {}
    any_road = False
    for ax, pid in zip(axes[:3], centres, strict=True):
        W = W0
        r0, c0 = window_at(int(f.row[pid]), int(f.col[pid]), W, (ny, nx))
        if pid == 28:                                              # the whole of the largest hollow, as in the appendix figure
            pf = fz[f"poly_{pid}"].astype(np.int64)
            pr, pc = pf // nx, pf % nx
            W = int(max(W0, 1.25 * max(pr.max() - pr.min(), pc.max() - pc.min())))
            r0, c0 = window_at(int((pr.max() + pr.min()) // 2), int((pc.max() + pc.min()) // 2), W, (ny, nx))
        Ws[pid] = W
        any_road = any_road or bool((dom["road_dist"][r0:r0 + W, c0:c0 + W] <= 0.5).any())
        base_map(ax, dom, hs, f, fz, r0, c0, W)
        tint(ax, UL, r0, c0, W, UL_RGBA, 5)
        tint(ax, strip, r0, c0, W, STRIP_RGBA, 6)
        sub = UG[r0:r0 + W, c0:c0 + W].astype(float)
        if sub.any():
            ax.contour(np.arange(c0, c0 + W) + 0.5, np.arange(r0, r0 + W) + 0.5, sub, levels=[0.5], colors=[UG_C], linewidths=1.7, linestyles=[(0, (3, 3))], zorder=9.5)
        for q in g.index:
            x0_, y0_, x1_, y1_ = gz[f"lineseg_{q}"]
            ax.plot([x0_ - dom["x0"], x1_ - dom["x0"]], [dom["y1"] - y0_, dom["y1"] - y1_], color=LINE_C, lw=2.4, zorder=11, solid_capstyle="butt")
        decor(ax, r0, c0, W)
        ax.set_title(f"all of hollow 28, the largest ({W} m window)" if pid == 28 else f"window centred on head {pid} (large gain from the strip)")
    ax = axes[3]
    ax.scatter(g.strip_share, g.UL_share, s=22, color="#b8860b", edgecolors="k", linewidths=0.4, zorder=3)
    ax.scatter(g.strip_share[centres], g.UL_share[centres], s=70, facecolors="none", edgecolors="k", linewidths=1.3, zorder=4)
    ax.plot([0, 1], [0, 1], color="k", lw=0.8, ls="--", zorder=2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(color="0.9", zorder=0)
    ax.set_xlabel("Addendum 28 strip, share of the traced polygon")
    ax.set_ylabel("new upper hollow (flow version), share of the traced polygon")
    ax.set_title("one dot per hollow; above the dashed 1:1 line\nthe new measure holds more of the polygon")
    leg = [Line2D([], [], marker="^", color=MAPPED_COLOUR, markeredgecolor="k", ls="none", ms=9, label="mapped heads (Steve's picks)"), Line2D([], [], color=HOLLOW_C, lw=1.5, label="colluvial hollows (Steve's tracing of M&D Fig. 3)"),
           Line2D([], [], color=LINE_C, lw=2.4, label="head line"), Patch(color=UL_RGBA[:3], alpha=0.7, label="new upper hollow, flow version (drains across the head line)"),
           Patch(color=STRIP_RGBA[:3], alpha=0.7, label="Addendum 28 strip"), Line2D([], [], color=UG_C, lw=1.7, ls=(0, (3, 3)), label="new upper hollow, geometric version (outline)"),
           Line2D([], [], color=PATH_C, lw=1.5, label="downslope path"), Line2D([], [], marker="x", color="k", ls="none", ms=8, mew=1.8, label="toe")]
    if any_road:
        leg.append(Line2D([], [], color=ROAD_GREY, lw=1.5, label="roads (TIGER)"))
    fig.legend(handles=leg, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Does the new upper hollow capture the bowl above each head?", y=0.99)
    fig.tight_layout(rect=(0, 0.09, 1, 0.97))
    s, c = geo["summary"], geo["counts"]
    per = "; ".join(f"head {pid}: strip {g.strip_cells[pid]:,} m² ({g.strip_share[pid]:.0%} of the polygon), flow version {g.UL_cells[pid]:,} m² ({g.UL_share[pid]:.0%}), geometric version {g.UG_cells[pid]:,} m² "
                    f"({g.UG_share[pid]:.0%})" for pid in centres)
    save(fig, "fig1_upper_hollow.png",
         f"Three windows of the 1 m lidar hillshade (light from the upper left), north up: one of {Ws[28]} m holding all of hollow 28 and two of 300 m centred on heads where the new measure gained most over the "
         "Addendum 28 strip. Brown outlines are the traced colluvial hollows; orange triangles the mapped heads; the magenta bar through each head is the head line, drawn across the valley. Yellow is the "
         "new upper hollow (flow version): the part of the polygon whose water crosses the head line before leaving the polygon. Red, drawn on top of it, is the Addendum 28 strip. The dashed blue outline is "
         "the geometric version: everything in the polygon on the upslope side of the head line (where it runs along the brown outline the two alternate). The light-blue line is the downslope path and the black cross the toe." + (" Dark grey lines are roads." if any_road else "") + " Right: one dot per hollow, the share "
         "of its polygon in the new upper hollow against the share in the strip; the three circled dots are the hollows of the windows. Both axes are linear.",
         f"{per}. Over the 67 hollows the strip is a median {s['strip_share']['median']:.0%} of the polygon (middle half {s['strip_share']['q25']:.0%} to {s['strip_share']['q75']:.0%}), the flow version "
         f"{s['UL_share']['median']:.0%} ({s['UL_share']['q25']:.0%} to {s['UL_share']['q75']:.0%}) and the geometric version {s['UG_share']['median']:.0%} ({s['UG_share']['q25']:.0%} to {s['UG_share']['q75']:.0%}). "
         f"The flow version is larger than the strip in {c['UL_larger_than_strip']} of 67 hollows and under 10 % of the polygon in {c['UL_share_under_10pct']} (the strip: {c['strip_share_under_10pct']}).")


# ----------------------------------------------------------------------------- 2: the main figure

def fig2() -> None:
    sc = load_json(out_path("score", "score.json"))
    md = sc["models"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13.5, 0.62 * len(ORDER) + 2.2), gridspec_kw={"width_ratios": [4.2, 1]}, sharey=True)
    y = np.arange(len(ORDER))[::-1]
    for yi, k in zip(y, ORDER, strict=True):
        left = 0.0
        for c in (1, 2, 3, 4):
            v = md[k]["counts"][str(c)] / md[k]["n"]
            ax.barh(yi, v, left=left, color=CC[c], edgecolor="k" if c == 1 else "w", linewidth=1.6 if c == 1 else 0.8, height=0.72, zorder=4 if c == 1 else 3, alpha=1.0 if c == 1 else 0.55)
            left += v
        ax2.barh(yi, md[k]["UG"]["counts"]["1"], color=CC[1], edgecolor="k", height=0.72, zorder=3)
        ax2.plot([md[k]["counts"]["1"]] * 2, [yi - 0.42, yi + 0.42], color="k", lw=2.2, zorder=5)
    ref = md["OBS"]["share_1"]
    ax.axvline(ref + H1_MARGIN, color="k", lw=1.4, ls="--", zorder=6)
    ax.axhline(y[0] - 0.5, color="0.4", lw=0.8)
    ax.axhline(y[len(PRIMARY)] - 0.5, color="0.4", lw=0.8, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT[k] for k in ORDER])
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of the 67 hollows  (the reading is the orange, outlined part: too high; a model past the dashed line starts its channels too high)")
    ax2.set_xlim(0, 67)
    ax2.set_xlabel("hollows too high with the\ngeometric upper hollow (bar);\nflow version (black tick)")
    ax2.grid(axis="x", color="0.9", zorder=0)
    ax.legend(handles=[Patch(facecolor=CC[1], edgecolor="k", label="too high: the channel runs more than 10 m above the head line (the reading)"), Patch(color=CC[2], alpha=0.55, label="at the mapped head (within 10 m)"),
                       Patch(color=CC[3], alpha=0.55, label="within the fill (head to toe)"), Patch(color=CC[4], alpha=0.55, label="retreated (below the toe, or no channel)"),
                       Line2D([], [], color="k", ls="--", lw=1.4, label="the real landscape's too-high share + 0.3 (reading H-1)")], loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.16))
    fig.suptitle("How often does each model start its channels too high?", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    rows = "; ".join(f"{PLAIN[k]}: {md[k]['counts']['1']} too high ({md[k]['UG']['counts']['1']} with the geometric version; {md[k]['a28_strip_counts']['1']} with the Addendum 28 strip), "
                     f"{md[k]['counts']['2']} at the head, {md[k]['counts']['3']} within the fill, {md[k]['counts']['4']} retreated" for k in ORDER)
    h1 = sc["readings"]["H1"]
    verdict = "; ".join(f"{PLAIN[k]} {'holds' if h1[k]['holds'] else 'does not hold'}{' (robust)' if h1[k]['robust'] else ''}" for k in PRIMARY)
    save(fig, "fig2_too_high.png",
         "One bar per model, the 67 hollows split by where the model's channel starts. The orange part with the black outline, on the left, is the reading: hollows where a connected channel runs more than "
         "10 m above the head line, up into the hollow that the field map shows as unchanneled. The paler parts are descriptive only: green, at the mapped head; purple, within the colluvial fill; grey, "
         "retreated below the toe. The top bar is the real landscape read through the same rule; the dashed line is its too-high share plus 0.3, the margin of reading H-1. Fewer hollows too high is better. "
         "The three bars below it are the models the reading is written for; below the dotted line are reference and sensitivity rows. Right: the number of hollows too high when the geometric version of the "
         "upper hollow is used (orange bar) against the flow version (black tick). Axes are linear.",
         f"{rows}. Reading H-1 (too-high share at least 0.3 above the real landscape's {ref:.2f}): {verdict}.")


# ----------------------------------------------------------------------------- 3: the hollow-by-hollow comparison

def fig3() -> None:
    sc = load_json(out_path("score", "score.json"))
    df = pd.read_parquet(out_path("score", "per_hollow.parquet"))
    rng = np.random.default_rng(29)
    piv = {(m, t): g.set_index("pick_id").p_m for (m, t), g in df.groupby(["model", "threshold"])}
    order = [k for k in ORDER if k != "OBS"]
    fig, ax = plt.subplots(figsize=(12.5, 0.7 * len(order) + 2.2))
    y = np.arange(len(order))[::-1].astype(float)
    lim = 300.0
    ax.axvspan(-TOL_M, TOL_M, color="#cfe8cf", zorder=0)
    ax.axvline(0, color="k", lw=0.8, zorder=1)

    def strip(v, yy, colour):
        v = np.asarray(v, dtype=float)
        v = v[np.isfinite(v)]
        ax.scatter(np.clip(v, -lim + 4, lim - 4), yy + rng.uniform(-0.11, 0.11, v.size), s=13, color=colour, alpha=0.75, edgecolors="k", linewidths=0.25, zorder=3)
        if v.size:
            ax.plot([np.percentile(v, 25), np.percentile(v, 75)], [yy - 0.19] * 2, color=colour, lw=3.2, zorder=4, solid_capstyle="butt")
            ax.plot([np.median(v)] * 2, [yy - 0.26, yy - 0.12], color="k", lw=2, zorder=5)

    for yi, k in zip(y, order, strict=True):
        strip(piv[(k, "C_star")] - piv[("OBS", "C_star")], yi + (0.16 if k in ("SCF", "NL1") else 0.0), "#4d4d4d")
        if k in ("SCF", "NL1"):
            strip(piv[(k, "C_self")] - piv[("OBS", "C_self")], yi - 0.22, "#e7298a")
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT[k] for k in order])
    ax.set_ylim(-0.7, len(order) - 0.4)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("Δ = the model's channel start minus the real landscape's start in the same hollow (m)\n← the model starts lower          the model starts higher →   (the green band, within 10 m, is best)")
    ax.grid(axis="x", color="0.92", zorder=0)
    ax.legend(handles=[Line2D([], [], marker="o", color="#4d4d4d", ls="none", ms=6, label=f"at the field threshold C* = {sc['C_star']:.0f} m²"),
                       Line2D([], [], marker="o", color="#e7298a", ls="none", ms=6, label=f"at the self-calibrated threshold C_self = {sc['C_self']:.0f} m² (both the model and the real landscape)"),
                       Patch(color="#cfe8cf", label="within 10 m of the real landscape's start")], loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.2))
    ax.set_title("Where does each model start relative to the real landscape in the same hollow?")
    fig.tight_layout()
    dl, dc = sc["delta"], sc["delta_cself"]
    rows = "; ".join(f"{PLAIN[k]}: median {dl[k]['median']:+.0f} m (middle half {dl[k]['q25']:+.0f} to {dl[k]['q75']:+.0f}), {dl[k]['bands']['10']['within']} of {dl[k]['n']} within 10 m, "
                     f"{dl[k]['bands']['10']['above']} higher, {dl[k]['bands']['10']['below']} lower" for k in order)
    rows_c = "; ".join(f"{PLAIN[k]}: median {dc[k]['median']:+.0f} m ({dc[k]['q25']:+.0f} to {dc[k]['q75']:+.0f}), {dc[k]['bands']['10']['within']} of {dc[k]['n']} within 10 m" for k in ("SCF", "NL1"))
    save(fig, "fig3_delta_vs_real_landscape.png",
         "One row per model, one dot per hollow: how far the model's channel start is from the start that the same rule finds on the real lidar in the same hollow, so that the rule's own error cancels. "
         "Positive (right) means the model starts higher up the hollow. The thick bar under each row of dots is the middle half and the black tick the median; the green band is within 10 m. Grey dots use "
         f"the field threshold on both surfaces; magenta dots (two models) use the self-calibrated threshold on both. The axis is linear; values beyond ±{lim:.0f} m are drawn at its edge. A start is measured "
         "as a flow length above the head line when the channel reaches up into the hollow and as a distance down the path otherwise, so Δ mixes the two where one start is above the line and the other below.",
         f"At the field threshold: {rows}. At the self-calibrated threshold: {rows_c}. Hollows where either has no channel within 300 m are left out (the counts say how many remain).")


# ----------------------------------------------------------------------------- 4: the self-calibrated threshold

def fig4() -> None:
    sc = load_json(out_path("score", "score.json"))
    df = pd.read_parquet(out_path("score", "per_hollow.parquet"))
    rng = np.random.default_rng(294)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    lim = (-200.0, 150.0)
    ax.axvspan(-TOL_M, TOL_M, color="#cfe8cf", zorder=0)
    ax.axvline(0, color=MAPPED_COLOUR, lw=1.6, zorder=1)
    labs = []
    for yy, (thr, colour) in enumerate((("C_self", "#e7298a"), ("C_star", "#4d4d4d"))):
        v = df[(df.model == "OBS") & (df.threshold == thr)].p_m.to_numpy()
        v = v[np.isfinite(v)]
        ax.scatter(np.clip(v, lim[0] + 3, lim[1] - 3), yy + rng.uniform(-0.2, 0.2, v.size), s=18, color=colour, alpha=0.75, edgecolors="k", linewidths=0.3, zorder=3)
        ax.plot([np.percentile(v, 25), np.percentile(v, 75)], [yy - 0.34] * 2, color=colour, lw=4, zorder=4, solid_capstyle="butt")
        ax.plot([np.median(v)] * 2, [yy - 0.44, yy - 0.24], color="k", lw=2.2, zorder=5)
        labs.append(f"at the {'self-calibrated' if thr == 'C_self' else 'field'} threshold\n({sc[thr]:.0f} m²)")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(labs)
    ax.set_ylim(-0.75, 1.45)
    ax.set_xlim(*lim)
    ax.set_xlabel("where the rule starts the channel on the real landscape, from the mapped head (m)\n← below the head          above the head →   (orange line: the mapped head; green band: within 10 m)")
    ax.set_title("the real landscape through the rule: one dot per hollow")
    ax.grid(axis="x", color="0.92", zorder=0)
    bars = [("OBS", "C_star"), ("OBS", "C_self"), ("SCF", "C_star"), ("SCF", "C_self"), ("NL1", "C_star"), ("NL1", "C_self")]
    y = np.array([6.2, 5.4, 3.9, 3.1, 1.6, 0.8])
    for yi, (k, thr) in zip(y, bars, strict=True):
        q = (sc["models"] if thr == "C_star" else sc["cself"])[k]
        left = 0.0
        for c in (1, 2, 3, 4):
            v = q["counts"][str(c)] / q["n"]
            ax2.barh(yi, v, left=left, color=CC[c], edgecolor="w", height=0.7, zorder=3)
            left += v
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"{SHORT[k].replace(chr(10), ' ')}\n{'field threshold' if thr == 'C_star' else 'self-calibrated threshold'}" for k, thr in bars], fontsize=7.5)
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("share of the 67 hollows")
    ax2.set_title("classes at the two thresholds")
    ax2.legend(handles=[Patch(color=CC[1], label="too high"), Patch(color=CC[2], label="at the mapped head"), Patch(color=CC[3], label="within the fill"), Patch(color=CC[4], label="retreated")],
               loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.2))
    fig.suptitle("What does the self-calibrated threshold change?", y=1.0)
    fig.tight_layout()
    rd = sc["readings"]
    po, ps = sc["models"]["OBS"]["p"], sc["cself"]["OBS"]["p"]
    cls = "; ".join(f"{PLAIN[k]} at the {'field' if thr == 'C_star' else 'self-calibrated'} threshold: " + " / ".join(str((sc["models"] if thr == "C_star" else sc["cself"])[k]["counts"][str(c)]) for c in (1, 2, 3, 4)) for k, thr in bars)
    save(fig, "fig4_self_calibrated_threshold.png",
         "Left: for each of the 67 hollows, where the head rule starts the channel on the real lidar, in metres from the mapped head (positive is above it), once with the field threshold (grey, top) and once "
         "with the threshold calibrated by the rule's own procedure (magenta, bottom). The thick bar is the middle half, the black tick the median; a rule without bias has its median on the orange line. "
         "Right: the four classes for the real landscape and the two split models at each threshold. Axes are linear; positions beyond the plotted range are drawn at its edge.",
         f"Real landscape at the field threshold ({sc['C_star']:.0f} m²): median {po['median']:+.0f} m, middle half {po['q25']:+.0f} to {po['q75']:+.0f} m. At the self-calibrated threshold ({sc['C_self']:.0f} m²): "
         f"median {ps['median']:+.0f} m, middle half {ps['q25']:+.0f} to {ps['q75']:+.0f} m (a span of {rd['C2']['span_m']:.0f} m). Reading C-1 (median within 10 m of the head) "
         f"{'holds' if rd['C1']['holds'] else 'fails'}; reading C-2 (the middle half still spans at least 30 m) {'holds' if rd['C2']['holds'] else 'fails'}. Classes as too high / at the head / within the fill / "
         f"retreated: {cls}.")


# ----------------------------------------------------------------------------- 5: the nonlinear pilot

def fig5() -> None:
    pj = load_json(out_path("pilot", "pilot.json"))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 4.8))
    cap = []
    for net in ("N0", "N1", "N2"):
        if net not in pj["networks"]:
            continue
        d = pd.DataFrame(pj["networks"][net]["rows"]).sort_values("S_c")
        for a, col in ((ax, "frac_clipped_interior"), (ax2, "mse_poly")):
            yv = d[col] * (100 if col == "frac_clipped_interior" else 1)
            a.plot(d.S_c, yv, "-", color=NET_C[net], lw=1, zorder=2)
            a.scatter(d.S_c[d.converged], yv[d.converged], s=42, color=NET_C[net], edgecolors="k", linewidths=0.6, zorder=4)
            a.scatter(d.S_c[~d.converged], yv[~d.converged], s=42, facecolors="w", edgecolors=NET_C[net], linewidths=1.6, zorder=4)
        r = pj["networks"][net]
        s1 = "none on the ladder" if r["Sc_1pct"] is None else f"{r['Sc_1pct']:.3g}"
        cap.append(f"{NET_PLAIN[net]}: {r['n_converged']} of {r['n_solves']} solves converged; cells at the slope limit "
                   + ", ".join(f"{q.frac_clipped_interior:.2%} at {q.S_c:.3g}{'' if q.converged else ' (not converged)'}" for q in d.sort_values("S_c", ascending=False).itertuples())
                   + f"; lowest critical slope with a converged solve and at most 1 % at the limit: {s1}; misfit {d.mse_poly.min():.0f} to {d.mse_poly.max():.0f} m²")
    if "N1_cap" in pj["networks"]:
        d = pd.DataFrame(pj["networks"]["N1_cap"]["rows"])
        for a, col in ((ax, "frac_clipped_interior"), (ax2, "mse_poly")):
            yv = d[col] * (100 if col == "frac_clipped_interior" else 1)
            a.scatter(d.S_c[d.converged], yv[d.converged], s=60, marker="s", color=NET_C["N1"], edgecolors="k", linewidths=0.6, zorder=5)
            a.scatter(d.S_c[~d.converged], yv[~d.converged], s=60, marker="s", facecolors="w", edgecolors=NET_C["N1"], linewidths=1.6, zorder=5)
        cap.append("cap check on the first-pass network from the Addendum 28 start (squares): " + "; ".join(f"S_c {q.S_c:.4f} {'converged' if q.converged else 'did not converge'} in {q.n_iter} iterations, "
                                                                                                             f"{q.frac_clipped_interior:.2%} at the limit, misfit {q.mse_poly:.0f} m²" for q in d.itertuples()))
    ax.axhline(100 * CLIP_RULE, color="k", lw=1.2, ls="--", zorder=1)
    ax.axvline(N1_MAX_SC, color="0.5", lw=1.0, ls=":", zorder=1)
    ax.set_ylim(bottom=0)
    ax.set_xlim(0.54, 1.02)
    ax2.set_xlim(0.54, 1.02)
    ax.set_xlabel("critical slope S_c (the fitted value on the lidar's network is 0.561)")
    ax2.set_xlabel("critical slope S_c")
    ax.set_ylabel("interior hillslope cells at the slope limit (%)\n(lower is better; a steady solution needs at most 1 %)")
    ax2.set_ylabel("misfit inside the M&D study area (m²)\n(lower is better)")
    ax2.set_ylim(bottom=0)
    for a in (ax, ax2):
        a.grid(color="0.92", zorder=0)
    fig.legend(handles=[Line2D([], [], marker="o", color=NET_C[n], markeredgecolor="k", ls="-", ms=7, label=NET_PLAIN[n]) for n in ("N0", "N1", "N2")]
               + [Line2D([], [], marker="o", color="0.4", markerfacecolor="w", ls="none", ms=7, label="open marker: the Newton solve did not converge"),
                  Line2D([], [], marker="s", color=NET_C["N1"], markeredgecolor="k", ls="none", ms=7, label="squares: first-pass network from the Addendum 28 start"),
                  Line2D([], [], color="k", ls="--", lw=1.2, label="1 % of cells at the limit"), Line2D([], [], color="0.5", ls=":", lw=1.0, label="S_c = 0.62 (reading N-1)")],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Is there a steady nonlinear solution on the model's own network?", y=1.0)
    fig.tight_layout(rect=(0, 0.13, 1, 0.98))
    save(fig, "fig5_nonlinear_pilot.png",
         "Each point is one solve of the split model with nonlinear hillslopes on a fixed channel network, stepping the critical slope down from 1.00 (right) to the fitted 0.561 (left), each solve started "
         "from the last one that converged (open markers are solves that did not converge; none of them reached the 60-iteration limit, each stopped when its line search failed). Green: the lidar's network (the control); orange: the network the model finds on its own surface after one pass; purple: the network after a second pass. Left: the share of "
         "interior hillslope cells held at the slope limit; a steady solution needs a converged solve (filled marker) at or under the dashed 1 % line. Right: the misfit to the lidar. Both axes are linear.",
         ". ".join(cap) + ".")


# ----------------------------------------------------------------------------- 6: where the clipped cells are

def fig6() -> None:
    from scipy.ndimage import uniform_filter
    dom = load_domain()
    f, fz = field()
    pj = load_json(out_path("pilot", "pilot.json"))
    gz = np.load(out_path("hollow", "geom.npz"))
    ny, nx = dom["shape"]
    n1 = pj["networks"]["N1"]
    clip = np.zeros((ny, nx), dtype=bool)
    clip.ravel()[np.load(out_path("pilot", "N1_clipped_interior_lowest.npy")).astype(np.int64)] = True
    UL = np.zeros((ny, nx), dtype=bool)
    for pid in f.index:
        UL.ravel()[gz[f"UL_{pid}"].astype(np.int64)] = True
    m0, m1 = network_mask("N0", dom), network_mask("N1", dom)
    W = 300
    dens = uniform_filter(clip.astype(float), size=W, mode="constant")
    dens[: W // 2, :] = dens[-W // 2:, :] = -1
    dens[:, : W // 2] = dens[:, -W // 2:] = -1
    wins = []
    for _ in range(2):
        r, c = np.unravel_index(int(np.argmax(dens)), dens.shape)
        wins.append((r - W // 2, c - W // 2))
        dens[max(r - W, 0): r + W, max(c - W, 0): c + W] = -1
    hs = hs_image(dom["Z"])
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.6), gridspec_kw={"width_ratios": [1, 1, 0.95]})
    shown = []
    for ax, (r0, c0) in zip(axes[:2], wins, strict=True):
        base_map(ax, dom, hs, f, fz, r0, c0, W, paths=False)
        tint(ax, UL, r0, c0, W, (1.0, 0.88, 0.30, 0.35), 5)
        tint(ax, clip, r0, c0, W, (0.84, 0.10, 0.11, 0.95), 6)
        for mk, colour in ((m0 & m1, "#08306b"), (m1 & ~m0, "#00e5ff"), (m0 & ~m1, "#ffffff")):
            rr, cc = np.nonzero(mk[r0:r0 + W, c0:c0 + W])
            ax.scatter(cc + c0 + 0.5, rr + r0 + 0.5, s=2.6, color=colour, marker="s", linewidths=0, zorder=7)
        decor(ax, r0, c0, W)
        shown.append(int(clip[r0:r0 + W, c0:c0 + W].sum()))
        ax.set_title(f"window at {dom['x0'] + c0:.0f} E, {dom['y1'] - r0 - W:.0f} N (lower left; EPSG:6339)")
    ax = axes[2]
    classes = pj["classes"]
    names = {"U_L": "upper hollow", "lower_fill": "lower fill", "polygon_buffer": "within 20 m\nof a traced polygon", "near_channel": "within 20 m\nof a channel", "elsewhere": "elsewhere"}
    nets = [n for n in ("N0", "N1", "N2") if pj["networks"].get(n, {}).get("where", {}).get("lowest_converged")]
    wd = 0.8 / max(len(nets), 1)
    for j, net in enumerate(nets):
        w = pj["networks"][net]["where"]["lowest_converged"]
        ax.bar(np.arange(len(classes)) + (j - (len(nets) - 1) / 2) * wd, [w["classes"][c]["enrichment"] or 0 for c in classes], width=wd, color=NET_C[net], edgecolor="k", linewidth=0.6, zorder=3,
               label=f"{NET_PLAIN[net]}, S_c {w['S_c']:.3g}")
    ax.axhline(1.0, color="k", lw=1.0, ls="--", zorder=4)
    ax.set_xticks(np.arange(len(classes)))
    ax.set_xticklabels([names[c] for c in classes], fontsize=8)
    ax.set_ylabel("enrichment: share of the cells at the slope limit ÷\nshare of the interior hillslope area (1 = no preference)")
    ax.set_ylim(0, 1.32 * ax.get_ylim()[1])
    ax.grid(axis="y", color="0.9", zorder=0)
    ax.legend(loc="upper right", fontsize=7.5)
    ax.set_title("where the cells at the slope limit sit, each network at its lowest converged S_c")
    leg = [Patch(color=(0.84, 0.10, 0.11), label="hillslope cells at the slope limit (first-pass network)"), Patch(color=(1.0, 0.88, 0.30), alpha=0.6, label="upper hollows"),
           Line2D([], [], color=HOLLOW_C, lw=1.5, label="colluvial hollows (Steve's tracing)"), Line2D([], [], marker="^", color=MAPPED_COLOUR, markeredgecolor="k", ls="none", ms=9, label="mapped heads"),
           Line2D([], [], color="#08306b", lw=2, label="channel on both networks (kept)"), Line2D([], [], color="#00e5ff", lw=2, label="channel only on the model's own network (gained)"),
           Line2D([], [], color="k", lw=0.6, marker="s", markerfacecolor="w", markeredgecolor="k", ms=6, ls="none", label="channel only on the lidar's network (lost; white)"), Line2D([], [], color=ROAD_GREY, lw=1.5, label="roads (TIGER)")]
    fig.legend(handles=leg, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Where are the cells at the slope limit?", y=0.99)
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    w1 = n1["where"]["lowest_converged"]
    enr = "; ".join(f"{NET_PLAIN[net]} (S_c {pj['networks'][net]['where']['lowest_converged']['S_c']:.3g}, {pj['networks'][net]['where']['lowest_converged']['n_clipped_interior']:,} cells at the limit): "
                    + ", ".join(f"{names[c].replace(chr(10), ' ')} {pj['networks'][net]['where']['lowest_converged']['classes'][c]['enrichment']:.2f}" for c in classes) for net in nets)
    lo = w1.get("lost_vs_other")
    lost = "" if not lo else (f" On the first-pass network, hollows that lost channel cells ({lo['n_hollows_lost']} of 67) hold {lo['lost']['share_of_clipped']:.1%} of the cells at the limit on "
                               f"{lo['lost']['share_of_interior_area']:.1%} of the interior hillslope area; the other hollows {lo['other']['share_of_clipped']:.1%} on {lo['other']['share_of_interior_area']:.1%}.")
    save(fig, "fig6_clipped_cells.png",
         "Left and middle: the two 300 m windows of the 1 m hillshade (light from the upper left, north up) that hold the most cells at the slope limit, for the nonlinear split model solved on its own "
         "first-pass network at the lowest critical slope that converged. Red cells are interior hillslope cells at the slope limit. Brown outlines are the traced colluvial hollows, yellow their upper "
         "hollows, orange triangles the mapped heads. Channel cells: dark blue on both the lidar's and the model's network, cyan only on the model's (gained), white only on the lidar's (lost). Right: for "
         "each network, how strongly the cells at the limit prefer each kind of ground; a bar at the dashed line (1) means no preference, above it the cells are concentrated there. Axes are linear.",
         f"The windows hold {shown[0]:,} and {shown[1]:,} of the {w1['n_clipped_interior']:,} cells at the limit on the first-pass network at S_c {w1['S_c']:.3g}. Enrichment by class: {enr}. Upper hollow and "
         f"lower fill together on the first-pass network: {w1['hollows']['enrichment']:.2f} ({w1['hollows']['share_of_clipped']:.1%} of the cells at the limit on {w1['hollows']['share_of_interior_area']:.1%} of "
         f"the area).{lost}")
    _ = unpack


# ----------------------------------------------------------------------------- 7 (appendix): the listed hollows

def fig7() -> None:
    dom = load_domain()
    f, fz = field()
    geo = load_json(out_path("hollow", "geom.json"))
    gz = np.load(out_path("hollow", "geom.npz"))
    g = pd.DataFrame(geo["per_hollow"]).set_index("pick_id")
    ny, nx = dom["shape"]
    ids = geo["listed"]
    UL = np.zeros((ny, nx), dtype=bool)
    UG = np.zeros((ny, nx), dtype=bool)
    back = np.zeros((ny, nx), dtype=bool)
    for pid in ids:
        UL.ravel()[gz[f"UL_{pid}"].astype(np.int64)] = True
        UG.ravel()[gz[f"UG_{pid}"].astype(np.int64)] = True
        back.ravel()[gz[f"back_{pid}"].astype(np.int64)] = True
    hs = hs_image(dom["Z"])
    Zs = dom["Z"]
    ncol = 5
    any_road = False
    nrow = int(np.ceil(len(ids) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.3 * ncol, 4.5 * nrow), squeeze=False)
    for ax, pid in zip(axes.ravel(), ids, strict=False):
        pf = fz[f"poly_{pid}"].astype(np.int64)
        pr, pc = pf // nx, pf % nx
        W = int(max(140, 1.25 * max(pr.max() - pr.min(), pc.max() - pc.min())))
        r0, c0 = window_at(int((pr.max() + pr.min()) // 2), int((pc.max() + pc.min()) // 2), W, (ny, nx))
        ax.imshow(hs[r0:r0 + W, c0:c0 + W], cmap="gray", vmin=0, vmax=1, extent=(c0, c0 + W, r0 + W, r0), interpolation="nearest", zorder=1)
        sub = Zs[r0:r0 + W, c0:c0 + W]
        lev = np.arange(np.floor(np.nanmin(sub) / 5) * 5, np.nanmax(sub) + 5, 5)
        ax.contour(np.arange(c0, c0 + W) + 0.5, np.arange(r0, r0 + W) + 0.5, sub, levels=lev, colors="k", linewidths=0.35, alpha=0.6, zorder=2)
        only = np.zeros((ny, nx), dtype=bool)
        only.ravel()[gz[f"UL_{pid}"].astype(np.int64)] = True
        tint(ax, only, r0, c0, W, UL_RGBA, 5)
        bk = np.zeros((ny, nx), dtype=bool)
        bk.ravel()[gz[f"back_{pid}"].astype(np.int64)] = True
        tint(ax, bk, r0, c0, W, (0.0, 0.75, 0.85, 0.45), 5)
        ug = np.zeros((ny, nx), dtype=bool)
        ug.ravel()[gz[f"UG_{pid}"].astype(np.int64)] = True
        ax.contour(np.arange(c0, c0 + W) + 0.5, np.arange(r0, r0 + W) + 0.5, ug[r0:r0 + W, c0:c0 + W].astype(float), levels=[0.5], colors=[UG_C], linewidths=1.7, linestyles=[(0, (3, 3))], zorder=9.5)
        ring = fz[f"ring_{pid}"]
        rc = np.column_stack([dom["y1"] - ring[:, 1], ring[:, 0] - dom["x0"]])
        ax.plot(rc[:, 1], rc[:, 0], color="w", lw=2.4, zorder=8)
        ax.plot(rc[:, 1], rc[:, 0], color=HOLLOW_C, lw=1.2, zorder=9)
        x0_, y0_, x1_, y1_ = gz[f"lineseg_{pid}"]
        ax.plot([x0_ - dom["x0"], x1_ - dom["x0"]], [dom["y1"] - y0_, dom["y1"] - y1_], color=LINE_C, lw=2.6, zorder=11, solid_capstyle="butt")
        path = fz[f"path_{pid}"]
        ax.plot(path[:, 1] + 0.5, path[:, 0] + 0.5, color=PATH_C, lw=1.1, zorder=10)
        ax.scatter([f.col[pid] + 0.5], [f.row[pid] + 0.5], marker="^", s=64, color=MAPPED_COLOUR, edgecolors="k", linewidths=0.7, zorder=13)
        rr, cc = np.nonzero(dom["road_dist"][r0:r0 + W, c0:c0 + W] <= 0.5)
        ax.scatter(cc + c0 + 0.5, rr + r0 + 0.5, s=1.2, color=ROAD_GREY, marker="s", linewidths=0, zorder=4)
        any_road = any_road or rr.size > 0
        ax.set_xlim(c0, c0 + W)
        ax.set_ylim(r0 + W, r0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.plot([c0 + 6, c0 + 56], [r0 + W - 7, r0 + W - 7], color="k", lw=3, zorder=20)
        ax.text(c0 + 31, r0 + W - 11, "50 m", ha="center", va="bottom", fontsize=8, zorder=20, bbox={"facecolor": "w", "alpha": 0.75, "edgecolor": "none", "pad": 1})
        ax.annotate("N", xy=(c0 + W * 0.94, r0 + W * 0.04), xytext=(c0 + W * 0.94, r0 + W * 0.17), ha="center", va="center", fontsize=9, fontweight="bold", arrowprops={"arrowstyle": "-|>", "color": "k", "lw": 1.4}, zorder=20,
                    bbox={"facecolor": "w", "alpha": 0.75, "edgecolor": "none", "pad": 1})
        ax.set_title(f"head {pid} ({W} m window)")
    for ax in axes.ravel()[len(ids):]:
        ax.set_visible(False)
    leg = [Line2D([], [], marker="^", color=MAPPED_COLOUR, markeredgecolor="k", ls="none", ms=9, label="mapped head"), Line2D([], [], color=HOLLOW_C, lw=1.5, label="colluvial hollow (Steve's tracing)"),
           Line2D([], [], color=LINE_C, lw=2.4, label="head line"), Patch(color=UL_RGBA[:3], alpha=0.7, label="upper hollow, flow version"),
           Patch(color=(0.0, 0.75, 0.85), alpha=0.6, label="polygon cells whose flow reaches the head line only after leaving the polygon (not counted)"),
           Line2D([], [], color=UG_C, lw=1.7, ls=(0, (3, 3)), label="upper hollow, geometric version (outline)"), Line2D([], [], color=PATH_C, lw=1.5, label="downslope path"),
           Line2D([], [], color="k", lw=0.5, label="5 m contours of the lidar")]
    if any_road:
        leg.append(Line2D([], [], color=ROAD_GREY, lw=1.5, label="roads (TIGER)"))
    fig.legend(handles=leg, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Why does the flow version miss part of the bowl in the listed hollows?", y=0.995)
    fig.tight_layout(rect=(0, 0.07, 1, 0.98), h_pad=2.2)
    per = "; ".join(f"head {pid}: flow version {g.UL_share[pid]:.0%} of the polygon, geometric {g.UG_share[pid]:.0%}, {g.reach_line_after_leaving[pid] / g.polygon_cells[pid]:.0%} reaches the line after leaving" for pid in ids)
    save(fig, "fig7_listed_hollows.png",
         "One panel per listed hollow (flow version under half or over twice the geometric version, or under 10 % of the polygon), on the 1 m lidar hillshade (light from the upper left, north up) with 5 m "
         "contours; each window is sized to its polygon. Brown outline: the traced hollow. Magenta bar: the head line. Yellow: the upper hollow, flow version. Dashed blue outline: the geometric version (it alternates with the brown where the two coincide). "
         "Cyan: polygon cells whose water does cross the head line, but only after the flow path has left the polygon, so that they are not counted. Polygon ground with no tint drains somewhere else. "
         "Light-blue line: the downslope path from the head." + (" Dark grey: roads." if any_road else ""),
         f"{per}.")
    _ = UL, UG, back


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", default="")
    a = p.parse_args()
    figs = {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5, 6: fig6, 7: fig7}
    sel = [int(v) for v in a.only.split(",") if v] or list(figs)
    cp = out_path("post", "captions.json")
    if os.path.exists(cp):
        CAPTIONS.update(load_json(cp))
    for i in sel:
        figs[i]()
        print(f"figure {i} done", flush=True)
    dump(CAPTIONS, cp)


if __name__ == "__main__":
    main()
