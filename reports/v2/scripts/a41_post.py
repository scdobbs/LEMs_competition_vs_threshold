#!/usr/bin/env python3
"""Addendum 41: the figures, from a41_measure.py's record.

  fig1_are_the_channels_as_steep.png   a: elevation against distance upstream along the flow path through the Figure D window
                                       (the lidar, the split models' channel, and the two own-network surfaces above their
                                       heads), the window's extent shaded; b: k_s / 4.859 on the raw lidar in the three area
                                       bins (marker = length-weighted median, bar = middle half), a line at 1
  fig2_channels_or_hillslopes.png      stacked bars of the medians of the three parts of the error (trunk, headwater channel,
                                       hillslope) for the ridge crests and for the window's high ground, linear and nonlinear
                                       split on their own networks; a diamond at the median of the whole error
  fig3_error_along_the_main_stems.png  appendix: the trunk error against distance upstream along each basin's main stem
PDF and grayscale previews go to <A41 run>/pub/.
usage: a41_post.py
"""
from __future__ import annotations

import os
import sys
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a41_measure import dump, json_ready, outp  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a41")
PART_COLOR = {"trunk": "#56B4E9", "headwater": "#E69F00", "hillslope": "0.62"}
PART_NAME = {"trunk": "Trunk channel", "headwater": "Headwater channel", "hillslope": "Hillslope"}


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import a35_pubstyle as ps
    import matplotlib.pyplot as plt
    from a23_common import load_json
    font = ps.apply()
    os.makedirs(FIG_DIR, exist_ok=True)
    pdf_dir = os.path.dirname(outp("pub", "x"))
    M = load_json(outp("measure.json"))
    Z = np.load(outp("arrays.npz"))
    rec: dict[str, Any] = {"font": font}
    shared = bool(M["readings"]["R0"]["holds"])

    # ---- figure 1
    fig = plt.figure(figsize=(ps.W2, 7.4 * ps.CM))
    ax = fig.add_axes([0.075, 0.15, 0.555, 0.72])
    ax2 = fig.add_axes([0.735, 0.15, 0.25, 0.72])
    d, tr = Z["wp_d"], Z["wp_trunk"].astype(bool)
    wp = M["A2"]["window_path"]
    ax.axvspan(wp["window_from_m"], wp["window_to_m"], color="0.90", lw=0, zorder=0)
    ax.plot(d, Z["wp_zl"], color=ps.COLOR["LID"], lw=1.2, zorder=5, label="Real landscape (lidar)")
    it = int(np.flatnonzero(tr).max())
    if shared:
        ax.plot(d[:it + 1], Z["wp_z_NLo"][:it + 1], color="#CC79A7", lw=1.2, zorder=6, label="Split models, shared trunk channel")
    for k, ck, lab in (("LSo", "LS71", "Linear split"), ("NLo", "NL71", "Nonlinear split")):
        sl = slice(it, None) if shared else slice(None)
        ax.plot(d[sl], Z[f"wp_z_{k}"][sl], color=ps.COLOR[ck], lw=1.0, zorder=4, label=lab + (", above the trunk" if shared else ""))
        ih = int(np.flatnonzero(Z[f"wp_net_{k}"].astype(bool)).max())
        ax.plot([d[ih]], [Z[f"wp_z_{k}"][ih]], ls="none", marker=ps.MARKER[ck], ms=4.5, mfc="w", mec=ps.COLOR[ck], mew=0.9, zorder=7)
    ymax = float(max(np.nanmax(Z["wp_zl"]), np.nanmax(Z["wp_z_LSo"]), np.nanmax(Z["wp_z_NLo"])))
    ax.set_xlim(0, d[-1] * 1.01)
    ax.set_ylim(0, ymax * 1.08)
    ax.text(0.5 * (wp["window_from_m"] + wp["window_to_m"]), ymax * 1.065, "Figure D window", fontsize=ps.PT_TICK, ha="center", va="top", color="0.30")
    ax.set_xlabel("Distance upstream from the outlet (m)")
    ax.set_ylabel("Elevation (m)")
    ax.legend(loc="upper left", frameon=False, handletextpad=0.5, labelspacing=0.3, handlelength=1.8)
    ps.panel_letter(ax, "a", dx=-0.11, dy=1.04)
    bins = M["A3"]["bins"][1:]
    labs = ["$10^4$ to\n$3{\\times}10^4$", "$3{\\times}10^4$\nto $10^5$", "at least\n$10^5$"]
    ax2.axhline(1.0, color="0.45", lw=0.75, ls=(0, (4, 2)), zorder=1)
    for i, b in enumerate(bins):
        q = b["raw"]
        ax2.vlines(i, q["q25"], q["q75"], color="0.0", lw=ps.LW_WHISKER, zorder=3)
        ax2.plot([i], [q["median"]], ls="none", marker="D", ms=5, mfc="0.0", mec="w", mew=0.5, zorder=5)
        ax2.text(i + 0.13, q["median"], f"{q['median']:.2f}", fontsize=ps.PT_TICK, va="center", ha="left")
    lo = min(b["raw"]["q25"] for b in bins)
    hi = max(b["raw"]["q75"] for b in bins)
    ax2.set_ylim(min(0.0, lo - 0.1), max(hi + 0.15, 1.3))
    ax2.set_xlim(-0.5, 2.6)
    ax2.set_xticks(range(3))
    ax2.set_xticklabels(labs)
    ax2.set_xlabel("Drainage area (m$^2$)")
    ax2.set_ylabel("Real channel steepness ÷ the models'")
    ax2.text(2.55, 1.02, "models", fontsize=ps.PT_TICK, ha="right", va="bottom", color="0.35")
    ps.panel_letter(ax2, "b", dx=-0.30, dy=1.04)
    fig.text(0.012, 0.975, "Are the model's channels as steep as the real ones?", fontsize=ps.PT_AXIS, ha="left", va="top")
    rec["fig1"] = ps.save(fig, FIG_DIR, pdf_dir, "fig1_are_the_channels_as_steep")
    plt.close(fig)

    # ---- figure 2
    fig = plt.figure(figsize=(ps.W1 * 1.25, 7.6 * ps.CM))
    ax = fig.add_axes([0.15, 0.16, 0.83, 0.70])
    bars = [("crest", "LSo", "Linear\nsplit"), ("crest", "NLo", "Nonlinear\nsplit"), ("high", "LSo", "Linear\nsplit"), ("high", "NLo", "Nonlinear\nsplit")]
    xs = [0.0, 1.0, 2.6, 3.6]
    lo_all, hi_all = 0.0, 0.0
    for x, (sn, k, _lab) in zip(xs, bars, strict=True):
        q = M["B"]["models"][k][sn]
        up, dn = 0.0, 0.0
        for part in ("trunk", "headwater", "hillslope"):
            v = q[part]["median"]
            b0 = up if v >= 0 else dn
            ax.bar(x, v, bottom=b0, width=0.62, color=PART_COLOR[part], ec="w", lw=0.5, zorder=3, label=PART_NAME[part] if x == xs[0] else None)
            if abs(v) >= 3.0:
                ax.text(x, b0 + v / 2, f"{v:+.0f}", fontsize=ps.PT_TICK, ha="center", va="center", zorder=6)
            if v >= 0:
                up += v
            else:
                dn += v
        ax.plot([x + 0.31, x + 0.50], [q["e"]["median"]] * 2, color="0.0", lw=0.75, zorder=6)
        ax.plot([x + 0.50], [q["e"]["median"]], ls="none", marker="D", ms=4.5, mfc="0.0", mec="w", mew=0.5, zorder=7, label="Whole error (median)" if x == xs[0] else None)
        lo_all, hi_all = min(lo_all, dn, q["e"]["median"]), max(hi_all, up)
    ax.axhline(0.0, color="0.0", lw=ps.LW_AXIS, zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels([b[2] for b in bars])
    ax.tick_params(axis="x", length=0)
    pad = 0.12 * (hi_all - lo_all)
    ax.set_ylim(lo_all - pad, hi_all + 4.6 * pad)
    ax.set_xlim(-0.6, 4.4)
    ax.text(0.5, hi_all + 1.0 * pad, "Ridge crests,\nstudy area", fontsize=ps.PT_LABEL, ha="center", va="center")
    ax.text(3.1, hi_all + 1.0 * pad, "High ground of the\nFigure D window", fontsize=ps.PT_LABEL, ha="center", va="center")
    ax.set_ylabel("Model minus lidar elevation (m)")
    ax.legend(loc="upper center", ncol=2, frameon=False, handletextpad=0.5, columnspacing=1.2, labelspacing=0.3)
    fig.text(0.012, 0.975, "Is the relief lost in the channels or on the hillslopes?", fontsize=ps.PT_AXIS, ha="left", va="top")
    rec["fig2"] = ps.save(fig, FIG_DIR, pdf_dir, "fig2_channels_or_hillslopes")
    plt.close(fig)

    # ---- figure 3 (appendix)
    fig = plt.figure(figsize=(ps.W1 * 1.25, 6.6 * ps.CM))
    ax = fig.add_axes([0.14, 0.17, 0.83, 0.70])
    cols = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "0.3", "#E69F00"]
    nb = M["trunk"]["n_outlets"]
    for b in range(nb):
        dd, ev = Z[f"stem{b}_d"], Z[f"stem{b}_z_NLo"] - Z[f"stem{b}_zl"]
        if dd.size < 3:
            continue
        ax.plot(dd, ev, color=cols[b % len(cols)], lw=1.0, label=f"Basin {b + 1} ({M['trunk']['outlet_area_m2'][b] / 1e6:.2f} km$^2$)")
    ax.axhline(0.0, color="0.0", lw=ps.LW_AXIS)
    ax.set_xlabel("Distance upstream from the outlet along the main stem (m)")
    ax.set_ylabel("Model minus lidar elevation (m)")
    ax.legend(loc="best", frameon=False, handletextpad=0.5, labelspacing=0.3)
    fig.text(0.012, 0.975, "Where along the main stems are the model's channels too high?", fontsize=ps.PT_AXIS, ha="left", va="top")
    rec["fig3"] = ps.save(fig, FIG_DIR, pdf_dir, "fig3_error_along_the_main_stems")
    plt.close(fig)
    dump(json_ready(rec), outp("figs.json"))
    print(rec, flush=True)


if __name__ == "__main__":
    main()
