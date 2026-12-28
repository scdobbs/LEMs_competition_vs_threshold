#!/usr/bin/env python3
"""Addendum 40, paste a40-3: the figure, from a40c_measure.py's record.

  fig5_how_far_below_the_divide.png   a: divide-to-head distance (measure 1) for M&D Table 1, the mapped heads, the real landscape,
                                      the nonlinear split, the linear split and AD (box = middle half, line = median, whiskers =
                                      5th to 95th percentile), M&D's middle half as a band; b: median distance against grid spacing
                                      for AD, the nonlinear split control and the lidar (bars = middle half)
(numbered 5 so that the a40-1 and a40-2 figure files are not overwritten). PDF and grayscale preview go to <A40C run>/pub/.
usage: a40c_post.py
"""
from __future__ import annotations

import os
import sys
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a40c_measure import SPACINGS, dump, json_ready, outc  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a40")
MD_BAND = (100.0, 170.0)         # M&D (1989) middle half, as the paste gives it
ROWS = [("MD", "Field survey\n(M&D 1989)", "0.45"), ("mapped", "Mapped heads", "0.0"), ("LID", "Real landscape\n(head rule on lidar)", "LID"), ("NL71", "Nonlinear split", "NL71"), ("LS71", "Linear split", "LS71"), ("AD", "AD model", "AD")]


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import a35_pubstyle as ps
    import matplotlib.pyplot as plt
    from a23_common import load_json
    font = ps.apply()
    os.makedirs(FIG_DIR, exist_ok=True)
    pdf_dir = os.path.dirname(outc("pub", "x"))
    M = load_json(outc("measure.json"))
    Z = np.load(outc("arrays.npz"))
    rec: dict[str, Any] = {"font": font}
    col = lambda c: ps.COLOR.get(c, c)  # noqa: E731

    fig = plt.figure(figsize=(ps.W2, 7.6 * ps.CM))
    ax = fig.add_axes([0.205, 0.17, 0.40, 0.70])
    ax2 = fig.add_axes([0.70, 0.17, 0.285, 0.70])
    ax.axvspan(*MD_BAND, color="0.88", lw=0, zorder=0)
    n = len(ROWS)
    for i, (k, _lab, ck) in enumerate(ROWS):
        v = Z["MD"] if k == "MD" else Z[f"{k}_longest"]
        v = v[np.isfinite(v)]
        p5, q1, med, q3, p95 = np.percentile(v, [5, 25, 50, 75, 95])
        y = n - 1 - i
        c = col(ck)
        ax.plot([p5, p95], [y, y], color=c, lw=ps.LW_WHISKER, zorder=3)
        ax.add_patch(plt.Rectangle((q1, y - 0.27), q3 - q1, 0.54, fc="w", ec=c, lw=0.9, zorder=4))
        ax.plot([med, med], [y - 0.27, y + 0.27], color=c, lw=1.8, zorder=5, solid_capstyle="butt")
        ax.text(max(p95, q3) + 6, y, f"{med:.0f} m (n = {v.size})", fontsize=ps.PT_TICK, va="center", ha="left", color="0.0")
        rec[f"a_{k}"] = [float(x) for x in (p5, q1, med, q3, p95)]
    ax.set_yticks(range(n))
    ax.set_yticklabels([lab for _k, lab, _c in ROWS][::-1])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(0, 370)
    ax.set_xlabel("Distance from the divide to the channel head (m)")
    ax.text(MD_BAND[0] + 2, n - 0.45, "field middle half", fontsize=ps.PT_TICK, ha="left", va="top", color="0.35")
    ps.panel_letter(ax, "a", dx=-0.5, dy=1.06)

    sets = [("LID", "Real landscape (lidar)", "LID", -0.05), ("NSc", "Nonlinear split,\nlidar's network", "NL71", 0.0), ("AD", "AD model", "AD", 0.05)]
    for k, lab, ck, sh in sets:
        q = [M["m3"][k][str(d)]["longest"] for d in SPACINGS]
        x = np.array(SPACINGS, dtype=float) * (1.0 + sh)
        med = np.array([s["median"] for s in q])
        lo, hi = np.array([s["q25"] for s in q]), np.array([s["q75"] for s in q])
        c = col(ck)
        ax2.vlines(x, lo, hi, color=c, lw=ps.LW_WHISKER, zorder=3)
        ax2.plot(x, med, color=c, lw=1.0, marker=ps.MARKER.get(ck, "o"), ms=5, mfc=c, mec=c, zorder=5, label=lab)
        rec[f"b_{k}"] = {"median": med.tolist(), "q25": lo.tolist(), "q75": hi.tolist()}
    ax2.set_xscale("log")
    ax2.set_xticks(SPACINGS)
    ax2.set_xticklabels([str(d) for d in SPACINGS])
    ax2.minorticks_off()
    ax2.set_xlim(0.8, 10)
    ax2.set_ylim(0, 260)
    ax2.set_xlabel("Grid spacing (m)")
    ax2.set_ylabel("Median distance from the divide (m)")
    ax2.legend(loc="upper left", frameon=False, handletextpad=0.4, labelspacing=0.3, bbox_to_anchor=(0.0, 1.02))
    ps.panel_letter(ax2, "b", dx=-0.24, dy=1.06)
    fig.text(0.012, 0.975, "How far below the divide do channels begin?", fontsize=ps.PT_AXIS, ha="left", va="top")
    rec["fig5"] = ps.save(fig, FIG_DIR, pdf_dir, "fig5_how_far_below_the_divide")
    plt.close(fig)
    dump(json_ready(rec), outc("figs.json"))
    print(rec, flush=True)


if __name__ == "__main__":
    main()
