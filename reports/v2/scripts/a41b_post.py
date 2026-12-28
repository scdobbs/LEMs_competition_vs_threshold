#!/usr/bin/env python3
"""Addendum 41, paste a41-2: the supplement figure, from a41b_measure.py's record.

  figS_do_the_results_depend_on_the_pass.png   three stacked panels against pass number: a head count (log axis), b median
      divide-to-head distance with the middle half, c hillslope gradient / lidar. Nonlinear and linear split in each; the real
      landscape as a horizontal line (98 heads, 147 m, 1); the reported passes (nonlinear 5, linear 20) as filled markers, the
      others open; passes 0 to 2 (spin-up, not scored) shaded.
PDF and grayscale previews go to <A41B run>/pub/.
usage: a41b_post.py
"""
from __future__ import annotations

import os
import sys
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a41b_measure import LIDAR, PUBLISHED, SPIN_UP, dump, json_ready, outb  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a41")
KEY = {"NL": "NL71", "LS": "LS71"}
LABEL = {"NL": "Nonlinear split", "LS": "Linear split"}


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import a35_pubstyle as ps
    import matplotlib.pyplot as plt
    from a23_common import load_json
    from matplotlib.lines import Line2D
    font = ps.apply()
    os.makedirs(FIG_DIR, exist_ok=True)
    pdf_dir = os.path.dirname(outb("pub", "x"))
    M = load_json(outb("measure.json"))
    fig = plt.figure(figsize=(ps.W1 * 1.25, 15.0 * ps.CM))
    x0, w, h, gap, y0 = 0.15, 0.82, 0.235, 0.045, 0.075
    axs = [fig.add_axes([x0, y0 + (2 - i) * (h + gap), w, h]) for i in range(3)]
    kmax = max(r["pass"] for r in M["passes"]["LS"])

    def series(ax: Any, model: str, q: str, band: bool = False) -> None:
        rows = M["passes"][model]
        k = np.array([r["pass"] for r in rows])
        v = np.array([r["dist"]["median"] if q == "median_m" else r[q] for r in rows], dtype=float)
        col, mk = ps.COLOR[KEY[model]], ps.MARKER[KEY[model]]
        ax.plot(k, v, color=col, lw=0.9, zorder=4)
        if band:
            lo, hi = np.array([r["dist"]["q25"] for r in rows]), np.array([r["dist"]["q75"] for r in rows])
            ax.vlines(k, lo, hi, color=col, lw=ps.LW_WHISKER, zorder=3)
        rep = k == PUBLISHED[model]["pass"]
        ax.plot(k[~rep], v[~rep], ls="none", marker=mk, ms=4.0, mfc="w", mec=col, mew=0.9, zorder=5)
        ax.plot(k[rep], v[rep], ls="none", marker=mk, ms=5.5, mfc=col, mec="0.0", mew=0.7, zorder=6)

    for ax, q, ref, ylab in zip(axs, ("n_heads", "median_m", "gradient_ratio"), (LIDAR["n_heads"], LIDAR["median_m"], LIDAR["gradient"]),
                                ("Channel heads", "Divide-to-head\ndistance (m)", "Hillslope gradient\n÷ the lidar's"), strict=True):
        ax.axvspan(-0.5, SPIN_UP - 0.5, color="0.92", lw=0, zorder=0)
        ax.axhline(ref, color=ps.COLOR["LID"], lw=0.9, ls=(0, (4, 2)), zorder=2)
        for model in ("LS", "NL"):
            series(ax, model, q, band=(q == "median_m"))
        ax.set_xlim(-0.5, kmax + 0.6)
        ax.set_xticks(range(0, kmax + 1, 2))
        ax.set_ylabel(ylab)
        if ax is not axs[-1]:
            ax.set_xticklabels([])
    axs[0].set_yscale("log")
    axs[0].set_ylim(20, 1500)
    axs[0].set_yticks([30, 100, 300, 1000])
    axs[0].set_yticklabels(["30", "100", "300", "1,000"])
    axs[0].minorticks_off()
    axs[1].set_ylim(0, None)
    lo3 = min(min(r["gradient_ratio"] for r in M["passes"][m]) for m in ("NL", "LS"))
    hi3 = max(max(r["gradient_ratio"] for r in M["passes"][m]) for m in ("NL", "LS"))
    axs[2].set_ylim(min(0.8, lo3 - 0.08), hi3 + 0.12)
    axs[2].set_xlabel("Pass of the network loop")
    axs[0].text(SPIN_UP / 2 - 0.5, 0.965, "Spin-up", transform=axs[0].get_xaxis_transform(), fontsize=ps.PT_TICK, ha="center", va="top", color="0.35")
    for ax, letter in zip(axs, "abc", strict=True):
        ps.panel_letter(ax, letter, dx=-0.165, dy=1.02)
    hd = [Line2D([], [], color=ps.COLOR["NL71"], lw=0.9, marker=ps.MARKER["NL71"], ms=4.0, mfc="w", mec=ps.COLOR["NL71"], mew=0.9, label=LABEL["NL"]),
          Line2D([], [], color=ps.COLOR["LS71"], lw=0.9, marker=ps.MARKER["LS71"], ms=4.0, mfc="w", mec=ps.COLOR["LS71"], mew=0.9, label=LABEL["LS"]),
          Line2D([], [], color=ps.COLOR["LID"], lw=0.9, ls=(0, (4, 2)), label="Real landscape (lidar)"),
          Line2D([], [], ls="none", marker="o", ms=5.5, mfc="0.35", mec="0.0", mew=0.7, label="Reported pass (filled)")]
    fig.legend(handles=hd, loc="upper left", bbox_to_anchor=(x0 - 0.01, 0.965), ncol=2, frameon=False, handletextpad=0.5, columnspacing=1.4, labelspacing=0.3, handlelength=1.8)
    fig.text(0.012, 0.993, "Do the results depend on the pass?", fontsize=ps.PT_AXIS, ha="left", va="top")
    rec = {"font": font, "fig": ps.save(fig, FIG_DIR, pdf_dir, "figS_do_the_results_depend_on_the_pass")}
    plt.close(fig)
    dump(json_ready(rec), outb("figs.json"))
    print(rec, flush=True)


if __name__ == "__main__":
    main()
