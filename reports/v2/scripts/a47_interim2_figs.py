#!/usr/bin/env python3
"""Addendum 47, second interim figures (asked for by Steve on 2027-01-01, before Part B is closed). Provisional: the fit is
computed from the surfaces accepted so far and written to <run>/fit/interim2.json, NOT to fit.json, which is written once, when
every threshold is solved or failed. The published field range (500 to 4,000 m2) is shaded because the readings are defined
against it; the 63 field heads are left for the final figure. No mapped head is read.

Style: a35_pubstyle.py, PNAS one-column width. PNGs go to reports/v2/figures/a47/; PDFs to <run>/pub/.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import a35_pubstyle as ps  # noqa: E402
import a47_common as c  # noqa: E402
import a47_figs as fg  # noqa: E402
import a47_fit as ft  # noqa: E402
from a47_common import dump  # noqa: E402


def fig_scores(fit: dict, stem: str = "figI3_is_the_misfit_lowest_inside_the_field_range_so_far") -> str:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(ps.W1, ps.W1 * 1.25), sharex=True, gridspec_kw={"hspace": 0.12, "left": 0.15, "right": 0.975, "top": 0.925, "bottom": 0.09})
    fg.curve_panel(a1, fit, "main")
    fg.curve_panel(a2, fit, "second", label_cases=False)
    a2.set_ylabel("Misfit ÷ lowest misfit,\nmean error removed")
    for ax in (a1, a2):
        fg.x_axis(ax)
    a2.text(np.sqrt(c.MD_RANGE[0] * c.MD_RANGE[1]), a2.get_ylim()[1], "field range, 500 to 4,000 m$^2$", fontsize=ps.PT_TICK, ha="center", va="top", color="0.25")
    a2.set_xlabel("Area × slope$^2$ threshold (m$^2$)")
    ps.panel_letter(a1, "A", dx=-0.17, dy=1.0)
    ps.panel_letter(a2, "B", dx=-0.17, dy=1.0)
    fig.suptitle("Is the misfit lowest inside the field range so far?", x=0.01, ha="left", fontsize=ps.PT_AXIS, y=0.995)
    p = ps.save(fig, c.FIG_DIR, c.out_path("pub", "x")[:-2], stem)
    plt.close(fig)
    return p["png"]


def fig_error_steep(fit: dict, stem: str = "figI4_how_do_the_mean_error_and_the_steep_cells_change") -> str:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(ps.W1, ps.W1 * 1.05), sharex=True, gridspec_kw={"hspace": 0.12, "left": 0.15, "right": 0.975, "top": 0.91, "bottom": 0.105})
    for case in ("A", "B"):
        rows = [r for r in fit["cases"][case]["rows"] if "mse" in r]
        t = np.array([r["threshold"] for r in rows])
        a1.plot(t, [r["mean_error"] for r in rows], color=fg.COL[case], lw=ps.LW_DATA, marker=fg.MRK[case], ms=2.8, mfc=fg.COL[case], mec="w", mew=0.3, zorder=5, label=c.CASE_LABEL[case])
        rs = [r for r in rows if "steep_share_hillslope" in r]
        a2.plot([r["threshold"] for r in rs], [100.0 * r["steep_share_hillslope"] for r in rs], color=fg.COL[case], lw=ps.LW_DATA, marker=fg.MRK[case], ms=2.8, mfc=fg.COL[case], mec="w", mew=0.3, zorder=5)
    a1.axhline(0.0, color="0.6", lw=0.4, zorder=1)
    a1.set_ylabel("Mean elevation error (m)")
    a1.legend(loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.2, labelspacing=0.3)
    a2.set_ylabel("Hillslope cells steeper\nthan the slope limit (%)")
    a2.set_ylim(bottom=0.0)
    a2.set_xlabel("Area × slope$^2$ threshold (m$^2$)")
    for ax in (a1, a2):
        fg.x_axis(ax)
    ps.panel_letter(a1, "A", dx=-0.17, dy=1.0)
    ps.panel_letter(a2, "B", dx=-0.17, dy=1.0)
    fig.suptitle("How do the mean error and the steep cells\nchange with the threshold?", x=0.01, ha="left", fontsize=ps.PT_AXIS, y=0.995)
    p = ps.save(fig, c.FIG_DIR, c.out_path("pub", "x")[:-2], stem)
    plt.close(fig)
    return p["png"]


if __name__ == "__main__":
    ps.apply()
    os.makedirs(c.FIG_DIR, exist_ok=True)
    fit = ft.fit_all(show=True)
    fit["provisional"] = "interim, written before Part B is closed; not fit.json"
    fit["time"] = c.stamp()
    dump(ft.json_ready(fit) if hasattr(ft, "json_ready") else fit, c.out_path("fit", "interim2.json"))
    print(fig_scores(fit))
    print(fig_error_steep(fit))
