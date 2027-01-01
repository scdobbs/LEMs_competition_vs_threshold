#!/usr/bin/env python3
"""Addendum 47, third interim figures (asked for by Steve on 2027-01-01, before Part B is closed; case B at 200 m2 is still
running). Provisional: the fit goes to <run>/fit/interim3.json, NOT to fit.json. Figures I5 and I6 are figures I3 and I4 of the
second interim note with the surfaces accepted since; figure I7 shows the one test on the ground outside the study area
(<run>/outside/outside.json, written once by a47_outside.py). The 63 field heads are left for the final figure. No mapped head
is read.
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
import a47_interim2_figs as i2  # noqa: E402
from a47_common import dump, load_json  # noqa: E402

GRAY = "0.35"


def fig_outside(fit: dict) -> str:
    out = load_json(c.out_path("outside", "outside.json"))
    ro = [r for r in out["rows"] if r["status"] == "done"]
    ri = {r["threshold"]: r for r in fit["cases"]["A"]["rows"] if "mse" in r}
    t = np.array([r["threshold"] for r in ro])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(ps.W1, ps.W1 * 1.15), sharex=True, gridspec_kw={"hspace": 0.12, "left": 0.16, "right": 0.975, "top": 0.925, "bottom": 0.10})
    for ax, k, lab in ((a1, "mse", "Misfit (m$^2$)"), (a2, "second", "Misfit, mean error\nremoved (m$^2$)")):
        ax.axvspan(*c.MD_RANGE, color=fg.SHADE, lw=0, zorder=0)
        ax.plot(t, [ri[x][k] for x in t], color=fg.COL["A"], lw=ps.LW_DATA, marker="o", ms=2.8, mfc=fg.COL["A"], mec="w", mew=0.3, zorder=5, label="study area")
        ax.plot(t, [r[k] for r in ro], color=GRAY, lw=ps.LW_DATA, marker="D", ms=2.6, mfc="w", mec=GRAY, mew=0.7, zorder=6, label="outside the study area")
        ax.set_yscale("log")
        ax.set_ylabel(lab)
        fg.x_axis(ax)
        from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
        ax.yaxis.set_major_locator(FixedLocator([500, 1000, 2000, 4000]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:,.0f}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(450, 4500)
    a1.legend(loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.2, labelspacing=0.3)
    a2.text(np.sqrt(c.MD_RANGE[0] * c.MD_RANGE[1]), 4300, "field range, 500 to 4,000 m$^2$", fontsize=ps.PT_TICK, ha="center", va="top", color="0.25")
    a2.set_xlabel("Area × slope$^2$ threshold (m$^2$)")
    ps.panel_letter(a1, "A", dx=-0.18, dy=1.0)
    ps.panel_letter(a2, "B", dx=-0.18, dy=1.0)
    fig.suptitle("Does the ground outside the study area show a lower limit?", x=0.01, ha="left", fontsize=ps.PT_AXIS, y=0.995)
    p = ps.save(fig, c.FIG_DIR, c.out_path("pub", "x")[:-2], "figI7_does_the_ground_outside_the_study_area_show_a_lower_limit")
    plt.close(fig)
    return p["png"]


if __name__ == "__main__":
    ps.apply()
    os.makedirs(c.FIG_DIR, exist_ok=True)
    fit = ft.fit_all(show=True)
    fit["provisional"] = "third interim, written before Part B is closed; not fit.json"
    fit["time"] = c.stamp()
    dump(ft.json_ready(fit), c.out_path("fit", "interim3.json"))
    print(i2.fig_scores(fit, "figI5_is_the_misfit_lowest_inside_the_field_range_so_far"))
    print(i2.fig_error_steep(fit, "figI6_how_do_the_mean_error_and_the_steep_cells_change"))
    print(fig_outside(fit))
