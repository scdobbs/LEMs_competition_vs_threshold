#!/usr/bin/env python3
"""Addendum 47, interim figures (asked for by Steve on 2026-12-31, before Part B is closed). They show only what exists then:
Part A (<run>/parta/parta.json) and the log of the route 2 trial on case A at 440 m2. No misfit, no field number and no mapped
head is read. Style: a35_pubstyle.py, PNAS one-column width. PNGs go to reports/v2/figures/a47/; PDFs to <run>/pub/.

usage: a47_interim_figs.py [log of the route 2 trial]
"""
from __future__ import annotations

import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

import a35_pubstyle as ps  # noqa: E402
import a47_common as c  # noqa: E402
from a47_common import load_json  # noqa: E402

COL = {"A": "#0072B2", "B": "#D55E00"}
A46_FAILED = (200.0, 300.0, 440.0)                       # Addendum 46, case A: no solution found
A46_SOLVED_FROM = 650.0                                  # Addendum 46, case A: solved from here up
XLIM = (170.0, 16000.0)


def x_axis(ax) -> None:
    ax.set_xscale("log")
    ax.set_xlim(*XLIM)
    ax.xaxis.set_major_locator(FixedLocator([200, 500, 1000, 2000, 5000, 10000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:,.0f}"))
    ax.xaxis.set_minor_locator(FixedLocator([300, 400, 600, 700, 800, 900, 3000, 4000, 6000, 7000, 8000, 9000]))
    ax.xaxis.set_minor_formatter(NullFormatter())


def fig_parta() -> str:
    rows = load_json(c.out_path("parta", "parta.json"))["rows"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(ps.W1, ps.W1 * 1.05), sharex=True, gridspec_kw={"hspace": 0.10, "left": 0.15, "right": 0.975, "top": 0.90, "bottom": 0.105})
    for ax, field, lab in ((a1, "share_break", "Channel cells above\nthe slope limit (%)"), (a2, "max_excess_m", "Largest excess (m)")):
        for case in ("A", "B"):
            r = sorted((v for v in rows.values() if v["case"] == case), key=lambda v: v["threshold"])
            t = np.array([v["threshold"] for v in r])
            y = np.array([v[field] for v in r]) * (100.0 if field == "share_break" else 1.0)
            ax.plot(t, y, color=COL[case], lw=ps.LW_DATA, zorder=3)
            if case == "A":
                ok = t >= A46_SOLVED_FROM
                bad = np.isin(t, A46_FAILED)
                ax.plot(t[ok], y[ok], ls="none", marker="o", ms=3.0, mfc=COL[case], mec="w", mew=0.3, zorder=5, label="steepness from all channels: solved")
                ax.plot(t[bad], y[bad], ls="none", marker="x", ms=4.2, mec=COL[case], mew=1.0, zorder=6, label="no solution found")
                ax.plot(t[~ok & ~bad], y[~ok & ~bad], ls="none", marker="o", ms=3.0, mfc="w", mec=COL[case], mew=0.7, zorder=5, label="not yet run")
            else:
                ax.plot(t, y, ls="none", marker="s", ms=2.8, mfc="w", mec=COL[case], mew=0.7, zorder=5, label="steepness from large channels only: not yet run")
        ax.set_yscale("log")
        ax.set_ylabel(lab)
        x_axis(ax)
    a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    a2.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    a1.legend(loc="upper right", frameon=False, handlelength=1.2, borderaxespad=0.1, labelspacing=0.3, fontsize=ps.PT_TICK)
    a2.set_xlabel("Area × slope$^2$ threshold (m$^2$)")
    ps.panel_letter(a1, "A", dx=-0.17, dy=1.0)
    ps.panel_letter(a2, "B", dx=-0.17, dy=1.0)
    fig.suptitle("Do the networks that failed break the slope limit\nmore than the ones that solved?", x=0.01, ha="left", fontsize=ps.PT_AXIS, y=0.995)
    p = ps.save(fig, c.FIG_DIR, c.out_path("pub", "x")[:-2], "figI1_do_the_failed_networks_break_the_slope_limit_more")
    plt.close(fig)
    return p["png"]


def fig_march(log: str) -> str:
    pat = re.compile(r"march step (\d+): dt ([0-9.e+-]+) yr, (ok|rejected); residual ([0-9.e+-]+|None)")
    k, dt, ok, res = [], [], [], []
    start = None
    with open(log) as fh:
        for line in fh:
            m0 = re.search(r"march: start residual ([0-9.e+-]+)", line)
            if m0:
                start = float(m0.group(1))
            m = pat.search(line)
            if m and m.group(4) != "None":
                k.append(int(m.group(1)))
                dt.append(float(m.group(2)))
                ok.append(m.group(3) == "ok")
                res.append(float(m.group(4)))
    k, dt, ok, res = np.array(k), np.array(dt), np.array(ok), np.array(res)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(ps.W1, ps.W1 * 0.95), sharex=True, gridspec_kw={"hspace": 0.10, "left": 0.15, "right": 0.975, "top": 0.90, "bottom": 0.115})
    a1.plot(np.r_[0, k[ok]], np.r_[start, res[ok]], color="k", lw=ps.LW_DATA, marker="o", ms=2.6, mfc="k", mec="w", mew=0.3, zorder=4, label="step kept")
    a1.plot(k[~ok], res[~ok], ls="none", marker="x", ms=3.8, mec="0.45", mew=0.9, zorder=5, label="step rejected")
    a1.axhline(c.MARCH_TRY_REL, color="0.5", lw=0.5, ls=(0, (2, 2)))
    a1.text(k.max(), c.MARCH_TRY_REL * 1.3, "steady solve is tried below this", fontsize=ps.PT_TICK, ha="right", va="bottom", color="0.35")
    a1.set_yscale("log")
    a1.set_ylim(c.MARCH_TRY_REL / 3, max(res.max(), start) * 3)
    a1.set_ylabel("Relative residual")
    a1.legend(loc=(0.02, 0.16), frameon=False, handlelength=1.2, borderaxespad=0.1, labelspacing=0.3, fontsize=ps.PT_TICK)
    a2.plot(k, dt, color="k", lw=ps.LW_DATA, marker="o", ms=2.2, mfc="k", mec="w", mew=0.3)
    a2.set_yscale("log")
    a2.set_ylabel("Time step (yr)")
    a2.set_xlabel("Time step number")
    ps.panel_letter(a1, "A", dx=-0.17, dy=1.0)
    ps.panel_letter(a2, "B", dx=-0.17, dy=1.0)
    fig.suptitle("Is the time-step route settling at 1 m?", x=0.01, ha="left", fontsize=ps.PT_AXIS, y=0.995)
    p = ps.save(fig, c.FIG_DIR, c.out_path("pub", "x")[:-2], "figI2_is_the_time_step_route_settling_at_1_m")
    plt.close(fig)
    print(f"route 2 trial: {k.size} steps, {int(ok.sum())} kept; last kept residual {res[ok][-1]:.3g}; lowest {res[ok].min():.3g}; start {start:.3g}")
    return p["png"]


if __name__ == "__main__":
    ps.apply()
    import os
    os.makedirs(c.FIG_DIR, exist_ok=True)
    print(fig_parta())
    if len(sys.argv) > 1:
        print(fig_march(sys.argv[1]))
