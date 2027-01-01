#!/usr/bin/env python3
"""Addendum 47, directive 6: the figure, "Does the topography recover the field threshold?", and the small supplementary copy of
its top panel for the second score. Reads <run>/fit.json (refuses before it is written) and the transcription of Montgomery and
Dietrich (1989), Table 1 (Addendum 16). Style: a35_pubstyle.py, PNAS one-column width. No mapped head is read.

PNGs go to reports/v2/figures/a47/; the PDFs and grayscale previews to <run>/pub/ (PDFs are never committed).
"""
from __future__ import annotations

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import a35_pubstyle as ps  # noqa: E402
import a47_common as c  # noqa: E402
from a47_common import dump, load_json  # noqa: E402

MD_TABLE1 = os.path.join(c.RESULTS_ROOT, "20261118T185206Z_a16_tile_finish", "md_georef", "md1989_table1.csv")
XLIM = (170.0, 9000.0)
COL = {"A": "#0072B2", "B": "#D55E00"}
MRK = {"A": "o", "B": "s"}
SHADE = "0.90"


def field_heads() -> np.ndarray:
    """Area x slope^2 of the 63 heads of Montgomery and Dietrich (1989), Table 1, from their area and local slope; checked against the directive."""
    with open(MD_TABLE1) as fh:
        v = np.array([float(r["source_area_m2"]) * float(r["local_valley_slope_m_per_m"]) ** 2 for r in csv.DictReader(fh)])
    q = np.percentile(v, [25, 50, 75])
    m = c.MD89
    assert v.size == m["n"] and round(float(q[1])) == m["median"] and round(float(v.min())) == m["min"] and round(float(v.max())) == m["max"] and round(float(q[0])) == m["q25"] and round(float(q[2])) == m["q75"], (v.size, q, v.min(), v.max())
    return v


def x_axis(ax) -> None:
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    ax.set_xscale("log")
    ax.set_xlim(*XLIM)
    ax.xaxis.set_major_locator(FixedLocator([200, 500, 1000, 2000, 4000, 8000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:,.0f}"))
    ax.xaxis.set_minor_locator(FixedLocator([300, 400, 600, 700, 800, 900, 3000, 5000, 6000, 7000, 9000]))
    ax.xaxis.set_minor_formatter(NullFormatter())


def curve_panel(ax, fit: dict, score: str, y_top: float | None = None, label_cases: bool = True) -> dict:
    ax.axvspan(*c.MD_RANGE, color=SHADE, lw=0, zorder=0)
    ymax = 1.0
    for case in ("A", "B"):
        o = fit["cases"][case]["fit"][score]
        thr = np.array([float(k) for k in o["ratio"]])
        r = np.array(list(o["ratio"].values()))
        ymax = max(ymax, float(r[(thr >= XLIM[0]) & (thr <= XLIM[1])].max()))
    top = y_top or (np.ceil(ymax * 1.08 * 2) / 2)
    base = 1.0 - 0.30 * (top - 1.0) / 2.0                                      # room under the curves for the best values
    yb = {"A": 1.0 - 0.42 * (1.0 - base), "B": 1.0 - 0.80 * (1.0 - base)}
    out = {}
    for case in ("A", "B"):
        g = fit["cases"][case]
        o = g["fit"][score]
        thr = np.array([float(k) for k in o["ratio"]])
        r = np.array(list(o["ratio"].values()))
        ax.plot(thr, r, color=COL[case], lw=ps.LW_DATA, marker=MRK[case], ms=2.8, mfc=COL[case], mec="w", mew=0.3, zorder=5, clip_on=True, label=c.CASE_LABEL[case])
        lo, hi = o["interval"]
        b = o["best_value"]
        ax.errorbar([b], [yb[case]], xerr=[[b - lo], [hi - b]], ecolor=COL[case], elinewidth=ps.LW_WHISKER, capsize=ps.CAP, capthick=ps.LW_WHISKER, ls="none", zorder=6)
        ax.plot([b], [yb[case]], ls="none", marker=MRK[case], ms=4.2, mfc="w", mec=COL[case], mew=0.9, zorder=7)
        failed = [t["threshold"] for t in g["rows"] if t["status"] == "failed" and XLIM[0] <= t["threshold"] <= XLIM[1]]
        if failed:
            ax.plot(failed, [base + (0.045 if case == "A" else 0.02) * (top - base)] * len(failed), ls="none", marker="x", ms=3.6, mec=COL[case], mew=0.9, zorder=8, clip_on=False)
        out[case] = {"best": b, "interval": [lo, hi], "failed": failed}
    ax.axhline(1.0, color="0.6", lw=0.4, zorder=1)
    ax.axhline(1.0 + c.GOOD_FIT, color="0.6", lw=0.4, ls=(0, (2, 2)), zorder=1)
    ax.set_ylim(base, top)
    ax.set_ylabel("Misfit ÷ lowest misfit")
    if label_cases:
        ax.legend(loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.2, labelspacing=0.3)
    any_failed = any(out[k]["failed"] for k in out)
    if any_failed:
        xs = min(t for k in out for t in out[k]["failed"])
        ax.text(xs * 1.07, base + 0.04 * (top - base), "no solution", fontsize=ps.PT_TICK, ha="left", va="center", color="0.25")   # beside the cross, clear of the best values
    ax.text(XLIM[1] * 0.97, 1.0 + c.GOOD_FIT, "10 % above the lowest", fontsize=ps.PT_TICK - 0.5, ha="right", va="bottom", color="0.4")
    return out | {"y_top": float(top)}


def main() -> None:
    fit_path = os.path.join(c.run_dir(), "fit.json")
    if not os.path.exists(fit_path):
        raise SystemExit("fit.json is not written; the figure is made only after Part B is closed")
    fit = load_json(fit_path)
    font = ps.apply()
    os.makedirs(c.FIG_DIR, exist_ok=True)
    heads = field_heads()
    q25, med, q75 = np.percentile(heads, [25, 50, 75])

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(ps.W1, ps.W1 * 1.02), sharex=True, gridspec_kw={"height_ratios": [2.6, 1.0], "hspace": 0.10, "left": 0.135, "right": 0.975, "top": 0.93, "bottom": 0.105})
    info = curve_panel(a1, fit, "main")
    x_axis(a1)
    ps.panel_letter(a1, "A", dx=-0.15, dy=1.0)
    a2.axvspan(*c.MD_RANGE, color=SHADE, lw=0, zorder=0)
    rng = np.random.default_rng(47)
    order = np.argsort(heads)
    yj = np.empty(heads.size)
    yj[order] = 0.5 + 0.30 * np.sin(np.arange(heads.size) * 2.39996) * rng.uniform(0.35, 1.0, heads.size)     # spread only, no meaning
    a2.plot(heads, yj, ls="none", marker="o", ms=2.6, mfc="0.25", mec="w", mew=0.3, zorder=4)
    a2.plot([q25, q75], [1.02, 1.02], color="k", lw=2.2, solid_capstyle="butt", zorder=5)
    a2.plot([med], [1.02], ls="none", marker="|", ms=7, mec="w", mew=1.2, zorder=6)
    a2.plot([med], [1.02], ls="none", marker="|", ms=7, mec="k", mew=0.0, zorder=6)
    a2.text(q75 * 1.06, 1.02, "median and middle half", fontsize=ps.PT_TICK, ha="left", va="center")
    a2.text(XLIM[0] * 1.06, 0.5, "63 channel heads\nmeasured in the field", fontsize=ps.PT_TICK, ha="left", va="center")
    a2.text(np.sqrt(c.MD_RANGE[0] * c.MD_RANGE[1]), 0.02, "field range, 500 to 4,000 m$^2$", fontsize=ps.PT_TICK, ha="center", va="bottom", color="0.25")   # in panel B: the legend holds the top of panel A
    a2.set_ylim(0.0, 1.22)
    a2.set_yticks([])
    a2.spines["left"].set_visible(False)
    a2.set_xlabel("Area × slope$^2$ threshold (m$^2$)")
    x_axis(a2)
    ps.panel_letter(a2, "B", dx=-0.15, dy=0.90)
    fig.suptitle("Does the topography recover the field threshold?", x=0.01, ha="left", fontsize=ps.PT_AXIS, y=0.995)
    stem = "fig1_does_the_topography_recover_the_field_threshold"
    paths = ps.save(fig, c.FIG_DIR, c.out_path("pub", "x")[:-2], stem)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(ps.W1, ps.W1 * 0.62), gridspec_kw={"left": 0.135, "right": 0.975, "top": 0.89, "bottom": 0.17})
    info2 = curve_panel(ax, fit, "second")
    x_axis(ax)
    ax.set_xlabel("Area × slope$^2$ threshold (m$^2$)")
    ax.set_ylabel("Misfit ÷ lowest misfit,\nmean error removed")
    fig.suptitle("Does it change when the mean elevation error is removed?", x=0.01, ha="left", fontsize=ps.PT_AXIS, y=0.995)
    stem2 = "figS1_does_it_change_when_the_mean_elevation_error_is_removed"
    paths2 = ps.save(fig, c.FIG_DIR, c.out_path("pub", "x")[:-2], stem2)
    plt.close(fig)
    dump({"font": font, "fig1": paths, "figS1": paths2, "main": info, "second": info2, "field": {"n": int(heads.size), "median": float(med), "q25": float(q25), "q75": float(q75), "min": float(heads.min()), "max": float(heads.max())},
          "time": c.stamp()}, c.out_path("pub", "figures.json"))
    print(f"wrote {paths['png']} and {paths2['png']}; font {font['used']}")


if __name__ == "__main__":
    main()
