#!/usr/bin/env python3
"""Addendum 48, directive 6: the figure "Does the topography recover the field threshold at two sites?" and the supplementary
map of the Coos Bay channel network at the best threshold. Reads <run>/fit.json and refuses before it is written; only then
is the file of digitized Coos Bay heads opened (directive 3.3). Style: a35_pubstyle.py, PNAS one-column width.

PNGs go to reports/v2/figures/a48/; the PDFs and grayscale previews to <run>/pub/ (PDFs are never committed).
"""
from __future__ import annotations

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import a35_pubstyle as ps  # noqa: E402
import a48_common as c  # noqa: E402
from a48_common import dump, load_json  # noqa: E402

XLIM = (85.0, 9000.0)
COL = {"TTV": "#0072B2", "CB": "#D55E00"}
SHADE = "0.90"
Y_TOP_MAX = 2.6


def field_heads() -> dict:
    """Area x slope^2 of the digitized heads of Montgomery and Dietrich (1988, Fig. 1a), with the check against the directive's numbers."""
    with open(c.HEADS_CSV) as fh:
        rows = list(csv.DictReader(fh))
    v = np.array([float(r["area_x_slope2_m2"]) for r in rows])
    q25, med, q75 = np.percentile(v, [25, 50, 75])
    return {"values": v, "n": int(v.size), "median": float(med), "q25": float(q25), "q75": float(q75), "min": float(v.min()), "max": float(v.max()),
            "matches_directive": bool(round(float(med)) == 923 and round(float(v.min())) == 310 and round(float(v.max())) == 1973)}


def x_axis(ax) -> None:
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    ax.set_xscale("log")
    ax.set_xlim(*XLIM)
    ax.xaxis.set_major_locator(FixedLocator([100, 200, 500, 1000, 2000, 4000, 8000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:,.0f}"))
    ax.xaxis.set_minor_locator(FixedLocator([90, 300, 400, 600, 700, 800, 900, 3000, 5000, 6000, 7000, 9000]))
    ax.xaxis.set_minor_formatter(NullFormatter())


def panel(ax, g: dict, site: str, heads: np.ndarray | None) -> dict:
    col = COL[site]
    lo_f, hi_f = c.FIELD_RANGE[site]
    ax.axvspan(lo_f, hi_f, color=SHADE, lw=0, zorder=0)
    f = g["fit"]
    thr = np.array(f["local"]["thresholds"])
    rl = np.array([f["local"]["vs_lowest"][f"{t:g}"]["ratio"] for t in thr])
    ra = np.array([f["all"]["vs_lowest"][f"{t:g}"]["ratio"] for t in thr])
    top = min(Y_TOP_MAX, float(np.ceil(max(rl.max(), min(ra.max(), Y_TOP_MAX)) * 1.06 * 5) / 5))
    base = 1.0 - 0.34 * (top - 1.0)
    ax.plot(thr, ra, color=col, lw=0.55, marker="o", ms=1.6, mfc="w", mec=col, mew=0.45, zorder=4, clip_on=True, label="all elevations")
    ax.plot(thr, rl, color=col, lw=ps.LW_DATA, marker="o", ms=2.8, mfc=col, mec="w", mew=0.3, zorder=5, clip_on=True, label="local misfit")
    b, (lo, hi) = f["local"]["best_value"], f["local"]["interval"]
    yb = 1.0 - 0.36 * (1.0 - base)
    ax.errorbar([b], [yb], xerr=[[b - lo], [hi - b]], ecolor=col, elinewidth=ps.LW_WHISKER, capsize=ps.CAP, capthick=ps.LW_WHISKER, ls="none", zorder=6)
    ax.plot([b], [yb], ls="none", marker="o", ms=4.2, mfc="w", mec=col, mew=0.9, zorder=7)
    ax.axvline(c.FIELD_MEDIAN[site], color="0.35", lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.axhline(1.0, color="0.6", lw=0.4, zorder=1)
    y_low = base + 0.07 * (top - base)
    failed = [r["threshold"] for r in g["rows"] if r["status"] == "failed"]
    if failed:
        ax.plot(failed, [y_low] * len(failed), ls="none", marker="x", ms=3.4, mec="k", mew=0.8, zorder=8, clip_on=False)
        ax.text(max(failed) * 1.10, y_low, "no solution", fontsize=ps.PT_TICK, ha="left", va="center", color="0.25")
    if heads is not None:
        ax.plot(heads, np.full(heads.size, base + 0.035 * (top - base)) if not failed else np.full(heads.size, base + 0.02 * (top - base)), ls="none", marker="o", ms=1.5, mfc="0.2", mec="none", alpha=0.75, zorder=3)
    ax.set_ylim(base, top)
    ax.set_ylabel("Misfit ÷ lowest misfit")
    ax.text(0.985, 0.975, c.SITE_PLAIN[site], transform=ax.transAxes, fontsize=ps.PT_AXIS, ha="right", va="top")
    return {"best": b, "interval": [lo, hi], "failed": failed, "y_top": top, "clipped_all_elevations": bool(ra.max() > top), "all_elevations_max_ratio": float(ra.max())}


def main_figure(fit: dict, heads: dict) -> dict:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(ps.W1, ps.W1 * 1.18), sharex=True, gridspec_kw={"hspace": 0.10, "left": 0.135, "right": 0.975, "top": 0.935, "bottom": 0.09})
    i1 = panel(a1, fit["cases"]["TTV"], "TTV", None)
    i2 = panel(a2, fit["cases"]["CB"], "CB", heads["values"])
    a1.legend(loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.2, labelspacing=0.3)
    for ax, site in ((a1, "TTV"), (a2, "CB")):
        lo_f, hi_f = c.FIELD_RANGE[site]
        y0, y1 = ax.get_ylim()
        ax.text(np.sqrt(lo_f * hi_f), y0 + 0.86 * (y1 - y0) if site == "CB" else y0 + 0.70 * (y1 - y0), f"field range\n{lo_f:,.0f} to {hi_f:,.0f} m$^2$", fontsize=ps.PT_TICK, ha="center", va="top", color="0.25")
        ax.text(c.FIELD_MEDIAN[site] * 1.05, y0 + 0.30 * (y1 - y0), "field\nmedian", fontsize=ps.PT_TICK - 0.5, ha="left", va="center", color="0.35")
        x_axis(ax)
    y0, y1 = a2.get_ylim()
    a2.text(XLIM[1] * 0.97, y0 + (0.035 if not i2["failed"] else 0.02) * (y1 - y0), "heads measured in the field", fontsize=ps.PT_TICK - 0.5, ha="right", va="center", color="0.25")
    a2.set_xlabel("Area × slope$^2$ threshold (m$^2$)")
    ps.panel_letter(a1, "A", dx=-0.15, dy=1.0)
    ps.panel_letter(a2, "B", dx=-0.15, dy=1.0)
    fig.suptitle("Does the topography recover the field threshold at two sites?", x=0.01, ha="left", fontsize=ps.PT_AXIS, y=0.995)
    paths = ps.save(fig, c.FIG_DIR, c.out_path("pub", "x")[:-2], "fig1_does_the_topography_recover_the_field_threshold_at_two_sites")
    plt.close(fig)
    return {"paths": paths, "TTV": i1, "CB": i2}


def map_figure(fit: dict) -> dict:
    from a17_common import hillshade
    S = c.load_site("CB")
    G = S["G"]
    d = float(G["dx"])
    f = fit["cases"]["CB"]["fit"]["local"]
    thr = np.array(f["thresholds"])
    t = float(thr[int(np.argmin(np.abs(np.log(thr) - np.log(f["best_value"]))))])
    net = c.network(S, "CB", t)["net"]
    ny, nx = G["Z"].shape
    ext = (0.0, nx * d / 1e3, ny * d / 1e3, 0.0)
    w = ps.W1
    fig, ax = plt.subplots(figsize=(w, w * ny / nx + 0.45), gridspec_kw={"left": 0.02, "right": 0.98, "top": 0.93, "bottom": 0.02})
    ax.imshow(hillshade(G["Z"], d), cmap="gray", vmin=0.1, vmax=1.0, extent=ext, interpolation="bilinear")
    rr, cc = np.nonzero(net)
    ax.plot((cc + 0.5) * d / 1e3, (rr + 0.5) * d / 1e3, ls="none", marker="s", ms=0.28, mfc="#0072B2", mec="none", zorder=4, rasterized=True)
    z = np.load(os.path.join(c.run_dir(), "grids", "CB_dx4.npz"))
    mapped = np.unpackbits(z["mapped_bits"])[: ny * nx].reshape(ny, nx).astype(float)
    ax.contour((np.arange(nx) + 0.5) * d / 1e3, (np.arange(ny) + 0.5) * d / 1e3, mapped, levels=[0.5], colors="#D55E00", linewidths=0.7, zorder=5)
    ro, co = np.nonzero(G["outlets_true"])
    ax.plot((co + 0.5) * d / 1e3, (ro + 0.5) * d / 1e3, ls="none", marker="o", ms=3.2, mfc="w", mec="k", mew=0.7, zorder=6)
    x0b, y0b = 0.06 * nx * d / 1e3, 0.96 * ny * d / 1e3
    ax.plot([x0b, x0b + 0.5], [y0b, y0b], color="k", lw=1.4, solid_capstyle="butt", zorder=7)
    ax.text(x0b + 0.25, y0b - 0.02 * ny * d / 1e3, "500 m", fontsize=ps.PT_TICK, ha="center", va="bottom")
    ax.set_axis_off()
    fig.suptitle(f"Where are the channels at the best threshold at Coos Bay? ({t:,.0f} m$^2$)", x=0.01, ha="left", fontsize=ps.PT_AXIS, y=0.995)
    paths = ps.save(fig, c.FIG_DIR, c.out_path("pub", "x")[:-2], "figS1_where_are_the_channels_at_the_best_threshold_at_coos_bay")
    plt.close(fig)
    return {"paths": paths, "threshold": t, "n_channel": int(net.sum())}


def parta_figure() -> None:
    """The Tennessee Valley panel alone, with the 1 m best values, for the report of the 4 m test (reads fit/show_TTV.json; the
    heads file is not opened)."""
    g = load_json(os.path.join(c.run_dir(), "fit", "show_TTV.json"))["cases"]["TTV"]
    font = ps.apply()
    os.makedirs(c.FIG_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(ps.W1, ps.W1 * 0.70), gridspec_kw={"left": 0.135, "right": 0.975, "top": 0.89, "bottom": 0.16})
    info = panel(ax, g, "TTV", None)
    y0, y1 = ax.get_ylim()
    yb = 1.0 - 0.36 * (1.0 - y0) - 0.40 * (1.0 - y0)
    ax.plot([c.PARTA_RANGE["local"][0], c.PARTA_RANGE["local"][1]], [yb, yb], color="k", lw=ps.LW_WHISKER, zorder=6)
    ax.plot([c.TTV_1M["local"]], [yb], ls="none", marker="D", ms=3.6, mfc="w", mec="k", mew=0.8, zorder=7)
    ax.text(c.PARTA_RANGE["local"][0] * 0.93, yb, "1 m best value and\nrange allowed at 4 m", fontsize=ps.PT_TICK - 0.5, ha="right", va="center", color="0.15")
    ax.text(np.sqrt(500.0 * 4000.0), y0 + 0.66 * (y1 - y0), "field range\n500 to 4,000 m$^2$", fontsize=ps.PT_TICK, ha="center", va="top", color="0.25")
    ax.text(c.FIELD_MEDIAN["TTV"] * 1.05, y0 + 0.13 * (y1 - y0), "field\nmedian", fontsize=ps.PT_TICK - 0.5, ha="left", va="center", color="0.35")
    ax.legend(loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.2, labelspacing=0.3)
    x_axis(ax)
    ax.set_xlim(170.0, 9000.0)
    ax.set_xlabel("Area × slope$^2$ threshold (m$^2$)")
    fig.suptitle("Does the 4 m grid give the Tennessee Valley answer?", x=0.01, ha="left", fontsize=ps.PT_AXIS, y=0.995)
    paths = ps.save(fig, c.FIG_DIR, c.out_path("pub", "x")[:-2], "figA_does_the_4_m_grid_give_the_tennessee_valley_answer")
    plt.close(fig)
    dump({"font": font, "paths": paths, "info": info, "time": c.stamp()}, c.out_path("pub", "figure_parta.json"))
    print(paths["png"])


def main() -> None:
    import sys
    if "--parta" in sys.argv:
        parta_figure()
        return
    fit_path = os.path.join(c.run_dir(), "fit.json")
    if not os.path.exists(fit_path):
        raise SystemExit("fit.json is not written; the figure is made, and the heads file opened, only after Part B is closed")
    fit = load_json(fit_path)
    font = ps.apply()
    os.makedirs(c.FIG_DIR, exist_ok=True)
    heads = field_heads()
    out = {"font": font, "fit_written": fit["written"], "heads_opened": c.stamp(), "heads": {k: v for k, v in heads.items() if k != "values"}, "fig1": main_figure(fit, heads)}
    if "fit" in fit["cases"].get("CB", {}):
        out["figS1"] = map_figure(fit)
    dump(out | {"time": c.stamp()}, c.out_path("pub", "figures.json"))
    print(out)


if __name__ == "__main__":
    main()
