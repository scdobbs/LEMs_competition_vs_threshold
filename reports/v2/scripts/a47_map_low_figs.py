#!/usr/bin/env python3
"""Addendum 47, map of where the error is largest for the low thresholds of case A (asked for by Steve on 2027-01-01, after the
test on the ground outside the study area had been run once; it adds no score to any reading): |model minus lidar| over the
whole domain for the accepted case A surfaces at 250, 300, 360, 440 and 550 m2, and at 1,081 m2 (lowest misfit) for reference.
On each: the channel network of that threshold, the study-area outline, a line around the 5 % of study-area cells with the
largest error, and a cross at the largest error in the study area. Style: a35_pubstyle.py, PNAS two-column width. PNG to
reports/v2/figures/a47/; PDF and the numbers (map_low.json) to <run>/pub/. No mapped head is read.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import a35_pubstyle as ps  # noqa: E402
import a47_common as c  # noqa: E402
from a47_common import dump, json_ready  # noqa: E402

THRESHOLDS = (250.0, 300.0, 360.0, 440.0, 550.0, 1081.0)
ERR_MAX = 80.0
TOP_SHARE = 0.05
NET_RGB = (0.34, 0.71, 0.91)


def main() -> None:
    from scipy.ndimage import binary_dilation, gaussian_filter
    ps.apply()
    os.makedirs(c.FIG_DIR, exist_ok=True)
    G = c.c46.load_grid(1)
    g12 = c.c46.grid12()
    valid, poly = G["valid"], G["poly"] & G["valid"]
    outside = valid & ~G["poly"]
    rr, cc = np.nonzero(valid)
    r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
    Zl = G["Z"].astype(float)
    asp = (r1 - r0) / (c1 - c0)
    pw = ps.W2 / 3.0
    top, bot = 0.75 * ps.CM, 1.25 * ps.CM
    H = 2 * (pw * asp + 0.42 * ps.CM) + top + bot
    fig = plt.figure(figsize=(ps.W2, H))
    ext = (0, c1 - c0, r1 - r0, 0)
    rows = []
    im = None
    for k, t in enumerate(THRESHOLDS):
        i, j = divmod(k, 3)
        e = np.where(valid, np.load(c.surface_path("A", t))["Z"].astype(float) - Zl, np.nan)
        ae = np.abs(e)
        net = c.network(G, g12, "A", t)["net"]
        cut = float(np.quantile(ae[poly], 1.0 - TOP_SHARE))
        topm = poly & (ae >= cut)
        e2 = e * e
        km = int(np.nanargmax(np.where(poly, ae, np.nan)))
        rm, cm = divmod(km, e.shape[1])
        ko = int(np.nanargmax(np.where(outside, ae, np.nan)))
        ro, co = divmod(ko, e.shape[1])
        rows.append({"threshold": t, "cut_m": cut, "top_share_of_sq_error": float(e2[topm].sum() / e2[poly].sum()), "top_mean_error": float(e[topm].mean()), "top_share_too_high": float((e[topm] > 0).mean()),
                     "top_share_channel_cells": float(net[topm].mean()), "channel_share_study_area": float(net[poly].mean()),
                     "max_abs_study_area": float(ae[rm, cm]), "max_error_study_area": float(e[rm, cm]), "max_x": float(G["x0"] + cm + 0.5), "max_y": float(G["y1"] - rm - 0.5),
                     "max_abs_outside": float(ae[ro, co]), "max_error_outside": float(e[ro, co]), "rms_study_area": float(np.sqrt(e2[poly].mean())), "rms_outside": float(np.sqrt(e2[outside].mean()))})
        q = rows[-1]
        print(f"A {t:g}: the 5 % of study-area cells with the largest error (|error| at least {cut:.1f} m) carry {100 * q['top_share_of_sq_error']:.1f} % of the squared error; mean error there {q['top_mean_error']:+.1f} m, "
              f"{100 * q['top_share_too_high']:.0f} % too high; largest in the study area {q['max_error_study_area']:+.1f} m at x {q['max_x']:.0f}, y {q['max_y']:.0f}; largest outside {q['max_error_outside']:+.1f} m", flush=True)
        ax = fig.add_axes((j / 3.0 + 0.004, (bot + (1 - i) * (pw * asp + 0.42 * ps.CM)) / H, 1 / 3.0 - 0.008, pw * asp / H))
        im = ax.imshow(ae[r0:r1, c0:c1], cmap="inferno_r", vmin=0.0, vmax=ERR_MAX, extent=ext, interpolation="bilinear", zorder=0)
        wide = binary_dilation(net, iterations=2)[r0:r1, c0:c1]
        rgba = np.zeros(wide.shape + (4,))
        rgba[wide] = NET_RGB + (1.0,)
        ax.imshow(rgba, extent=ext, interpolation="nearest", zorder=2)
        xs, ys = np.arange(c1 - c0) + 0.5, np.arange(r1 - r0) + 0.5
        ax.contour(xs, ys, poly[r0:r1, c0:c1].astype(float), levels=[0.5], colors="k", linewidths=0.5, zorder=4)
        ax.contour(xs, ys, gaussian_filter(topm[r0:r1, c0:c1].astype(float), 6.0), levels=[0.5], colors="w", linewidths=1.5, zorder=5)
        ax.contour(xs, ys, gaussian_filter(topm[r0:r1, c0:c1].astype(float), 6.0), levels=[0.5], colors="k", linewidths=0.6, zorder=6)
        ax.plot([cm - c0 + 0.5], [rm - r0 + 0.5], ls="none", marker="x", ms=5.0, mec="w", mew=2.0, zorder=7)
        ax.plot([cm - c0 + 0.5], [rm - r0 + 0.5], ls="none", marker="x", ms=4.4, mec="k", mew=0.9, zorder=8)
        ax.set_title(f"{t:,.0f} m$^2$" + (" (lowest misfit)" if t == 1081.0 else ""), fontsize=ps.PT_AXIS, pad=2)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if k == 0:
            ax.plot([0.06 * (c1 - c0), 0.06 * (c1 - c0) + 500], [0.95 * (r1 - r0)] * 2, color="k", lw=1.2, solid_capstyle="butt")
            ax.text(0.06 * (c1 - c0) + 250, 0.935 * (r1 - r0), "500 m", fontsize=ps.PT_TICK, ha="center", va="bottom")
    cax = fig.add_axes((0.03, 0.62 * ps.CM / H, 0.30, 0.22 * ps.CM / H))
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="max")
    cb.set_label("Size of the elevation error (m)", fontsize=ps.PT_TICK, labelpad=1)
    cb.ax.tick_params(labelsize=ps.PT_TICK, length=2, width=0.4)
    cb.outline.set_linewidth(0.4)
    lax = fig.add_axes((0.38, 0.0, 0.62, 1.1 * ps.CM / H))
    lax.axis("off")
    lax.plot([], [], color="k", lw=0.5, label="study area")
    lax.plot([], [], color="k", lw=0.9, label="5 % of study-area cells with the largest error")
    lax.plot([], [], ls="none", marker="x", ms=4.4, mec="k", mew=0.9, label="largest error in the study area")
    lax.plot([], [], color=NET_RGB, lw=1.4, label="channels of that threshold")
    lax.legend(loc="center", ncol=2, frameon=False, fontsize=ps.PT_TICK, handlelength=1.6, columnspacing=1.2, labelspacing=0.3)
    fig.suptitle("Where is the error largest at the low thresholds?", x=0.01, ha="left", fontsize=ps.PT_AXIS, y=0.995)
    p = ps.save(fig, c.FIG_DIR, c.out_path("pub", "x")[:-2], "figI9_where_is_the_error_largest_at_the_low_thresholds")
    plt.close(fig)
    dump(json_ready({"what": "map of the size of the error, case A low thresholds; report only", "top_share": TOP_SHARE, "rows": rows, "time": c.stamp()}), c.out_path("pub", "map_low.json"))
    print(p["png"])


if __name__ == "__main__":
    main()
