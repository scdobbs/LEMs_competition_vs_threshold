#!/usr/bin/env python3
"""Addendum 47, map for the test on the ground outside the study area (asked for by Steve on 2027-01-01, after that test had
been run once; it shows the surfaces the test scored and adds no score): the lidar and three accepted case A surfaces (one
below 400 m2, the one with the lowest misfit, one above the field range) over the whole domain, as hillshades (light from the
northwest, a17_common.hillshade) and as model minus lidar, with the study-area outline. Style: a35_pubstyle.py, PNAS two-column
width. PNG to reports/v2/figures/a47/; PDF to <run>/pub/. No mapped head is read.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import a35_pubstyle as ps  # noqa: E402
import a47_common as c  # noqa: E402

THRESHOLDS = (300.0, 1081.0, 4400.0)
DIFF_MAX = 80.0


def main() -> None:
    from a17_common import hillshade
    ps.apply()
    os.makedirs(c.FIG_DIR, exist_ok=True)
    G = c.c46.load_grid(1)
    valid, poly = G["valid"], G["poly"] & G["valid"]
    rr, cc = np.nonzero(valid)
    r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
    Zl = np.where(valid, G["Z"].astype(float), np.nan)
    surf = {t: np.where(valid, np.load(c.surface_path("A", t))["Z"].astype(float), np.nan) for t in THRESHOLDS}
    cols = [("Lidar", Zl)] + [(f"Model, {t:,.0f} m$^2$", surf[t]) for t in THRESHOLDS]
    asp = (r1 - r0) / (c1 - c0)
    pw = ps.W2 / 4.0
    top, bot = 0.85 * ps.CM, 1.35 * ps.CM
    H = 2 * pw * asp + top + bot
    fig = plt.figure(figsize=(ps.W2, H))
    ext = (0, c1 - c0, r1 - r0, 0)
    ims = {}
    for j, (name, Z) in enumerate(cols):
        for i in range(2):
            ax = fig.add_axes((j / 4.0 + 0.004, (bot + (1 - i) * pw * asp) / H + 0.003, 0.25 - 0.008, pw * asp / H - 0.006))
            if i == 0:
                ax.imshow(hillshade(Z, 1.0)[r0:r1, c0:c1], cmap="gray", vmin=0.1, vmax=1.0, extent=ext, interpolation="bilinear")
                ax.set_title(name, fontsize=ps.PT_AXIS, pad=2)
            elif j == 0:
                ims["z"] = ax.imshow(Z[r0:r1, c0:c1], cmap="cividis", extent=ext, interpolation="bilinear")
            else:
                ims["d"] = ax.imshow((Z - Zl)[r0:r1, c0:c1], cmap="RdBu_r", vmin=-DIFF_MAX, vmax=DIFF_MAX, extent=ext, interpolation="bilinear")
            ax.contour(np.arange(c1 - c0) + 0.5, np.arange(r1 - r0) + 0.5, poly[r0:r1, c0:c1].astype(float), levels=[0.5], colors="k", linewidths=0.5)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0 and j == 0:
                ax.plot([0.06 * (c1 - c0), 0.06 * (c1 - c0) + 500], [0.95 * (r1 - r0)] * 2, color="k", lw=1.2, solid_capstyle="butt")
                ax.text(0.06 * (c1 - c0) + 250, 0.935 * (r1 - r0), "500 m", fontsize=ps.PT_TICK, ha="center", va="bottom")
    for key, x, lab, extend in (("z", 0.03, "Lidar elevation (m)", "neither"), ("d", 0.40, "Model minus lidar (m)", "both")):
        cax = fig.add_axes((x, 0.62 * ps.CM / H + 0.02, 0.19 if key == "z" else 0.36, 0.22 * ps.CM / H))
        cb = fig.colorbar(ims[key], cax=cax, orientation="horizontal", extend=extend)
        cb.set_label(lab, fontsize=ps.PT_TICK, labelpad=1)
        cb.ax.tick_params(labelsize=ps.PT_TICK, length=2, width=0.4)
        cb.outline.set_linewidth(0.4)
    fig.text(0.89, 0.62 * ps.CM / H + 0.02, "black line: study area", fontsize=ps.PT_TICK, ha="center", va="bottom")
    fig.suptitle("Where do the model surfaces differ from the lidar, inside and outside the study area?", x=0.01, ha="left", fontsize=ps.PT_AXIS, y=0.995)
    p = ps.save(fig, c.FIG_DIR, c.out_path("pub", "x")[:-2], "figI8_where_do_the_model_surfaces_differ_from_the_lidar")
    plt.close(fig)
    out = (G["valid"] & ~G["poly"])
    for t in THRESHOLDS:
        e = surf[t] - Zl
        print(f"A {t:g}: mean error inside {np.mean(e[poly]):+.2f} m, outside {np.mean(e[out]):+.2f} m; largest |error| shown {np.nanmax(np.abs(e)):.0f} m")
    print(p["png"], f"panel {c1 - c0} x {r1 - r0} m")


if __name__ == "__main__":
    main()
