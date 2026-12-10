#!/usr/bin/env python3
"""Steve's request of 10 December after paste a35-10: each surface's 3D elevation field as its own figure, nothing compressed.
Stored surfaces only; layout and style only; 2 CPUs. Style: a35_pubstyle.py.

The four surfaces of a35_compute.surfaces in the scorecard's 400 m window (a35h_pub_map3d.WINDOW), each in its own file, at
true vertical scale, in the terrain colors of the scorecard figures on its own elevation range with its own color bar; the same
view and lighting as Figure D. Every file is 8.7 cm wide and draws the window at the same horizontal size (TARGET_CM across), so
the four are at one scale and only their heights differ: each figure is as tall as its surface needs.
How the common scale is set: matplotlib's 3D axes fits its box into a square, so the surface is first drawn alone in a large
square, its drawn width is measured from the pixels, the zoom is corrected to give TARGET_CM, and it is measured again to place
it in a figure of the height it needs.
Writes reports/v2/figures/a35/fig_pub_D_single_{lidar,AD,linear_split,nonlinear_split}.png and, in <A35 run>/pub/, the PDFs,
grayscale previews and pub_3d_single.json.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a35_pubstyle as ps  # noqa: E402
from a35_common import FIG_DIR, ORDER, out_path  # noqa: E402
from a35h_pub_map3d import NAME, VIEW, WINDOW  # noqa: E402
from a23_common import dump, json_ready, slurm_record  # noqa: E402

STEM = {"LID": "fig_pub_D_single_lidar", "AD": "fig_pub_D_single_AD", "LS71": "fig_pub_D_single_linear_split", "NL71": "fig_pub_D_single_nonlinear_split"}
TARGET_CM = 6.0                      # the drawn width of the 400 m window, corner to corner, in every file
SQUARE_CM = 26.0                     # the square the 3D axes is measured in
LEFT_CM, BOTTOM_CM, TOP_CM = 0.25, 0.75, 1.15
MEASURE_DPI = 150


def draw_surface(fig: Any, rect: tuple[float, float, float, float], H: np.ndarray, rgb: np.ndarray, zoom: float, stride: int, bar: bool) -> Any:
    n = H.shape[0]
    X, Y = np.meshgrid(np.arange(n) + 0.5, n - (np.arange(n) + 0.5))
    ax = fig.add_axes(rect, projection="3d", computed_zorder=False)
    q = slice(None, None, stride)
    sf = ax.plot_surface(X[q, q], Y[q, q], H[q, q], facecolors=rgb[q, q][:-1, :-1], rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
    sf.set_rasterized(True)
    sf.set_clip_on(False)
    top = float(H.max())
    ax.set_xlim(0, n)
    ax.set_ylim(0, n)
    ax.set_zlim(0.0, top)
    ax.set_box_aspect((1.0, 1.0, top / n), zoom=zoom)
    ax.view_init(elev=VIEW[0], azim=VIEW[1])
    ax.set_axis_off()
    if bar:
        z = float(H[-1, 350])
        ax.plot([300.0, 400.0], [-14.0, -14.0], [z, z], color="k", lw=1.2, solid_capstyle="butt", zorder=12, clip_on=False)
        ax.text(350.0, -55.0, z, "100 m", ha="center", va="top", fontsize=ps.PT_TICK, zorder=12)
    return ax


def measure(H: np.ndarray, rgb: np.ndarray, zoom: float) -> dict[str, float]:
    """The surface's drawn extent, in cm from the left and the bottom of the measuring square."""
    side = SQUARE_CM * ps.CM
    fig = plt.figure(figsize=(side, side), dpi=MEASURE_DPI)
    draw_surface(fig, (0.0, 0.0, 1.0, 1.0), H, rgb, zoom, 4, False)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    plt.close(fig)
    ink = (buf < 250).any(axis=2)
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    assert rows.size and rows[0] > 0 and rows[-1] < ink.shape[0] - 1 and cols[0] > 0 and cols[-1] < ink.shape[1] - 1, "the surface does not fit the measuring square"
    px = SQUARE_CM / ink.shape[0]
    return {"x0": float(cols[0] * px), "x1": float((cols[-1] + 1) * px), "y0": float((ink.shape[0] - 1 - rows[-1]) * px), "y1": float((ink.shape[0] - rows[0]) * px)}


def main() -> None:
    from a24_common import load_box
    from a35_compute import surfaces
    from matplotlib.colors import LightSource, Normalize
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("pub", "x")))
    print("ESTIMATE a35i_pub_3d_single: four full-resolution 3D surfaces, each measured twice at low resolution and saved as PDF and 600 dpi PNG (the AD one about 20 cm tall): about 5 min on 2 CPUs.", flush=True)
    font = ps.apply()
    pdf_dir = os.path.dirname(out_path("pub", "x"))
    dom = load_box()
    Zs = surfaces(dom)
    wr, wc, n = WINDOW
    ls = LightSource(315.0, 45.0)
    cmap = plt.get_cmap("terrain")
    info: dict[str, Any] = {"font": font, "window": list(WINDOW), "view": list(VIEW), "target_width_cm": TARGET_CM, "figures": {}}
    for k in ORDER:
        W = Zs[k][wr:wr + n, wc:wc + n].astype(float)
        lo, hi = float(W.min()), float(W.max())
        H = W - lo
        norm = Normalize(lo, hi)
        rgb = ls.shade(W, cmap=cmap, norm=norm, vert_exag=1.0, dx=1.0, dy=1.0, blend_mode="soft")
        zoom = 0.16 * float(np.linalg.norm((1.0, 1.0, (hi - lo) / n)))   # close to TARGET_CM already; a larger start puts the AD surface outside the measuring square (job 55441125)
        m = measure(H, rgb, zoom)
        zoom *= TARGET_CM / (m["x1"] - m["x0"])
        m = measure(H, rgb, zoom)
        width, height = m["x1"] - m["x0"], m["y1"] - m["y0"]
        fw, fh = ps.W1 / ps.CM, height + BOTTOM_CM + TOP_CM
        fig = plt.figure(figsize=(fw * ps.CM, fh * ps.CM))
        draw_surface(fig, ((LEFT_CM - m["x0"]) / fw, (BOTTOM_CM - m["y0"]) / fh, SQUARE_CM / fw, SQUARE_CM / fh), H, rgb, zoom, 1, True)
        fig.text(0.03, 1.0 - 0.18 * ps.CM / (fh * ps.CM), f"{NAME[k]}\nrelief {hi - lo:,.0f} m; true vertical scale", fontsize=ps.PT_LABEL, ha="left", va="top", linespacing=1.15)
        cb_h = 3.0
        cax = fig.add_axes(((LEFT_CM + TARGET_CM + 0.55) / fw, (BOTTOM_CM + 0.5 * (height - cb_h)) / fh, 0.14 / fw, cb_h / fh))
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
        cb.outline.set_linewidth(ps.LW_AXIS)
        cb.set_ticks([lo, 0.5 * (lo + hi), hi])
        cb.ax.set_yticklabels([f"{v:,.0f}" for v in (lo, 0.5 * (lo + hi), hi)])
        cb.ax.tick_params(labelsize=ps.PT_TICK, width=ps.LW_AXIS, length=1.6, pad=1.2)
        cb.ax.set_title("m", fontsize=ps.PT_TICK, pad=2.0)
        files = ps.save(fig, FIG_DIR, pdf_dir, STEM[k])
        plt.close(fig)
        info["figures"][k] = {"files": files, "size_cm": [fw, fh], "surface_drawn_cm": [width, height], "zoom": zoom, "elevation_range_m": [lo, hi], "relief_m": hi - lo, "relief_over_window_side": (hi - lo) / n,
                              "meters_per_cm_across": float(n * (abs(np.cos(np.radians(VIEW[1]))) + abs(np.sin(np.radians(VIEW[1])))) / width)}
        print(k, {q: v for q, v in info["figures"][k].items() if q != "files"}, f"[{time.time() - t0:.0f} s]", flush=True)
    dump(json_ready(info), out_path("pub", "pub_3d_single.json"))


if __name__ == "__main__":
    main()
