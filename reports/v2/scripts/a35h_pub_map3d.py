#!/usr/bin/env python3
"""Paste a35-9 (10 December): publication versions of the head map (Figure C, with a 2 x 2 supplement) and of the 3D landscapes
with one profile (Figure D). Stored results only; layout and style only; 2 CPUs. Style: a35_pubstyle.py.

Figure C: the heads of <A35 run>/heads/heads.npz on a muted multidirectional hillshade of the lidar (a17_common.hillshade from
azimuths 225, 270, 315, 360 and 45 degrees with weights 1, 1.5, 2, 1.5, 1, altitude 60 degrees; stretched between its 0.5th and
99.5th percentiles onto greys 0.62 to 0.98); ground outside the domain white.
Figure D: the four surfaces of a35_compute.surfaces in the scorecard's 400 m window (a34e_one_surface.WINDOW), seen as in its
Figure 6 (elevation 32 degrees, azimuth -55 degrees, light from the northwest at 45 degrees), every panel in the same box so the
scale is the same and true; height above the panel's lowest point; one color scale (0 to the largest relief of the lidar and the
two split models). The AD surface has its least-squares plane removed first. Panel E: the four surfaces along one fixed line.
3D rendering is matplotlib's (PyVista is not installed); the color map is cividis (batlow is not installed).
Writes reports/v2/figures/a35/fig_pub_C_heads_map.png, fig_pub_C_heads_map_wide.png, fig_pub_S_heads_map_2x2.png,
fig_pub_D_landscapes.png and, in <A35 run>/pub/, the PDFs, grayscale previews and pub_map3d.json.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a35_pubstyle as ps  # noqa: E402
from a35_common import FIG_DIR, MARGIN_M, ORDER, SCALE_BAR_M, out_path  # noqa: E402
from a23_common import dump, json_ready, load_json, slurm_record  # noqa: E402

Z_CAP = 0.6                          # a34c_figs.Z_CAP: the tallest a 3D panel is drawn, as a fraction of the window's side
WINDOW = (580, 520, 400)             # a34e_one_surface.WINDOW: first row, first column on the 1 m domain lattice, side in m
VIEW = (32.0, -55.0)                 # elevation, azimuth of the scorecard's Figure 6
LINE = ((399.0, 0.0), (160.0, 399.0))   # the profile line in window (row, column): chosen on the lidar (two ridges, two valleys, each at least 20 m)
HS_AZ = ((225.0, 1.0), (270.0, 1.5), (315.0, 2.0), (360.0, 1.5), (45.0, 1.0))
HS_ALT = 60.0
GREY_LO, GREY_HI = 0.62, 0.98
NAME = {"LID": "Lidar", "AD": "AD", "LS71": "Linear split", "NL71": "Nonlinear split"}
HALO = [pe.withStroke(linewidth=1.4, foreground="w")]


def muted_hillshade(dom: dict[str, Any]) -> np.ndarray:
    from a24_common import hillshade
    acc = np.zeros(dom["shape"])
    for az, w in HS_AZ:
        acc += w * hillshade(dom["Z"], 1.0, azimuth=az, altitude=HS_ALT)
    hs = acc / sum(w for _a, w in HS_AZ)
    ok = np.isfinite(hs) & dom["domain"]
    lo, hi = np.percentile(hs[ok], [0.5, 99.5])
    g = GREY_LO + (GREY_HI - GREY_LO) * np.clip((hs - lo) / (hi - lo), 0.0, 1.0)
    g[~ok] = 1.0
    return g


def map_frame(dom: dict[str, Any]) -> dict[str, Any]:
    from a24_common import out_path as a24_out
    ny, nx = dom["shape"]
    rr, cc = np.nonzero(dom["poly"] & dom["domain"])
    m = int(MARGIN_M)
    r0, r1, c0, c1 = max(rr.min() - m, 0), min(rr.max() + 1 + m, ny), max(cc.min() - m, 0), min(cc.max() + 1 + m, nx)
    pxy = np.array(load_json(a24_out("georef", "georef.json"))["polygon_vertices_xy"])
    return {"r0": int(r0), "r1": int(r1), "c0": int(c0), "c1": int(c1), "h": int(r1 - r0), "w": int(c1 - c0), "pr": dom["y1"] - pxy[:, 1], "pc": pxy[:, 0] - dom["x0"], "nx": nx, "ny": ny}


def base_map(ax: Any, g: np.ndarray, fr: dict[str, Any], furniture: bool) -> None:
    r0, r1, c0, c1, h, w = fr["r0"], fr["r1"], fr["c0"], fr["c1"], fr["h"], fr["w"]
    ax.imshow(g[r0:r1, c0:c1], cmap="gray", vmin=0.0, vmax=1.0, extent=(c0, c1, r1, r0), interpolation="bilinear", zorder=0, rasterized=True)
    ax.plot(np.append(fr["pc"], fr["pc"][0]), np.append(fr["pr"], fr["pr"][0]), color="0.25", lw=0.6, ls=(0, (4, 2.5)), zorder=3)
    ax.set_xlim(c0, c1)
    ax.set_ylim(r1, r0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(False)
    if furniture:
        bx, by = c0 + 0.03 * w, r1 - 0.035 * h
        ax.plot([bx, bx + SCALE_BAR_M], [by, by], color="k", lw=1.2, solid_capstyle="butt", zorder=9)
        ax.text(bx + SCALE_BAR_M / 2, by - 0.012 * h, f"{SCALE_BAR_M:.0f} m", ha="center", va="bottom", fontsize=ps.PT_TICK, zorder=9, path_effects=HALO)
        ax.annotate("N", xy=(c1 - 0.04 * w, r1 - 0.115 * h), xytext=(c1 - 0.04 * w, r1 - 0.03 * h), ha="center", va="center", fontsize=ps.PT_LABEL, zorder=9, path_effects=HALO,
                    arrowprops={"arrowstyle": "-|>,head_width=0.18,head_length=0.35", "color": "k", "lw": 0.6, "shrinkA": 3.0, "shrinkB": 0.0})


def xy_of(cells: np.ndarray, nx: int) -> tuple[np.ndarray, np.ndarray]:
    return cells % nx + 0.5, cells // nx + 0.5


def figure_c(dom: dict[str, Any], g: np.ndarray, fr: dict[str, Any], Z: Any, hd: dict[str, Any], width: float, stem: str, pdf_dir: str) -> dict[str, Any]:
    from matplotlib.lines import Line2D
    key_h = 0.55 * ps.CM
    fig_h = width * fr["h"] / fr["w"] + key_h
    fig = plt.figure(figsize=(width, fig_h))
    ax = fig.add_axes((0.0, key_h / fig_h, 1.0, 1.0 - key_h / fig_h))
    base_map(ax, g, fr, True)
    nx = fr["nx"]
    x, y = xy_of(Z["AD_heads"], nx)
    ax.scatter(x, y, marker=ps.MARKER["AD"], s=7.0, color=ps.COLOR["AD"], edgecolors="none", zorder=5)
    x, y = xy_of(Z["NL71_heads"], nx)
    ax.scatter(x, y, marker=ps.MARKER["NL71"], s=8.0, color=ps.COLOR["NL71"], edgecolors="0.15", linewidths=0.35, zorder=6)
    x, y = xy_of(Z["mapped"], nx)
    ax.scatter(x, y, marker="o", s=9.0, color="k", edgecolors="w", linewidths=0.35, zorder=7)
    wr, wc, n = WINDOW
    ax.plot([wc, wc + n, wc + n, wc, wc], [wr, wr, wr + n, wr + n, wr], color="k", lw=0.6, zorder=8)
    ax.text(wc + 0.03 * n, wr + 0.03 * n, "D", ha="left", va="top", fontsize=ps.PT_AXIS, fontweight="bold", zorder=9, path_effects=HALO)
    S = hd["surfaces"]
    hs = [Line2D([], [], marker="o", ls="none", ms=3.0, mfc="k", mec="w", mew=0.35), Line2D([], [], marker=ps.MARKER["AD"], ls="none", ms=2.7, mfc=ps.COLOR["AD"], mec="none"),
          Line2D([], [], marker=ps.MARKER["NL71"], ls="none", ms=2.9, mfc=ps.COLOR["NL71"], mec="0.15", mew=0.35), Line2D([], [], color="0.25", lw=0.6, ls=(0, (4, 2.5)))]
    fig.legend(hs, [f"Mapped heads ({hd['n_mapped']})", f"AD heads ({S['AD']['n_heads']})", f"Nonlinear split heads ({S['NL71']['n_heads']})", "Study area"], loc="lower center", ncol=4, frameon=False,
               fontsize=ps.PT_LABEL, bbox_to_anchor=(0.5, 0.0), borderpad=0.2, handletextpad=0.4, columnspacing=1.2, handlelength=1.6)
    files = ps.save(fig, FIG_DIR, pdf_dir, stem)
    plt.close(fig)
    return {"files": files, "size_cm": [width / ps.CM, fig_h / ps.CM], "map_scale_1_to": fr["w"] / (width * 0.0254)}


def figure_s(dom: dict[str, Any], g: np.ndarray, fr: dict[str, Any], Z: Any, hd: dict[str, Any], pdf_dir: str) -> dict[str, Any]:
    from matplotlib.lines import Line2D
    from scipy.ndimage import binary_dilation
    nx, ny = fr["nx"], fr["ny"]
    gap = 0.25 * ps.CM
    key_h = 0.55 * ps.CM
    pw = (ps.W2 - gap) / 2
    ph = pw * fr["h"] / fr["w"]
    fig_h = 2 * ph + gap + key_h
    fig = plt.figure(figsize=(ps.W2, fig_h))
    col = {"LID": "0.30", "AD": ps.COLOR["AD"], "LS71": ps.COLOR["LS71"], "NL71": ps.COLOR["NL71"]}
    mx, my = xy_of(Z["mapped"], nx)
    r0, r1, c0, c1 = fr["r0"], fr["r1"], fr["c0"], fr["c1"]
    for i, k in enumerate(ORDER):
        ax = fig.add_axes(((i % 2) * (pw + gap) / ps.W2, (key_h + (1 - i // 2) * (ph + gap)) / fig_h, pw / ps.W2, ph / fig_h))
        base_map(ax, g, fr, i == 0)
        mask = np.unpackbits(Z[f"{k}_mask_bits"])[: ny * nx].reshape(ny, nx).astype(bool)[r0:r1, c0:c1]
        mask = binary_dilation(mask, iterations=1)                 # 3 m wide, so a 1 m path prints as a thin line
        rgba = np.zeros(mask.shape + (4,))
        rgba[mask] = matplotlib.colors.to_rgba(col[k])
        ax.imshow(rgba, extent=(c0, c1, r1, r0), interpolation="nearest", zorder=2, rasterized=True)
        x, y = xy_of(Z[f"{k}_heads"], nx)
        ax.scatter(x, y, marker=ps.MARKER[k], s=7.5, color=col[k], edgecolors="w", linewidths=0.25, zorder=5)
        ax.scatter(mx, my, marker="o", s=8.0, color="k", edgecolors="w", linewidths=0.35, zorder=7)
        s = hd["surfaces"][k]
        q = s["rates"]["50"]
        name = "Real landscape" if k == "LID" else f"{NAME[k]} model"
        ax.text(c0 + 0.015 * fr["w"], r0 + 0.015 * fr["h"], f"{'ABCD'[i]}", ha="left", va="top", fontsize=ps.PT_PANEL, fontweight="bold", zorder=9)
        ax.text(c0 + 0.065 * fr["w"], r0 + 0.02 * fr["h"], f"{name}: {s['n_heads']} heads;\n{q['mapped_hit']} of {hd['n_mapped']} mapped heads\nhave one within 50 m", ha="left", va="top", fontsize=ps.PT_LABEL, zorder=9,
                linespacing=1.1)
    hs = [Line2D([], [], marker="o", ls="none", ms=2.9, mfc="k", mec="w", mew=0.35)] + [Line2D([], [], marker=ps.MARKER[k], ls="-", lw=0.8, color=col[k], ms=2.8, mfc=col[k], mec="w", mew=0.25) for k in ORDER] + \
         [Line2D([], [], color="0.25", lw=0.6, ls=(0, (4, 2.5)))]
    fig.legend(hs, [f"Mapped heads ({hd['n_mapped']})", "Real landscape: heads and network", "AD", "Linear split", "Nonlinear split", "Study area"], loc="lower center", ncol=6, frameon=False, fontsize=ps.PT_LABEL,
               bbox_to_anchor=(0.5, 0.0), borderpad=0.2, handletextpad=0.4, columnspacing=1.3, handlelength=1.8)
    files = ps.save(fig, FIG_DIR, pdf_dir, "fig_pub_S_heads_map_2x2")
    plt.close(fig)
    return {"files": files, "size_cm": [ps.W2 / ps.CM, fig_h / ps.CM]}


def line_profile(Zw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from scipy.ndimage import map_coordinates
    (ra, ca), (rb, cb) = LINE
    length = float(np.hypot(rb - ra, cb - ca))
    t = np.linspace(0.0, 1.0, int(round(length)) + 1)
    return t * length, map_coordinates(Zw, [ra + (rb - ra) * t, ca + (cb - ca) * t], order=1)


def figure_d(dom: dict[str, Any], Zs: dict[str, np.ndarray], pdf_dir: str, mode: str = "terrain") -> dict[str, Any]:
    """mode "terrain" (paste a35-10, the paper version): each panel in the terrain colors of the scorecard figures on its own
    elevation range with its own color bar; AD as it is, its height compressed to Z_CAP of the window's side. mode "detrended"
    (paste a35-9, kept, not for the paper): cividis on one shared scale, AD with its best-fit plane removed."""
    from matplotlib.colors import LightSource, Normalize
    from scipy.signal import find_peaks
    wr, wc, n = WINDOW
    W = {k: Zs[k][wr:wr + n, wc:wc + n].astype(float) for k in ORDER}
    assert all(np.isfinite(v).all() for v in W.values())
    # the light: from the northwest on a north-up array (checked on a dome: its northwest quarter is the brighter one)
    ls = LightSource(315.0, 45.0)
    yy, xx = np.indices((101, 101))
    dome = 40.0 - 0.01 * ((yy - 50.0) ** 2 + (xx - 50.0) ** 2)
    hsd = ls.hillshade(dome, vert_exag=1.0, dx=1.0, dy=1.0)
    assert hsd[10:40, 10:40].mean() > hsd[60:90, 60:90].mean(), "the light is not from the northwest"
    relief = {k: float(W[k].max() - W[k].min()) for k in ORDER}
    # AD: least-squares plane over the window, x east, y north
    rr, cc = np.indices((n, n))
    x, y = cc + 0.5, n - (rr + 0.5)
    G = np.c_[x.ravel(), y.ravel(), np.ones(n * n)]
    co, *_ = np.linalg.lstsq(G, W["AD"].ravel(), rcond=None)
    resid = W["AD"] - (G @ co).reshape(n, n)
    plane = {"dz_dx_east": float(co[0]), "dz_dy_north": float(co[1]), "gradient_m_per_m": float(np.hypot(co[0], co[1])), "slope_deg": float(np.degrees(np.arctan(np.hypot(co[0], co[1])))),
             "downslope_azimuth_deg": float(np.degrees(np.arctan2(-co[0], -co[1])) % 360.0), "residual_relief_m": float(resid.max() - resid.min()), "residual_rms_m": float(resid.std())}
    cmax = max(relief[k] for k in ("LID", "LS71", "NL71"))
    terrain = mode == "terrain"
    if terrain:
        comp = {k: max(1.0, relief[k] / (Z_CAP * n)) for k in ORDER}          # the scorecard rule: relief above Z_CAP of the side is compressed to it
        H = {k: (W[k] - W[k].min()) / comp[k] for k in ORDER}
        zbox = 1.02 * Z_CAP * n
        cmap = plt.get_cmap("terrain")
        norms = {k: Normalize(float(W[k].min()), float(W[k].max())) for k in ORDER}
        tint = {k: W[k] for k in ORDER}
    else:
        comp = {k: 1.0 for k in ORDER}
        H = {k: (resid - resid.min() if k == "AD" else W[k] - W[k].min()) for k in ORDER}
        zbox = 1.02 * max(float(H[k].max()) for k in ORDER)
        cmap = plt.get_cmap("cividis")
        norms = {k: Normalize(0.0, cmax) for k in ORDER}
        tint = H
    shown = {k: float(H[k].max()) for k in ORDER}
    exceeds = bool(plane["residual_relief_m"] > 0.6 * n)
    norm = norms["LID"]

    fw, fh = ps.W2, 13.5 * ps.CM
    fig = plt.figure(figsize=(fw, fh))
    X, Y = np.meshgrid(np.arange(n) + 0.5, n - (np.arange(n) + 0.5))
    pw = 0.25
    top0, top_h = (0.505 if terrain else 0.535), 0.40
    d, zl = line_profile(W["LID"])
    for i, k in enumerate(ORDER):
        ax = fig.add_axes((i * pw, top0, 0.200 if terrain else pw, top_h), projection="3d", computed_zorder=False)
        rgb = ls.shade(tint[k], cmap=cmap, norm=norms[k], vert_exag=1.0 / comp[k], dx=1.0, dy=1.0, blend_mode="soft")
        sf = ax.plot_surface(X, Y, H[k], facecolors=rgb[:-1, :-1], rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
        sf.set_rasterized(True)
        sf.set_clip_on(False)
        ax.set_xlim(0, n)
        ax.set_ylim(0, n)
        ax.set_zlim(0.0, zbox)
        ax.set_box_aspect((1.0, 1.0, zbox / n), zoom=1.08 if terrain else 1.0)
        ax.view_init(elev=VIEW[0], azim=VIEW[1])
        ax.set_axis_off()
        if k == "LID":
            (ra, ca), (rb, cb) = LINE
            t = d / d[-1]
            lx, ly = ca + (cb - ca) * t + 0.5, n - (ra + (rb - ra) * t + 0.5)
            lz = zl - W["LID"].min() + 2.0
            ax.plot(lx, ly, lz, color="w", lw=1.6, zorder=10, clip_on=False)
            ax.plot(lx, ly, lz, color="k", lw=0.8, zorder=11, clip_on=False)
            ax.plot([300.0, 400.0], [-14.0, -14.0], [float(H[k][-1, 350])] * 2, color="k", lw=1.2, solid_capstyle="butt", zorder=12, clip_on=False)
            ax.text(350.0, -55.0, float(H[k][-1, 350]), "100 m", ha="center", va="top", fontsize=ps.PT_TICK, zorder=12)
        x0 = i * pw + 0.012
        fig.text(x0, 0.985, "ABCD"[i], fontsize=ps.PT_PANEL, fontweight="bold", ha="left", va="top")
        if terrain:
            lab = f"{NAME[k]}\nrelief {relief[k]:,.0f} m"
            cax = fig.add_axes((i * pw + 0.204, top0 + 0.135, 0.0055, 0.135))
            cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norms[k], cmap=cmap), cax=cax)
            cb.outline.set_linewidth(ps.LW_AXIS)
            lo, hi = norms[k].vmin, norms[k].vmax
            cb.set_ticks([lo, 0.5 * (lo + hi), hi])
            cb.ax.set_yticklabels([f"{v:,.0f}" for v in (lo, 0.5 * (lo + hi), hi)])
            cb.ax.tick_params(labelsize=ps.PT_TICK, width=ps.LW_AXIS, length=1.6, pad=1.2)
            cb.ax.set_title("m", fontsize=ps.PT_TICK, pad=2.0)
            if comp[k] > 1.0:
                fig.text(i * pw + 0.10, top0 + 0.022, f"height compressed {comp[k]:.1f}× to fit", ha="center", va="bottom", fontsize=ps.PT_LABEL)
        elif k == "AD":
            lab = f"AD: regional slope removed;\ntrue relief {relief[k]:,.0f} m\n({shown[k]:,.0f} m after removal)"
        else:
            lab = f"{NAME[k]}\nrelief {relief[k]:,.0f} m"
        fig.text(x0 + 0.022, 0.983, lab, fontsize=ps.PT_LABEL, ha="left", va="top", linespacing=1.15)
    if not terrain:
        cax = fig.add_axes((0.36, 0.475, 0.28, 0.011))
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
        cb.outline.set_linewidth(ps.LW_AXIS)
        cb.set_label("Height above the panel's lowest point (m)", fontsize=ps.PT_AXIS, labelpad=1.5)
        cb.ax.tick_params(labelsize=ps.PT_TICK, width=ps.LW_AXIS, length=2.0)

    # ---- panel E: the profile
    prof = {k: line_profile(W[k])[1] for k in ORDER}
    z0 = float(prof["LID"].min())
    P = {k: prof[k] - z0 for k in ORDER}
    b0, eh = 0.08, 0.30
    ax1 = fig.add_axes((0.10, b0, 0.26, eh))
    for k in ("AD", "LS71", "NL71", "LID"):
        ax1.plot(d, P[k], color=ps.COLOR[k], lw=ps.LW_DATA, zorder=6 if k == "LID" else 5)
    y_top = 1.04 * float(P["AD"].max())
    ax1.axhspan(0.0, 250.0, color="0.88", zorder=1, lw=0)
    ax1.set_xlim(0.0, d[-1])
    ax1.set_ylim(0.0, y_top)
    ax1.set_xlabel("Distance along the line (m)")
    ax1.set_ylabel("Elevation above the lowest\nlidar point on the line (m)")
    ax1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: f"{v:,.0f}"))
    ax1.text(0.5 * d[-1], float(np.interp(0.5 * d[-1], d, P["AD"])) - 0.035 * y_top, "AD", color=ps.COLOR["AD"], ha="left", va="top", fontsize=ps.PT_LABEL)
    ax1.text(0.5 * d[-1], 250.0 + 0.02 * y_top, "lidar and split models\n(lowest 250 m, at right)", color="0.2", ha="center", va="bottom", fontsize=ps.PT_LABEL, linespacing=1.1)
    fig.text(0.004, b0 + eh + 0.02, "E", fontsize=ps.PT_PANEL, fontweight="bold", ha="left", va="bottom")
    # the lowest 250 m at true scale: the axes box has the data's own proportions
    w2 = 0.45
    h2 = w2 * fw * (250.0 / d[-1]) / fh
    ax2 = fig.add_axes((0.50, b0, w2, h2))
    for k in ("LS71", "NL71", "LID"):
        ax2.plot(d, P[k], color=ps.COLOR[k], lw=ps.LW_DATA, zorder=6 if k == "LID" else 5)
    ax2.set_xlim(0.0, d[-1])
    ax2.set_ylim(0.0, 250.0)
    ax2.set_xlabel("Distance along the line (m)")
    ax2.set_ylabel("Elevation (m)")
    ax2.text(0.99, 0.97, "Lowest 250 m, true scale (no vertical exaggeration)", transform=ax2.transAxes, ha="right", va="top", fontsize=ps.PT_LABEL, color="0.2")
    info_lab = {}
    for k, name in (("LID", "Lidar"), ("LS71", "Linear split"), ("NL71", "Nonlinear split")):
        info_lab[k] = name
    files_pending = (fig, ax2, P, d, info_lab)

    pk, _ = find_peaks(zl, prominence=10.0)
    vl, _ = find_peaks(-zl, prominence=10.0)
    (ra, ca), (rb, cb) = LINE
    ends = [{"easting": float(dom["x0"] + wc + c_ + 0.5), "northing": float(dom["y1"] - (wr + r_ + 0.5)), "window_row": r_, "window_col": c_} for r_, c_ in ((ra, ca), (rb, cb))]
    rec = {"window": {"rows": [wr, wr + n - 1], "cols": [wc, wc + n - 1], "easting": [float(dom["x0"] + wc), float(dom["x0"] + wc + n)], "northing": [float(dom["y1"] - wr - n), float(dom["y1"] - wr)]},
           "mode": mode, "height_compression": comp, "color_bar_range_m": {k: [float(W[k].min()), float(W[k].max())] for k in ORDER}, "relief_m": relief, "relief_shown_m": shown, "color_scale_max_m": cmax, "box_height_m": zbox, "ad_plane": plane, "ad_residual_exceeds_0p6_of_window": exceeds, "view": {"elev": VIEW[0], "azim": VIEW[1]},
           "line": {"ends": ends, "length_m": float(d[-1]), "lidar_ridges_at_m": d[pk].tolist(), "lidar_valleys_at_m": d[vl].tolist(), "lowest_lidar_point_m": z0,
                    "range_above_lowest_lidar_m": {k: [float(P[k].min()), float(P[k].max())] for k in ORDER}, "relief_on_line_m": {k: float(P[k].max() - P[k].min()) for k in ORDER}},
           "main_profile_vertical_compression": float((y_top / (eh * fh)) / (d[-1] / (0.26 * fw)))}
    return {"rec": rec, "pending": files_pending}


def finish_d(pending: tuple, labels_xy: dict[str, tuple[float, float, str, str]], pdf_dir: str, stem: str = "fig_pub_D_landscapes") -> dict[str, str]:
    fig, ax2, _P, _d, names = pending
    for k, (x, y, ha, va) in labels_xy.items():
        ax2.text(x, y, names[k], color=ps.COLOR[k], ha=ha, va=va, fontsize=ps.PT_LABEL)
    files = ps.save(fig, FIG_DIR, pdf_dir, stem)
    plt.close(fig)
    return files


def main() -> None:
    from a24_common import load_box
    from a35_compute import surfaces
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("pub", "x")))
    print("ESTIMATE a35h_pub_map3d: four hillshades of the domain, three maps and one figure with four full-resolution 3D surfaces, each saved as PDF and 600 dpi PNG: about 8 min on 2 CPUs.", flush=True)
    font = ps.apply()
    pdf_dir = os.path.dirname(out_path("pub", "x"))
    dom = load_box()
    info: dict[str, Any] = {"font": font}
    if "--d-only" not in sys.argv:
        Z = np.load(out_path("heads", "heads.npz"))
        hd = load_json(out_path("heads", "heads.json"))
        g = muted_hillshade(dom)
        fr = map_frame(dom)
        info["map"] = {"extent_rows": [fr["r0"], fr["r1"]], "extent_cols": [fr["c0"], fr["c1"]], "h_m": fr["h"], "w_m": fr["w"]}
        info["C"] = figure_c(dom, g, fr, Z, hd, 11.4 * ps.CM, "fig_pub_C_heads_map", pdf_dir)
        info["C_wide"] = figure_c(dom, g, fr, Z, hd, ps.W2, "fig_pub_C_heads_map_wide", pdf_dir)
        info["S"] = figure_s(dom, g, fr, Z, hd, pdf_dir)
        print("maps", info["map"], info["C"]["size_cm"], info["C_wide"]["size_cm"], info["S"]["size_cm"], f"[{time.time() - t0:.0f} s]", flush=True)
    if "--map-only" not in sys.argv:
        Zs = surfaces(dom)
        old_d = figure_d(dom, Zs, pdf_dir, mode="detrended")
        info["D_detrended"] = {"files": finish_d(old_d["pending"], LABELS_E, pdf_dir, "fig_pub_D_landscapes_detrended")} | old_d["rec"]
        out = figure_d(dom, Zs, pdf_dir)
        # direct labels of the true-scale panel (positions set after looking at the render)
        info["D"] = {"files": finish_d(out["pending"], LABELS_E, pdf_dir)} | out["rec"]
        print("D", json_ready(out["rec"]), f"[{time.time() - t0:.0f} s]", flush=True)
    old = load_json(out_path("pub", "pub_map3d.json")) if os.path.exists(out_path("pub", "pub_map3d.json")) else {}
    dump(json_ready(old | info), out_path("pub", "pub_map3d.json"))


LABELS_E = {"LID": (100.0, 46.0, "center", "top"), "LS71": (108.0, 104.0, "center", "bottom"), "NL71": (100.0, 74.0, "center", "bottom")}

if __name__ == "__main__":
    main()
