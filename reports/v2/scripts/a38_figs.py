#!/usr/bin/env python3
"""Addendum 38, Part B figures (directive section 3 as amended by paste a38-4). Stored results only (a38_measure.py outputs and
the Part A surfaces); style a35_pubstyle.py; methods those of a35g_pub.py (Figure A) and a35h_pub_map3d.py mode "terrain"
(Figure D), with the site-specific choices below.

  --fig A --site S   slope against area: the lidar's cells as grey density (the a35b_figs smoothing, four levels), the lidar's
                     median and the models' medians from <A38 run>/partb/<site>/sa.json (2 m version); a bin is drawn only where
                     it holds at least 200 cells; the bin at 1 m2 is not drawn. At AP the D-sensitivity run is a dashed line.
  --fig D --site S   four 3D panels in one 400 m window (terrain colors, own range and color bar per panel, relief above 0.6 of
                     the window's side compressed, factor stated; light from the northwest) and one profile line (panel E).
                     The window and the line are chosen on the lidar by `choose_window` (rule in its docstring).
  --fig summary      three panels across the three sites: slope-area factor below 1e4 m2, hillslope gradient / lidar, crest
                     curvature / lidar, by model. Tennessee Valley's numbers are read from the stored Addendum 35 slope-area
                     table and the scorecard's shape rows (nothing recomputed).
Writes reports/v2/figures/a38/fig_pub_A_slope_area_<site>.png, fig_pub_D_landscapes_<site>.png, fig_pub_summary_sites.png and, in
<A38 run>/pub/, the PDFs, grayscale previews and figs_<name>.json (no PDF in the repository).
"""
from __future__ import annotations

import argparse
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
from a38_common import FIG_DIR, SITES, dump, json_ready, load_domain, load_json, out_path, slurm_record  # noqa: E402
from a38_parta import SUB  # noqa: E402

MIN_CELLS_PUB = 200
A_LEVELS = (3, 30, 300, 3000)
A_GREYS = ("0.95", "0.89", "0.82", "0.74")
CHANNEL_A = 1.0e4
Z_CAP = 0.6
CAP_RELIEF = 1.5
VIEW = (32.0, -55.0)
WIN = 400
WIN_STRIDE = 40
PROMS = (10.0, 5.0, 3.0)                  # ridge and valley prominence on the lidar along the line, tried in this order
COLOR = {"LID": "0.0", "AD": ps.COLOR["AD"], "LS": ps.COLOR["LS71"], "NL": ps.COLOR["NL71"], "NLD": ps.COLOR["NL71"]}
MARKER = {"LID": "D", "AD": "^", "LS": "o", "NL": "s", "NLD": "s"}
LABEL = {"LID": "Lidar median", "AD": "AD", "LS": "Linear split", "NL": "Nonlinear split", "NLD": "Nonlinear split,\n$\\mathit{D}$ from hilltop curvature"}
SITE_NAME = {"TTV": "Tennessee Valley", "AP": "Allegheny Plateau", "GM": "Gabilan Mesa"}


def pick(keys: Any, k: str) -> str | None:
    """The surface drawn for a model: its scored own-network pass, else its pass on the lidar's network."""
    return k if k in keys else (f"{k}0" if f"{k}0" in keys else None)


def kept_bins(bins: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [b for b in bins if b["bin"] > 0 and b["n"] >= MIN_CELLS_PUB]


def figure_a(site: str, pdf_dir: str) -> dict[str, Any]:
    from a35b_figs import SMOOTH_BINS
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.lines import Line2D
    from scipy.ndimage import gaussian_filter
    sa = load_json(out_path("partb", site, "sa.json"))
    H = np.load(out_path("partb", site, "hist.npz"))
    ver = sa["used"]
    per = sa["versions"][ver]["per_surface"]
    fig, ax = plt.subplots(figsize=(ps.W1, 7.4 * ps.CM))
    ea, es = H["edges_log10_area"], H["edges_log10_slope"]
    Hk = H[f"{ver}_LID"].astype(float)
    amax_bin = int(np.flatnonzero(Hk.sum(axis=1) > 0).max())
    empty = [i for i in range(amax_bin) if Hk[i].sum() == 0]
    for i in empty:
        lo = max(j for j in range(i) if j not in empty)
        hi = min(j for j in range(i + 1, amax_bin + 1) if j not in empty)
        t = (i - lo) / (hi - lo)
        Hk[i] = (1 - t) * Hk[lo] + t * Hk[hi]
    G = 10 ** gaussian_filter(np.log10(Hk + 1.0), SMOOTH_BINS, mode="nearest") - 1.0
    xa, xs = 10 ** (0.5 * (ea[:-1] + ea[1:])), 10 ** (0.5 * (es[:-1] + es[1:]))
    cmap = ListedColormap(list(A_GREYS[:-1]))
    cmap.set_over(A_GREYS[-1])
    ax.contourf(xa, xs, G.T, levels=A_LEVELS, cmap=cmap, norm=BoundaryNorm(A_LEVELS, cmap.N), extend="max", zorder=1)
    drawn: dict[str, str] = {}
    kept: dict[str, list[dict[str, Any]]] = {}
    for k in ("AD", "LS", "NL", "NLD", "LID"):
        key = pick(per, k)
        if key is None:
            continue
        drawn[k] = key
        kept[k] = kept_bins(per[key]["bins"])
        ax.plot([b["area_mid_m2"] for b in kept[k]], [b["median"] for b in kept[k]], color=COLOR[k], lw=ps.LW_DATA, ls=(0, (3, 1.5)) if k == "NLD" else "-", zorder=6 if k == "LID" else 5, solid_joinstyle="round")
    x_hi = max(10 ** ((b["bin"] + 1) * 0.1) for k in kept for b in kept[k])
    y_all = [b["median"] for k in kept for b in kept[k]]
    y_top = 1.25 * max(y_all)
    y_lo = min(1.0e-2, 0.8 * min(y_all))
    ps.log_axes(ax)
    ax.set_xlim(2.0, x_hi)
    ax.set_ylim(y_lo, y_top)
    ax.set_xlabel(r"Drainage area, $\mathit{A}$ (m$^{2}$)")
    ax.set_ylabel(r"Slope, $\mathit{S}$ (m m$^{-1}$)")
    order = [k for k in ("AD", "LS", "NL", "NLD", "LID") if k in kept]
    hs = [Line2D([], [], color=COLOR[k], lw=ps.LW_DATA, ls=(0, (3, 1.5)) if k == "NLD" else "-") for k in order]
    leg = ax.legend(hs, [LABEL[k] for k in order], loc="lower left", frameon=False, fontsize=ps.PT_LABEL, handlelength=1.8, labelspacing=0.3, borderpad=0.2, borderaxespad=0.4, handletextpad=0.5)
    leg.set_zorder(9)
    ax.plot([CHANNEL_A, CHANNEL_A, x_hi, x_hi], [y_top / 1.10, y_top, y_top, y_top / 1.10], color="0.25", lw=0.5, zorder=7, solid_capstyle="butt", clip_on=False)
    ax.text(x_hi, y_top * 1.06, "channels: $\\mathit{K}$ from lidar profiles", color="0.25", ha="right", va="bottom", fontsize=ps.PT_LABEL, zorder=9)
    fig.subplots_adjust(left=0.155, right=0.975, bottom=0.14, top=0.925)
    files = ps.save(fig, FIG_DIR, pdf_dir, f"fig_pub_A_slope_area_{site}")
    plt.close(fig)
    return {"files": files, "version": ver, "drawn": drawn, "limits": {"x": [2.0, x_hi], "y": [y_lo, y_top]}, "n_bins_drawn": {k: len(v) for k, v in kept.items()},
            "max_cells_per_bin_smoothed": float(G.max()), "lidar_check": sa["versions"][ver]["lidar_check"]}


def line_profile(Zw: np.ndarray, line: tuple[tuple[float, float], tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    from scipy.ndimage import map_coordinates
    (ra, ca), (rb, cb) = line
    length = float(np.hypot(rb - ra, cb - ca))
    t = np.linspace(0.0, 1.0, int(round(length)) + 1)
    return t * length, map_coordinates(Zw, [ra + (rb - ra) * t, ca + (cb - ca) * t], order=1)


def choose_window(dom: dict[str, Any]) -> dict[str, Any]:
    """The 400 m window and the profile line, chosen on the lidar alone. Candidate windows: every 40 m, wholly inside the
    domain. Candidate lines in a window: from each of the two west corners to points every 80 m on the east edge and on the far
    north or south edge, and the two mid-lines. A line counts if the lidar along it has at least two ridges and two valleys of
    the stated prominence (10 m; if no window has such a line, 5 m, then 3 m). Among the windows with a counting line: the
    largest share of study-area cells; ties by the lidar's relief along the line."""
    from scipy.signal import find_peaks
    n = WIN
    ok = dom["domain"]
    ny, nx = ok.shape
    I = np.zeros((ny + 1, nx + 1))
    I[1:, 1:] = np.cumsum(np.cumsum(ok, axis=0), axis=1)
    P = np.zeros((ny + 1, nx + 1))
    P[1:, 1:] = np.cumsum(np.cumsum(ok & dom["poly"], axis=0), axis=1)
    e = n - 1.0
    lines = [((e, 0.0), (r, e)) for r in (0.0, 80.0, 160.0, 240.0, 320.0)] + [((0.0, 0.0), (r, e)) for r in (80.0, 160.0, 240.0, 320.0, e)] + \
            [((e, 0.0), (0.0, c)) for c in (80.0, 160.0, 240.0, 320.0)] + [((0.0, 0.0), (e, c)) for c in (80.0, 160.0, 240.0, 320.0)] + [((200.0, 0.0), (200.0, e)), ((0.0, 200.0), (e, 200.0))]
    wins = []
    for r in range(0, ny - n + 1, WIN_STRIDE):
        for c in range(0, nx - n + 1, WIN_STRIDE):
            if I[r + n, c + n] - I[r, c + n] - I[r + n, c] + I[r, c] == n * n:
                wins.append((r, c, float(P[r + n, c + n] - P[r, c + n] - P[r + n, c] + P[r, c]) / (n * n)))
    assert wins, "no 400 m window lies wholly inside the domain"
    for prom in PROMS:
        best = None
        for r, c, share in wins:
            Zw = dom["Z"][r:r + n, c:c + n]
            for ln in lines:
                d, z = line_profile(Zw, ln)
                pk, _ = find_peaks(z, prominence=prom)
                vl, _ = find_peaks(-z, prominence=prom)
                if len(pk) >= 2 and len(vl) >= 2:
                    key = (round(share, 3), float(z.max() - z.min()))
                    if best is None or key > best[0]:
                        best = (key, r, c, ln, d[pk].tolist(), d[vl].tolist())
        if best is not None:
            return {"window": (best[1], best[2], n), "line": best[3], "prominence_m": prom, "study_area_share": best[0][0], "lidar_relief_on_line_m": best[0][1], "ridges_at_m": best[4], "valleys_at_m": best[5],
                    "n_windows_inside_domain": len(wins)}
    raise RuntimeError("no window has a line with two ridges and two valleys at 3 m prominence")


def figure_d(site: str, pdf_dir: str, t0: float) -> dict[str, Any]:
    from a38_measure import surfaces
    from matplotlib.colors import LightSource, Normalize
    from matplotlib.lines import Line2D
    from a38_parta import model_domain
    dom = model_domain(site)
    Zall, _info = surfaces(site, dom)
    ch = choose_window(dom)
    wr, wc, n = ch["window"]
    LINE = ch["line"]
    order = [k for k in ("LID", "AD", "LS", "NL") if pick(Zall, k)]
    src = {k: pick(Zall, k) for k in order}
    name = {"LID": "Lidar", "AD": "AD", "LS": "Linear split", "NL": "Nonlinear split"}
    W = {k: Zall[src[k]][wr:wr + n, wc:wc + n].astype(float) for k in order}
    assert all(np.isfinite(v).all() for v in W.values())
    # the view is TTV's; the window is turned by quarter turns so that the lidar's lowest quadrant is the one nearest the viewer
    # (the southeast corner of the drawn array), so the valleys open toward the reader and are not hidden behind the high ground
    LINE0 = [list(q) for q in LINE]
    h = n // 2
    quad = {0: W["LID"][h:, h:].mean(), 1: W["LID"][h:, :h].mean(), 2: W["LID"][:h, :h].mean(), 3: W["LID"][:h, h:].mean()}  # turns that bring SE, SW, NW, NE to the front
    kturn = int(min(quad, key=lambda q: quad[q]))
    W = {k: np.ascontiguousarray(np.rot90(v, kturn)) for k, v in W.items()}
    for _ in range(kturn):
        LINE = [[n - 1 - c_, r_] for r_, c_ in LINE]
    looking = {0: "northwest", 1: "northeast", 2: "southeast", 3: "southwest"}[kturn]
    ls = LightSource(315.0, 45.0)
    yy, xx = np.indices((101, 101))
    hsd = ls.hillshade(40.0 - 0.01 * ((yy - 50.0) ** 2 + (xx - 50.0) ** 2), vert_exag=1.0, dx=1.0, dy=1.0)
    assert hsd[10:40, 10:40].mean() > hsd[60:90, 60:90].mean(), "the light is not from the northwest"
    relief = {k: float(W[k].max() - W[k].min()) for k in order}
    # the tallest a panel is drawn: Z_CAP of the window's side as at TTV, or, where the land is lower, CAP_RELIEF times the
    # largest relief among the lidar and the split models (so the low-relief panels are not lost in a tall empty box)
    cap = min(Z_CAP * n, CAP_RELIEF * max(relief[k] for k in order if k != "AD"))
    comp = {k: max(1.0, relief[k] / cap) for k in order}
    Hh = {k: (W[k] - W[k].min()) / comp[k] for k in order}
    zbox = 1.02 * cap
    cmap = plt.get_cmap("terrain")
    norms = {k: Normalize(float(W[k].min()), float(W[k].max())) for k in order}
    fw, fh = ps.W2, 9.0 * ps.CM
    fig = plt.figure(figsize=(fw, fh))
    X, Y = np.meshgrid(np.arange(n) + 0.5, n - (np.arange(n) + 0.5))
    pw, top0, top_h = 0.25, 0.50, 0.40
    d, zl = line_profile(W["LID"], LINE)
    for i, k in enumerate(order):
        ax = fig.add_axes((i * pw, top0, 0.200, top_h), projection="3d", computed_zorder=False)
        rgb = ls.shade(W[k], cmap=cmap, norm=norms[k], vert_exag=1.0 / comp[k], dx=1.0, dy=1.0, blend_mode="soft")
        sf = ax.plot_surface(X, Y, Hh[k], facecolors=rgb[:-1, :-1], rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
        sf.set_rasterized(True)
        sf.set_clip_on(False)
        ax.set_xlim(0, n)
        ax.set_ylim(0, n)
        ax.set_zlim(0.0, zbox)
        ax.set_box_aspect((1.0, 1.0, zbox / n), zoom=1.08)
        ax.view_init(elev=VIEW[0], azim=VIEW[1])
        ax.set_axis_off()
        if k == "LID":
            (ra, ca), (rb, cb) = LINE
            t = d / d[-1]
            lx, ly = ca + (cb - ca) * t + 0.5, n - (ra + (rb - ra) * t + 0.5)
            lz = zl - W["LID"].min() + 2.0
            ax.plot(lx, ly, lz, color="w", lw=1.6, zorder=10, clip_on=False)
            ax.plot(lx, ly, lz, color="k", lw=0.8, zorder=11, clip_on=False)
            ax.plot([300.0, 400.0], [-14.0, -14.0], [float(Hh[k][-1, 350])] * 2, color="k", lw=1.2, solid_capstyle="butt", zorder=12, clip_on=False)
            ax.text(350.0, -55.0, float(Hh[k][-1, 350]), "100 m", ha="center", va="top", fontsize=ps.PT_TICK, zorder=12)
        x0 = i * pw + 0.012
        fig.text(x0, 0.985, "ABCD"[i], fontsize=ps.PT_PANEL, fontweight="bold", ha="left", va="top")
        cax = fig.add_axes((i * pw + 0.204, top0 + 0.10, 0.0055, 0.20))
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norms[k], cmap=cmap), cax=cax)
        cb.outline.set_linewidth(ps.LW_AXIS)
        lo, hi = norms[k].vmin, norms[k].vmax
        cb.set_ticks([lo, 0.5 * (lo + hi), hi])
        cb.ax.set_yticklabels([f"{v:,.0f}" for v in (lo, 0.5 * (lo + hi), hi)])
        cb.ax.tick_params(labelsize=ps.PT_TICK, width=ps.LW_AXIS, length=1.6, pad=1.2)
        cb.ax.set_title("m", fontsize=ps.PT_TICK, pad=2.0)
        if comp[k] > 1.0:
            fig.text(i * pw + 0.10, top0 - 0.005, f"height compressed {comp[k]:.1f}× to fit", ha="center", va="bottom", fontsize=ps.PT_LABEL)
        fig.text(x0 + 0.022, 0.983, f"{name[k]}\nrelief {relief[k]:,.0f} m", fontsize=ps.PT_LABEL, ha="left", va="top", linespacing=1.15)
    # ---- panel E: the profile; left every surface, right the band of the lidar and the split models at true scale
    prof = {k: line_profile(W[k], LINE)[1] for k in order}
    z0 = float(prof["LID"].min())
    P = {k: prof[k] - z0 for k in order}
    close = [k for k in order if k != "AD"]
    lo_b = 10.0 * np.floor(min(float(P[k].min()) for k in close) / 10.0)
    hi_b = 10.0 * np.ceil(1.05 * max(float(P[k].max()) for k in close) / 10.0)
    b0, eh = 0.125, 0.25
    ax1 = fig.add_axes((0.10, b0, 0.26, eh))
    for k in [q for q in ("AD", "LS", "NL", "LID") if q in order]:
        ax1.plot(d, P[k], color=COLOR[k], lw=ps.LW_DATA, zorder=6 if k == "LID" else 5)
    y_hi = 1.04 * max(float(P[k].max()) for k in order)
    y_lo = min(lo_b, 1.04 * min(float(P[k].min()) for k in order))
    ax1.axhspan(lo_b, hi_b, color="0.88", zorder=1, lw=0)
    ax1.set_xlim(0.0, d[-1])
    ax1.set_ylim(y_lo, y_hi)
    ax1.set_xlabel("Distance along the line (m)")
    ax1.set_ylabel("Elevation above the lowest\nlidar point on the line (m)")
    ax1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: f"{v:,.0f}"))
    ax1.legend([Line2D([], [], color=COLOR[k], lw=ps.LW_DATA) for k in order], [name[k] for k in order], loc="upper left", bbox_to_anchor=(0.0, 1.30), ncol=4, frameon=False, fontsize=ps.PT_LABEL, handlelength=1.6,
               labelspacing=0.25, columnspacing=1.0, borderpad=0.0, handletextpad=0.5)
    fig.text(0.004, b0 + eh + 0.02, "E", fontsize=ps.PT_PANEL, fontweight="bold", ha="left", va="bottom")
    w2 = 0.45
    h2 = w2 * fw * ((hi_b - lo_b) / d[-1]) / fh
    ax2 = fig.add_axes((0.50, b0, w2, h2))
    for k in [q for q in ("LS", "NL", "LID") if q in order]:
        ax2.plot(d, P[k], color=COLOR[k], lw=ps.LW_DATA, zorder=6 if k == "LID" else 5)
    ax2.set_xlim(0.0, d[-1])
    ax2.set_ylim(lo_b, hi_b)
    ax2.set_xlabel("Distance along the line (m)")
    ax2.set_ylabel("Elevation (m)")
    ax2.set_title(f"Grey band at left ({lo_b:,.0f} to {hi_b:,.0f} m), true scale (no vertical exaggeration)", fontsize=ps.PT_LABEL, color="0.2", pad=3.0)
    files = ps.save(fig, FIG_DIR, pdf_dir, f"fig_pub_D_landscapes_{site}")
    plt.close(fig)
    (ra, ca), (rb, cb_) = LINE0
    ends = [{"easting": float(dom["x0"] + wc + c_ + 0.5), "northing": float(dom["y1"] - (wr + r_ + 0.5)), "window_row": r_, "window_col": c_} for r_, c_ in ((ra, ca), (rb, cb_))]
    print("D", site, f"[{time.time() - t0:.0f} s]", flush=True)
    return {"files": files, "choice": ch, "surfaces_drawn": src, "window": {"rows": [wr, wr + n - 1], "cols": [wc, wc + n - 1], "easting": [float(dom["x0"] + wc), float(dom["x0"] + wc + n)],
                                                                            "northing": [float(dom["y1"] - wr - n), float(dom["y1"] - wr)]},
            "height_compression": comp, "relief_m": relief, "color_bar_range_m": {k: [float(W[k].min()), float(W[k].max())] for k in order}, "box_height_m": zbox, "cap_m": cap, "view": {"elev": VIEW[0], "azim": VIEW[1], "quarter_turns": kturn, "looking_toward": looking, "quadrant_mean_lidar_m": {str(q): float(v) for q, v in quad.items()}},
            "line": {"ends": ends, "length_m": float(d[-1]), "lowest_lidar_point_m": z0, "range_above_lowest_lidar_m": {k: [float(P[k].min()), float(P[k].max())] for k in order},
                     "relief_on_line_m": {k: float(P[k].max() - P[k].min()) for k in order}}, "true_scale_band_m": [lo_b, hi_b],
            "main_profile_vertical_compression": float(((y_hi - y_lo) / (eh * fh)) / (d[-1] / (0.26 * fw)))}


def ttv_numbers() -> dict[str, Any]:
    """Tennessee Valley as stored: the Addendum 35 slope-area table (2 m version) and the scorecard's shape rows."""
    import a35_common  # noqa: F401  (sets the earlier run-id defaults)
    from a23_common import RESULTS_ROOT
    from a34d_loops import out_path as du71
    from a35_common import out_path as a35_out
    sa = load_json(a35_out("sa", "sa.json"))
    tab = sa["versions"][sa["used"]]["table"]
    S = load_json(du71("score", "table.json"))
    X = load_json(os.path.join(RESULTS_ROOT, os.environ["A34C_RUN"], "extras.json"))["AD_scaled"]
    lid = S["lidar"]
    out: dict[str, Any] = {}
    for k, kk in (("AD", "AD"), ("LS", "LS71"), ("NL", "NL71")):
        sh = X if k == "AD" else S["rows"][kk]["shape"]
        few = bool(sh["n_crest"] < 50)
        out[k] = {"sa_below": float(10 ** tab[kk]["below"]["median_abs_dlog10"]), "gradient_ratio": float(sh["gradient"] / lid["gradient"]),
                  "crest_ratio": None if few else float(sh["crest_curvature"] / lid["crest_curvature"]), "n_crest": int(sh["n_crest"])}
    return out


def site_numbers(site: str) -> dict[str, Any]:
    M = load_json(out_path("partb", site, "measures.json"))["rows"]
    sa = load_json(out_path("partb", site, "sa.json"))
    tab = sa["versions"][sa["used"]]["table"]
    out: dict[str, Any] = {}
    for k in ("AD", "LS", "NL", "NLD"):
        key = pick(M, k)
        if key is None:
            continue
        r = M[key]
        out[k] = {"surface": key, "sa_below": tab[key]["below"]["factor"], "gradient_ratio": r["gradient_ratio"], "crest_ratio": r["crest_ratio"], "n_crest": r["n_crest"]}
    return out


def figure_summary(pdf_dir: str) -> dict[str, Any]:
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter
    N = {"TTV": ttv_numbers(), "AP": site_numbers("AP"), "GM": site_numbers("GM")}
    sites = ("TTV", "AP", "GM")
    panels = (("sa_below", "Slope–area factor from the lidar,\n$\\mathit{A}$ < 10$^{4}$ m$^{2}$"), ("gradient_ratio", "Hillslope gradient ÷ lidar"), ("crest_ratio", "Crest curvature ÷ lidar"))
    off = {"NL": -0.24, "NLD": -0.08, "LS": 0.08, "AD": 0.24}
    fig, axes = plt.subplots(1, 3, figsize=(ps.W2, 6.6 * ps.CM))
    for ax, (q, lab) in zip(axes, panels):
        vals = [N[s][k][q] for s in sites for k in N[s] if N[s][k][q]]
        top = 1.6 * max(vals)
        ax.axhline(1.0, color="0.4", lw=0.5, zorder=1)
        for i, s in enumerate(sites):
            for k in ("NL", "NLD", "LS", "AD"):
                if k not in N[s]:
                    continue
                v = N[s][k][q]
                if v:
                    ax.plot([i + off[k]], [v], ls="none", marker=MARKER[k], ms=5.0, mfc="w" if k == "NLD" else COLOR[k], mec=COLOR[k] if k == "NLD" else "w", mew=0.9 if k == "NLD" else 0.5, zorder=5)
                    ax.text(i + off[k], v * 1.13, f"{v:,.0f}" if v >= 100 else (f"{v:.1f}" if v >= 10 else f"{v:.2f}"), ha="center", va="bottom", fontsize=ps.PT_TICK - 1.0, color=COLOR[k], rotation=90)
                else:
                    ax.text(i + off[k], 1.0, "too few crests", ha="center", va="bottom", fontsize=ps.PT_TICK - 1.0, color=COLOR[k], rotation=90)
        ax.set_yscale("log")
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(min(0.5, 0.7 * min(vals)), top * 2.2)
        ax.set_xticks(range(3))
        ax.set_xticklabels([SITE_NAME[s].replace(" ", "\n") for s in sites])
        ax.tick_params(axis="x", length=0)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
        ax.set_ylabel(lab)
    hs = [Line2D([], [], ls="none", marker=MARKER[k], ms=4.5, mfc="w" if k == "NLD" else COLOR[k], mec=COLOR[k] if k == "NLD" else "w", mew=0.9 if k == "NLD" else 0.5) for k in ("NL", "NLD", "LS", "AD")]
    fig.legend(hs, ["Nonlinear split", "Nonlinear split, $\\mathit{D}$ from hilltop curvature (Allegheny Plateau only)", "Linear split", "AD"], loc="lower center", ncol=4, frameon=False, fontsize=ps.PT_LABEL,
               bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=1.4)
    fig.suptitle("Is the result the same at all three sites?", fontsize=ps.PT_PANEL, y=0.985)
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.235, top=0.90, wspace=0.42)
    for ax, letter in zip(axes, "ABC"):
        ps.panel_letter(ax, letter, dx=-0.26, dy=1.01)
    files = ps.save(fig, FIG_DIR, pdf_dir, "fig_pub_summary_sites")
    plt.close(fig)
    return {"files": files, "numbers": N}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fig", required=True, choices=["A", "D", "summary"])
    p.add_argument("--site", choices=list(SITES))
    a = p.parse_args()
    t0 = time.time()
    pdf_dir = os.path.dirname(out_path("pub", "x"))
    slurm_record(pdf_dir)
    font = ps.apply()
    if a.fig == "A":
        rec = figure_a(a.site, pdf_dir)
        name = f"figs_A_{a.site}.json"
    elif a.fig == "D":
        rec = figure_d(a.site, pdf_dir, t0)
        name = f"figs_D_{a.site}.json"
    else:
        rec = figure_summary(pdf_dir)
        name = "figs_summary.json"
    dump(json_ready({"font": font} | rec), out_path("pub", name))
    print(name, json_ready(rec), f"[{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
