#!/usr/bin/env python3
"""Addendum 43, added at Steve's request (2026-12-29): the mixed model with nonlinear creep drawn as a landscape next to the
other models. Stored surfaces only; no solve.

One figure per site: five 3D panels of one 400 m window (real landscape; mixed model, linear creep; mixed model, nonlinear
creep; partitioned, linear creep; partitioned, nonlinear creep) and one profile line (panel F) without the mixed model with linear
creep, which is off the scale of the others. No title (paper version). The window, the line, the view, the light (from the
northwest), the terrain colors and the height compression are those of the earlier landscape figures: at Tennessee Valley
a35h_pub_map3d.py's WINDOW and LINE; at Allegheny Plateau and Gabilan Mesa a38_figs.choose_window with its quarter turn.

Surfaces:
  mixed model, nonlinear creep   at the site's S_c. TTV: the 1 m grid, <A42 run>/solve/NLAD_dx1_last.npz (since 2026-12-30;
                                 before that the 2 m grid). AP, GM: the 2 m grid, <run>/solve/<site>/NL_dx2_last.npz,
                                 brought to the 1 m lattice by bilinear interpolation
  all others                     the stored 1 m surfaces (TTV: <A36 run>/fit/dx1_plain.npy, <A34C run>/du71/LS71_it20.npy and
                                 NL71_it5.npy; AP, GM: a38_measure.surfaces)
Writes reports/v2/figures/a43/landscapes_<site>.png and, in <run>/pub/, the PDF and grayscale preview; <run>/post/landscapes.json.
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
from a43_common import S_C_TTV, SITES, c36, dump, json_ready, load_grid, out_path, rpath, site_values  # noqa: E402

FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures", "a43")
SITE_NAME = {"TTV": "Tennessee Valley", "AP": "Allegheny Plateau", "GM": "Gabilan Mesa"}
ORDER = ("LID", "ML", "MN", "LS", "NL")
NAME = {"LID": "Real landscape", "ML": "Mixed, linear creep", "MN": "Mixed, nonlinear\ncreep", "LS": "Partitioned,\nlinear creep", "NL": "Partitioned,\nnonlinear creep"}
COLOR = {"LID": "0.0", "ML": ps.COLOR["AD"], "MN": "#E69F00", "LS": ps.COLOR["LS71"], "NL": ps.COLOR["NL71"]}
NL_DX = {"TTV": 1, "AP": 2, "GM": 2}        # the grid of the mixed model with nonlinear creep: Tennessee Valley on its 1 m grid since 2026-12-30


def name(site: str, k: str) -> str:
    """The panel name; a grid other than 1 m is named."""
    return NAME[k] + (f" ({NL_DX[site]} m grid)" if k == "MN" and NL_DX[site] != 1 else "")


def site_surfaces(site: str) -> tuple[dict[str, np.ndarray], dict[str, Any], tuple[int, int, int], Any, int]:
    """The five 1 m surfaces, the 1 m domain, the window, the profile line (window row, column) and the quarter turns."""
    from a26_measures import resample_to_1m
    v = site_values(site)
    if site == "TTV":
        from a24_common import load_box
        from a35h_pub_map3d import LINE, WINDOW
        dom = load_box()
        Z = {"LID": dom["Z"], "ML": np.load(rpath("A36_RUN", "fit", "dx1_plain.npy")).astype(float),
             "LS": np.load(rpath("A34C_RUN", "du71", "LS71_it20.npy")).astype(float), "NL": np.load(rpath("A34C_RUN", "du71", "NL71_it5.npy")).astype(float)}
        G = c36.load_grid(NL_DX[site])
        L = np.load(rpath("A42_RUN", "solve", f"NLAD_dx{NL_DX[site]}_last.npz"))
        assert abs(float(L["S_c"]) - S_C_TTV) < 1e-12
        win, line, kturn = tuple(WINDOW), [list(q) for q in LINE], 0
    else:
        from a38_figs import choose_window, pick
        from a38_measure import surfaces
        from a38_parta import model_domain
        dom = model_domain(site)
        Zall, _info = surfaces(site, dom)
        Z = {"LID": Zall["LID"], "ML": Zall["AD"], "LS": Zall[pick(Zall, "LS")], "NL": Zall[pick(Zall, "NL")]}
        G = load_grid(site, NL_DX[site])
        L = np.load(out_path("solve", site, f"NL_dx{NL_DX[site]}_last.npz"))
        assert abs(float(L["S_c"]) - v["S_c"]) < 1e-12
        ch = choose_window(dom)
        win, line = tuple(ch["window"]), [list(q) for q in ch["line"]]
        wr, wc, n = win
        Wl = dom["Z"][wr:wr + n, wc:wc + n]
        h = n // 2
        quad = {0: Wl[h:, h:].mean(), 1: Wl[h:, :h].mean(), 2: Wl[:h, :h].mean(), 3: Wl[:h, h:].mean()}
        kturn = int(min(quad, key=lambda q: quad[q]))
    Zg = np.where(G["valid"], L["Z"].astype(float), np.nan)
    if NL_DX[site] == 1:                                         # already on the 1 m lattice of the domain
        assert Zg.shape == tuple(dom["shape"]) and float(G["x0"]) == float(dom["x0"]) and float(G["y1"]) == float(dom["y1"])
        Z["MN"] = Zg
    else:
        Z["MN"] = resample_to_1m(Zg, G, dom)
    for k, val in Z.items():
        assert val.shape == tuple(dom["shape"]), (site, k, val.shape, dom["shape"])
    return Z, dom, win, line, kturn


def figure(site: str, pdf_dir: str) -> dict[str, Any]:
    from a38_figs import CAP_RELIEF, VIEW, Z_CAP, line_profile
    from matplotlib.colors import LightSource, Normalize
    Z, _dom, (wr, wc, n), LINE, kturn = site_surfaces(site)
    W = {k: Z[k][wr:wr + n, wc:wc + n].astype(float) for k in ORDER}
    n_nan = {k: int((~np.isfinite(v)).sum()) for k, v in W.items()}
    assert all(q == 0 for q in n_nan.values()), (site, n_nan)
    W = {k: np.ascontiguousarray(np.rot90(v, kturn)) for k, v in W.items()}
    for _ in range(kturn):
        LINE = [[n - 1 - c_, r_] for r_, c_ in LINE]
    ls = LightSource(315.0, 45.0)
    yy, xx = np.indices((101, 101))
    hsd = ls.hillshade(40.0 - 0.01 * ((yy - 50.0) ** 2 + (xx - 50.0) ** 2), vert_exag=1.0, dx=1.0, dy=1.0)
    assert hsd[10:40, 10:40].mean() > hsd[60:90, 60:90].mean(), "the light is not from the northwest"
    relief = {k: float(W[k].max() - W[k].min()) for k in ORDER}
    cap = min(Z_CAP * n, CAP_RELIEF * max(relief[k] for k in ("LID", "LS", "NL")))
    comp = {k: max(1.0, relief[k] / cap) for k in ORDER}
    Hh = {k: (W[k] - W[k].min()) / comp[k] for k in ORDER}
    zbox = 1.02 * cap
    cmap = plt.get_cmap("terrain")
    norms = {k: Normalize(float(W[k].min()), float(W[k].max())) for k in ORDER}
    fig = plt.figure(figsize=(ps.W2, 9.6 * ps.CM))
    X, Y = np.meshgrid(np.arange(n) + 0.5, n - (np.arange(n) + 0.5))
    pw, top0, top_h = 0.2, 0.49, 0.38
    d, zl = line_profile(W["LID"], LINE)
    for i, k in enumerate(ORDER):
        ax = fig.add_axes((i * pw - 0.005, top0, 0.172, top_h), projection="3d", computed_zorder=False)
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
        ax.patch.set_alpha(0.0)
        if k == "LID":
            (ra, ca), (rb, cb) = LINE
            t = d / d[-1]
            lx, ly = ca + (cb - ca) * t + 0.5, n - (ra + (rb - ra) * t + 0.5)
            lz = zl - W["LID"].min() + 2.0
            ax.plot(lx, ly, lz, color="w", lw=1.6, zorder=10, clip_on=False)
            ax.plot(lx, ly, lz, color="k", lw=0.8, zorder=11, clip_on=False)
            ax.plot([300.0, 400.0], [-14.0, -14.0], [float(Hh[k][-1, 350])] * 2, color="k", lw=1.2, solid_capstyle="butt", zorder=12, clip_on=False)
            ax.text(350.0, -55.0, float(Hh[k][-1, 350]), "100 m", ha="center", va="top", fontsize=ps.PT_TICK, zorder=12)
        x0 = i * pw + 0.008
        fig.text(x0, 0.985, "ABCDE"[i], fontsize=ps.PT_PANEL, fontweight="bold", ha="left", va="top")
        fig.text(x0 + 0.020, 0.983, f"{name(site, k)}\nrelief {relief[k]:,.0f} m", fontsize=ps.PT_LABEL, ha="left", va="top", linespacing=1.15)
        cax = fig.add_axes((i * pw + 0.168, top0 + 0.08, 0.0050, 0.19))
        cax.set_zorder(5)
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norms[k], cmap=cmap), cax=cax)
        cb.outline.set_linewidth(ps.LW_AXIS)
        lo, hi = norms[k].vmin, norms[k].vmax
        cb.set_ticks([lo, 0.5 * (lo + hi), hi])
        cb.ax.set_yticklabels([f"{q:,.0f}" for q in (lo, 0.5 * (lo + hi), hi)])
        cb.ax.tick_params(labelsize=ps.PT_TICK - 1, width=ps.LW_AXIS, length=1.4, pad=1.0)
        cb.ax.set_title("m", fontsize=ps.PT_TICK - 1, pad=2.0)
        if comp[k] > 1.0:
            fig.text(i * pw + 0.085, top0 - 0.012, f"height compressed {comp[k]:.1f}×" if comp[k] >= 2.0 else f"height compressed {comp[k]:.2f}×", ha="center", va="bottom", fontsize=ps.PT_LABEL)
    # ---- panel F: the profile line, without the mixed model with linear creep (it is off the scale of the others)
    prof = {k: line_profile(W[k], LINE)[1] for k in ORDER}
    z0 = float(prof["LID"].min())
    P = {k: prof[k] - z0 for k in ORDER}
    ax = fig.add_axes((0.16, 0.115, 0.70, 0.215))
    for k in ("MN", "LS", "NL", "LID"):
        ax.plot(d, P[k], color=COLOR[k], lw=ps.LW_DATA, zorder=6 if k == "LID" else 5, label=name(site, k).replace("\n", " "))
    ax.set_xlim(0.0, d[-1])
    ax.set_xlabel("Distance along the line (m)")
    ax.set_ylabel("Elevation above the lowest\nlidar point on the line (m)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda q, _p: f"{q:,.0f}"))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=False, fontsize=ps.PT_LABEL, handlelength=1.4, columnspacing=1.2, borderaxespad=0.0)
    fig.text(0.075, 0.345, "F", fontsize=ps.PT_PANEL, fontweight="bold", ha="left", va="bottom")
    gy, gx = zip(*(np.gradient(W[k], 1.0) for k in ORDER), strict=True)
    grad = {k: float(np.median(np.hypot(gy[i_], gx[i_]))) for i_, k in enumerate(ORDER)}
    files = ps.save(fig, FIG_DIR, pdf_dir, f"landscapes_{site}")
    plt.close(fig)
    return {"files": files, "window": [wr, wc, n], "quarter_turns": kturn, "line": LINE, "relief_m": relief, "median_gradient": grad, "grid_m": {k: (NL_DX[site] if k == "MN" else 1) for k in ORDER}, "height_compression": comp,
            "range_above_lowest_lidar_m": {k: [float(P[k].min()), float(P[k].max())] for k in ORDER}}


def main() -> None:
    t0 = time.time()
    ps.apply()
    os.makedirs(FIG_DIR, exist_ok=True)
    pdf_dir = os.path.dirname(out_path("pub", "x"))
    sites = tuple(a for a in sys.argv[1:] if a in SITES) or SITES          # e.g. "TTV" redraws that site only and keeps the others' records
    old = out_path("post", "landscapes.json")
    rec: dict[str, Any] = {}
    if sites != SITES and os.path.exists(old):
        import json
        with open(old) as fh:
            rec = json.load(fh)
    for site in sites:
        rec[site] = figure(site, pdf_dir)
        print(f"{site}: window {rec[site]['window']}, turns {rec[site]['quarter_turns']}; relief in the window (m) " + ", ".join(f"{k} {val:,.0f}" for k, val in rec[site]["relief_m"].items()) +
              f"; compression {rec[site]['height_compression']}; {rec[site]['files']['png']} [{time.time() - t0:.0f} s]", flush=True)
    print("| Site (window) | Panel | Grid (m) | Relief in the window (m) | Median gradient in the window | Height compressed |\n|---|---|---|---|---|---|")
    for site in sites:
        r = rec[site]
        for k in ORDER:
            print(f"| {SITE_NAME[site]} ({r['window'][2]} m x {r['window'][2]} m) | {name(site, k).replace(chr(10), ' ')} | {r['grid_m'][k]} | {r['relief_m'][k]:,.0f} | {r['median_gradient'][k]:.3f} | "
                  f"{'no' if r['height_compression'][k] == 1.0 else format(r['height_compression'][k], '.2f') + ' x'} |")
    dump(json_ready(rec), out_path("post", "landscapes.json"))
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
