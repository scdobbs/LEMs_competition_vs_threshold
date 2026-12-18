#!/usr/bin/env python3
"""Addendum 39 figures. Stored results only.

  --fig A --site S    (supplement, not a paper figure) "Does a higher S_c bring the nonlinear split model onto the lidar?" The
                      Addendum 38 Figure A style (a38_figs.figure_a): the lidar's cells as grey density and the lidar's median,
                      the linear split model and the nonlinear split model at the Addendum 38 S_c (solid green), all from
                      <A38 run>/partb/<site>/; the nonlinear split model at the second S_c (dashed green) from
                      <A39 run>/partb/<site>/sa.json. Own-network surfaces. No AD curve, so the axis shows the split models' range.
  --fig dip           one figure, three panels (Allegheny Plateau, Gabilan Mesa, Tennessee Valley): the binned median slopes
                      between 100 and 3,000 m2 of the lidar and the split models, from the stored tables, with the 200 to
                      1,000 m2 bins marked.
  --fig map --site S  (directive section 2, item 2) the cells of the 200 to 1,000 m2 bins whose slope is below half the lidar's
                      median for the bin, on the hillshade of the stored nonlinear split surface (light from the northwest), with
                      that surface's scored network. Left: the study area. Right: a 300 m window around the densest cluster.
  --fig D             (directive section 3) the Addendum 38 Figure D for AP redrawn by a38_figs.figure_d, unchanged, with the
                      grey band of the left profile panel made visible. The band was drawn in the original, but it spans
                      0 to 70 m on an axis that runs to about 6,100 m, so it was thinner than the curves over it. Here the band
                      is drawn at least MIN_BAND_SHARE of the panel's height (said in the report). The Addendum 38 file is not
                      overwritten: the redrawn figure goes to reports/v2/figures/a39/ under the same name.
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
import a38_figs  # noqa: E402
from a38_common import SITES, dump, json_ready, load_json, slurm_record  # noqa: E402
from a38_common import out_path as a38_out  # noqa: E402
from a39_common import DIP_BINS, FIG_DIR, NAME, SC_NEW, out_path  # noqa: E402

MIN_BAND_SHARE = 0.04
GREEN, BLUE = ps.COLOR["NL71"], ps.COLOR["LS71"]
DASH = (0, (3, 1.5))


def figure_a(site: str, pdf_dir: str) -> dict[str, Any]:
    from a35b_figs import SMOOTH_BINS
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.lines import Line2D
    from scipy.ndimage import gaussian_filter
    sa38 = load_json(a38_out("partb", site, "sa.json"))
    sa39 = load_json(out_path("partb", site, "sa.json"))
    fv = load_json(a38_out("setup", site, "setup.json"))["field_values"]
    H = np.load(a38_out("partb", site, "hist.npz"))
    ver = sa38["used"]
    assert sa39["used"] == ver
    p38, p39 = sa38["versions"][ver]["per_surface"], sa39["versions"][ver]["per_surface"]
    assert p39["LID"]["bins"] == p38["LID"]["bins"], "the lidar's bins differ from Addendum 38's"
    fig, ax = plt.subplots(figsize=(ps.W1, 7.9 * ps.CM))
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
    cmap = ListedColormap(list(a38_figs.A_GREYS[:-1]))
    cmap.set_over(a38_figs.A_GREYS[-1])
    ax.contourf(xa, xs, G.T, levels=a38_figs.A_LEVELS, cmap=cmap, norm=BoundaryNorm(a38_figs.A_LEVELS, cmap.N), extend="max", zorder=1)
    key39 = NAME if NAME in p39 else (f"{NAME}0" if f"{NAME}0" in p39 else None)
    curves = [("LS", p38[a38_figs.pick(p38, "LS")]["bins"], BLUE, "-", "Linear split"),
              ("NL", p38[a38_figs.pick(p38, "NL")]["bins"], GREEN, "-", f"Nonlinear split, $\\mathit{{S}}_c$ {fv['S_c_erstar']:.3f} (Addendum 38)")]
    if key39:
        curves.append((key39, p39[key39]["bins"], GREEN, DASH, f"Nonlinear split, $\\mathit{{S}}_c$ {SC_NEW[site]:.3f} (test)" + ("" if key39 == NAME else ", lidar's network")))
    curves.append(("LID", p38["LID"]["bins"], "0.0", "-", "Lidar median"))
    kept = {k: a38_figs.kept_bins(b) for k, b, *_ in curves}
    for k, _b, col, ls, _lab in curves:
        ax.plot([b["area_mid_m2"] for b in kept[k]], [b["median"] for b in kept[k]], color=col, lw=ps.LW_DATA, ls=ls, zorder=6 if k == "LID" else 5, solid_joinstyle="round")
    x_hi = max(10 ** ((b["bin"] + 1) * 0.1) for k in kept for b in kept[k])
    y_all = [b["median"] for k in kept for b in kept[k]]
    y_top, y_lo = 1.6 * max(y_all), 0.55 * min(y_all)
    ps.log_axes(ax)
    ax.set_xlim(2.0, x_hi)
    ax.set_ylim(y_lo, y_top)
    ax.set_xlabel(r"Drainage area, $\mathit{A}$ (m$^{2}$)")
    ax.set_ylabel(r"Slope, $\mathit{S}$ (m m$^{-1}$)")
    hs = [Line2D([], [], color=c, lw=ps.LW_DATA, ls=ls) for _k, _b, c, ls, _l in curves]
    leg = ax.legend(hs, [c[4] for c in curves], loc="lower left", frameon=False, fontsize=ps.PT_LABEL, handlelength=1.8, labelspacing=0.3, borderpad=0.2, borderaxespad=0.4, handletextpad=0.5)
    leg.set_zorder(9)
    ax.set_title(f"{SITES[site]['name']}: does a higher $\\mathit{{S}}_c$ bring the\nnonlinear split model onto the lidar?", fontsize=ps.PT_AXIS, pad=4.0)
    fig.subplots_adjust(left=0.155, right=0.975, bottom=0.13, top=0.89)
    files = ps.save(fig, FIG_DIR, pdf_dir, f"fig_S_sc_test_slope_area_{site}")
    plt.close(fig)
    return {"files": files, "version": ver, "drawn": [c[0] for c in curves], "limits": {"x": [2.0, x_hi], "y": [y_lo, y_top]}, "n_bins_drawn": {k: len(v) for k, v in kept.items()}}


def figure_dip(pdf_dir: str) -> dict[str, Any]:
    import a35_common  # noqa: F401
    from a35_common import out_path as a35_out
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 3, figsize=(ps.W2, 6.4 * ps.CM), sharey=True)
    rec: dict[str, Any] = {}
    lo_k, hi_k = 20, 34
    for ax, site in zip(axes, ("AP", "GM", "TTV")):
        if site == "TTV":
            sa = load_json(a35_out("sa", "sa.json"))
            per = sa["versions"][sa["used"]]["per_surface"]
            curves = [("LS71", BLUE, "-"), ("NL71", GREEN, "-"), ("LID", "0.0", "-")]
            name = "Tennessee Valley"
        else:
            sa = load_json(a38_out("partb", site, "sa.json"))
            per = sa["versions"][sa["used"]]["per_surface"]
            curves = [("LS", BLUE, "-"), ("NL", GREEN, "-")] + ([("NLD", GREEN, DASH)] if "NLD" in per else []) + [("LID", "0.0", "-")]
            name = SITES[site]["name"]
        ax.axvspan(10 ** (DIP_BINS[0] * 0.1), 10 ** ((DIP_BINS[-1] + 1) * 0.1), color="0.90", lw=0, zorder=1)
        rec[site] = {}
        for k, col, ls in curves:
            b = [q for q in per[k]["bins"] if lo_k <= q["bin"] <= hi_k]
            ax.plot([q["area_mid_m2"] for q in b], [q["median"] for q in b], color=col, lw=ps.LW_DATA, ls=ls, marker="o", ms=2.0, zorder=6 if k == "LID" else 5)
            rec[site][k] = {q["bin"]: q["median"] for q in b}
        ax.set_xscale("log")
        ax.set_xlim(10 ** (lo_k * 0.1), 10 ** ((hi_k + 1) * 0.1))
        ax.set_ylim(0.0, 0.62)
        ax.set_xlabel(r"Drainage area, $\mathit{A}$ (m$^{2}$)")
        ax.set_title(name, fontsize=ps.PT_AXIS, pad=3.0)
    axes[0].set_ylabel(r"Median slope, $\mathit{S}$ (m m$^{-1}$)")
    hs = [Line2D([], [], color="0.0", lw=ps.LW_DATA), Line2D([], [], color=BLUE, lw=ps.LW_DATA), Line2D([], [], color=GREEN, lw=ps.LW_DATA), Line2D([], [], color=GREEN, lw=ps.LW_DATA, ls=DASH)]
    fig.legend(hs, ["Lidar", "Linear split", "Nonlinear split", "Nonlinear split, $\\mathit{D}$ 0.0033 (Allegheny Plateau only)"], loc="lower center", ncol=4, frameon=False, fontsize=ps.PT_LABEL, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Where is the dip, and does Tennessee Valley have it?", fontsize=ps.PT_PANEL, y=0.985)
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.26, top=0.84, wspace=0.08)
    files = ps.save(fig, FIG_DIR, pdf_dir, "fig_S_dip_bins")
    plt.close(fig)
    return {"files": files, "medians": rec}


def figure_map(site: str, pdf_dir: str, key: str = "NL") -> dict[str, Any]:
    from a38_parta import model_domain
    from a38_parta import pa as pa38
    from a39_dip import load_mask
    from matplotlib.colors import LightSource
    from matplotlib.lines import Line2D
    from scipy.ndimage import uniform_filter
    dom = model_domain(site)
    ny, nx = dom["shape"]
    r38 = load_json(pa38(site, f"{key}.json"))
    k = int(r38["scored_pass"])
    Z = np.where(dom["domain"], np.load(pa38(site, f"{key}_it{k}.npy")).astype(float), np.nan)
    mask = load_mask(site, key, k, dom["shape"]) & dom["domain"]
    low = np.load(out_path("dip", site, f"low_{key}_2m.npz"))
    lr, lc = np.divmod(low["idx"], nx)
    tr, tc = np.divmod(low["tops"], nx)
    ls = LightSource(315.0, 45.0)
    yy, xx = np.indices((101, 101))
    hsd = ls.hillshade(40.0 - 0.01 * ((yy - 50.0) ** 2 + (xx - 50.0) ** 2), vert_exag=1.0, dx=1.0, dy=1.0)
    assert hsd[10:40, 10:40].mean() > hsd[60:90, 60:90].mean(), "the light is not from the northwest"
    Zf = np.where(np.isfinite(Z), Z, np.nanmean(Z))
    hs = ls.hillshade(Zf, vert_exag=2.0, dx=1.0, dy=1.0)
    hs = np.where(dom["domain"], hs, np.nan)
    poly = dom["poly"] & dom["domain"]
    rr, cc = np.nonzero(poly)
    r0, r1, c0, c1 = int(rr.min()), int(rr.max()) + 1, int(cc.min()), int(cc.max()) + 1
    # the window: the 300 m square (on a 20 m lattice, inside the study area's box) holding the most low cells
    W = 300
    cnt = np.zeros((ny, nx))
    cnt[lr, lc] = 1.0
    dens = uniform_filter(cnt, W, mode="constant") * W * W
    sub = dens[r0 + W // 2:r1 - W // 2:20, c0 + W // 2:c1 - W // 2:20]
    i, j = np.unravel_index(int(np.argmax(sub)), sub.shape)
    wr, wc = r0 + i * 20, c0 + j * 20
    n_win = int(((lr >= wr) & (lr < wr + W) & (lc >= wc) & (lc < wc + W)).sum())
    fig, axes = plt.subplots(1, 2, figsize=(ps.W2, 8.6 * ps.CM))
    mr, mc = np.nonzero(mask)
    for ax, (a0, a1, b0, b1), s_low, s_net in ((axes[0], (r0, r1, c0, c1), 1.2, 0.5), (axes[1], (wr, wr + W, wc, wc + W), 9.0, 5.0)):
        ax.imshow(hs[a0:a1, b0:b1], cmap="gray", vmin=0.0, vmax=1.0, extent=(b0, b1, a1, a0), interpolation="nearest", zorder=1)
        ax.scatter(mc + 0.5, mr + 0.5, s=s_net, marker="s", color=ps.COLOR["LS71"], lw=0, zorder=3)
        ax.scatter(lc + 0.5, lr + 0.5, s=s_low, marker="s", color="#D55E00", lw=0, zorder=4)
        ax.scatter(tc + 0.5, tr + 0.5, s=14.0, marker="o", facecolor="none", edgecolor="#F0E442", lw=0.7, zorder=5)
        ax.set_xlim(b0, b1)
        ax.set_ylim(a1, a0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        bar = 200.0 if ax is axes[0] else 50.0
        xb, yb = b0 + 0.05 * (b1 - b0), a1 - 0.05 * (a1 - a0)
        ax.plot([xb, xb + bar], [yb, yb], color="k", lw=1.5, solid_capstyle="butt", zorder=6)
        ax.text(xb + bar / 2, yb - 0.015 * (a1 - a0), f"{bar:.0f} m", ha="center", va="bottom", fontsize=ps.PT_TICK, zorder=6)
    axes[0].plot([wc, wc + W, wc + W, wc, wc], [wr, wr, wr + W, wr + W, wr], color="k", lw=0.7, zorder=6)
    axes[0].set_title("Study area", fontsize=ps.PT_AXIS, pad=3.0)
    axes[1].set_title("The 300 m window with the most such cells (box at left)", fontsize=ps.PT_AXIS, pad=3.0)
    hl = [Line2D([], [], ls="none", marker="s", ms=3.5, color="#D55E00"), Line2D([], [], ls="none", marker="s", ms=3.5, color=ps.COLOR["LS71"]), Line2D([], [], ls="none", marker="o", ms=4.5, mfc="none", mec="#F0E442", mew=0.8)]
    fig.legend(hl, ["Cells with 200 to 1,000 m$^2$ of drainage area and slope under half the lidar's median", "The model's channel network (scored pass)", "Upper ends of the network"], loc="lower center", ncol=3,
               frameon=False, fontsize=ps.PT_LABEL, bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=1.2)
    fig.suptitle(f"{SITES[site]['name']}: where are the cells that make the dip?", fontsize=ps.PT_PANEL, y=0.985)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.08, top=0.90, wspace=0.03)
    files = ps.save(fig, FIG_DIR, pdf_dir, f"fig_S_dip_map_{site}")
    plt.close(fig)
    return {"files": files, "surface": key, "pass": k, "n_low": int(lr.size), "n_low_in_window": n_win, "window_rows_cols": [wr, wr + W, wc, wc + W], "n_upper_ends": int(tr.size), "hillshade": "the stored model surface, light from azimuth 315, vertical exaggeration 2"}


def figure_d_redraw(pdf_dir: str, t0: float) -> dict[str, Any]:
    """a38_figs.figure_d("AP"), unchanged, writing to figures/a39; the band of panel E (left) is widened to a visible height
    just before the file is saved."""
    from matplotlib.axes import Axes
    spans: list[tuple[Any, Any, float, float, dict[str, Any]]] = []
    orig_span, orig_save = Axes.axhspan, ps.save
    info: dict[str, Any] = {}

    def axhspan(self: Any, ymin: float, ymax: float, *args: Any, **kw: Any) -> Any:
        art = orig_span(self, ymin, ymax, *args, **kw)
        spans.append((self, art, float(ymin), float(ymax), dict(kw)))
        return art

    def save(fig: Any, png_dir: str, pdf_dir_: str, stem: str) -> dict[str, str]:
        assert len(spans) == 1, len(spans)
        ax, art, lo, hi, kw = spans[0]
        y0, y1 = ax.get_ylim()
        need = MIN_BAND_SHARE * (y1 - y0)
        top = max(hi, lo + need)
        info.update({"band_m": [lo, hi], "axis_m": [float(y0), float(y1)], "band_share_of_axis_true": float((hi - lo) / (y1 - y0)), "band_drawn_to_m": float(top), "band_share_of_axis_drawn": float((top - lo) / (y1 - y0)),
                     "widened": bool(top > hi)})
        art.remove()
        orig_span(ax, lo, top, **kw)
        ax.set_ylim(y0, y1)
        return orig_save(fig, png_dir, pdf_dir_, stem)

    Axes.axhspan = axhspan
    a38_figs.ps.save = save
    a38_figs.FIG_DIR = FIG_DIR
    try:
        rec = a38_figs.figure_d("AP", pdf_dir, t0)
    finally:
        Axes.axhspan = orig_span
        a38_figs.ps.save = orig_save
    stored = load_json(a38_out("pub", "figs_D_AP.json"))
    same = {k: rec[k] == stored[k] for k in ("choice", "surfaces_drawn", "window", "height_compression", "relief_m", "true_scale_band_m", "line", "view") if k in stored}
    return json_ready(rec) | {"band": info, "same_as_a38_record": {k: bool(json_ready(rec[k]) == stored[k]) for k in same}}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fig", required=True, choices=["A", "dip", "map", "D"])
    p.add_argument("--site", choices=list(SITES))
    a = p.parse_args()
    t0 = time.time()
    os.makedirs(FIG_DIR, exist_ok=True)
    pdf_dir = os.path.dirname(out_path("pub", "x"))
    slurm_record(pdf_dir)
    font = ps.apply()
    if a.fig == "A":
        rec, name = figure_a(a.site, pdf_dir), f"figs_A_{a.site}.json"
    elif a.fig == "dip":
        rec, name = figure_dip(pdf_dir), "figs_dip.json"
    elif a.fig == "map":
        rec, name = figure_map(a.site, pdf_dir), f"figs_map_{a.site}.json"
    else:
        rec, name = figure_d_redraw(pdf_dir, t0), "figs_D_AP.json"
    dump(json_ready({"font": font} | rec), out_path("pub", name))
    print(name, json_ready(rec), f"[{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
