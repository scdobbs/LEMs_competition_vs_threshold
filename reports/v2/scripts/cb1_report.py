#!/usr/bin/env python3
"""Coos Bay step 1: the four-corner table, the reading, the vertical-unit check on the map's contours, and the two figures.

Fixed before any result (directive of 2026-12-30): lc = (D ks / U)^(1/(2m+1)), m = 0.33, n = 1; R = lc(CB) / lc(TTV);
TTV ks 4.859, U 65 m/Myr, D 0.0025 m2/yr; CB U 70 and 117 m/Myr, D 0.0016 and 0.0025 m2/yr; reading from the 95 % interval
of ks at CB against 13.7 and 10.4; sensitivity with TTV D 0.004643.
usage: cb1_report.py --run RUN_DIR --grid GRID_DIR --rgb NPY --figs DIR
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, map_coordinates

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cb1_register import K, MAP_ROWS, to_map  # noqa: E402
from cb1_view import dome_test, hillshade  # noqa: E402

M = 0.33
TTV = {"ks": 4.859, "U": 65e-6, "D": 0.0025}
CB_U = (70e-6, 117e-6)
CB_D = (0.0016, 0.0025)
D_TTV_PAPER = 0.004643
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"


def lc(D, ks, U):
    return (D * ks / U) ** (1.0 / (2 * M + 1))


def bits(z, key, shape):
    return np.unpackbits(z[key])[: shape[0] * shape[1]].reshape(shape).astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--grid", required=True)
    ap.add_argument("--rgb", required=True)
    ap.add_argument("--figs", required=True)
    a = ap.parse_args()
    dome_test()
    J = lambda *p: json.load(open(os.path.join(a.run, *p)))  # noqa: E731
    ttv, cb, cbn = J("ks", "ks_TTV.json"), J("ks_tin", "ks_CB.json"), J("ks_nn", "ks_CB.json")
    dom, reg = J("domain", "domain_tin.json"), J("register", "register.json")
    assert abs(ttv["ks_a23_estimator"]["1000"]["ks"] - TTV["ks"]) < 5e-4
    out = {"thresholds": {"contradicts_above": TTV["ks"] * (TTV["D"] / min(CB_D)) * (max(CB_U) / TTV["U"]),
                          "does_not_contradict_below": TTV["ks"] * (TTV["D"] / min(CB_D)) * (max(CB_U) / TTV["U"]) * 0.85 ** (2 * M + 1),
                          "contradicts_above_with_paper_D": TTV["ks"] * (D_TTV_PAPER / min(CB_D)) * (max(CB_U) / TTV["U"])}}

    def corners(ks, d_ttv):
        return [{"U_m_per_Myr": U * 1e6, "D_m2_per_yr": D, "lc_CB_m": lc(D, ks, U), "R": lc(D, ks, U) / lc(d_ttv, TTV["ks"], TTV["U"])} for U in CB_U for D in CB_D]
    t = cb["tributary"]["1000"]["outlet_referred"]
    ks, lo, hi = t["value"], t["ci95"][0], t["ci95"][1]
    th = out["thresholds"]
    reading = "CONTRADICTS" if lo > th["contradicts_above"] else "DOES NOT CONTRADICT" if hi < th["does_not_contradict_below"] else "UNDECIDED"
    out.update({"ks_CB": ks, "ks_CB_ci95": [lo, hi], "reading": reading, "lc_TTV_m": lc(TTV["D"], TTV["ks"], TTV["U"]), "lc_TTV_paper_D_m": lc(D_TTV_PAPER, TTV["ks"], TTV["U"]),
                "corners": {"main": corners(ks, TTV["D"]), "ci_low": corners(lo, TTV["D"]), "ci_high": corners(hi, TTV["D"])},
                "corners_paper_D": {"main": corners(ks, D_TTV_PAPER), "ci_low": corners(lo, D_TTV_PAPER), "ci_high": corners(hi, D_TTV_PAPER)},
                "reading_paper_D": "CONTRADICTS" if lo > th["contradicts_above_with_paper_D"] else "does not reach the contradiction threshold"})
    sens = {}
    for name, rec in (("CB_tin", cb), ("CB_nn", cbn), ("TTV", ttv)):
        tr = rec["tributary"]
        sens[name] = {"ks_1e3": tr["1000"]["outlet_referred"], "ks_1e3_junction_referred": tr["1000"]["junction_referred"], "ks_1e5": tr["100000"]["outlet_referred"],
                      "links_all": tr["1000"]["links_all"], "links_low_slope": tr["1000"]["links_low_slope"], "best_fit_m": rec["best_fit_m"]["pooled_theta_star"],
                      "best_fit_m_equal_weight": rec["best_fit_m"]["equal_weight_theta_star"], "ks_at_best_fit_m": rec["best_fit_m"]["ks_at_theta_star"],
                      "ssr_ratio": rec["best_fit_m"]["ssr_at_star_over_ssr_at_0.33"], "basin_estimator": rec["ks_a23_estimator"]["1000"],
                      "reach_slope_pct": tr["1000"]["reach_slope_pct_5_25_50_75_95"], "per_tributary": tr["1000"]["per_tributary_ks_junction"]}
    out["sensitivities"] = sens

    # ---- arrays
    D = np.load(os.path.join(a.run, "domain", "domain_tin.npz"))
    shape = D["Z"].shape
    domain, poly, outl, road, forest = (bits(D, k, shape) for k in ("domain_bits", "poly_bits", "outlets_bits", "road_cells_bits", "forest_bits"))
    x0, y1 = float(D["x0"]), float(D["y1"])
    with rasterio.open(os.path.join(a.grid, "CB_1m_tin_mean.tif")) as ds:
        c0, r0 = int(round(x0 - ds.transform.c)), int(round(ds.transform.f - y1))
        Z = ds.read(1, window=Window(c0, r0, shape[1], shape[0])).astype(float)
    A = D["A"].astype(float)
    ext = [x0, x0 + shape[1], y1 - shape[0], y1]
    xs, ys = x0 + np.arange(shape[1]) + 0.5, y1 - np.arange(shape[0]) - 0.5

    # ---- vertical-unit check: the map's 5 m contours against lidar contours at 5 m and at two wrong intervals
    R = np.load(os.path.join(a.run, "register", "register.npz"))
    p2, (cx, cy) = tuple(R["p2"]), R["cxcy"]
    rgb = np.load(a.rgb)[:MAP_ROWS].astype(int)
    black = rgb.sum(2) == 0
    coloured = (rgb.max(2) == 255) & (rgb.min(2) == 0)                      # red, green, blue fills and lines
    thin = black & ~binary_dilation(coloured, iterations=3)                # contours away from the hachured polygons and channels
    rr, cc = np.nonzero(poly)
    rsl, csl = slice(max(rr.min() - 30, 0), rr.max() + 30), slice(max(cc.min() - 30, 0), cc.max() + 30)
    E, N = np.meshgrid(xs[csl], ys[rsl])
    mx, my = to_map(p2, E, N, cx, cy)
    near = lambda m: map_coordinates(m.astype(float), [my, mx], order=0, mode="constant", cval=0) > 0.5  # noqa: E731
    map_c = near(thin)
    zone = poly[rsl, csl] & ~near(binary_dilation(coloured, iterations=6))    # mapped area, away from fills and channels
    d_map = distance_transform_edt(~map_c)
    Zs = gaussian_filter(Z[rsl, csl], 2.0)
    unit = {}
    for name, interval in (("5 m (as stated: metres)", 5.0), ("16.4 (5 m if the lidar heights were feet)", 16.404), ("1.524 (5 ft if the map's interval were feet)", 1.524)):
        best = None
        for dz in np.linspace(0, interval, 10, endpoint=False):
            lev = np.floor((Zs + dz) / interval)
            c = np.zeros(Zs.shape, bool)
            c[:, :-1] |= lev[:, :-1] != lev[:, 1:]
            c[:-1, :] |= lev[:-1, :] != lev[1:, :]
            d_l = distance_transform_edt(~c)
            v = (float(d_l[map_c & zone].mean()), float(d_map[c & zone].mean()))
            if best is None or sum(v) < sum(best[1]):
                best = (float(dz), v, float((c & zone).sum() / zone.sum()))
        unit[name] = {"offset": best[0], "map_to_lidar_m": best[1][0], "lidar_to_map_m": best[1][1], "lidar_contour_cells_per_cell": best[2]}
    unit["map_contour_cells_per_cell"] = float((map_c & zone).sum() / zone.sum())
    out["vertical_unit_check"] = unit
    json.dump(out, open(os.path.join(a.run, "numbers.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "sensitivities"}, indent=1))

    # ---- figure 1: hillshade, registered outline, domain
    os.makedirs(a.figs, exist_ok=True)
    hs = hillshade(Z, 1.0)
    fig, axs = plt.subplots(1, 2, figsize=(15, 8.6), gridspec_kw={"width_ratios": [shape[1] / shape[0] * 1.0, 1.25]})
    ax = axs[0]
    ax.imshow(hs, cmap="gray", extent=ext, vmin=0, vmax=1, interpolation="bilinear")
    ax.contour(xs, ys, domain.astype(float), levels=[0.5], colors=[BLUE], linewidths=1.4)
    ax.contour(xs, ys, poly.astype(float), levels=[0.5], colors=[ORANGE], linewidths=1.8)
    yy, xx = np.nonzero(road)
    ax.plot(x0 + xx + 0.5, y1 - yy - 0.5, ",", color="#f2a600")
    oy, ox = np.nonzero(outl)
    ax.plot(x0 + ox + 0.5, y1 - oy - 0.5, "v", color=BLUE, mec="white", ms=10)
    for x, y, ar in zip(x0 + ox + 0.5, y1 - oy - 0.5, A[oy, ox]):
        ax.annotate(f"{ar / 1e6:.2f} km²", (x, y), xytext=(8, 6), textcoords="offset points", color="white", fontsize=9,
                    bbox={"boxstyle": "round,pad=0.15", "fc": INK, "ec": "none", "alpha": 0.75})
    ax.set_title(f"Domain: {dom['domain']['area_km2']:.2f} km², {dom['outlets']['n_fixed']} outlets", loc="left", fontsize=11, color=INK)
    ax2 = axs[1]
    pad = 60
    r_a, r_b, c_a, c_b = max(rr.min() - pad, 0), min(rr.max() + pad, shape[0]), max(cc.min() - pad, 0), min(cc.max() + pad, shape[1])
    ax2.imshow(hs[r_a:r_b, c_a:c_b], cmap="gray", extent=[x0 + c_a, x0 + c_b, y1 - r_b, y1 - r_a], vmin=0, vmax=1, interpolation="bilinear")
    ax2.contour(xs, ys, poly.astype(float), levels=[0.5], colors=[ORANGE], linewidths=2)
    sub = road[r_a:r_b, c_a:c_b]
    yy, xx = np.nonzero(sub)
    ax2.plot(x0 + c_a + xx + 0.5, y1 - r_a - yy - 0.5, ".", color="#f2a600", ms=1.5)
    pts = reg["step2_control_points"]["points"]
    ax2.plot([p["lidar_E"] for p in pts], [p["lidar_N"] for p in pts], "o", color=BLUE, mec="white", ms=8)
    for p in pts:
        ax2.annotate(f"{p['id']}: {p['residual_m']:.0f} m", (p["lidar_E"], p["lidar_N"]), xytext=(6, 5), textcoords="offset points", fontsize=8, color="white",
                     bbox={"boxstyle": "round,pad=0.12", "fc": INK, "ec": "none", "alpha": 0.7})
    ax2.set_xlim(x0 + c_a, x0 + c_b)
    ax2.set_ylim(y1 - r_b, y1 - r_a)
    ax2.set_title(f"Mapped area and the {len(pts)} control points (residual in m; RMS {reg['step2_control_points']['rms_m']:.1f} m)", loc="left", fontsize=11, color=INK)
    for q in axs:
        q.ticklabel_format(style="plain", useOffset=False)
        q.tick_params(labelsize=8, colors=MUTED)
        q.set_xlabel("easting (m), NAD83(NSRS2007) UTM 10N", fontsize=9, color=MUTED)
    axs[0].set_ylabel("northing (m)", fontsize=9, color=MUTED)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=ORANGE, lw=2, label="registered outline of the mapped area (Berkeley figure 2b)"),
                        Line2D([], [], color=BLUE, lw=1.4, label="domain"), Line2D([], [], marker="v", color=BLUE, mec="white", ls="none", ms=9, label="outlet"),
                        Line2D([], [], marker="o", color=BLUE, mec="white", ls="none", ms=8, label="control point (lidar confluence)"),
                        Line2D([], [], color="#f2a600", lw=1.5, label="TIGER 2024 road line")], loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(a.figs, "fig1_hillshade_outline.png"), dpi=130)
    plt.close(fig)

    # ---- figure 2: slope-area, both sites
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    for rec, col, mk, name, k in ((ttv, BLUE, "o", "Tennessee Valley", TTV["ks"]), (cb, ORANGE, "s", "Coos Bay", ks)):
        rows = np.array(rec["slope_area_bins"]["rows"])
        rows = rows[rows[:, 1] >= 100]                       # bins with fewer than 100 cells are not drawn
        ax.fill_between(rows[:, 0], rows[:, 2], rows[:, 4], color=col, alpha=0.15, lw=0)
        ax.plot(rows[:, 0], rows[:, 3], marker=mk, ms=5, lw=2, color=col, mec="white", mew=0.6, label=f"{name}: median slope, band = middle half of cells")
        aa = np.array([1e3, rows[-1, 0]])
        ax.plot(aa, k * aa ** -M, ls="--", lw=1.4, color=col, label=f"{name}: S = {k:.2f} A^-0.33 (channel steepness from the profiles)")
        ax.annotate(name, (rows[8, 0], rows[8, 3]), xytext=(0, 14 if name == "Coos Bay" else -20), textcoords="offset points", color=INK, fontsize=10, ha="center")
    ax.axvline(1e3, color=MUTED, lw=0.8, ls=":")
    ax.annotate("steepness measured\nabove 10³ m²", (1e3, 0.012), xytext=(5, 0), textcoords="offset points", fontsize=8, color=MUTED)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("drainage area (m²)", color=INK)
    ax.set_ylabel("slope along the flow path (10 cells downstream)", color=INK)
    ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(a.figs, "fig2_slope_area.png"), dpi=130)
    plt.close(fig)
    print("figures written to", a.figs)


if __name__ == "__main__":
    sys.exit(main())
