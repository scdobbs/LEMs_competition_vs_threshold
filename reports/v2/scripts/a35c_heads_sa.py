#!/usr/bin/env python3
"""Paste a35-3 (10 December): channel heads and the lidar's median on the slope-area figure. Stored surfaces and the a35 heads
only; no solve; 2 CPUs.

fig_A1_slope_area_heads.png is fig_A1_slope_area_density.png (a35b_figs.py: the real landscape as grey density contours, the
three models' binned median slopes as lines) with three things added:
  1. the real landscape's binned median slope as a thin black line (the values of Figure A1);
  2. the 67 mapped heads as black points, each at the drainage area and slope of its 1 m cell on the lidar smoothed at 2 m;
  3. for each model, one marker at the median area and median slope of its heads inside the study area, read at each head's
     1 m cell on that model's own surface smoothed at 2 m, with whiskers from the 25th to the 75th percentile both ways.
Area and slope are a35_compute's: the surface with everything outside the domain missing, smoothed (Gaussian, sigma 2 m), filled
and D8-routed on its own 1 m grid; slope the largest drop per unit distance to any of the eight neighbours on the smoothed
surface. The heads are a35's (the area x slope2 rule on each surface itself, seeded at the largest-area 1 m cell of the 12 m
block ON THE LIDAR), so a model head's cell is a lidar flow-line cell and need not be on that model's own flow line.
Percentiles are over every head with a finite area and slope; a head whose slope is not positive is kept in them and cannot be
drawn as a point. The real landscape's own heads are tabulated the same way (not drawn).
Writes <A35 run>/a35c/{heads_sa.json, heads_sa.npz, table.md, caption.json} and reports/v2/figures/a35/fig_A1_slope_area_heads.png.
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
from a35_common import COL, FIG_DIR, ORDER, SHORT, SMOOTH_M, out_path  # noqa: E402
from a35_compute import binned, steepest_slope, surfaces  # noqa: E402
from a35_figs import split_runs, xy  # noqa: E402
from a35b_figs import LEVELS, SMOOTH_BINS  # noqa: E402
from a23_common import dump, fill_and_route, gaussian_smooth_nan, json_ready, load_json, slurm_record  # noqa: E402

FIG = "fig_A1_slope_area_heads.png"
FIG_MD = "fig_A1_slope_area_heads_md.png"
SETS = (("mapped", "LID", "Mapped heads (67), on the lidar"), ("AD", "AD", "AD model heads, on the AD surface"), ("LS71", "LS71", "Linear split model heads, on its surface"),
        ("NL71", "NL71", "Nonlinear split model heads, on its surface"), ("LID", "LID", "Real landscape's own heads (the rule on the lidar), on the lidar; not drawn"))
MARK = {"AD": "o", "LS71": "s", "NL71": "D"}


def compute() -> None:
    from a24_common import load_box
    t0 = time.time()
    dom = load_box()
    Zs = surfaces(dom)
    Z = np.load(out_path("heads", "heads.npz"))
    sa = load_json(out_path("sa", "sa.json"))
    assert sa["used"] == "2m"
    cells = dom["poly"] & dom["domain"]
    AS: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for k in ORDER:
        S0 = gaussian_smooth_nan(np.where(dom["domain"], Zs[k], np.nan), SMOOTH_M)
        fr = fill_and_route(S0, 1.0)
        S = steepest_slope(S0)
        ok = cells & np.isfinite(fr["A"]) & np.isfinite(S) & (S > 0)
        b = binned(fr["A"][ok], S[ok])
        ref = sa["versions"]["2m"]["per_surface"][k]["bins"]
        assert len(b) == len(ref) and all(x["bin"] == y["bin"] and x["n"] == y["n"] and abs(x["median"] - y["median"]) < 1e-12 for x, y in zip(b, ref, strict=True)), f"{k}: the stored binned medians are not reproduced"
        AS[k] = (fr["A"].ravel(), S.ravel())
        print(k, f"routed; the stored bins are reproduced [{time.time() - t0:.0f} s]", flush=True)
    rec: dict[str, Any] = {"sets": {}}
    arr: dict[str, np.ndarray] = {}
    for key, surf, name in SETS:
        h = Z["mapped"] if key == "mapped" else Z[f"{key}_heads"]
        a, s = AS[surf][0][h], AS[surf][1][h]
        fin = np.isfinite(a) & np.isfinite(s)
        pa, ps = np.percentile(a[fin], [25, 50, 75]), np.percentile(s[fin], [25, 50, 75])
        rec["sets"][key] = {"name": name, "n": int(h.size), "n_finite": int(fin.sum()), "n_slope_not_positive": int(np.sum(fin & ~(s > 0))), "area_q25_m2": float(pa[0]), "area_median_m2": float(pa[1]), "area_q75_m2": float(pa[2]),
                            "slope_q25": float(ps[0]), "slope_median": float(ps[1]), "slope_q75": float(ps[2]), "n_area_below_100_m2": int(np.sum(a[fin] < 100.0)),
                            "area_x_slope2_median_m2": float(np.median(a[fin] * np.where(s[fin] > 0, s[fin], 0.0) ** 2))}
        arr |= {f"{key}_area": a, f"{key}_slope": s}
        print(key, rec["sets"][key], flush=True)
    dump(json_ready(rec), out_path("a35c", "heads_sa.json"))
    np.savez_compressed(out_path("a35c", "heads_sa.npz"), **arr)
    md = ["| heads | number | drainage area (m²): 25th, median, 75th | slope (m/m): 25th, median, 75th | heads with less than 100 m² of area on that surface | heads with slope not above zero |", "|---|---|---|---|---|---|"]
    for key, _surf, name in SETS:
        r = rec["sets"][key]
        md.append(f"| {name} | {r['n']} | {r['area_q25_m2']:,.0f}, {r['area_median_m2']:,.0f}, {r['area_q75_m2']:,.0f} | {r['slope_q25']:.2f}, {r['slope_median']:.2f}, {r['slope_q75']:.2f} | {r['n_area_below_100_m2']} | {r['n_slope_not_positive']} |")
    open(out_path("a35c", "table.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


def figure(field: bool = False) -> str:
    """field=True (10 December, after a35-6): Montgomery and Dietrich's Table 1 field heads in place of the mapped heads."""
    from matplotlib.colors import BoundaryNorm
    from scipy.ndimage import gaussian_filter
    sa = load_json(out_path("sa", "sa.json"))
    rec = load_json(out_path("a35c", "heads_sa.json"))["sets"]
    P = np.load(out_path("a35c", "heads_sa.npz"))
    H = np.load(out_path("sa", "hist.npz"))
    ver = sa["used"]
    per = sa["versions"][ver]["per_surface"]
    ea, es = H["edges_log10_area"], H["edges_log10_slope"]
    Hk = H[f"{ver}_LID"].astype(float)
    amax_bin = int(np.flatnonzero(Hk.sum(axis=1) > 0).max())
    empty = [i for i in range(amax_bin) if Hk[i].sum() == 0]
    for i in empty:                                  # as a35b_figs.figure_density: drawing only
        lo = max(j for j in range(i) if j not in empty)
        hi = min(j for j in range(i + 1, amax_bin + 1) if j not in empty)
        t = (i - lo) / (hi - lo)
        Hk[i] = (1 - t) * Hk[lo] + t * Hk[hi]
    G = 10 ** gaussian_filter(np.log10(Hk + 1.0), SMOOTH_BINS, mode="nearest") - 1.0
    xa, xs = 10 ** (0.5 * (ea[:-1] + ea[1:])), 10 ** (0.5 * (es[:-1] + es[1:]))
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10.5, "legend.fontsize": 9})
    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    cmap = plt.get_cmap("Greys")
    cf = ax.contourf(xa, xs, G.T, levels=LEVELS, cmap=cmap, norm=BoundaryNorm(LEVELS, cmap.N * 0.8, extend="max"), extend="max", zorder=1)
    first = True
    for run in split_runs(per["LID"]["bins"]):
        ra, rm, _l, _h = xy(run)
        ax.plot(ra, rm, color="k", lw=1.0, marker="." if len(run) == 1 else None, ms=3, zorder=5, label="real landscape, median" if first else None)
        first = False
    for k in ORDER[1:]:
        first = True
        for run in split_runs(per[k]["bins"]):
            ra, rm, _l, _h = xy(run)
            ax.plot(ra, rm, color=COL[k], lw=2.0, marker="o" if len(run) == 1 else None, ms=3, zorder=4, label=f"{SHORT[k]}, median" if first else None)
            first = False
    if field:
        from a27_common import table1
        t1 = table1()
        a, s = t1["A"], t1["tan"]
        ok = np.ones(a.size, dtype=bool)
        ax.plot(a, s, ls="none", marker="o", ms=3.6, mfc="k", mec="w", mew=0.4, zorder=6, label=f"Montgomery and Dietrich field heads ({a.size}), their Table 1")
    else:
        a, s = P["mapped_area"], P["mapped_slope"]
        ok = np.isfinite(a) & np.isfinite(s) & (s > 0)
        ax.plot(a[ok], s[ok], ls="none", marker="o", ms=3.6, mfc="k", mec="w", mew=0.4, zorder=6, label=f"mapped heads ({int(ok.sum())})")
    for k in ORDER[1:]:
        r = rec[k]
        ax.errorbar(r["area_median_m2"], r["slope_median"], xerr=[[r["area_median_m2"] - r["area_q25_m2"]], [r["area_q75_m2"] - r["area_median_m2"]]],
                    yerr=[[r["slope_median"] - r["slope_q25"]], [r["slope_q75"] - r["slope_median"]]], marker=MARK[k], ms=9, mfc=COL[k], mec="w", mew=1.2, ecolor=COL[k], elinewidth=1.8, capsize=3, ls="none", zorder=8,
                    label=f"{SHORT[k]}, its heads ({r['n']}): median and 25th to 75th")
    amax = max(per[k]["area_max_m2"] for k in ORDER)
    ymax = max(b["median"] for k in ORDER for b in per[k]["bins"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.0, amax * 1.5)
    ax.set_ylim(4e-3, ymax * 1.6)
    ax.set_xlabel("drainage area (m²)")
    ax.set_ylabel("slope (m/m)")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.legend(loc="lower left", frameon=False, ncol=1)
    cb = fig.colorbar(cf, ax=ax, pad=0.02, fraction=0.045)
    cb.set_label("real landscape: cells per bin")
    ax.set_title("Where do the field heads and each model's heads sit on the slope–area relation?" if field else "Where do the mapped heads and each model's heads sit on the slope–area relation?", pad=10)
    m = {"area_median_m2": float(np.median(a)), "slope_median": float(np.median(s))} if field else rec["mapped"]
    pts = "Montgomery and Dietrich's field heads at their measured source area and local slope" if field else "the mapped heads"
    what = (f"On the surfaces smoothed at 2 m: the real landscape's cells (grey) and median slope (black line), each model's median slope (colored lines), {pts} (black points; median area {m['area_median_m2']:,.0f} m², "
            f"median slope {m['slope_median']:.2f}), and the median area and slope of each model's own heads with the 25th to 75th percentile (AD {rec['AD']['area_median_m2']:,.0f} m² and {rec['AD']['slope_median']:.2f}; "
            f"linear split {rec['LS71']['area_median_m2']:,.0f} m² and {rec['LS71']['slope_median']:.2f}; nonlinear split {rec['NL71']['area_median_m2']:,.0f} m² and {rec['NL71']['slope_median']:.2f}).")
    fig.tight_layout()
    fig.text(0.01, -0.005, f"What it shows: {what}", ha="left", va="top", fontsize=8.5, wrap=True, transform=fig.transFigure)
    name = FIG_MD if field else FIG
    fig.savefig(os.path.join(FIG_DIR, name), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    dump({name: what}, out_path("a35c", "caption_md.json" if field else "caption.json"))
    print(name, "|", what, flush=True)
    return what


def main() -> None:
    slurm_record(os.path.dirname(out_path("a35c", "x")))
    print("ESTIMATE a35c_heads_sa: smoothing, fill and D8 on four 5.4 million cell grids (about 40 s each, as in a35_compute) and one figure: about 4 min on 2 CPUs.", flush=True)
    if "--md-only" in sys.argv:
        figure(field=True)
        return
    if "--fig-only" not in sys.argv:
        compute()
    figure()


if __name__ == "__main__":
    main()
