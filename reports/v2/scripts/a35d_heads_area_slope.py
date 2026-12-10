#!/usr/bin/env python3
"""Paste a35-5 (10 December): the heads in area-slope space at the head rule's own 12 m scale. Stored surfaces and the a35 heads
only; no solve; 2 CPUs.

Every head is read on the 12 m blocks of its own surface (a27_common.md_products, the arrays the head rule itself uses; block
lattice offset as a27_heads.mask_from_surface): A = the block's D8 drainage area, S = the slope over the first >= 10 m up its
largest-area donor chain. A x S^2 of those two is the number the rule compares with 876 m2.
Sets: the 67 mapped heads and the real landscape's own heads on the lidar; the AD, linear split and nonlinear split heads each on
its own surface (the heads of a35_compute, inside the study area).
Snap (a24_common.snap_picks, unchanged: flow-path blocks are those carrying at least 2,000 m2; among the ones within 30 m whose
along-flow coordinate puts the head beside them, the one nearest measured perpendicular to its flow, if within 15 m): the head is
read at that block. A head with no such block stays in its own block and is flagged. "Moved" means the block read is not the
block the head sits in; the distance moved is from the head's 1 m cell to the centre of the block read.
The mapped heads are also read without the snap (the block each sits in): table only.
Writes <A35 run>/a35d/{heads_12m.json, heads_12m.npz, table.md, caption.json} and reports/v2/figures/a35/fig_S_heads_area_slope.png.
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
from a35_common import COL, FIG_DIR, ORDER, out_path  # noqa: E402
from a35_compute import surfaces  # noqa: E402
from a23_common import dump, json_ready, load_json, slurm_record  # noqa: E402

FIG = "fig_S_heads_area_slope.png"
FIG_MD = "fig_S_heads_area_slope_md_density.png"
S_FLAT = 0.005                       # as a31_fig4: a slope under this is a flat of the filled 12 m surface and is drawn at the panel edge
SETS = (("mapped", "LID", "Mapped heads, on the lidar"), ("LID", "LID", "Real landscape's own heads (the rule on the lidar), on the lidar"), ("AD", "AD", "AD model heads, on the AD surface"),
        ("LS71", "LS71", "Linear split model heads, on its surface"), ("NL71", "NL71", "Nonlinear split model heads, on its surface"))
LABEL = {"LID": "real landscape's own heads", "AD": "AD model heads", "LS71": "linear split model heads", "NL71": "nonlinear split model heads"}
MARK = {"LID": "^", "AD": "o", "LS71": "s", "NL71": "D"}
T1_COL = "0.72"


def quart(v: np.ndarray) -> list[float]:
    return [float(x) for x in np.percentile(v[np.isfinite(v)], [25, 50, 75])]


def compute() -> None:
    from a24_common import DCOL, DROW, FLOW_AREA_M2, SNAP_MAX_M, load_box, snap_picks
    from a27_common import md_products
    from a28_common import B_STAR, c_star
    t0 = time.time()
    dom = load_box()
    ny, nx = dom["shape"]
    Zs = surfaces(dom)
    Z = np.load(out_path("heads", "heads.npz"))
    hj = load_json(out_path("heads", "heads.json"))
    C, b = c_star(), int(B_STAR)
    off = tuple(int(v) for v in hj["off"])
    assert abs(C - hj["C_star"]) < 1e-9 and b == hj["block_m"] == 12
    rec: dict[str, Any] = {"C_star": C, "block_m": b, "off": list(off), "flow_path_area_m2": FLOW_AREA_M2, "snap_max_m": SNAP_MAX_M, "sets": {}}
    arr: dict[str, np.ndarray] = {}
    Ps: dict[str, dict] = {}
    for k in ORDER:
        P = md_products(np.where(dom["domain"], Zs[k], np.nan)[off[0]:, off[1]:], b)
        assert np.array_equal(P["M"], Z[f"{k}_M"], equal_nan=True), f"{k}: the stored 12 m head statistic is not reproduced"
        # the flow codes are a24_common's: every flow-path block's receiver carries more area
        R, Cc = np.nonzero(np.isfinite(P["A"]) & (P["A"] >= FLOW_AREA_M2) & P["valid"] & (P["FD"] > 0))
        r2, c2 = R + DROW[P["FD"][R, Cc]], Cc + DCOL[P["FD"][R, Cc]]
        inb = (r2 >= 0) & (r2 < P["A"].shape[0]) & (c2 >= 0) & (c2 < P["A"].shape[1])
        a2 = P["A"][r2[inb], c2[inb]]
        assert np.all(~np.isfinite(a2) | (a2 > P["A"][R[inb], Cc[inb]])), f"{k}: flow codes do not follow a24_common's convention"
        Ps[k] = dict(P, off=0, shape=P["A"].shape)
        print(k, f"12 m blocks {P['A'].shape}; flow-path blocks (at least {FLOW_AREA_M2:,.0f} m2) {R.size:,} [{time.time() - t0:.0f} s]", flush=True)
    for key, surf, name in SETS:
        P = Ps[surf]
        cells = Z["mapped"] if key == "mapped" else Z[f"{key}_heads"]
        rs, cs = (cells // nx - off[0]).astype(float), (cells % nx - off[1]).astype(float)       # 1 m index on the block lattice
        Ro, Co = (rs // b).astype(int), (cs // b).astype(int)
        assert Ro.min() >= 0 and Co.min() >= 0 and Ro.max() < P["A"].shape[0] and Co.max() < P["A"].shape[1]
        sn = snap_picks(P, rs, cs)
        has = sn["moved"]                                   # a flow-path block beside the head within 15 m
        Rr, Cr = np.where(has, sn["cell"][:, 0], Ro), np.where(has, sn["cell"][:, 1], Co)
        moved = has & ((Rr != Ro) | (Cr != Co))
        dist = np.hypot(rs - (b * Rr + b // 2), cs - (b * Cr + b // 2))
        A, S = P["A"][Rr, Cr], P["S"][Rr, Cr]
        A0, S0 = P["A"][Ro, Co], P["S"][Ro, Co]
        T = A * np.where(S > 0, S, 0.0) ** 2
        T0 = A0 * np.where(S0 > 0, S0, 0.0) ** 2
        fin = np.isfinite(A) & np.isfinite(S)
        r = {"name": name, "n": int(cells.size), "n_flow_path_block_within_15m": int(has.sum()), "n_flagged_no_block": int((~has).sum()), "n_moved": int(moved.sum()),
             "n_already_in_its_block": int((has & ~moved).sum()), "moved_median_m": float(np.median(dist[moved])) if moved.any() else None,
             "moved_max_m": float(dist[moved].max()) if moved.any() else None, "n_finite": int(fin.sum()), "n_flat": int(np.sum(fin & (S < S_FLAT))),
             "area_q": quart(A), "slope_q": quart(S), "T_q": quart(T), "n_T_at_least_C": int(np.sum(T >= C)),
             "unsnapped": {"n_finite": int(np.sum(np.isfinite(A0) & np.isfinite(S0))), "n_flat": int(np.sum(np.isfinite(S0) & (S0 < S_FLAT))), "area_q": quart(A0), "slope_q": quart(S0), "T_q": quart(T0),
                           "n_T_at_least_C": int(np.sum(T0 >= C)), "n_own_block_on_flow_path": int(np.sum(A0 >= FLOW_AREA_M2))}}
        rec["sets"][key] = r
        arr.update({f"{key}_area": A, f"{key}_slope": S, f"{key}_area_unsnapped": A0, f"{key}_slope_unsnapped": S0, f"{key}_moved": moved, f"{key}_flagged": ~has, f"{key}_dist_m": dist})
        print(key, r, flush=True)
    dump(json_ready(rec), out_path("a35d", "heads_12m.json"))
    np.savez_compressed(out_path("a35d", "heads_12m.npz"), **arr)

    def row(name: str, n: int, mv: str, fl: str, md: str, aq: list[float], sq: list[float]) -> str:
        return f"| {name} | {n} | {mv} | {fl} | {md} | {aq[0]:,.0f}, {aq[1]:,.0f}, {aq[2]:,.0f} | {sq[0]:.2f}, {sq[1]:.2f}, {sq[2]:.2f} |"

    md = ["| heads | number | moved to another block | no flow-path block within 15 m (stays, flagged) | median distance moved (m) | drainage area (m²): 25th, median, 75th | slope (m/m): 25th, median, 75th |", "|---|---|---|---|---|---|---|"]
    for key, _surf, name in SETS:
        r = rec["sets"][key]
        md.append(row(name, r["n"], str(r["n_moved"]), str(r["n_flagged_no_block"]), f"{r['moved_median_m']:.1f}" if r["n_moved"] else "none moved", r["area_q"], r["slope_q"]))
        if key == "mapped":
            u = r["unsnapped"]
            md.append(row("Mapped heads without the snap (the block each sits in); check, not drawn", r["n"], "not snapped", "not snapped", "not snapped", u["area_q"], u["slope_q"]))
    open(out_path("a35d", "table.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


def figure() -> str:
    from a27_common import table1
    rec = load_json(out_path("a35d", "heads_12m.json"))
    P = np.load(out_path("a35d", "heads_12m.npz"))
    C, sets = rec["C_star"], rec["sets"]
    t1 = table1()
    lo1, hi1 = (float(x) for x in np.percentile(t1["T"], (5.0, 95.0)))          # as a31_fig4: the band of M&D's Table 1
    a, s = P["mapped_area"], P["mapped_slope"]
    ok = np.isfinite(a) & np.isfinite(s)
    flat = ok & (s < S_FLAT)
    x_lo, x_hi = 0.03, 4.0
    y_lo = min(100.0, 0.7 * float(min(np.nanmin(a), min(sets[k]["area_q"][0] for k in ORDER))))
    y_hi = 1.6 * float(max(np.nanmax(a), t1["A"].max()))
    xs = np.geomspace(x_lo, x_hi, 100)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10.5, "legend.fontsize": 8.5})
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    ax.fill_between(xs, lo1 / xs ** 2, hi1 / xs ** 2, color="0.90", lw=0, zorder=1, label="range of the field heads (area × slope², 5th to 95th percentile)")
    ax.scatter(t1["tan"], t1["A"], s=16, color=T1_COL, edgecolors="none", zorder=2, label=f"Montgomery and Dietrich field heads ({t1['A'].size}), their Table 1")
    ax.plot(xs, C / xs ** 2, color="k", lw=1.2, ls="--", zorder=3, label="head rule (threshold set from the mapped heads)")
    d = ok & ~flat
    ax.plot(s[d], a[d], ls="none", marker="o", ms=4.2, mfc="k", mec="w", mew=0.4, zorder=5, label=f"mapped heads ({int(ok.sum())})")
    if flat.any():
        ax.plot(np.full(int(flat.sum()), x_lo * 1.06), a[flat], ls="none", marker="<", ms=5.5, mfc="k", mec="w", mew=0.4, zorder=5, clip_on=False)
    for k in ORDER:
        r = sets[k]
        (a25, a50, a75), (s25, s50, s75) = r["area_q"], r["slope_q"]
        ax.errorbar(s50, a50, xerr=[[s50 - s25], [s75 - s50]], yerr=[[a50 - a25], [a75 - a50]], marker=MARK[k], ms=14 if k == "LID" else 10, mfc=COL[k], mec="w", mew=1.2, ecolor=COL[k], elinewidth=1.9, capsize=3.5, ls="none", zorder=7 if k == "LID" else 8,
                    label=f"{LABEL[k]} ({r['n']}): median, 25th to 75th")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel("slope of the 12 m block (m/m)")
    ax.set_ylabel("drainage area of the 12 m block (m²)")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.legend(loc="lower left", frameon=False)
    ax.set_title("Read at the head rule's own 12 m scale, where do the mapped heads and each model's heads plot?", pad=10)
    m = sets["mapped"]
    what = (f"Drainage area against slope of the 12 m block at each head. Black points: {int(ok.sum())} of the {m['n']} mapped heads on the lidar (the other {m['n'] - int(ok.sum())} sit in a block with no block upslope, so no slope; median {m['area_q'][1]:,.0f} m² and {m['slope_q'][1]:.2f}"
            + (f"; {int(flat.sum())} on a flat at the left edge" if flat.any() else "") + "). Markers with whiskers: the median and 25th to 75th percentile of each set of rule-made heads on its own surface ("
            + "; ".join(f"{LABEL[k].replace(' heads', '')} {sets[k]['area_q'][1]:,.0f} m² and {sets[k]['slope_q'][1]:.2f}" for k in ORDER)
            + f"). Light grey: Montgomery and Dietrich's field heads and their range. Dashed: area × slope² = {C:,.0f} m².")
    fig.tight_layout()
    fig.text(0.01, -0.005, f"What it shows: {what}", ha="left", va="top", fontsize=8.5, wrap=True, transform=fig.transFigure)
    fig.savefig(os.path.join(FIG_DIR, FIG), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    dump({FIG: what, "table1_band_m2": [lo1, hi1], "n_mapped_flat": int(flat.sum())}, out_path("a35d", "caption.json"))
    print(FIG, "|", what, flush=True)
    print(f"Table 1 band {lo1:.0f} to {hi1:.0f} m2", flush=True)
    return what


def figure_md() -> str:
    """The user's request of 10 December after a35-5: the field heads alone as a density map, the medians of the rule-made sets on
    top, no mapped heads. Density: a Gaussian kernel estimate (Scott's rule) of the 63 Table 1 heads in log10 slope, log10 area;
    filled contours enclose 25, 50, 75 and 95 % of the estimated density."""
    from a27_common import table1
    from scipy.stats import gaussian_kde
    rec = load_json(out_path("a35d", "heads_12m.json"))
    C, sets = rec["C_star"], rec["sets"]
    t1 = table1()
    x_lo, x_hi, y_lo, y_hi = 0.1, 4.0, 300.0, 1.0e5
    gx, gy = np.linspace(np.log10(x_lo), np.log10(x_hi), 300), np.linspace(np.log10(y_lo), np.log10(y_hi), 300)
    kde = gaussian_kde(np.vstack([np.log10(t1["tan"]), np.log10(t1["A"])]))
    X, Y = np.meshgrid(gx, gy)
    D = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
    v = np.sort(D.ravel())[::-1]
    cum = np.cumsum(v) / v.sum()
    fr = (0.95, 0.75, 0.50, 0.25)
    lev = [float(v[np.searchsorted(cum, f)]) for f in fr] + [float(v[0]) * 1.001]
    inside = float(v.sum() * (gx[1] - gx[0]) * (gy[1] - gy[0]))
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10.5, "legend.fontsize": 8.5})
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    cf = ax.contourf(10 ** X, 10 ** Y, D, levels=lev, colors=["0.90", "0.80", "0.68", "0.55"], zorder=1)
    ax.scatter(t1["tan"], t1["A"], s=9, color="0.25", edgecolors="none", zorder=2, label=f"Montgomery and Dietrich field heads ({t1['A'].size}), their Table 1")
    xs = np.geomspace(x_lo, x_hi, 100)
    ax.plot(xs, C / xs ** 2, color="k", lw=1.2, ls="--", zorder=3, label=f"head rule (area × slope² = {C:,.0f} m²)")
    mt = (float(np.median(t1["A"])), float(np.median(t1["tan"])))
    for k in ORDER:
        r = sets[k]
        (a25, a50, a75), (s25, s50, s75) = r["area_q"], r["slope_q"]
        ax.errorbar(s50, a50, xerr=[[s50 - s25], [s75 - s50]], yerr=[[a50 - a25], [a75 - a50]], marker=MARK[k], ms=14 if k == "LID" else 10, mfc=COL[k], mec="w", mew=1.2, ecolor=COL[k], elinewidth=1.9, capsize=3.5, ls="none",
                    zorder=7 if k == "LID" else 8, label=f"{LABEL[k]} ({r['n']}): median, 25th to 75th")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel("slope (m/m)")
    ax.set_ylabel("drainage area (m²)")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.legend(loc="lower left", frameon=False)
    cb = fig.colorbar(cf, ax=ax, pad=0.02, fraction=0.045, ticks=lev[:4])
    cb.ax.set_yticklabels([f"{int(f * 100)} %" for f in fr])
    cb.set_label("share of the field heads' density enclosed")
    ax.set_title("Do each model's channel heads plot where Montgomery and Dietrich's field heads do?", pad=10)
    what = (f"Drainage area against slope at channel heads. Grey: the density of Montgomery and Dietrich's {t1['A'].size} field heads (median {mt[0]:,.0f} m² and {mt[1]:.2f}), with the heads as dots. "
            "Markers with whiskers: the median and 25th to 75th percentile of each set of heads made by the head rule, read on the 12 m blocks of its own surface ("
            + "; ".join(f"{LABEL[k].replace(' heads', '')} {sets[k]['area_q'][1]:,.0f} m² and {sets[k]['slope_q'][1]:.2f}" for k in ORDER) + f"). Dashed: area × slope² = {C:,.0f} m².")
    fig.tight_layout()
    fig.text(0.01, -0.005, f"What it shows: {what}", ha="left", va="top", fontsize=8.5, wrap=True, transform=fig.transFigure)
    fig.savefig(os.path.join(FIG_DIR, FIG_MD), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    pt = np.log10(np.array([[sets[k]["slope_q"][1] for k in ORDER], [sets[k]["area_q"][1] for k in ORDER]]))
    dens = kde(pt)
    encl = {k: float(cum[min(np.searchsorted(-v, -d), v.size - 1)]) for k, d in zip(ORDER, dens, strict=True)}       # share of density enclosed by the contour through each median
    q1 = {"area_q": quart(t1["A"]), "slope_q": quart(t1["tan"])}
    dump({FIG_MD: what, "table1": q1, "kde_factor": float(kde.factor), "density_inside_panel": inside, "median_on_contour_enclosing": encl}, out_path("a35d", "caption_md.json"))
    print(FIG_MD, "|", what, flush=True)
    print("Table 1 quartiles", q1, "kde factor", kde.factor, "density inside the panel", inside, "contour through each median encloses", encl, flush=True)
    return what


def main() -> None:
    slurm_record(os.path.dirname(out_path("a35d", "x")))
    print("ESTIMATE a35d_heads_area_slope: loading four stored surfaces, four 12 m block fills and routings (seconds each, as in a35_compute), five snaps and one figure: about 3 min on 2 CPUs.", flush=True)
    if "--fig-only" not in sys.argv and "--md-only" not in sys.argv:
        compute()
    if "--md-only" in sys.argv:
        figure_md()
        return
    figure()
    figure_md()


if __name__ == "__main__":
    main()
