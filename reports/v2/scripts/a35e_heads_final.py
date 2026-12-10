#!/usr/bin/env python3
"""Paste a35-6 (10 December): the rule-made heads read without the snap, and the AD model's heads under both head rules, against
the density of Montgomery and Dietrich's field heads. Stored surfaces only; no solve; 2 CPUs.

Reading: each head at the 12 m block it sits in, on its own surface (a27_common.md_products on the head rule's lattice): A = the
block's D8 drainage area, S = the head rule's slope. These are a35d's "unsnapped" readings and must equal its stored arrays.
Added sets (the incision-to-diffusion, "Peclet", rule of Addendum 33; the code path of a33_heads.py / a34c_heads.py):
  ADP   the AD surface at K0 and D/U 71 m (Addendum 25 AD_f35_25) with R_cal scaled by its own K / D: the scorecard's 306-head row;
  LIDP  the lidar with the 1 m AD fit's K and D at R_cal: the scorecard's 360-head row (table only, a control).
Both are checked against the stored head counts and flow-path distance matrices before anything is read.
Density of the 63 Table 1 heads and the share enclosed by the contour through a median: as a35d_heads_area_slope.figure_md.
Writes <A35 run>/a35e/{final.json, final.npz, table.md, captions.json} and reports/v2/figures/a35/fig_S_heads_md_snap_compare.png,
fig_S_heads_md_density_final.png.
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
import a34_common  # noqa: E402,F401  (sets the earlier run-id defaults)
from a35_common import COL, FIG_DIR, ORDER, out_path  # noqa: E402
from a35_compute import same_distances, surfaces  # noqa: E402
from a35d_heads_area_slope import LABEL, MARK, quart  # noqa: E402
from a23_common import dump, json_ready, load_json, slurm_record  # noqa: E402

FIG_CMP = "fig_S_heads_md_snap_compare.png"
FIG_FIN = "fig_S_heads_md_density_final.png"
TABLE = (("LID", "Real landscape's own heads (area × slope² rule on the lidar)"), ("NL71", "Nonlinear split model"), ("LS71", "Linear split model"), ("AD", "AD model, area × slope² rule"),
         ("ADP", "AD model, Péclet rule (calibrated at the mapped heads)"), ("LIDP", "Real landscape under the Péclet rule (control, not drawn)"))
FIN_LABEL = {"LID": "real landscape's own heads", "NL71": "nonlinear split model", "LS71": "linear split model", "AD": "AD model, area × slope² rule", "ADP": "AD model, Péclet rule (calibrated at the mapped heads)"}
N_EXPECT = {"ADP": 306, "LIDP": 360}
LIM = (0.1, 4.0, 200.0, 1.0e5)
FRACS = (0.95, 0.75, 0.50, 0.25)


def field_density() -> dict[str, Any]:
    from a27_common import table1
    from scipy.stats import gaussian_kde
    t1 = table1()
    gx, gy = np.linspace(np.log10(LIM[0]), np.log10(LIM[1]), 300), np.linspace(np.log10(LIM[2]), np.log10(LIM[3]), 300)
    kde = gaussian_kde(np.vstack([np.log10(t1["tan"]), np.log10(t1["A"])]))
    X, Y = np.meshgrid(gx, gy)
    D = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
    v = np.sort(D.ravel())[::-1]
    cum = np.cumsum(v) / v.sum()
    lev = [float(v[np.searchsorted(cum, f)]) for f in FRACS] + [float(v[0]) * 1.001]

    def enclosed(area: float, slope: float) -> float:
        d = float(kde(np.array([[np.log10(slope)], [np.log10(area)]]))[0])
        return float(cum[min(int(np.searchsorted(-v, -d)), v.size - 1)])

    return {"t1": t1, "X": X, "Y": Y, "D": D, "lev": lev, "enclosed": enclosed, "factor": float(kde.factor)}


def compute() -> None:
    from a23_common import out_path as a23_out
    from a24_common import load_box
    from a25_common import out_path as a25_out
    from a27_common import md_products
    from a28_common import B_STAR
    from a29_hollow import load_a28_field
    from a33_common import FlowDistance, ratio_products, seeds_and_mask
    from a33_common import out_path as a33_out
    from a34c_measure import run_dir as a34c_run
    t0 = time.time()
    dom = load_box()
    ny, nx = dom["shape"]
    Zs = surfaces(dom)
    Z = np.load(out_path("heads", "heads.npz"))
    hj = load_json(out_path("heads", "heads.json"))
    old = np.load(out_path("a35d", "heads_12m.npz"))
    oldj = load_json(out_path("a35d", "heads_12m.json"))["sets"]
    b = int(B_STAR)
    off = tuple(int(v) for v in hj["off"])
    poly = (dom["poly"] & dom["domain"]).ravel()
    Ps = {k: md_products(np.where(dom["domain"], Zs[k], np.nan)[off[0]:, off[1]:], b) for k in ORDER}
    print(f"12 m blocks on four surfaces [{time.time() - t0:.0f} s]", flush=True)

    # ---- the Peclet-rule heads, as a33_heads.py (lidar) and a34c_heads.py (AD at the field values)
    rules = load_json(a33_out("heads", "rules.json"))
    ad1 = load_json(a23_out("fits", "AD.json"))["optimum_poly"]
    K1, D1 = float(ad1["K"]), float(ad1["D"])
    recf = load_json(a25_out("fits", "AD_field.json"))["runs"]["AD_f35_25"]
    Kf, Df = float(recf["K0"]), float(recf["D"])
    thr = {"LIDP": float(rules["percentiles"]["p50"]), "ADP": float(rules["percentiles"]["p50"]) * (Kf / Df) / (K1 / D1)}
    f, _fz = load_a28_field()
    mapped = f.head_cell_row.to_numpy(dtype=np.int64) * nx + f.head_cell_col.to_numpy(dtype=np.int64)
    fd = FlowDistance(dom, mapped)
    stored = {"LIDP": a33_out("heads", "dist_OBSR.npy"), "ADP": os.path.join(a34c_run(), "heads", "dist_ADF_R.npy")}
    heads: dict[str, np.ndarray] = {k: Z[f"{k}_heads"] for k in ORDER}
    surf = {k: k for k in ORDER} | {"ADP": "AD", "LIDP": "LID"}
    for code, (K, D) in (("LIDP", (K1, D1)), ("ADP", (Kf, Df))):
        Q = ratio_products(Ps[surf[code]], b, K, D)
        res = seeds_and_mask(Q["MR"], Q["MRdon"], thr[code], dom, b, off[0], off[1])
        hs = (res["seed_rows"].astype(np.int64) * nx + res["seed_cols"])
        hs = hs[poly[hs]]
        assert hs.size == N_EXPECT[code], f"{code}: {hs.size} heads, not the scorecard's {N_EXPECT[code]}"
        Dm = fd.matrix(hs).astype(np.float32).astype(float)
        ref = np.load(stored[code]).astype(float)
        assert ref.shape == Dm.shape and same_distances(ref, Dm) < 1e-3, f"{code}: the stored distance matrix is not reproduced"
        heads[code] = hs
        print(f"{code}: {hs.size} heads at threshold {thr[code]:.4g}; the stored flow-path distances are reproduced [{time.time() - t0:.0f} s]", flush=True)

    fdn = field_density()
    rec: dict[str, Any] = {"block_m": b, "off": list(off), "thresholds": thr, "kde_factor": fdn["factor"], "sets": {}, "snapped": {}}
    arr: dict[str, np.ndarray] = {}
    for code, name in TABLE:
        P = Ps[surf[code]]
        cells = heads[code]
        R, Cc = (cells // nx - off[0]) // b, (cells % nx - off[1]) // b
        A, S = P["A"][R, Cc], P["S"][R, Cc]
        if code in ORDER:
            assert np.array_equal(A, old[f"{code}_area_unsnapped"], equal_nan=True) and np.array_equal(S, old[f"{code}_slope_unsnapped"], equal_nan=True), f"{code}: a35d's unsnapped reading is not reproduced"
        fin = np.isfinite(A) & np.isfinite(S)
        aq, sq = quart(np.where(fin, A, np.nan)), quart(np.where(fin, S, np.nan))
        rec["sets"][code] = {"name": name, "n": int(cells.size), "n_no_slope": int((~fin).sum()), "n_slope_not_positive": int(np.sum(fin & ~(S > 0))), "area_q": aq, "slope_q": sq,
                             "T_median": float(np.median(A[fin] * np.where(S[fin] > 0, S[fin], 0.0) ** 2)), "enclosed": fdn["enclosed"](aq[1], sq[1])}
        arr.update({f"{code}_heads": cells, f"{code}_area": A, f"{code}_slope": S})
        print(code, rec["sets"][code], flush=True)
    for k in ORDER:
        r = oldj[k]
        rec["snapped"][k] = {"n": r["n"], "area_q": r["area_q"], "slope_q": r["slope_q"], "enclosed": fdn["enclosed"](r["area_q"][1], r["slope_q"][1])}
    t1 = fdn["t1"]
    rec["table1"] = {"n": int(t1["A"].size), "area_q": quart(t1["A"]), "slope_q": quart(t1["tan"])}
    dump(json_ready(rec), out_path("a35e", "final.json"))
    np.savez_compressed(out_path("a35e", "final.npz"), **arr)
    md = ["| heads | number | drainage area (m²): 25th, median, 75th | slope (m/m): 25th, median, 75th | share of the field heads' density enclosed by the contour through the median |", "|---|---|---|---|---|"]
    for code, name in TABLE:
        r = rec["sets"][code]
        a, s = r["area_q"], r["slope_q"]
        md.append(f"| {name} | {r['n']} | {a[0]:,.0f}, {a[1]:,.0f}, {a[2]:,.0f} | {s[0]:.2f}, {s[1]:.2f}, {s[2]:.2f} | {100 * r['enclosed']:.1f} % |")
    open(out_path("a35e", "table.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    print("snapped, for the left panel:", {k: (rec["snapped"][k]["area_q"][1], rec["snapped"][k]["slope_q"][1], round(rec["snapped"][k]["enclosed"], 3)) for k in ORDER}, flush=True)


def panel(ax: Any, fdn: dict[str, Any], sets: dict[str, Any], keys: tuple[str, ...], labels: dict[str, str], legend: bool) -> Any:
    t1 = fdn["t1"]
    cf = ax.contourf(10 ** fdn["X"], 10 ** fdn["Y"], fdn["D"], levels=fdn["lev"], colors=["0.90", "0.80", "0.68", "0.55"], zorder=1)
    ax.scatter(t1["tan"], t1["A"], s=9, color="0.25", edgecolors="none", zorder=2, label=f"Montgomery and Dietrich field heads ({t1['A'].size}), their Table 1")
    for k in keys:
        r = sets[k]
        (a25, a50, a75), (s25, s50, s75) = r["area_q"], r["slope_q"]
        base = "AD" if k == "ADP" else k
        ax.errorbar(s50, a50, xerr=[[s50 - s25], [s75 - s50]], yerr=[[a50 - a25], [a75 - a50]], marker=MARK[base], ms=14 if k == "LID" else 10, mfc="w" if k == "ADP" else COL[base],
                    mec=COL[base] if k == "ADP" else "w", mew=2.0 if k == "ADP" else 1.2, ecolor=COL[base], elinewidth=1.9, capsize=3.5, ls="none", zorder=7 if k == "LID" else 8,
                    label=f"{labels[k]} ({r['n']}): median, 25th to 75th")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(LIM[0], LIM[1])
    ax.set_ylim(LIM[2], LIM[3])
    ax.set_xlabel("slope (m/m)")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    if legend:
        ax.legend(loc="upper right", frameon=False)
    return cf


def colorbar(fig: Any, cf: Any, ax: Any, fdn: dict[str, Any]) -> None:
    cb = fig.colorbar(cf, ax=ax, pad=0.02, fraction=0.045, ticks=fdn["lev"][:4])
    cb.ax.set_yticklabels([f"{int(f * 100)} %" for f in FRACS])
    cb.set_label("share of the field heads' density enclosed")


def figures() -> None:
    rec = load_json(out_path("a35e", "final.json"))
    fdn = field_density()
    un, sn = rec["sets"], rec["snapped"]
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10.5, "legend.fontsize": 8.5})
    caps: dict[str, str] = {}

    # ---- the supplement: snapped beside unsnapped
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 6.2), sharex=True, sharey=True)
    panel(axes[0], fdn, sn, ORDER, LABEL, True)
    cf = panel(axes[1], fdn, un, ORDER, LABEL, False)
    axes[0].set_title("snapped to the 12 m flow path (section 10)")
    axes[1].set_title("not snapped: the block each head sits in")
    axes[0].set_ylabel("drainage area (m²)")
    fig.suptitle("Does snapping the heads to the 12 m flow path change where they plot against the field heads?", fontsize=12.5)
    fig.tight_layout()
    colorbar(fig, cf, list(axes), fdn)
    what = ("Median area and slope (25th to 75th percentile) of each set of heads made by the area × slope² rule, on the density of Montgomery and Dietrich's field heads. Snapped, then not snapped: "
            + "; ".join(f"{LABEL[k].replace(' heads', '')} {sn[k]['area_q'][1]:,.0f} m² and {sn[k]['slope_q'][1]:.2f}, then {un[k]['area_q'][1]:,.0f} m² and {un[k]['slope_q'][1]:.2f}" for k in ORDER) + ".")
    fig.text(0.01, -0.005, f"What it shows: {what}", ha="left", va="top", fontsize=8.5, wrap=True, transform=fig.transFigure)
    fig.savefig(os.path.join(FIG_DIR, FIG_CMP), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    caps[FIG_CMP] = what

    # ---- the paper version: not snapped, with the AD model under the Peclet rule
    keys = ("LID", "NL71", "LS71", "AD", "ADP")
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    cf = panel(ax, fdn, un, keys, FIN_LABEL, True)
    ax.set_ylabel("drainage area (m²)")
    colorbar(fig, cf, ax, fdn)
    ax.set_title("Do each model's channel heads plot where Montgomery and Dietrich's field heads do?", pad=10)
    t1 = rec["table1"]
    what = (f"Drainage area against slope at channel heads. Grey: the density of Montgomery and Dietrich's {t1['n']} field heads (median {t1['area_q'][1]:,.0f} m² and {t1['slope_q'][1]:.2f}), with the heads as dots. "
            "Markers with whiskers: the median and 25th to 75th percentile of each set of rule-made heads, read at the 12 m block each head sits in on its own surface ("
            + "; ".join(f"{FIN_LABEL[k].split(' (')[0]} {un[k]['area_q'][1]:,.0f} m² and {un[k]['slope_q'][1]:.2f}" for k in keys) + ").")
    fig.tight_layout()
    fig.text(0.01, -0.005, f"What it shows: {what}", ha="left", va="top", fontsize=8.5, wrap=True, transform=fig.transFigure)
    fig.savefig(os.path.join(FIG_DIR, FIG_FIN), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    caps[FIG_FIN] = what
    dump(caps, out_path("a35e", "captions.json"))
    for k, v in caps.items():
        print(k, "|", v, flush=True)


def main() -> None:
    slurm_record(os.path.dirname(out_path("a35e", "x")))
    print("ESTIMATE a35e_heads_final: four stored surfaces, four 12 m block routings, two head rules with their flow-path distance checks (a34c_heads did one surface in under 2 min) and two figures: about 4 min on 2 CPUs.", flush=True)
    if "--fig-only" not in sys.argv:
        compute()
    figures()


if __name__ == "__main__":
    main()
