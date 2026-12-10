#!/usr/bin/env python3
"""Paste a35-7 (10 December): the slope-area figure with everything at the head rule's 12 m scale. Stored surfaces only; no solve;
2 CPUs. A check, not yet a paper figure.

On each of the four surfaces (a35_compute.surfaces) the head rule's 12 m blocks are built with its own code
(a27_common.md_products on the lattice of section 9, everything outside the domain missing; no smoothing). Every block whose
centre is inside the study area and the domain is read: A = the block's D8 drainage area, S = the rule's slope (over the first
>= 10 m up the largest-area donor chain). Blocks with no slope or a slope not above zero are dropped and counted.
Binned medians: 0.1-decade area bins (a35_compute.bin_index), bins with at least 20 blocks. Table numbers: a35_compute.table_numbers.
The lidar's density: a Gaussian kernel estimate (Scott's rule) of its blocks in log10 area, log10 slope; contours enclose 25, 50,
75 and 95 % of it. The smallest area a block can have is 144 m2; such a block has no slope, so the smallest used is 288 m2 and no
density is drawn below 250 m2.
Head markers: the unsnapped 12 m readings of a35e (Table 6), unchanged.
Writes <A35 run>/a35f/{sa12.json, blocks.npz, table.md, caption.json} and reports/v2/figures/a35/fig_A1_slope_area_12m.png.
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
from a35_common import BIN_DEC, COL, FIG_DIR, ORDER, SHORT, out_path  # noqa: E402
from a35_compute import bin_index, surfaces, table_numbers  # noqa: E402
from a35_figs import xy  # noqa: E402
from a35d_heads_area_slope import MARK  # noqa: E402
from a23_common import dump, json_ready, load_json, slurm_record  # noqa: E402

FIG = "fig_A1_slope_area_12m.png"
MIN_BLOCKS = 20
BLOCK_AREA = 144.0
FRACS = (0.95, 0.75, 0.50, 0.25)
HEADS = (("LID", "LID", "real landscape's own heads"), ("NL71", "NL71", "nonlinear split model heads"), ("LS71", "LS71", "linear split model heads"), ("AD", "AD", "AD model heads, area × slope² rule"),
         ("ADP", "AD", "AD model heads, Péclet rule"))


def binned12(A: np.ndarray, S: np.ndarray) -> list[dict[str, Any]]:
    k = bin_index(A)
    out = []
    for kk in np.unique(k):
        v = S[k == kk]
        if v.size < MIN_BLOCKS:
            continue
        q25, q50, q75 = np.percentile(v, [25, 50, 75])
        out.append({"bin": int(kk), "log10_area_lo": int(kk) * BIN_DEC, "area_mid_m2": float(10 ** ((int(kk) + 0.5) * BIN_DEC)), "n": int(v.size), "q25": float(q25), "median": float(q50), "q75": float(q75)})
    return out


def possible(kk: int) -> bool:
    """Can a block area (a whole multiple of 144 m2) fall in bin kk?"""
    lo, hi = 10 ** (kk * BIN_DEC), 10 ** ((kk + 1) * BIN_DEC)
    return bool(np.ceil(lo / BLOCK_AREA - 1e-9) * BLOCK_AREA < hi)


def runs12(bins: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Runs of bins; a line is broken only across a bin that could hold a block area and was dropped (under 20 blocks)."""
    runs: list[list[dict[str, Any]]] = []
    for b in bins:
        if runs and not any(possible(k) for k in range(runs[-1][-1]["bin"] + 1, b["bin"])):
            runs[-1].append(b)
        else:
            runs.append([b])
    return runs


def compute() -> None:
    from a24_common import load_box
    from a27_common import md_products
    from a28_common import B_STAR
    t0 = time.time()
    dom = load_box()
    ny, nx = dom["shape"]
    Zs = surfaces(dom)
    Z = np.load(out_path("heads", "heads.npz"))
    hj = load_json(out_path("heads", "heads.json"))
    b = int(B_STAR)
    off = tuple(int(v) for v in hj["off"])
    cells = dom["poly"] & dom["domain"]
    rec: dict[str, Any] = {"block_m": b, "off": list(off), "min_blocks": MIN_BLOCKS, "per_surface": {}, "table": {}}
    arr: dict[str, np.ndarray] = {}
    for k in ORDER:
        P = md_products(np.where(dom["domain"], Zs[k], np.nan)[off[0]:, off[1]:], b)
        assert np.array_equal(P["M"], Z[f"{k}_M"], equal_nan=True), f"{k}: the stored 12 m head statistic is not reproduced"
        nb = P["A"].shape
        cr, cc = off[0] + b * np.arange(nb[0]) + b // 2, off[1] + b * np.arange(nb[1]) + b // 2
        inside = np.zeros(nb, dtype=bool)
        okr, okc = cr < ny, cc < nx
        inside[np.ix_(okr, okc)] = cells[np.ix_(cr[okr], cc[okc])]
        A, S = P["A"], P["S"]
        have = inside & np.isfinite(A)
        ok = have & np.isfinite(S) & (S > 0)
        bins = binned12(A[ok], S[ok])
        rec["per_surface"][k] = {"n_blocks_inside": int(have.sum()), "n_no_slope": int((have & ~np.isfinite(S)).sum()), "n_slope_not_positive": int((have & np.isfinite(S) & ~(S > 0)).sum()), "n_used": int(ok.sum()),
                                 "area_max_m2": float(A[ok].max()), "n_at_144": int(np.sum(A[ok] == BLOCK_AREA)), "bins": bins}
        arr.update({f"{k}_area": A[ok], f"{k}_slope": S[ok]})
        print(k, {q: v for q, v in rec["per_surface"][k].items() if q != "bins"}, f"{len(bins)} bins [{time.time() - t0:.0f} s]", flush=True)
    for k in ORDER[1:]:
        rec["table"][k] = table_numbers(rec["per_surface"][k]["bins"], rec["per_surface"]["LID"]["bins"])
    old = load_json(out_path("sa", "sa.json"))["versions"]["2m"]["table"]
    rec["table_2m"] = {k: old[k] for k in ORDER[1:]}
    dump(json_ready(rec), out_path("a35f", "sa12.json"))
    np.savez_compressed(out_path("a35f", "blocks.npz"), **arr)

    def cell(t: dict[str, Any], part: str) -> str:
        v = t[part]["median_abs_dlog10"]
        return f"{v:.3f} ({10 ** v:.2f} ×), {t[part]['n_bins']} bins"

    md = ["| model | 12 m blocks: bins below 10⁴ m² | bins at or above 10⁴ m² | bins where the model's median is above the lidar's | 2 m version (Table 1): bins below 10⁴ m² | bins at or above 10⁴ m² | bins where the model's median is above the lidar's |",
          "|---|---|---|---|---|---|---|"]
    for k in ORDER[1:]:
        t, o = rec["table"][k], rec["table_2m"][k]
        md.append(f"| {SHORT[k]} | {cell(t, 'below')} | {cell(t, 'above')} | {t['n_bins_model_above_lidar']} of {t['n_shared_bins']} | {cell(o, 'below')} | {cell(o, 'above')} | {o['n_bins_model_above_lidar']} of {o['n_shared_bins']} |")
    open(out_path("a35f", "table.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    for k in ORDER:
        print(k, "bins:", " ".join(f"{b_['area_mid_m2']:.0f}:{b_['median']:.3f}({b_['n']})" for b_ in rec["per_surface"][k]["bins"]), flush=True)


def figure() -> str:
    from a27_common import table1
    from a28_common import c_star
    from scipy.stats import gaussian_kde
    rec = load_json(out_path("a35f", "sa12.json"))
    B = np.load(out_path("a35f", "blocks.npz"))
    hd = load_json(out_path("a35e", "final.json"))["sets"]
    per = rec["per_surface"]
    C = c_star()
    t1 = table1()
    x_lo, x_hi = 100.0, 1.5 * max(per[k]["area_max_m2"] for k in ORDER)
    meds = [b["median"] for k in ORDER for b in per[k]["bins"]] + [hd[k]["slope_q"][2] for k, _s, _n in HEADS]
    y_lo, y_hi = 0.02, 1.5 * max(meds)
    gx, gy = np.linspace(np.log10(x_lo), np.log10(x_hi), 220), np.linspace(np.log10(y_lo), np.log10(y_hi), 220)
    X, Y = np.meshgrid(gx, gy)
    kde = gaussian_kde(np.vstack([np.log10(B["LID_area"]), np.log10(B["LID_slope"])]))
    D = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
    v = np.sort(D.ravel())[::-1]
    cum = np.cumsum(v) / v.sum()
    lev = [float(v[np.searchsorted(cum, f)]) for f in FRACS] + [float(v[0]) * 1.001]
    D = np.where(10 ** X >= 250.0, D, np.nan)                 # no block with a slope has under 288 m2; 250 m2 is the lower edge of its bin
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10.5, "legend.fontsize": 8.5})
    fig, ax = plt.subplots(figsize=(9.0, 6.2))
    cf = ax.contourf(10 ** X, 10 ** Y, D, levels=lev, colors=["0.92", "0.84", "0.74", "0.62"], zorder=1)
    first = True
    for run in runs12(per["LID"]["bins"]):
        ra, rm, _l, _h = xy(run)
        ax.plot(ra, rm, color="k", lw=1.0, marker="." if len(run) == 1 else None, ms=3, zorder=5, label="real landscape, median" if first else None)
        first = False
    for k in ORDER[1:]:
        first = True
        for run in runs12(per[k]["bins"]):
            ra, rm, _l, _h = xy(run)
            ax.plot(ra, rm, color=COL[k], lw=2.0, marker="o" if len(run) == 1 else None, ms=3, zorder=4, label=f"{SHORT[k]}, median" if first else None)
            first = False
    xs = np.geomspace(x_lo, x_hi, 100)
    ax.plot(xs, np.sqrt(C / xs), color="k", lw=0.9, ls="--", zorder=3, label=f"head rule, area × slope² = {C:,.0f} m²")
    ax.plot(t1["A"], t1["tan"], ls="none", marker="o", ms=3.4, mfc="k", mec="w", mew=0.4, zorder=6, label=f"Montgomery and Dietrich field heads ({t1['A'].size}), their Table 1")
    for code, base, name in HEADS:
        r = hd[code]
        (a25, a50, a75), (s25, s50, s75) = r["area_q"], r["slope_q"]
        op = code == "ADP"
        ax.errorbar(a50, s50, xerr=[[a50 - a25], [a75 - a50]], yerr=[[s50 - s25], [s75 - s50]], marker=MARK[base], ms=13 if code == "LID" else 9.5, mfc="w" if op else COL[base], mec=COL[base] if op else "w",
                    mew=2.0 if op else 1.2, ecolor=COL[base], elinewidth=1.8, capsize=3, ls="none", zorder=7 if code == "LID" else 8, label=f"{name} ({r['n']}): median, 25th to 75th")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel("drainage area of the 12 m block (m²)")
    ax.set_ylabel("slope of the 12 m block (m/m)")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    cb = fig.colorbar(cf, ax=ax, pad=0.02, fraction=0.045, ticks=lev[:4])
    cb.ax.set_yticklabels([f"{int(f * 100)} %" for f in FRACS])
    cb.set_label("real landscape: share of its blocks' density enclosed")
    ax.set_title("At the head rule's 12 m scale, do the models' slopes and heads follow the real landscape and the field heads?", pad=10)
    fig.tight_layout()
    leg = fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.47, 0.0), ncol=2, frameon=False)
    what = (f"On 12 m blocks inside the study area: the real landscape's blocks (grey; {per['LID']['n_used']:,}) and its median slope by area (black line), each model's median slope (colored lines), "
            "Montgomery and Dietrich's field heads (black points), and the median and 25th to 75th percentile of each set of rule-made heads (markers). "
            "The smallest area a block can have is 144 m²; such a block has no block upslope and so no slope, and the smallest drawn is 288 m².")
    fig.canvas.draw()
    y0 = leg.get_window_extent().transformed(fig.transFigure.inverted()).y0
    fig.text(0.01, y0 - 0.02, f"What it shows: {what}", ha="left", va="top", fontsize=8.5, wrap=True, transform=fig.transFigure)
    fig.savefig(os.path.join(FIG_DIR, FIG), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    dump({FIG: what}, out_path("a35f", "caption.json"))
    print(FIG, "|", what, flush=True)
    return what


def main() -> None:
    slurm_record(os.path.dirname(out_path("a35f", "x")))
    print("ESTIMATE a35f_sa_12m: four stored surfaces, four 12 m block routings (seconds each), a kernel density of about 14,000 blocks on a 220 x 220 grid, one figure: about 3 min on 2 CPUs.", flush=True)
    if "--fig-only" not in sys.argv:
        compute()
    figure()


if __name__ == "__main__":
    main()
