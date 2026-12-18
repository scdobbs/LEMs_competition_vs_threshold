#!/usr/bin/env python3
"""Addendum 39, paste a39-2: the "routed-area" slope-area measure on stored surfaces. No solve.

The measure (the same rule for every surface, the lidar included):
  - drainage area: D8 area from a23_common.fill_and_route on the surface's own UNSMOOTHED 1 m grid (everything outside the domain
    missing). This is the routine that made the lidar's stored area, which the steady solves use. It is also the area of the
    stored "1 m" version;
  - slope: the steepest slope of the 2 m-smoothed surface (a35_compute.steepest_slope after a23_common.gaussian_smooth_nan,
    sigma 2 m), exactly as the stored "2 m" version;
  - cells, bins (0.1 decade, at least 50 cells), and the factors below and at or above 1e4 m2: a35_compute.binned and
    table_numbers, unchanged.
So routed-area is the stored 1 m version's area with the stored 2 m version's slope. Beside it the script recomputes the 2 m
version (area from the smoothed surface) and stops if its bins are not the stored ones; the count of cells that change bins is
taken against that version.

Surfaces:
  TTV      a35_compute.surfaces: LID, AD, LS71, NL71 (Addendum 35).
  AP, GM   a38_measure.surfaces: LID, AD, LS, NL (scored passes), at AP also NLD; and NLS, the Addendum 39 S_c test (scored pass).
Outputs <A39 run>/routed/<site>/{sa.json, hist.npz} in the layout of the stored sa.json files (version name "routed"), so the
Addendum 35 and 38 figure code can draw from them.

  --site S     compute (in a job)
  --tables     print the report's tables and readings from the stored JSON (light)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a38_common import dump, json_ready, load_json, slurm_record  # noqa: E402
from a38_common import out_path as a38_out  # noqa: E402
from a39_common import DIP_BINS, NAME, out_path  # noqa: E402

VER = "routed"
RANGE = (200.0, 1.0e4)                    # paste a39-2 item 1: cells in 200 to 10,000 m2
KEYS = {"TTV": ("LID", "AD", "LS71", "NL71"), "AP": ("LID", "AD", "LS", "NL", "NLD", NAME), "GM": ("LID", "AD", "LS", "NL", NAME)}
LS_KEY = {"TTV": "LS71", "AP": "LS", "GM": "LS"}
NL_KEY = {"TTV": "NL71", "AP": "NL", "GM": "NL"}
LABEL = {"LID": "real landscape", "AD": "AD model", "LS71": "linear split", "NL71": "nonlinear split", "LS": "linear split", "NL": "nonlinear split", "NLD": "nonlinear split, D 0.0033",
         NAME: "nonlinear split, S_c test"}
R1_BINS, R1_REF, R1_TOL = (26, 27), (23, 24, 29), 0.15
R2_TOL = 0.05
SPLIT_BIN = 40


def load(site: str) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    """The domain, the surfaces, and the stored slope-area record(s) keyed by surface."""
    if site == "TTV":
        import a35_compute
        from a23_common import load_domain
        from a35_common import out_path as a35_out
        dom = load_domain()
        Zs = a35_compute.surfaces(dom)
        st = load_json(a35_out("sa", "sa.json"))
        return dom, Zs, {k: st for k in Zs}
    import a38_measure
    import a39_measure
    from a38_parta import model_domain
    dom = model_domain(site)
    Z38, _ = a38_measure.surfaces(site, dom)
    Z39, _ = a39_measure.surfaces(site, dom)
    Zs = {k: Z38[k] for k in KEYS[site] if k in Z38}
    Zs[NAME] = Z39[NAME]
    s38, s39 = load_json(a38_out("partb", site, "sa.json")), load_json(out_path("partb", site, "sa.json"))
    return dom, Zs, {k: (s39 if k == NAME else s38) for k in Zs}


def compute(site: str) -> None:
    from a23_common import fill_and_route, gaussian_smooth_nan
    from a35_common import HIST_A, HIST_S, SMOOTH_M
    from a35_compute import bin_index, binned, lidar_check, steepest_slope, table_numbers
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("routed", site, "x")))
    dom, Zs, stored = load(site)
    assert tuple(Zs) == KEYS[site], (tuple(Zs), KEYS[site])
    cells = dom["poly"] & dom["domain"]
    ea = np.arange(HIST_A[0], HIST_A[1] + 1e-9, HIST_A[2])
    es = np.arange(HIST_S[0], HIST_S[1] + 1e-9, HIST_S[2])
    per: dict[str, Any] = {}
    hist: dict[str, np.ndarray] = {"edges_log10_area": ea, "edges_log10_slope": es}
    for k, Zk in Zs.items():
        Z = np.where(dom["domain"], Zk, np.nan)
        A1 = fill_and_route(Z, 1.0)["A"]                       # unsmoothed surface: the routed area
        Z2 = gaussian_smooth_nan(Z, SMOOTH_M)
        A2 = fill_and_route(Z2, 1.0)["A"]                      # smoothed surface: the area of the stored 2 m version
        S2 = steepest_slope(Z2)
        okS = cells & np.isfinite(S2) & (S2 > 0)
        okr, ok2 = okS & np.isfinite(A1), okS & np.isfinite(A2)
        b_r, b_2 = binned(A1[okr], S2[okr]), binned(A2[ok2], S2[ok2])
        st2 = stored[k]["versions"]["2m"]["per_surface"][k]["bins"]
        st1 = stored[k]["versions"]["1m"]["per_surface"][k]["bins"]
        assert b_2 == st2, f"{site} {k}: the recomputed 2 m bins are not the stored ones"
        same_n_1m = {b["bin"]: b["n"] for b in b_r} == {b["bin"]: b["n"] for b in st1}
        both = okr & ok2
        k1, k2 = np.full(Z.shape, -99), np.full(Z.shape, -99)
        k1[both], k2[both] = bin_index(A1[both]), bin_index(A2[both])
        in2 = both & (A2 >= RANGE[0]) & (A2 < RANGE[1])
        inr = both & (A1 >= RANGE[0]) & (A1 < RANGE[1])
        ch = {"n_cells_in_range_2m_version": int(in2.sum()), "n_of_those_in_another_bin": int((in2 & (k1 != k2)).sum()), "n_of_those_out_of_the_range": int((in2 & ~inr).sum()),
              "n_of_those_to_larger_area": int((in2 & (k1 > k2)).sum()), "n_of_those_to_smaller_area": int((in2 & (k1 < k2)).sum()),
              "n_cells_in_range_routed": int(inr.sum()), "n_routed_not_in_range_2m_version": int((inr & ~in2).sum())}
        ch["share_in_another_bin"] = ch["n_of_those_in_another_bin"] / max(ch["n_cells_in_range_2m_version"], 1)
        H, _, _ = np.histogram2d(np.log10(A1[okr]) + 1e-9, np.log10(S2[okr]), bins=[ea, es])
        hist[f"{VER}_{k}"] = H.astype(np.int32)
        per[k] = {"name": LABEL[k], "n_cells": int(okr.sum()), "bins": b_r, "bin_change": ch, "bin_counts_equal_the_stored_1m_version": bool(same_n_1m)}
        print(site, k, "bins", len(b_r), ch, "counts as 1 m version:", same_n_1m, f"[{time.time() - t0:.0f} s]", flush=True)
    tab = {k: table_numbers(per[k]["bins"], per["LID"]["bins"]) for k in Zs if k != "LID"}
    for t in tab.values():
        for part in ("below", "above"):
            v = t[part]["median_abs_dlog10"]
            t[part]["factor"] = float(10 ** v) if v is not None else None
    rec = {"site": site, "measure": "area: fill_and_route on the unsmoothed surface; slope: steepest slope of the 2 m-smoothed surface", "range_m2": list(RANGE),
           "versions": {VER: {"smoothing_m": SMOOTH_M, "per_surface": per, "lidar_check": lidar_check(per["LID"]["bins"]), "table": tab}}, "used": VER}
    dump(json_ready(rec), out_path("routed", site, "sa.json"))
    np.savez_compressed(out_path("routed", site, "hist.npz"), **hist)
    print(site, "table", {k: (t["below"]["factor"], t["above"]["factor"]) for k, t in tab.items()}, f"done [{time.time() - t0:.0f} s]", flush=True)


def stored_factor(site: str, k: str, ver: str, part: str) -> float:
    if site == "TTV":
        from a35_common import out_path as a35_out
        t = load_json(a35_out("sa", "sa.json"))["versions"][ver]["table"][k][part]
        return float(10 ** t["median_abs_dlog10"])
    s = load_json(out_path("partb", site, "sa.json")) if k == NAME else load_json(a38_out("partb", site, "sa.json"))
    return float(s["versions"][ver]["table"][k][part]["factor"])


def stored_bins(site: str, k: str, ver: str) -> dict[int, dict[str, Any]]:
    if site == "TTV":
        from a35_common import out_path as a35_out
        s = load_json(a35_out("sa", "sa.json"))
    else:
        s = load_json(out_path("partb", site, "sa.json")) if k == NAME else load_json(a38_out("partb", site, "sa.json"))
    return {b["bin"]: b for b in s["versions"][ver]["per_surface"][k]["bins"]}


def tables() -> None:
    out: dict[str, Any] = {}
    for site in ("TTV", "AP", "GM"):
        r = load_json(out_path("routed", site, "sa.json"))["versions"][VER]
        per, tab = r["per_surface"], r["table"]
        print(f"\n**{site}: slope–area factors.**\n\n| surface | A < 10⁴ m²: 2 m (stored) | routed-area | 1 m (stored) | A ≥ 10⁴ m²: 2 m (stored) | routed-area | 1 m (stored) |\n|---|---|---|---|---|---|---|")
        for k in KEYS[site][1:]:
            print(f"| {LABEL[k]} | " + " | ".join(f"{v:.2f}" for v in (stored_factor(site, k, "2m", "below"), tab[k]["below"]["factor"], stored_factor(site, k, "1m", "below"),
                                                                         stored_factor(site, k, "2m", "above"), tab[k]["above"]["factor"], stored_factor(site, k, "1m", "above"))) + " |")
        print(f"\n**{site}: cells that change bins.**\n\n| surface | cells in 200 to 10,000 m² (2 m version) | in another bin under routed-area | share | of those: out of the range | cells in the range under routed-area |\n|---|---|---|---|---|---|")
        for k in KEYS[site]:
            c = per[k]["bin_change"]
            print(f"| {LABEL[k]} | {c['n_cells_in_range_2m_version']:,} | {c['n_of_those_in_another_bin']:,} | {100 * c['share_in_another_bin']:.0f} % | {c['n_of_those_out_of_the_range']:,} | {c['n_cells_in_range_routed']:,} |")
        nl = NL_KEY[site]
        bl, bn = {b["bin"]: b for b in per["LID"]["bins"]}, {b["bin"]: b for b in per[nl]["bins"]}
        s2l, s2n = stored_bins(site, "LID", "2m"), stored_bins(site, nl, "2m")
        print(f"\n**{site}: dip bins.** Count; median slope.\n\n| drainage area (m²) | lidar, routed-area | nonlinear split, routed-area | nonlinear ÷ lidar | lidar, 2 m (stored) | nonlinear split, 2 m (stored) |\n|---|---|---|---|---|---|")
        for q in DIP_BINS:
            cell = lambda b: f"{b[q]['n']:,}; {b[q]['median']:.3f}" if q in b else "under 50 cells"  # noqa: E731
            ratio = f"{bn[q]['median'] / bl[q]['median']:.2f}" if q in bn and q in bl else ""
            print(f"| {10 ** (q * 0.1):,.0f} to {10 ** ((q + 1) * 0.1):,.0f} | {cell(bl)} | {cell(bn)} | {ratio} | {cell(s2l)} | {cell(s2n)} |")
        # ---- readings
        res: dict[str, Any] = {}
        for k in KEYS[site][1:]:
            if not k.startswith("N"):
                continue
            b = {x["bin"]: x["median"] for x in per[k]["bins"]}
            if all(q in b for q in R1_BINS + R1_REF):
                ref = float(np.mean([b[q] for q in R1_REF]))
                ref2 = 0.5 * (0.5 * (b[23] + b[24]) + b[29])
                res[f"R1_{k}"] = {"ref": ref, "ratios": [b[q] / ref for q in R1_BINS], "holds": bool(all(abs(b[q] / ref - 1) <= R1_TOL for q in R1_BINS)), "ratios_other_mean": [b[q] / ref2 for q in R1_BINS],
                                  "lowest_bin_200_1000": min((b[q] / ref, q) for q in DIP_BINS if q in b)}
            else:
                res[f"R1_{k}"] = {"holds": None, "missing_bins": [q for q in R1_BINS + R1_REF if q not in b]}
        mv = {q: bl[q]["median"] / s2l[q]["median"] - 1 for q in bl if q in s2l and q < SPLIT_BIN}
        worst = max(mv, key=lambda q: abs(mv[q]))
        res["R2"] = {"n_bins": len(mv), "largest_move": mv[worst], "at_bin_lo_m2": 10 ** (worst * 0.1), "n_bins_over_tol": int(sum(abs(v) >= R2_TOL for v in mv.values())), "median_abs_move": float(np.median(np.abs(list(mv.values())))),
                     "holds": bool(all(abs(v) < R2_TOL for v in mv.values())), "bins_only_in_one": sorted(set(q for q in bl if q < SPLIT_BIN) ^ set(q for q in s2l if q < SPLIT_BIN)),
                     "moves_pct": {f"{10 ** (q * 0.1):.0f}": round(100 * v, 1) for q, v in sorted(mv.items())}}
        f = {k: tab[k]["below"]["factor"] for k in tab}
        res["order_below"] = {"nonlinear": f[nl], "linear": f[LS_KEY[site]], "AD": f["AD"], "nonlinear_below_linear": bool(f[nl] < f[LS_KEY[site]])}
        res["lidar_check"] = {q: r["lidar_check"][q] for q in ("pass", "peak_area_mid_m2", "peak_over_lowest", "highest_over_peak")}
        out[site] = res
        print()
        for q, v in res.items():
            print(site, q, v)
    dump(json_ready(out), out_path("routed", "readings.json"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--site", choices=["TTV", "AP", "GM"])
    p.add_argument("--tables", action="store_true")
    a = p.parse_args()
    if a.tables:
        tables()
    else:
        compute(a.site)


if __name__ == "__main__":
    main()
