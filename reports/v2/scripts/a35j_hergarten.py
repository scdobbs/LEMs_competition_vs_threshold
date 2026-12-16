#!/usr/bin/env python3
"""Paste a35-11 (16 December): Hergarten's fix with nonlinear creep (Addendum 37, A_c = 5,000 m2, 1 m, S_c 0.50) measured exactly
as the four Addendum 35 surfaces were. Stored surface only; no solve; 2 CPUs.

Surface: <A37 run>/solve2/H5000_dx1_last.npz. Before anything is measured the record beside it must say: status done, target
reached, the last step accepted at S_c 0.50 by the direct solver (paste a37-4), U, K0, m and D equal to the Addendum 35 values,
and the surface must lie on the Addendum 35 lattice (same shape, finite exactly on the domain).

  1. Slope against area: a35_compute.stage_sa's steps on this surface (at 1 m and smoothed at 2 m), compared with the stored
     lidar bins by a35_compute.table_numbers. The lidar's 2 m bins are recomputed first and must equal the stored ones.
  2. Heads: the area x slope2 rule at C* on 12 m blocks applied to the surface itself (a27_heads.mask_from_surface), heads counted
     inside the study area, as for the AD and the linear split surfaces. Flow-path distances to the 67 mapped heads
     (a33_common.FlowDistance), hit rate, accuracy and F at 25, 50, 100 m (a33b_hitrate.rates, a34c_heads.fscore), the all-heads
     misfit and median pair distance (a33_common.pair_misfit, pairs from the larger set as in a34e_one_surface).
     Check row only: the same heads after the nonlinear split model's minimum-area cut (a32_common.apply_min_area).
  3. Each head read at the 12 m block it sits in, unsnapped (a35e_heads_final's reading), with the share of the field heads'
     density enclosed by the contour through the median.

Writes <A35 run>/hergarten/{hn.json, hn.npz}.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a35_common import BIN_DEC, HIST_A, HIST_S, SMOOTH_M, X_M, out_path  # noqa: E402
from a23_common import RESULTS_ROOT, dump, fill_and_route, gaussian_smooth_nan, json_ready, load_json, slurm_record  # noqa: E402

KEY = "HN"
PLAIN = "Hergarten's fix, nonlinear creep"
A37_RUN = os.environ.get("A37_RUN", "20261214T185437Z_a37_ttv_hergarten_nonlinear")
A_C = 5000.0
PARAMS = {"U": 6.5e-5, "m": 0.33, "D": 0.004643, "ks": 4.859, "S_c": 0.5}


def hergarten_surface(dom: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """The paste a37-4 surface on the Addendum 35 lattice, with the checks of the module docstring."""
    base = os.path.join(RESULTS_ROOT, A37_RUN, "solve2")
    r = load_json(os.path.join(base, "H5000_dx1.json"))
    L = np.load(os.path.join(base, "H5000_dx1_last.npz"))
    last = [s for s in r["steps"] if s["verdict"] != "failed"][-1]
    assert r["status"] == "done" and r["reached_target"] and r["A_c"] == A_C and r["dx"] == 1, (r["status"], r["reached_target"], r["A_c"])
    assert float(L["S_c"]) == last["S_c"] == r["last_accepted_S_c"] == PARAMS["S_c"], (float(L["S_c"]), last["S_c"])
    assert last["verdict"] == "accepted" and last["linear"] == "direct" and last["job"] == "56066561", (last["verdict"], last.get("linear"), last.get("job"))
    assert abs(r["U"] / PARAMS["U"] - 1) < 1e-12 and r["m"] == PARAMS["m"] and abs(r["D"] / PARAMS["D"] - 1) < 1e-4 and abs(r["ks"] / PARAMS["ks"] - 1) < 1e-4 and abs(r["K0"] * r["ks"] / r["U"] - 1) < 1e-12
    Z = L["Z"].astype(float)
    assert Z.shape == tuple(dom["shape"]), (Z.shape, dom["shape"])
    assert np.array_equal(np.isfinite(Z), dom["domain"]), "the surface is not finite exactly on the Addendum 35 domain"
    info = {"file": os.path.join(base, "H5000_dx1_last.npz"), "S_c": float(L["S_c"]), "job": last["job"], "linear": last["linear"], "n_iter": last["n_iter"], "rel_residual": last["rel_residual"],
            "mass_rel_error": last["mass_rel_error"], "n_clipped": last["clip"]["n_clipped"], "A_c": r["A_c"], "U": r["U"], "K0": r["K0"], "ks": r["ks"], "m": r["m"], "D": r["D"], "n_channel": r["n_channel"],
            "n_cells_equal_to_lidar": int(np.sum(Z[dom["domain"]] == dom["Z"][dom["domain"]])),
            "n_domain_cells_lidar_area_at_least_A_c": int(np.sum(dom["domain"] & (dom["A"] >= A_C)))}
    return Z, info


def sa_one(dom: dict[str, Any], Zin: np.ndarray, sigma: float) -> tuple[dict[str, Any], np.ndarray]:
    """One surface's part of a35_compute.stage_sa, line for line."""
    from a35_compute import binned, steepest_slope
    cells = dom["poly"] & dom["domain"]
    ea = np.arange(HIST_A[0], HIST_A[1] + 1e-9, HIST_A[2])
    es = np.arange(HIST_S[0], HIST_S[1] + 1e-9, HIST_S[2])
    Z = np.where(dom["domain"], Zin, np.nan)
    if sigma > 0:
        Z = gaussian_smooth_nan(Z, sigma)
    fr = fill_and_route(Z, 1.0)
    S = steepest_slope(Z)
    ok = cells & np.isfinite(fr["A"]) & np.isfinite(S) & (S > 0)
    A, Sv = fr["A"][ok], S[ok]
    b = binned(A, Sv)
    H, _, _ = np.histogram2d(np.log10(A) + 1e-9, np.log10(Sv), bins=[ea, es])
    return ({"n_cells": int(ok.sum()), "n_cells_slope_not_positive": int((cells & np.isfinite(S) & ~(S > 0)).sum()), "n_filled_cells_in_study_area": int((cells & (fr["Zf"] > Z + 1e-9)).sum()),
             "area_max_m2": float(A.max()), "slope_max": float(Sv.max()), "slope_min": float(Sv.min()), "n_outside_histogram": int(ok.sum() - H.sum()), "bins": b}, H.astype(np.int32))


def main() -> None:
    from a24_common import load_box
    from a27_common import md_products
    from a27_heads import mask_from_surface
    from a28_common import B_STAR, c_star
    from a29_hollow import load_a28_field
    from a32_common import apply_min_area
    from a33_common import FlowDistance, channel_tops, pair_misfit
    from a33b_hitrate import N_MAPPED, rates
    from a34c_heads import fscore
    from a34d_loops import out_path as du71
    from a35_compute import table_numbers
    from a35d_heads_area_slope import quart
    from a35e_heads_final import field_density
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("hergarten", "x")))
    print("ESTIMATE a35j_hergarten: fill and D8 on three 5.4 million cell grids (a35_compute did eight, with four head rules, in 6 min 19 s), one head rule, one distance matrix: about 4 min on 2 CPUs.", flush=True)
    dom = load_box()
    ny, nx = dom["shape"]
    Z, info = hergarten_surface(dom)
    print("surface", info, f"[{time.time() - t0:.0f} s]", flush=True)
    rec: dict[str, Any] = {"key": KEY, "name": PLAIN, "surface": info}
    arr: dict[str, np.ndarray] = {}

    # ---- 1. slope against area
    sa = load_json(out_path("sa", "sa.json"))
    assert sa["used"] == "2m"
    chk, _H = sa_one(dom, dom["Z"], SMOOTH_M)
    assert chk["bins"] == json_ready(sa["versions"]["2m"]["per_surface"]["LID"]["bins"]), "the stored lidar bins (2 m) are not reproduced"
    print(f"the stored lidar bins at 2 m are reproduced exactly ({len(chk['bins'])} bins) [{time.time() - t0:.0f} s]", flush=True)
    rec["sa"] = {"lidar_bins_reproduced": True, "used": sa["used"], "versions": {}}
    for ver, sigma in (("1m", 0.0), ("2m", SMOOTH_M)):
        per, H = sa_one(dom, Z, sigma)
        lid = sa["versions"][ver]["per_surface"]["LID"]["bins"]
        num = table_numbers(per["bins"], lid)
        ksplit = int(round(np.log10(1e4) / BIN_DEC))
        lm = {b["bin"]: b["median"] for b in lid}
        sh = [b for b in per["bins"] if b["bin"] in lm]
        num["below"]["n_bins_model_above_lidar"] = int(sum(b["median"] > lm[b["bin"]] for b in sh if b["bin"] < ksplit))
        num["above"]["n_bins_model_above_lidar"] = int(sum(b["median"] > lm[b["bin"]] for b in sh if b["bin"] >= ksplit))
        for part in ("below", "above"):
            v = num[part]["median_abs_dlog10"]
            num[part]["factor"] = None if v is None else float(10 ** v)
        num["others"] = {k: {p: sa["versions"][ver]["table"][k][p]["median_abs_dlog10"] for p in ("below", "above")} for k in ("AD", "LS71", "NL71")}
        rec["sa"]["versions"][ver] = {"smoothing_m": sigma, "per_surface": per, "table": num}
        arr[f"hist_{ver}"] = H
        print(ver, {q: per[q] for q in per if q != "bins"}, f"bins {len(per['bins'])}", "table", num, f"[{time.time() - t0:.0f} s]", flush=True)

    # ---- 2. heads, as the AD and linear split surfaces in a35_compute.stage_heads
    C = c_star()
    b = int(B_STAR)
    poly = (dom["poly"] & dom["domain"]).ravel()
    f, _fz = load_a28_field()
    mapped = f.head_cell_row.to_numpy(dtype=np.int64) * nx + f.head_cell_col.to_numpy(dtype=np.int64)
    assert mapped.size == N_MAPPED
    old = np.load(out_path("heads", "heads.npz"))
    hj = load_json(out_path("heads", "heads.json"))
    assert np.array_equal(old["mapped"], mapped) and hj["C_star"] == C and hj["block_m"] == b
    fd = FlowDistance(dom, mapped)
    res = mask_from_surface(Z, dom, b, C)
    tops = res["seed_rows"].astype(np.int64) * nx + res["seed_cols"]
    heads = tops[poly[tops]]
    Dm = fd.matrix(heads).astype(np.float32).astype(float)
    q = rates(Dm)
    for v in q.values():
        v["F"] = fscore(v["hit_rate"], v["accuracy"])
    src = "model" if heads.size >= N_MAPPED else "mapped"
    pm = pair_misfit(Dm, src)
    mask = res["mask"]
    A1 = dom["A"].ravel()
    rec["heads"] = {"C_star": C, "block_m": b, "x_m": X_M, "n_mapped": int(mapped.size), "n_heads": int(heads.size), "n_heads_whole_domain": int(tops.size), "n_network_cells": int(mask.sum()),
                    "n_network_cells_in_study_area": int((mask.ravel() & poly).sum()), "rates": q, "pairs_from": src, "rms_m": pm["rms_m"], "median_m": pm["median_m"], "n_no_partner": pm["n_no_partner"],
                    "n_heads_no_shared_path": int(np.sum(~np.isfinite(Dm.min(axis=1)))) if heads.size else 0,
                    "lidar_area_at_head_cell_q": quart(A1[heads]), "n_heads_lidar_area_at_least_A_c": int(np.sum(A1[heads] >= A_C))}
    arr |= {"HN_heads": heads, "HN_tops": tops, "HN_mask_bits": np.packbits(mask.ravel()), "HN_within": Dm.min(axis=1) <= X_M, "HN_near_mapped": Dm.min(axis=0)}
    print("heads", {k: v for k, v in rec["heads"].items() if k != "rates"}, q, f"[{time.time() - t0:.0f} s]", flush=True)
    # check row: with the nonlinear split model's minimum-area cut
    a_min = float(load_json(du71("NL71.json"))["A_min_m2"])
    mask2, _cut = apply_min_area(mask, dom, a_min)
    tops2 = channel_tops(mask2, dom)
    heads2 = tops2[poly[tops2]]
    Dm2 = fd.matrix(heads2).astype(np.float32).astype(float)
    q2 = rates(Dm2)
    for v in q2.values():
        v["F"] = fscore(v["hit_rate"], v["accuracy"])
    rec["heads_min_area_check"] = {"A_min_m2": a_min, "n_heads": int(heads2.size), "rates": q2}
    print("check, with the minimum-area cut:", heads2.size, q2["50"], flush=True)

    # ---- 3. the 12 m reading, unsnapped (a35e_heads_final.compute)
    off = tuple(int(v) for v in hj["off"])
    P = md_products(np.where(dom["domain"], Z, np.nan)[off[0]:, off[1]:], b)
    R, Cc = (heads // nx - off[0]) // b, (heads % nx - off[1]) // b
    A, S = P["A"][R, Cc], P["S"][R, Cc]
    fin = np.isfinite(A) & np.isfinite(S)
    aq, sq = quart(np.where(fin, A, np.nan)), quart(np.where(fin, S, np.nan))
    fdn = field_density()
    rec["reading"] = {"n": int(heads.size), "n_no_slope": int((~fin).sum()), "n_slope_not_positive": int(np.sum(fin & ~(S > 0))), "area_q": aq, "slope_q": sq,
                      "T_median": float(np.median(A[fin] * np.where(S[fin] > 0, S[fin], 0.0) ** 2)), "enclosed": fdn["enclosed"](aq[1], sq[1]),
                      "n_area_at_least_A_c": int(np.sum(A[fin] >= A_C)), "share_area_within_factor_2_of_A_c": float(np.mean((A[fin] >= A_C / 2) & (A[fin] <= A_C * 2)))}
    arr |= {"HN_area": A, "HN_slope": S}
    print("reading", rec["reading"], flush=True)
    dump(json_ready(rec), out_path("hergarten", "hn.json"))
    np.savez_compressed(out_path("hergarten", "hn.npz"), **arr)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
