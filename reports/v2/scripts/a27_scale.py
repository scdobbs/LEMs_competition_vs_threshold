#!/usr/bin/env python3
"""Addendum 27, Part B step 1 (directive section 3): which grid scale reproduces M&D's own head measurements?

The full-site 1 m lidar is block-meaned to each size of BLOCKS, filled and D8-routed over the full site. At each of the 64 mapped
heads (Steve's picks) the M&D-style measurement is taken (head cell = the largest-area cell within one cell of the pick's cell; A
its D8 area; S the slope over the first >= 10 m of the largest-area donor chain above it; 20 m as the sensitivity) and compared
with M&D Table 1 on four items; the scale rule of the directive picks b*. Outputs <run>/scale/scale.json, picks.parquet and, for
every block size, the filled surface, D8, A and S cropped to the Addendum 23 domain box (lidar_b<b>.npz).
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a21_common import picks as picks_csv  # noqa: E402
from a21_common import sha256_file  # noqa: E402
from a23_common import FULL_ORIGIN, HEADS_CSV, dump, json_ready, load_json, slurm_record  # noqa: E402
from a23_common import out_path as a23_out  # noqa: E402
from a26_grids import read_full_filled  # noqa: E402
from a27_common import (  # noqa: E402
    BLOCKS,
    MD_EQ10_B,
    MD_MEDIAN_AREA,
    MD_MEDIAN_T,
    N_BOOT,
    PICKS_SHA256_HEAD,
    PICKS_SHA256_TAIL,
    SEED27,
    SLOPE_REACH_M,
    SLOPE_REACH_SENS_M,
    head_cell,
    loglog_b,
    md_products,
    out_path,
    table1,
    upslope_slope,
)


def items(A: np.ndarray, S: np.ndarray, t1: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, Any]:
    T = A * np.where(S > 0, S, 0.0) ** 2
    okA = np.isfinite(A)
    q25, q50, q75 = (float(np.percentile(A[okA], q)) for q in (25, 50, 75))
    t_iqr = float(np.percentile(t1["A"], 75) / np.percentile(t1["A"], 25))
    b, la = loglog_b(A, S)
    n = A.size
    bs = np.array([loglog_b(A[i], S[i])[0] for i in (rng.integers(0, n, n) for _ in range(N_BOOT))])
    okT = np.isfinite(T)
    med_ratio = q50 / MD_MEDIAN_AREA
    iqr_ratio = (q75 / q25) / t_iqr
    score = abs(np.log10(med_ratio)) + abs(np.log10(iqr_ratio)) + abs(b - MD_EQ10_B) / MD_EQ10_B
    return {"n": int(n), "n_S_positive": int(np.sum(np.isfinite(S) & (S > 0))), "n_no_slope": int(np.sum(~np.isfinite(S))), "area_q25": q25, "area_median": q50, "area_q75": q75,
            "median_ratio": med_ratio, "iqr_ratio_area": q75 / q25, "iqr_ratio_table1": t_iqr, "iqr_ratio_over_table1": iqr_ratio, "b": b, "log10_a": la,
            "b_ci68": [float(np.nanpercentile(bs, 16)), float(np.nanpercentile(bs, 84))], "b_ci95": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
            "T_median": float(np.median(T[okT])), "T_q25": float(np.percentile(T[okT], 25)), "T_q75": float(np.percentile(T[okT], 75)), "T_median_over_table1": float(np.median(T[okT]) / MD_MEDIAN_T),
            "S_median": float(np.nanmedian(S)), "score_terms": [float(abs(np.log10(med_ratio))), float(abs(np.log10(iqr_ratio))), float(abs(b - MD_EQ10_B) / MD_EQ10_B)], "score": float(score)}


def main() -> None:
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("scale", "x")))
    sha = sha256_file(HEADS_CSV)
    assert sha.startswith(PICKS_SHA256_HEAD) and sha.endswith(PICKS_SHA256_TAIL), f"picks checksum {sha}"
    pk = picks_csv()
    xs, ys = np.array([q["x"] for q in pk]), np.array([q["y"] for q in pk])
    x0, y1 = FULL_ORIGIN
    r1, c1 = np.floor(y1 - ys).astype(int), np.floor(xs - x0).astype(int)
    box = load_json(a23_out("domain", "domain.json"))["box"]
    (fr0, fr1), (fc0, fc1) = box["full_rows"], box["full_cols"]
    t1 = table1()
    assert t1["A"].size == 63 and abs(np.median(t1["A"]) - MD_MEDIAN_AREA) < 1e-9 and abs(np.median(t1["T"]) - MD_MEDIAN_T) < 5.0, (np.median(t1["A"]), np.median(t1["T"]))
    tb, tla = loglog_b(t1["A"], t1["tan"])
    Z = read_full_filled()
    print(f"full-site lidar {Z.shape}, {np.isfinite(Z).sum():,} valid cells; picks sha256 {sha[:8]}...{sha[-6:]}; Table 1: median A {np.median(t1['A']):.0f}, IQR ratio "
          f"{np.percentile(t1['A'], 75) / np.percentile(t1['A'], 25):.3f}, median T {np.median(t1['T']):.0f}, OLS b {tb:.3f} (eq. 10: {MD_EQ10_B}) [{time.time() - t0:.0f} s]", flush=True)
    rows: list[dict[str, Any]] = []
    rec: dict[str, Any] = {"blocks": list(BLOCKS), "table1": {"n": 63, "area_median": float(np.median(t1["A"])), "area_q25": float(np.percentile(t1["A"], 25)), "area_q75": float(np.percentile(t1["A"], 75)),
                                                              "iqr_ratio_area": float(np.percentile(t1["A"], 75) / np.percentile(t1["A"], 25)), "T_median": float(np.median(t1["T"])),
                                                              "T_q25": float(np.percentile(t1["T"], 25)), "T_q75": float(np.percentile(t1["T"], 75)), "b_ols": tb, "log10_a_ols": tla, "b_eq10": MD_EQ10_B,
                                                              "L_median": float(np.median(t1["L"])), "L_q25": float(np.percentile(t1["L"], 25)), "L_q75": float(np.percentile(t1["L"], 75)),
                                                              "tan_median": float(np.median(t1["tan"]))},
                           "picks_sha256": sha, "per_block": {}, "per_block_reach20": {}}
    # the numba fill against the package's fill, on the 24 m full-site grid
    from a21_common import coarse_grid
    from a27_common import coarse_fast
    g_ref, g_fast = coarse_grid(Z, 24, 1.0), coarse_fast(Z, 24)
    rec["fill_check_24m"] = {"max_abs_dZf": float(np.nanmax(np.abs(g_ref["Zf"] - g_fast["Zf"]))), "FD_equal": bool(np.array_equal(g_ref["FD"], g_fast["FD"])),
                             "A_equal": bool(np.array_equal(np.nan_to_num(g_ref["A"]), np.nan_to_num(g_fast["A"])))}
    print(f"fill check at 24 m: {rec['fill_check_24m']} [{time.time() - t0:.0f} s]", flush=True)
    assert rec["fill_check_24m"]["FD_equal"] and rec["fill_check_24m"]["A_equal"], "the numba fill and the package fill route differently"
    for b in BLOCKS:
        tb0 = time.time()
        P = md_products(Z, b, SLOPE_REACH_M, with_M=False)
        S20 = upslope_slope(P["Zf"], P["A"], P["FD"], float(b), SLOPE_REACH_SENS_M)["S"]
        A, S = P["A"], P["S"]
        hr, hc = np.zeros(64, dtype=int), np.zeros(64, dtype=int)
        for i in range(64):
            hr[i], hc[i] = head_cell(A, r1[i] // b, c1[i] // b)
        Ap, Sp, S20p = A[hr, hc], S[hr, hc], S20[hr, hc]
        for i in range(64):
            rows.append({"b": b, "pick_id": pk[i]["pick_id"], "pick_R": int(r1[i] // b), "pick_C": int(c1[i] // b), "head_R": int(hr[i]), "head_C": int(hc[i]), "A": float(Ap[i]), "S": float(Sp[i]),
                         "S20": float(S20p[i]), "L_slope": float(P["L"][hr[i], hc[i]]), "short": bool(P["short"][hr[i], hc[i]]), "T": float(Ap[i] * max(Sp[i], 0.0) ** 2) if np.isfinite(Sp[i]) else np.nan,
                         "A_pick_cell": float(A[r1[i] // b, c1[i] // b])})
        rec["per_block"][str(b)] = items(Ap, Sp, t1, np.random.default_rng(SEED27))
        rec["per_block_reach20"][str(b)] = items(Ap, S20p, t1, np.random.default_rng(SEED27))
        # the crop to the domain box (two coarse cells of margin), for the later steps
        R0, R1, C0, C1 = max(fr0 // b - 2, 0), min(-(-fr1 // b) + 2, A.shape[0]), max(fc0 // b - 2, 0), min(-(-fc1 // b) + 2, A.shape[1])
        np.savez_compressed(out_path("scale", f"lidar_b{b}.npz"), Zf=P["Zf"][R0:R1, C0:C1].astype(np.float32), FD=P["FD"][R0:R1, C0:C1], A=A[R0:R1, C0:C1].astype(np.float32),
                            S=S[R0:R1, C0:C1].astype(np.float32), S20=S20[R0:R1, C0:C1].astype(np.float32), T=P["T"][R0:R1, C0:C1].astype(np.float32), R0=R0, C0=C0, b=b)
        q = rec["per_block"][str(b)]
        print(f"b {b:>2} m: grid {A.shape}; median A {q['area_median']:.0f} ({q['median_ratio']:.2f} x), IQR ratio {q['iqr_ratio_area']:.2f} ({q['iqr_ratio_over_table1']:.2f} x Table 1's), "
              f"b {q['b']:.2f} (68 % {q['b_ci68'][0]:.2f}-{q['b_ci68'][1]:.2f}), median A S^2 {q['T_median']:.0f}, S median {q['S_median']:.3f}; score {q['score']:.3f} "
              f"(20 m slope: {rec['per_block_reach20'][str(b)]['score']:.3f}); no slope {q['n_no_slope']}, S <= 0 {64 - q['n_no_slope'] - q['n_S_positive']} [{time.time() - tb0:.0f} s]", flush=True)
        del P
    for key in ("per_block", "per_block_reach20"):
        sc = {b: rec[key][str(b)]["score"] for b in BLOCKS}
        best = min(sc, key=sc.get)
        rec["chosen" if key == "per_block" else "chosen_reach20"] = {"b_star": best, "score": sc[best], "score_12": sc[12], "ratio_12_to_best": sc[12] / sc[best] if sc[best] > 0 else None,
                                                                    "twelve_within_10pct": bool(sc[12] <= 1.1 * sc[best]), "C_star": rec[key][str(best)]["T_median"]}
    dump(json_ready(rec), out_path("scale", "scale.json"))
    pd.DataFrame(rows).to_parquet(out_path("scale", "picks.parquet"), index=False)
    c = rec["chosen"]
    print(f"S-1: b* = {c['b_star']} m, score {c['score']:.3f}; 12 m score {c['score_12']:.3f} ({'within' if c['twelve_within_10pct'] else 'not within'} 10 %); C* = {c['C_star']:.1f} m2; "
          f"with the 20 m slope b* = {rec['chosen_reach20']['b_star']} m [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
