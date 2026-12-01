#!/usr/bin/env python3
"""Addendum 25, Part A (and Part B item 3): the misfit baseline (2.5) and crest sharpness and hillslope steepness (2.4) on every surface.

Surfaces: the lidar, the five Addendum 23 surfaces and, when present (Part B), the eight field-value runs of a25_fit.py. For each:
crest curvature (a) the Addendum 23 11 m quadratic estimator and (b) Heimsath et al.'s 5 m Laplacian, both at the lidar's crest pixels
inside the polygon with the segment bootstrap; (a) on the surface's own crest pixels (sensitivity); the median hillslope gradient
(sigma = 2 m) on the hillslope cells; the U/D check (and the AD incision term on the crests); the curvature-against-gradient relation
on the hillslope cells (added, figure 5). Outputs <run>/measures/measures_<part>.json and crest_values_<part>.npz.
usage: a25_measures.py --part A|B
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a23_common import receiver_rc  # noqa: E402
from a25_common import (  # noqa: E402
    A23_SURFACES,
    FIELD_RUNS,
    GRADIENT_BINS,
    MODEL_OF,
    ROAD_BUFFER_HILLTOP_M,
    SIGMA_BASELINE_M,
    SIGMA_BASELINE_SENS_M,
    SIGMA_STEEP_M,
    M,
    a23_fits,
    crest_sets,
    curvature_a,
    curvature_b_at,
    curvature_b_grid,
    dump,
    fixed_values,
    full_window_mask,
    gaussian_smooth_nan,
    gradient_sigma,
    hillslope_cells,
    json_ready,
    lidar_window_smoothed,
    load_a23_surfaces,
    load_domain,
    load_field_surfaces,
    load_json,
    mse_masked,
    out_path,
    own_crest_set,
    plane_fit_mse,
    segment_median,
    slurm_record,
)


def surface_parameters() -> dict[str, dict[str, Any]]:
    """U, K, D of every linear run (fitted or fixed) by surface key; the lidar has none."""
    P: dict[str, dict[str, Any]] = {}
    for k, v in a23_fits().items():
        P[k] = {"U": v["U"], "K": v["K"], "D": v["D"], "model": MODEL_OF[k]}
    for f, key in (("split_field.json", "split"), ("AD_field.json", "AD")):
        p = out_path("fits", f)
        if os.path.exists(p):
            for k, v in load_json(p)["runs"].items():
                P[k] = {"U": v["U"], "K": v["K0"], "D": v["D"], "model": key}
    return P


def ad_incision_on_crests(Zs: np.ndarray, dom: dict[str, Any], K: float, m: float, rows: np.ndarray, cols: np.ndarray) -> dict[str, float]:
    """K A^m S at the crest pixels: S the drop along the lidar D8 on this surface, A the lidar area."""
    nr, nc, good = receiver_rc(dom["FD"])
    r, c = rows, cols
    ok = good[r, c]
    dist = np.hypot(nr[r, c] - r, nc[r, c] - c).astype(float)
    S = np.full(r.size, np.nan)
    S[ok] = (Zs[r[ok], c[ok]] - Zs[nr[r, c][ok], nc[r, c][ok]]) / dist[ok]
    E = K * np.power(dom["A"][r, c], m) * S
    fin = np.isfinite(E)
    return {"median_KAmS": float(np.median(E[fin])), "p16": float(np.percentile(E[fin], 16)), "p84": float(np.percentile(E[fin], 84)), "median_S": float(np.median(S[fin])),
            "median_A": float(np.median(dom["A"][r, c][fin])), "n": int(fin.sum())}


def binned_relation(C: np.ndarray, G: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    ok = mask & np.isfinite(C) & np.isfinite(G)
    c, g = C[ok], G[ok]
    idx = np.digitize(g, GRADIENT_BINS) - 1
    med, n, p16, p84 = [], [], [], []
    for b in range(GRADIENT_BINS.size - 1):
        sel = idx == b
        n.append(int(sel.sum()))
        if sel.sum() >= 50:
            v = c[sel]
            med.append(float(np.median(v)))
            p16.append(float(np.percentile(v, 16)))
            p84.append(float(np.percentile(v, 84)))
        else:
            med.append(None)
            p16.append(None)
            p84.append(None)
    return {"bin_edges": GRADIENT_BINS.tolist(), "median": med, "p16": p16, "p84": p84, "n": n, "overall_median_curvature": float(np.median(c)), "overall_median_gradient": float(np.median(g))}


def baselines(dom: dict[str, Any], t0: float) -> dict[str, Any]:
    Z, poly = dom["Z"], dom["poly"] & dom["domain"]
    ref = a23_fits()
    out: dict[str, Any] = {"reference": {"AD_best": ref["AD"]["mse_poly"], "split_best_MD_rule": ref["PF_C"]["mse_poly"], "split_best_threshold_fitted": ref["SJ_C"]["mse_poly"]}, "rows": {}}
    pl = plane_fit_mse(Z, poly)
    out["rows"]["plane"] = pl | {"plain": "least-squares plane fitted to the lidar inside the polygon"}
    zm = float(np.nanmean(Z[poly]))
    out["rows"]["mean"] = mse_masked(np.full(Z.shape, zm), Z, poly) | {"plain": "the polygon's mean elevation (a flat surface; added sensitivity)", "mean_m": zm}
    for s in (SIGMA_BASELINE_M, *SIGMA_BASELINE_SENS_M):
        Zs = lidar_window_smoothed(dom, s)
        key = "smooth50" if s == SIGMA_BASELINE_M else f"smooth{s:g}"
        out["rows"][key] = mse_masked(Zs, Z, poly) | {"plain": f"the lidar smoothed with a Gaussian of sigma = {s:g} m (read with a 200 m margin outside the box)" + ("" if s == SIGMA_BASELINE_M else "; added sensitivity"), "sigma_m": s}
        print(f"baseline sigma {s:g}: mse {out['rows'][key]['mse']:.1f} [{time.time() - t0:.0f} s]", flush=True)
    Zn = gaussian_smooth_nan(Z, SIGMA_BASELINE_M)
    out["rows"]["smooth50_domain_only"] = mse_masked(Zn, Z, poly) | {"plain": "the lidar smoothed with sigma = 50 m using the domain cells only (NaN-aware; added sensitivity)", "sigma_m": SIGMA_BASELINE_M}
    for q in out["rows"].values():
        q["ratio_to_AD_best"] = q["mse"] / ref["AD"]["mse_poly"]
        q["ratio_to_split_best"] = q["mse"] / ref["PF_C"]["mse_poly"]
    print(f"baselines: plane {pl['mse']:.1f}, mean {out['rows']['mean']['mse']:.1f}, smooth 50 m {out['rows']['smooth50']['mse']:.1f} [{time.time() - t0:.0f} s]", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--part", required=True, choices=["A", "B"])
    a = p.parse_args()
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("measures", "x")))
    dom = load_domain()
    fv = fixed_values(dom)
    S = load_a23_surfaces(dom)
    if a.part == "B":
        S.update(load_field_surfaces())
    order = [k for k in A23_SURFACES + [q["key"] for q in FIELD_RUNS] if k in S]
    P = surface_parameters()
    print(f"surfaces ({len(order)}): {order} [{time.time() - t0:.0f} s]", flush=True)
    rec: dict[str, Any] = {"part": a.part, "surfaces": order, "fixed": fv}
    if a.part == "A":
        rec["baseline"] = baselines(dom, t0)
    cs = crest_sets(dom)
    hc = hillslope_cells(dom, cs["counted"])
    road_mask = dom["road_dist"] <= ROAD_BUFFER_HILLTOP_M
    rows, cols, seg_at = cs["rows"], cs["cols"], cs["seg_at"]
    rec["crest_set"] = {"n_counted": cs["n_counted"], "n_in_poly": cs["n_in_poly"], "n_segments_in_poly": cs["n_segments_in_poly"]}
    rec["hillslope_cells"] = {"n": hc["n"], "rule": f"lidar A < 1e3 m2, > {10} m from a crest pixel, inside the polygon and the domain", "sigma_m": SIGMA_STEEP_M}
    per: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {"crest_rows": rows, "crest_cols": cols, "crest_seg": seg_at, "hillslope_bits": np.packbits(hc["mask"])}
    lid: dict[str, float] = {}
    for name in order:
        t1 = time.perf_counter()
        Zs = S[name]
        q: dict[str, Any] = {"plain_key": name, "model": MODEL_OF.get(name, "lidar")}
        Ca = curvature_a(Zs)
        va = Ca[rows, cols]
        q["curv_a"] = segment_median(va, seg_at)
        fw = full_window_mask(Zs)[rows, cols] & np.isfinite(va)
        q["curv_a_full_window"] = segment_median(va[fw], seg_at[fw]) | {"n_dropped": int((~fw).sum())}
        Cb = curvature_b_grid(Zs)
        vb = curvature_b_at(Cb, rows, cols)
        q["curv_b"] = segment_median(vb, seg_at) | {"n_nan": int((~np.isfinite(vb)).sum())}
        G = gradient_sigma(Zs)
        gh = G[hc["mask"]]
        gh = gh[np.isfinite(gh)]
        q["steepness"] = {"median": float(np.median(gh)), "p16": float(np.percentile(gh, 16)), "p84": float(np.percentile(gh, 84)), "mean": float(gh.mean()), "n": int(gh.size)}
        dz = (Zs - dom["Z"])[hc["mask"]]
        dz = dz[np.isfinite(dz)]
        q["hillslope_residual"] = {"mean": float(dz.mean()), "median": float(np.median(dz)), "rms": float(np.sqrt(dz @ dz / dz.size))}
        q["relation"] = binned_relation(Ca, G, hc["mask"])
        own = own_crest_set(Zs, road_mask, dom["poly"])
        q["own_crest"] = {k: v for k, v in own.items() if k != "mask"}
        orr, occ = np.nonzero(own["mask"])
        arrays[f"{name}_own_rows"], arrays[f"{name}_own_cols"] = orr.astype(np.int32), occ.astype(np.int32)
        arrays[f"{name}_curv_a"], arrays[f"{name}_curv_b"] = va.astype(np.float32), vb.astype(np.float32)
        if name in P:
            prm = P[name]
            q["parameters"] = prm
            q["U_over_D"] = prm["U"] / prm["D"]
            q["U_over_D_over_measured_a"] = q["U_over_D"] / q["curv_a"]["median"]
            if prm["model"] == "AD":
                inc = ad_incision_on_crests(Zs, dom, prm["K"], M, rows, cols)
                q["ad_incision_on_crests"] = inc
                q["expected_crest_curvature_AD"] = (prm["U"] - inc["median_KAmS"]) / prm["D"]
                q["expected_AD_over_measured_a"] = q["expected_crest_curvature_AD"] / q["curv_a"]["median"]
        if name == "obs":
            lid = {"a": q["curv_a"]["median"], "b": q["curv_b"]["median"], "steep": q["steepness"]["median"], "own": q["own_crest"]["C_median"]}
        q["wall_s"] = time.perf_counter() - t1
        per[name] = q
        print(f"{name}: curv a {q['curv_a']['median']:.5f} (b {q['curv_b']['median']:.5f}; own {q['own_crest']['C_median']:.5f}, n {q['own_crest']['n_in_poly']}), steepness {q['steepness']['median']:.3f}, "
              f"hillslope residual mean {q['hillslope_residual']['mean']:+.1f} m" + (f", U/D {q['U_over_D']:.4f}" if "U_over_D" in q else "") + f" [{q['wall_s']:.0f} s; {time.time() - t0:.0f} s]", flush=True)
    for q in per.values():
        q["ratio_a"] = q["curv_a"]["median"] / lid["a"]
        q["ratio_b"] = q["curv_b"]["median"] / lid["b"]
        q["ratio_steep"] = q["steepness"]["median"] / lid["steep"]
        q["ratio_own"] = q["own_crest"]["C_median"] / lid["own"] if q["own_crest"]["C_median"] else None
    rec["per_surface"] = per
    rec["lidar"] = lid
    np.savez_compressed(out_path("measures", f"crest_values_{a.part}.npz"), **arrays)
    rec["wall_s"] = time.time() - t0
    dump(json_ready(rec), out_path("measures", f"measures_{a.part}.json"))
    print(f"measures part {a.part}: done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
