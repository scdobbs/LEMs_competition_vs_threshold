#!/usr/bin/env python3
"""Addendum 26 measures.

  --part A   on the Part A best surfaces (A1-A4 best converged, A5 = A1 at the E*-R* S_c, and the A1 linear check): crest curvature (a)
             at the lidar's crest pixels (segment bootstrap; full-window sensitivity), the median hillslope gradient and the mean
             hillslope residual on the Addendum 25 hillslope cells, the curvature-against-gradient relation (figure 4), measured ÷ U/D
             at the crests; the Addendum 25 lidar values beside them.
  --part B   per spacing (1, 2, 4, 8 m): the AD surface resampled to 1 m (bilinear) for the crest curvature (a) at the lidar's crest
             pixels; the AD channel steepness against the lidar's by the resolution-sweep estimators on the A >= 1e4 m2 network of each
             grid; the AD channel-cell load (D laplacian z, m/yr, the diffusive influx per unit cell area) at the A >= 1e4 m2 cells
             (876 m2 network as a sensitivity).
Outputs <run>/measures/measures_<part>.json. usage: a26_measures.py --part A|B
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a25_common import full_window_mask  # noqa: E402
from a25_measures import binned_relation  # noqa: E402
from a26_common import (  # noqa: E402
    ALL_SPACINGS,
    KS_SWEEP_MIN_AREA,
    KS_SWEEP_VERTICAL_INTERVAL,
    LOAD_A_MIN_M2,
    SC_LINEAR,
    SC_RUNS,
    U_PRIMARY,
    M,
    a23_path,
    crest_sets,
    curvature_a,
    dump,
    gradient_sigma,
    hillslope_cells,
    json_ready,
    load_domain,
    load_grid,
    load_json,
    out_path,
    references,
    run_parameters,
    segment_median,
    slurm_record,
    surface_path,
)

from lemcvt.measure.slope_area import ks_mod_from_modeled, ks_obs_from_observed  # noqa: E402

# ----------------------------------------------------------------------------- Part A

def part_a_surfaces(dom: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Key -> {Z, row, plain} for the Part A surfaces that exist."""
    summ = load_json(out_path("nl", "summary.json"))
    S: dict[str, dict[str, Any]] = {}
    for run in SC_RUNS + ["A4"]:
        rec = summ["runs"].get(run, {})
        b = rec.get("best")
        if run == "A4" and not rec.get("K_fitted"):
            continue                    # A4 stopped: its only converged evaluation is A1's own best at K = K0
        if b:
            p = surface_path(run, b["S_c"], None if run != "A4" else b["K_over_K0"])
            if os.path.exists(p):
                S[run] = {"Z": np.load(p).astype(float), "row": b, "plain": run_parameters(dom, run)["plain"] + f" (best: S_c = {b['S_c']:.3f})"}
    a5 = summ["runs"].get("A1", {}).get("A5")
    if a5:
        p = surface_path("A1", a5["S_c"])
        if os.path.exists(p):
            S["A5"] = {"Z": np.load(p).astype(float), "row": a5, "plain": run_parameters(dom, "A5")["plain"] + f" (S_c = {a5['S_c']:.3f})"}
    df = pd.read_parquet(out_path("nl", "A1_rows.parquet"))
    lin = df[df.S_c >= SC_LINEAR]
    if len(lin):
        p = surface_path("A1", float(lin.S_c.iloc[0]))
        if os.path.exists(p):
            S["A1_linear"] = {"Z": np.load(p).astype(float), "row": lin.iloc[0].to_dict(), "plain": "A1 linear check (S_c → ∞: the Addendum 25 split model at field values)"}
    return S


def measure_surface(Zs: np.ndarray, dom: dict[str, Any], cs: dict[str, Any], hc: dict[str, Any]) -> dict[str, Any]:
    rows, cols, seg_at = cs["rows"], cs["cols"], cs["seg_at"]
    Ca = curvature_a(Zs)
    va = Ca[rows, cols]
    q: dict[str, Any] = {"curv_a": segment_median(va, seg_at)}
    fw = full_window_mask(Zs)[rows, cols] & np.isfinite(va)
    q["curv_a_full_window"] = segment_median(va[fw], seg_at[fw]) | {"n_dropped": int((~fw).sum())}
    G = gradient_sigma(Zs)
    gh = G[hc["mask"]]
    gh = gh[np.isfinite(gh)]
    q["steepness"] = {"median": float(np.median(gh)), "p16": float(np.percentile(gh, 16)), "p84": float(np.percentile(gh, 84)), "mean": float(gh.mean()), "n": int(gh.size)}
    dz = (Zs - dom["Z"])[hc["mask"]]
    dz = dz[np.isfinite(dz)]
    q["hillslope_residual"] = {"mean": float(dz.mean()), "median": float(np.median(dz)), "rms": float(np.sqrt(dz @ dz / dz.size))}
    q["relation"] = binned_relation(Ca, G, hc["mask"])
    return q


def part_a(dom: dict[str, Any], t0: float) -> None:
    ref = references()
    lid = ref["a25_measures_A"]["per_surface"]["obs"]
    cs = crest_sets(dom)
    hc = hillslope_cells(dom, cs["counted"])
    S = part_a_surfaces(dom)
    rec: dict[str, Any] = {"part": "A", "surfaces": list(S), "lidar": {"curv_a": lid["curv_a"], "steepness": lid["steepness"], "relation": lid["relation"]},
                           "crest_set": {"n_in_poly": cs["n_in_poly"], "n_segments_in_poly": cs["n_segments_in_poly"]}, "hillslope_cells": {"n": hc["n"]}, "per_surface": {}}
    print(f"Part A surfaces: {list(S)}; lidar crest {lid['curv_a']['median']:.4f}, steepness {lid['steepness']['median']:.3f} [{time.time() - t0:.0f} s]", flush=True)
    for k, v in S.items():
        t1 = time.perf_counter()
        q = measure_surface(v["Z"], dom, cs, hc)
        row = v["row"]
        q.update({"plain": v["plain"], "S_c": row["S_c"], "D": row["D"], "U": row["U"], "K_over_K0": row.get("K_over_K0", 1.0), "mse_poly": row["mse_poly"], "outcome": row["outcome"],
                  "U_over_D": row["U"] / row["D"], "ratio_a": q["curv_a"]["median"] / lid["curv_a"]["median"], "ratio_steep": q["steepness"]["median"] / lid["steepness"]["median"]})
        q["measured_over_U_over_D"] = q["curv_a"]["median"] / q["U_over_D"]
        q["ratio_a_full_window"] = q["curv_a_full_window"]["median"] / lid["curv_a_full_window"]["median"] if lid.get("curv_a_full_window") else None
        q["wall_s"] = time.perf_counter() - t1
        rec["per_surface"][k] = q
        print(f"{k}: crest {q['curv_a']['median']:.5f} ({q['ratio_a']:.2f} x lidar; {q['measured_over_U_over_D']:.2f} x U/D), steepness {q['steepness']['median']:.3f} ({q['ratio_steep']:.2f} x), "
              f"residual {q['hillslope_residual']['mean']:+.1f} m [{q['wall_s']:.0f} s]", flush=True)
    rec["wall_s"] = time.time() - t0
    dump(json_ready(rec), out_path("measures", "measures_A.json"))


# ----------------------------------------------------------------------------- Part B

def resample_to_1m(Zb: np.ndarray, Gb: dict[str, Any], dom: dict[str, Any]) -> np.ndarray:
    """Bilinear interpolation of a b m surface onto the 1 m domain lattice (NaN outside the 1 m domain or where the nearest coarse
    cell is NaN)."""
    from scipy.ndimage import distance_transform_edt, map_coordinates
    b = Gb["dx"]
    ny, nx = dom["shape"]
    rr, cc = np.mgrid[0:ny, 0:nx]
    x = dom["x0"] + cc + 0.5
    y = dom["y1"] - rr - 0.5
    fr = (Gb["y1"] - y) / b - 0.5
    fc = (x - Gb["x0"]) / b - 0.5
    nan = ~np.isfinite(Zb)
    Zf = Zb
    if nan.any():
        idx = distance_transform_edt(nan, return_distances=False, return_indices=True)
        Zf = Zb[tuple(idx)]
    out = map_coordinates(Zf, [fr.ravel(), fc.ravel()], order=1, mode="nearest").reshape(ny, nx)
    near = map_coordinates(nan.astype(float), [fr.ravel(), fc.ravel()], order=0, mode="nearest").reshape(ny, nx) > 0.5
    out[near | ~np.isfinite(dom["Z"])] = np.nan
    return out


def channel_load(Z_ad: np.ndarray, D: float, dx: float, mask: np.ndarray) -> dict[str, Any]:
    """D laplacian(z) with the model's no-flux convention (invalid faces carry nothing): the diffusive influx per unit cell area (m/yr)
    at the cells of ``mask``; positive where the neighbours stand higher (sediment arriving)."""
    Z = np.asarray(Z_ad, dtype=float)
    val = np.isfinite(Z)
    s = np.zeros_like(Z)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        n = np.full_like(Z, np.nan)
        n[max(dr, 0): Z.shape[0] + min(dr, 0), max(dc, 0): Z.shape[1] + min(dc, 0)] = Z[max(-dr, 0): Z.shape[0] + min(-dr, 0), max(-dc, 0): Z.shape[1] + min(-dc, 0)]
        ok = np.isfinite(n)
        s[ok] += (n[ok] - Z[ok])
    load = D * s / (dx * dx)
    sel = mask & val
    v = load[sel]
    return {"median_m_yr": float(np.median(v)), "p16": float(np.percentile(v, 16)), "p84": float(np.percentile(v, 84)), "mean": float(v.mean()), "n": int(v.size),
            "median_over_U": float(np.median(v) / U_PRIMARY), "share_positive": float(np.mean(v > 0))}


def part_b(dom: dict[str, Any], t0: float) -> None:
    ref = references()
    lid = ref["a25_measures_A"]["per_surface"]["obs"]
    cs = crest_sets(dom)
    rows, cols, seg_at = cs["rows"], cs["cols"], cs["seg_at"]
    rec: dict[str, Any] = {"part": "B", "spacings": [], "per_spacing": {}, "lidar_crest": lid["curv_a"], "ks_sweep": {"min_area": KS_SWEEP_MIN_AREA, "vertical_interval": KS_SWEEP_VERTICAL_INTERVAL, "theta": M}}
    for b in ALL_SPACINGS:
        t1 = time.perf_counter()
        if b == 1:
            G = load_grid(1)
            fit = load_json(a23_path("fits", "AD.json"))
            Zad = np.load(a23_path("fits", "AD_surfaces.npz"))["AD"].astype(float)
            D = float(fit["optimum_poly"]["D"])
            net_1e4 = np.isfinite(G["A"]) & (G["A"] >= LOAD_A_MIN_M2)
        else:
            p = out_path("fits", f"dx{b}_AD.json")
            if not os.path.exists(p):
                print(f"{b} m: no AD fit yet", flush=True)
                continue
            G = load_grid(b)
            fit = load_json(p)
            Zad = np.load(out_path("fits", f"dx{b}_AD_surface.npz"))["AD"].astype(float)
            D = float(fit["optimum_poly"]["D"])
            net_1e4 = G["net_1e4"]
        q: dict[str, Any] = {"dx": b, "D": D, "K": float(fit["optimum_poly"]["K"]), "r": float(fit["optimum_poly"]["r"]), "mse_poly": float(fit["optimum_poly"]["mse"])}
        # crest curvature at the lidar's crest pixels on the surface resampled to 1 m
        Z1 = Zad if b == 1 else resample_to_1m(Zad, G, dom)
        va = curvature_a(Z1)[rows, cols]
        q["curv_a"] = segment_median(va, seg_at) | {"n_nan": int((~np.isfinite(va)).sum())}
        q["ratio_a"] = q["curv_a"]["median"] / lid["curv_a"]["median"]
        # the lidar on this grid, resampled the same way (a control on the resampling)
        if b > 1:
            Zl1 = resample_to_1m(G["Z"], G, dom)
            vl = curvature_a(Zl1)[rows, cols]
            q["lidar_resampled_curv_a"] = segment_median(vl, seg_at) | {"ratio_to_1m_lidar": float(np.nanmedian(vl) / lid["curv_a"]["median"])}
        # channel steepness against the lidar's (the resolution-sweep estimators) on this grid's own area and D8
        ko = ks_obs_from_observed(G["Z"], G["A"], G["FD"], float(b), M, min_area=KS_SWEEP_MIN_AREA, vertical_interval=KS_SWEEP_VERTICAL_INTERVAL)
        km = ks_mod_from_modeled(Zad, G["A"], G["FD"], float(b), M, min_area=KS_SWEEP_MIN_AREA, vertical_interval=KS_SWEEP_VERTICAL_INTERVAL)
        q["ks"] = {"obs": ko[0], "r2_obs": ko[1], "n_obs": ko[2], "mod": km[0], "r2_mod": km[1], "n_mod": km[2], "ratio_mod_over_obs": float(km[0] / ko[0]) if ko[0] > 0 else None}
        # the channel-cell load
        q["load_1e4"] = channel_load(Zad, D, float(b), net_1e4)
        q["load_net_C"] = channel_load(Zad, D, float(b), G["net_C"])
        q["load_hillslope"] = channel_load(Zad, D, float(b), np.isfinite(G["A"]) & (G["A"] < 1e3))
        q["wall_s"] = time.perf_counter() - t1
        rec["per_spacing"][str(b)] = q
        rec["spacings"].append(b)
        print(f"{b} m: AD crest {q['curv_a']['median']:.4f} ({q['ratio_a']:.2f} x lidar); k_s mod/obs {q['ks']['ratio_mod_over_obs']}; load at A >= 1e4: median {q['load_1e4']['median_m_yr']:.3e} m/yr "
              f"({q['load_1e4']['median_over_U']:.1f} U), 876 network {q['load_net_C']['median_over_U']:.1f} U [{q['wall_s']:.0f} s]", flush=True)
    rec["wall_s"] = time.time() - t0
    dump(json_ready(rec), out_path("measures", "measures_B.json"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--part", required=True, choices=["A", "B"])
    a = p.parse_args()
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("measures", "x")))
    dom = load_domain()
    if a.part == "A":
        part_a(dom, t0)
    else:
        part_b(dom, t0)
    print(f"measures part {a.part}: done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
