#!/usr/bin/env python3
"""Addendum 24, Part A item 3 (decision 2.5): the M&D (1989) map registration. Control points and residuals from Addendum 15;
the independent check of the traced channels against the lidar's valley axes (contour curvature at sigma 5 m above the
Addendum 23 threshold, thinned); the translation and the similarity transform that minimise the median distance, with a
bootstrap over traced channel trees; the picks against M&D's own heads; and the one-to-one matching with every pick shifted
by the fitted translation (a sensitivity only). Reading G-1. Outputs <run>/georef/georef.json, georef.npz.
usage: a24_georef.py
"""
from __future__ import annotations

import math
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a24_common import (  # noqa: E402
    BLOCK_M,
    G1_SHIFT_M,
    GRID_SEARCH_M,
    N_BOOT,
    SAMPLE_STEP_M,
    SEED,
    T_PRIMARY_M,
    THRESHOLD_FIELD,
    TOLERANCES_M,
    VALLEY_SIGMA_M,
    VALLEY_THRESHOLD_A23,
    contour_curvature,
    dump,
    heads_xy,
    json_ready,
    load_box,
    load_json,
    match_summary,
    md_channel_samples,
    md_ground_control,
    md_heads,
    md_polygon_vertices,
    out_path,
    pct_dict,
    pick_statistic,
    slurm_record,
    variant_products,
    xy_to_index,
    zhang_suen_thin,
)


def valley_axes(Z: np.ndarray, domain: np.ndarray) -> dict[str, Any]:
    kc = contour_curvature(Z, 1.0, VALLEY_SIGMA_M)
    v = kc[domain & np.isfinite(kc)]
    thr = float(v.mean() + 2.0 * v.std())
    mask = domain & np.isfinite(kc) & (kc > thr)
    skel = zhang_suen_thin(mask)
    return {"threshold_here": thr, "threshold_a23": VALLEY_THRESHOLD_A23, "n_valley_cells": int(mask.sum()), "share_domain": float(mask.sum() / domain.sum()), "n_axis_cells": int(skel.sum()), "axis": skel, "valley": mask}


def median_distance(edt: np.ndarray, r: np.ndarray, c: np.ndarray) -> float:
    from scipy.ndimage import map_coordinates
    d = map_coordinates(edt, [r, c], order=1, mode="nearest")
    return float(np.median(d))


def shifted(r: np.ndarray, c: np.ndarray, dx: float, dy: float) -> tuple[np.ndarray, np.ndarray]:
    """Shift by dx east and dy north in index coordinates (row down, col right)."""
    return r - dy, c + dx


def fit_translation(edt: np.ndarray, r: np.ndarray, c: np.ndarray, grid_m: int = GRID_SEARCH_M, start: tuple[float, float] | None = None) -> dict[str, Any]:
    from scipy.optimize import minimize
    best = None
    if start is None:
        for dx in range(-grid_m, grid_m + 1):
            for dy in range(-grid_m, grid_m + 1):
                m = median_distance(edt, *shifted(r, c, dx, dy))
                if best is None or m < best[0]:
                    best = (m, float(dx), float(dy))
        x0 = np.array([best[1], best[2]])
    else:
        x0 = np.array(start, dtype=float)
    res = minimize(lambda p: median_distance(edt, *shifted(r, c, p[0], p[1])), x0, method="Nelder-Mead", options={"xatol": 0.02, "fatol": 1e-4, "maxiter": 400, "initial_simplex": np.array([x0, x0 + [2.0, 0.0], x0 + [0.0, 2.0]])})
    return {"dx_east_m": float(res.x[0]), "dy_north_m": float(res.x[1]), "median_m": float(res.fun), "grid_best": best, "n_eval": int(res.nfev)}


def similarity_apply(r: np.ndarray, c: np.ndarray, p: np.ndarray, rc0: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """p = (dx east, dy north, rotation deg counter-clockwise, log scale) about the centroid rc0 (row, col)."""
    dx, dy, th, ls = p
    s = math.exp(ls)
    t = math.radians(th)
    # work in (east, north) = (c, -r)
    e, n = c - rc0[1], -(r - rc0[0])
    e2 = s * (math.cos(t) * e - math.sin(t) * n)
    n2 = s * (math.sin(t) * e + math.cos(t) * n)
    return rc0[0] - n2 - dy, rc0[1] + e2 + dx


def fit_similarity(edt: np.ndarray, r: np.ndarray, c: np.ndarray, start: tuple[float, float]) -> dict[str, Any]:
    from scipy.optimize import minimize
    rc0 = (float(r.mean()), float(c.mean()))
    x0 = np.array([start[0], start[1], 0.0, 0.0])
    simplex = np.array([x0, x0 + [2, 0, 0, 0], x0 + [0, 2, 0, 0], x0 + [0, 0, 0.5, 0], x0 + [0, 0, 0, 0.01]])
    res = minimize(lambda p: median_distance(edt, *similarity_apply(r, c, p, rc0)), x0, method="Nelder-Mead", options={"xatol": 0.02, "fatol": 1e-4, "maxiter": 2000, "initial_simplex": simplex})
    return {"dx_east_m": float(res.x[0]), "dy_north_m": float(res.x[1]), "rotation_deg_ccw": float(res.x[2]), "scale": float(math.exp(res.x[3])), "median_m": float(res.fun), "centroid_rc": rc0, "n_eval": int(res.nfev)}


def bootstrap_translation(edt: np.ndarray, r: np.ndarray, c: np.ndarray, unit: np.ndarray, start: tuple[float, float], n_boot: int, rng: np.random.Generator) -> dict[str, Any]:
    units = np.unique(unit)
    idx_by_unit = {u: np.nonzero(unit == u)[0] for u in units}
    dxs, dys = [], []
    for _ in range(n_boot):
        draw = rng.choice(units, size=units.size, replace=True)
        idx = np.concatenate([idx_by_unit[u] for u in draw])
        f = fit_translation(edt, r[idx], c[idx], start=start)
        dxs.append(f["dx_east_m"])
        dys.append(f["dy_north_m"])
    dxs, dys = np.array(dxs), np.array(dys)
    mag = np.hypot(dxs, dys)
    return {"n_units": int(units.size), "n_boot": n_boot, "dx_ci95": [float(np.percentile(dxs, 2.5)), float(np.percentile(dxs, 97.5))], "dy_ci95": [float(np.percentile(dys, 2.5)), float(np.percentile(dys, 97.5))],
            "mag_ci95": [float(np.percentile(mag, 2.5)), float(np.percentile(mag, 97.5))], "dx_sd": float(dxs.std()), "dy_sd": float(dys.std()), "dx": dxs.tolist(), "dy": dys.tolist()}


def main() -> None:
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("georef", "georef.json")))
    dom = load_box()
    Z, domain, poly, x0, y1 = dom["Z"], dom["domain"], dom["poly"], dom["x0"], dom["y1"]
    pk = dom["picks"]
    ids, prow, pcol = pk["id"], pk["row"].astype(int), pk["col"].astype(int)
    rec: dict[str, Any] = {}

    # 1. the Addendum 15 control points
    gc = md_ground_control()
    rec["control_points"] = gc
    print(f"ground control: n {gc['n']}, RMS {gc['rms_m']:.2f} m, max {gc['max_m']:.2f} m [{time.time() - t0:.0f} s]", flush=True)

    # 2. the valley axes and the traced channels
    va = valley_axes(Z, domain)
    axis = va["axis"]
    print(f"valley axes: threshold here {va['threshold_here']:.4f} (Addendum 23 {VALLEY_THRESHOLD_A23:.4f}), valley cells {va['n_valley_cells']:,} (share {va['share_domain']:.4f}), axis cells {va['n_axis_cells']:,} [{time.time() - t0:.0f} s]", flush=True)
    from scipy.ndimage import distance_transform_edt
    edt = distance_transform_edt(~axis).astype(np.float32)
    ch = md_channel_samples(SAMPLE_STEP_M)
    r_s, c_s = xy_to_index(ch["x"], ch["y"], x0, y1)
    inbox = (r_s >= 0) & (r_s < Z.shape[0] - 1) & (c_s >= 0) & (c_s < Z.shape[1] - 1)
    r_s, c_s, piece, comp = r_s[inbox], c_s[inbox], ch["piece"][inbox], ch["component"][inbox]
    from scipy.ndimage import map_coordinates
    d0 = map_coordinates(edt, [r_s, c_s], order=1, mode="nearest")
    rec["channels"] = {"n_pieces": ch["n_pieces"], "length_in_polygon_m": ch["length_in_polygon_m"], "n_samples": int(r_s.size), "n_trees": int(np.unique(comp).size), "sample_step_m": SAMPLE_STEP_M,
                       "distance_before_pct": pct_dict(d0), "share_le_5m_before": float(np.mean(d0 <= 5)), "share_le_10m_before": float(np.mean(d0 <= 10)), "share_le_25m_before": float(np.mean(d0 <= 25))}
    print(f"traced channels: {ch['n_pieces']} pieces, {r_s.size} samples, {rec['channels']['n_trees']} trees; distance to the axes before: {rec['channels']['distance_before_pct']} [{time.time() - t0:.0f} s]", flush=True)
    tr = fit_translation(edt, r_s, c_s)
    d1 = map_coordinates(edt, [*shifted(r_s, c_s, tr["dx_east_m"], tr["dy_north_m"])], order=1, mode="nearest")
    tr["distance_after_pct"] = pct_dict(d1)
    tr["share_le_5m_after"] = float(np.mean(d1 <= 5))
    tr["share_le_10m_after"] = float(np.mean(d1 <= 10))
    tr["magnitude_m"] = float(math.hypot(tr["dx_east_m"], tr["dy_north_m"]))
    print(f"translation: dx {tr['dx_east_m']:.2f} E, dy {tr['dy_north_m']:.2f} N (|t| {tr['magnitude_m']:.2f} m), median {rec['channels']['distance_before_pct']['50']:.2f} -> {tr['median_m']:.2f} m [{time.time() - t0:.0f} s]", flush=True)
    sim = fit_similarity(edt, r_s, c_s, (tr["dx_east_m"], tr["dy_north_m"]))
    print(f"similarity: dx {sim['dx_east_m']:.2f}, dy {sim['dy_north_m']:.2f}, rotation {sim['rotation_deg_ccw']:.3f} deg, scale {sim['scale']:.4f}, median {sim['median_m']:.2f} m [{time.time() - t0:.0f} s]", flush=True)
    rng = np.random.default_rng(SEED)
    boot_tree = bootstrap_translation(edt, r_s, c_s, comp, (tr["dx_east_m"], tr["dy_north_m"]), N_BOOT, rng)
    print(f"bootstrap over trees: dx 95% {boot_tree['dx_ci95']}, dy 95% {boot_tree['dy_ci95']}, |t| {boot_tree['mag_ci95']} [{time.time() - t0:.0f} s]", flush=True)
    boot_piece = bootstrap_translation(edt, r_s, c_s, piece, (tr["dx_east_m"], tr["dy_north_m"]), 200, rng)
    print(f"bootstrap over pieces (200 draws, sensitivity): dx 95% {boot_piece['dx_ci95']}, dy 95% {boot_piece['dy_ci95']} [{time.time() - t0:.0f} s]", flush=True)
    boot_tree_small = {k: v for k, v in boot_tree.items() if k not in ("dx", "dy")}
    boot_piece_small = {k: v for k, v in boot_piece.items() if k not in ("dx", "dy")}
    rec["translation"] = tr | {"bootstrap_trees": boot_tree_small, "bootstrap_pieces_sensitivity": boot_piece_small}
    rec["similarity"] = sim
    rec["valley_axes"] = {k: v for k, v in va.items() if k not in ("axis", "valley")}

    # 3. the picks against M&D's own heads
    mh = md_heads()
    hr, hc = xy_to_index(mh["x"], mh["y"], x0, y1)
    d_all = np.hypot(prow[:, None] - hr[None, :], pcol[:, None] - hc[None, :])
    j_all = np.argmin(d_all, axis=1)
    keep61 = mh["continuation"] == 0
    d61 = np.where(keep61[None, :], d_all, np.inf)
    j61 = np.argmin(d61, axis=1)
    dn_all = d_all[np.arange(ids.size), j_all]
    dn_61 = d61[np.arange(ids.size), j61]
    # the vector from the nearest M&D head to the pick, as (east, north): a systematic offset would show here
    vec_e = pcol - hc[j_all]
    vec_n = -(prow - hr[j_all])
    rec["picks_vs_md_heads"] = {"n_md_heads": int(mh["x"].size), "n_md_heads_not_continuation": int(keep61.sum()), "dist_all_pct": pct_dict(dn_all), "dist_61_pct": pct_dict(dn_61),
                                "share_le_10m": float(np.mean(dn_all <= 10)), "share_le_25m": float(np.mean(dn_all <= 25)), "share_le_50m": float(np.mean(dn_all <= 50)), "dist_all_m": dn_all.tolist(), "nearest_head_id": mh["head_id"][j_all].tolist(),
                                "median_vector_pick_minus_head_east_north_m": [float(np.median(vec_e)), float(np.median(vec_n))], "mean_vector_pick_minus_head_east_north_m": [float(vec_e.mean()), float(vec_n.mean())],
                                "n_md_heads_with_a_pick_within_25m": int(np.sum(np.min(d_all, axis=0) <= 25)), "dist_md_head_to_nearest_pick_pct": pct_dict(np.min(d_all, axis=0))}
    print(f"picks vs M&D heads: median {rec['picks_vs_md_heads']['dist_all_pct']['50']:.1f} m, <=25 m {rec['picks_vs_md_heads']['share_le_25m']:.2f}; median vector (E, N) {rec['picks_vs_md_heads']['median_vector_pick_minus_head_east_north_m']} [{time.time() - t0:.0f} s]", flush=True)

    # 4. shifted picks: the matching re-run (sensitivity only)
    base = variant_products(Z, domain, poly, BLOCK_M, 0, "d8")
    stat = pick_statistic(base, prow, pcol, "cross")
    C_self = float(np.nanmedian(stat["T"]))
    try:
        pa = load_json(out_path("parta", "parta.json"))
        C_self_a = pa["thresholds"]["self"]
        assert abs(C_self_a - C_self) < 1e-6, (C_self_a, C_self)
    except FileNotFoundError:
        pass
    sr, sc = shifted(prow.astype(float), pcol.astype(float), tr["dx_east_m"], tr["dy_north_m"])
    mapped_xy = np.stack([prow, pcol], axis=1).astype(float)
    shifted_xy = np.stack([sr, sc], axis=1)
    rec["shifted_matching"] = {"shift_applied_east_north_m": [tr["dx_east_m"], tr["dy_north_m"]], "note": "sensitivity only; Steve's picks are not replaced", "thresholds": {}}
    for name, Cthr in (("field", float(THRESHOLD_FIELD)), ("self", C_self)):
        hx = heads_xy(base, Cthr)
        rr: dict[str, Any] = {"C": Cthr, "n_heads": int(hx["xy"].shape[0]), "unshifted": {}, "shifted": {}}
        for t in TOLERANCES_M:
            mu = match_summary(mapped_xy, hx["xy"], t)
            ms = match_summary(shifted_xy, hx["xy"], t)
            rr["unshifted"][f"{t:g}"] = {k: v for k, v in mu.items() if k != "pairs"}
            rr["shifted"][f"{t:g}"] = {k: v for k, v in ms.items() if k != "pairs"}
        rec["shifted_matching"]["thresholds"][name] = rr
        u, s = rr["unshifted"][f"{T_PRIMARY_M:g}"], rr["shifted"][f"{T_PRIMARY_M:g}"]
        print(f"shifted picks at {name}: found {u['n_matched']} -> {s['n_matched']} of {u['n_mapped']} at 25 m [{time.time() - t0:.0f} s]", flush=True)

    # the reading
    ci_dx, ci_dy = boot_tree["dx_ci95"], boot_tree["dy_ci95"]
    excl = (ci_dx[0] > 0 or ci_dx[1] < 0) or (ci_dy[0] > 0 or ci_dy[1] < 0)
    rec["reading_G_1"] = {"magnitude_m": tr["magnitude_m"], "min_m": G1_SHIFT_M, "dx_ci95": ci_dx, "dy_ci95": ci_dy, "mag_ci95": boot_tree["mag_ci95"], "a_component_ci_excludes_zero": bool(excl),
                          "holds": bool(tr["magnitude_m"] >= G1_SHIFT_M and excl)}
    print(f"G-1: {rec['reading_G_1']} [{time.time() - t0:.0f} s]", flush=True)
    rec["polygon_vertices_xy"] = md_polygon_vertices()
    rec["wall_s"] = time.time() - t0
    dump(json_ready(rec), out_path("georef", "georef.json"))
    ar, ac = np.nonzero(axis)
    np.savez_compressed(out_path("georef", "georef.npz"), axis_rows=ar.astype(np.int32), axis_cols=ac.astype(np.int32), axis_bits=np.packbits(axis), valley_bits=np.packbits(va["valley"]),
                        ch_r=r_s.astype(np.float32), ch_c=c_s.astype(np.float32), ch_piece=piece.astype(np.int32), ch_comp=comp.astype(np.int32), ch_d_before=d0.astype(np.float32), ch_d_after=d1.astype(np.float32),
                        md_head_r=hr.astype(np.float32), md_head_c=hc.astype(np.float32), md_head_id=mh["head_id"].astype(np.int32), md_head_cont=mh["continuation"].astype(np.int8),
                        shifted_row=sr, shifted_col=sc, boot_dx=np.array(boot_tree["dx"], dtype=np.float32), boot_dy=np.array(boot_tree["dy"], dtype=np.float32))
    # the traced polylines for the viewer (index coordinates, one array with NaN breaks)
    parts = []
    for pl in ch["polylines"]:
        xy = np.array(pl["xy"])
        rr_, cc_ = xy_to_index(xy[:, 0], xy[:, 1], x0, y1)
        parts.append(np.stack([rr_, cc_], axis=1))
        parts.append(np.full((1, 2), np.nan))
    np.save(out_path("georef", "md_channels_polylines_rc.npy"), np.concatenate(parts).astype(np.float32))
    print(f"georef done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
