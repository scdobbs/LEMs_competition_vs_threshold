#!/usr/bin/env python3
"""Addendum 27, Part B steps 2 and 3 (directive sections 4 and 5): where does each model start its channels, hollow by hollow?

  --stage axes      the 64 hollow axes (4.1): the 1 m D8 path through each pick on the lidar smoothed with sigma = 6 m, up the
                    largest-area donor chain to the divide and 300 m down; the lateral tolerance, set from the lidar alone.
  --stage selfcons  the self-consistent split model (4.3): heads on the model's own surface with the M&D-style rule at b* and C*,
                    seeded onto the lidar 1 m D8, K and D re-fitted in closed form, repeated until the mask settles.
  --stage starts    each model's channel start along each axis (4.2) and the comparisons of section 5 (signed distance, A S^2 on
                    the lidar at the starts, source-basin length), the readings H-1 to H-3.
Outputs <run>/heads/{axes.npz,axes.json,selfcons.json,selfcons_*.npy,starts.json,per_pick.parquet,masks.npz}.

Choices made in applying the directive (listed in the report's appendix):
  - The lateral tolerance. The axis is a path on the smoothed lidar; a model's channel cells are a one-cell line on the unsmoothed
    lidar D8 (the split models) or a field on that D8 (the AD model). The two lines run side by side a few metres apart, so "the
    condition holds at an axis cell" is read as "it holds at some cell within r m of the axis cell". r is set from the lidar
    alone, before any model is read: the 90th percentile of the distance from the axis cells 50 to 300 m below each pick to the
    nearest lidar D8 cell carrying >= 2,000 m2, rounded up to a whole metre and held within 3 to 12 m. r/2 and 2r are sensitivities.
    On a coarse grid the tolerance is max(r, the cell size) between cell centres.
  - A channel start is the first axis cell (from the divide) where the condition holds there and at every axis cell within the next
    5 m of path. "Starts at the divide": that cell is the first axis cell. "No channel": no such cell on the axis (which ends
    300 m below the pick, or where the smoothed path leaves the domain).
  - The summary statistics of the signed distance are over the axes with a channel start (a start at the divide has one: the axis
    length above the pick); the shares within 25 and 50 m are over all 64 axes.
  - The AD condition: K A^m S >= share x U with A the lidar 1 m D8 area and S the drop of the AD surface to the cell's lidar D8
    receiver over the step length (the Addendum 25 form); on the 2, 4, 8 m grids the same with that grid's fitted K, A, D8, surface.
  - The 12 m method (reference) is not re-run: its signed distance per pick is Addendum 24's (876 m2, from the pick's cell); its
    position on the axis is the axis cell at that distance from the pick.
  - A S^2 at a channel start (5.2): the b* lidar cell holding the start, then the M&D-style measurement exactly as at a pick
    (largest-area cell within one cell; the 10 m upslope slope). A head cell with no slope (no donor) counts as A S^2 = 0.
  - Self-consistent iteration: heads may lie anywhere on the domain (as the 137 head cells of the 876 m2 network did); the change
    between iterations is the number of cells in one mask and not the other over the size of the previous mask; a cycle is an exact
    repeat of an earlier mask; "drift" is a mask below a quarter or above four times the first mask's size.
  - Added, labelled references: the real landscape through the same b*, C* rule (the lidar in place of a model surface).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a21_common import criterion_sets, mask_from_entries, max_area_donor  # noqa: E402
from a23_common import (  # noqa: E402
    RESULTS_ROOT,
    M,
    U,
    bounds_box,
    domain_profiler,
    dump,
    fit_terms,
    json_ready,
    load_json,
    partitioned_surface,
    receiver_rc,
    reduce_mask,
    slurm_record,
    terms_of,
)
from a23_common import out_path as a23_out  # noqa: E402
from a24_common import load_box, path_1m, sign_test, smoothed_1m_routing  # noqa: E402
from a26_common import load_grid  # noqa: E402
from a27_common import (  # noqa: E402
    AD_SHARE,
    AD_SHARE_SENS,
    AXIS_DOWN_M,
    AXIS_SIGMA_M,
    H1_MAX_FAIL_AXES,
    H1_MEDIAN_MAX_M,
    H1_WITHIN50_MIN,
    H3_RANGE,
    HOLD_M,
    IDEAL,
    MD_RANGE_T,
    SC_ITER_MAX,
    SC_ITER_TOL,
    a26_path,
    a26_surface,
    head_cell,
    md_products,
    out_path,
    table1,
)

A24 = os.path.join(RESULTS_ROOT, os.environ["A24_RUN"])
MODELS = ["AD", "AD_dx2", "AD_dx4", "AD_dx8", "SC", "PF_C", "NL1", "obs12", "obs_rule"]
PLAIN = {"AD": "AD model, fitted (1 m)", "AD_dx2": "AD model fitted at 2 m", "AD_dx4": "AD model fitted at 4 m", "AD_dx8": "AD model fitted at 8 m",
         "SC": "Split model, self-consistent", "PF_C": "Split model as fitted (channels copied from the lidar; reference)", "NL1": "Nonlinear split model, one pass",
         "obs12": "Real landscape, 12 m method (reference)", "obs_rule": "Real landscape through the same rule (reference, added)"}


def scale() -> tuple[int, float]:
    c = load_json(out_path("scale", "scale.json"))["chosen"]
    return int(c["b_star"]), float(c["C_star"])


def lidar_b(b: int) -> dict[str, Any]:
    z = np.load(out_path("scale", f"lidar_b{b}.npz"))
    return {"A": z["A"].astype(float), "S": z["S"].astype(float), "T": z["T"].astype(float), "R0": int(z["R0"]), "C0": int(z["C0"]), "b": b}


def box_origin(dom: dict[str, Any]) -> tuple[int, int]:
    b = dom["rec"]["box"]
    return int(b["full_rows"][0]), int(b["full_cols"][0])


# ----------------------------------------------------------------------------- 4.3 steps 2-3: a channel mask from a surface

def mask_from_surface(Zs: np.ndarray, dom: dict[str, Any], b: int, C: float) -> dict[str, Any]:
    fr0, fc0 = box_origin(dom)
    off_r, off_c = (-fr0) % b, (-fc0) % b
    P = md_products(np.where(dom["domain"], Zs, np.nan)[off_r:, off_c:], b)
    _ch, hd = criterion_sets(P["M"], P["Mdon"], C)
    R, Cc = np.nonzero(hd)
    A1 = np.where(dom["domain"], dom["A"], np.nan)
    ny, nx = A1.shape
    rows, cols = [], []
    for rb, cb in zip(R.tolist(), Cc.tolist(), strict=True):
        r_lo, c_lo = off_r + rb * b, off_c + cb * b
        sub = A1[r_lo:min(r_lo + b, ny), c_lo:min(c_lo + b, nx)]
        if sub.size == 0 or not np.isfinite(sub).any():
            continue
        k = int(np.nanargmax(sub))
        rows.append(r_lo + k // sub.shape[1])
        cols.append(c_lo + k % sub.shape[1])
    rows_a, cols_a = np.array(rows, dtype=int), np.array(cols, dtype=int)
    mask = mask_from_entries(rows_a, cols_a, dom["A"], dom["FD"]) & dom["domain"]
    return {"mask": mask, "n_heads": int(rows_a.size), "seed_rows": rows_a, "seed_cols": cols_a, "n_channel_coarse": int(_ch.sum())}


# ----------------------------------------------------------------------------- stage: axes

def stage_axes(dom: dict[str, Any], t0: float) -> None:
    from scipy.ndimage import distance_transform_edt
    sm = smoothed_1m_routing(dom["Z"], AXIS_SIGMA_M)
    fd24 = np.load(os.path.join(A24, "parta", "parta.npz"))["FD1_smoothed6"]
    same = bool(np.array_equal(fd24, sm["FD"]))
    print(f"smoothed lidar routed; D8 equal to Addendum 24's stored one: {same} [{time.time() - t0:.0f} s]", flush=True)
    best = max_area_donor(sm["A"], sm["FD"])
    ny, nx = dom["shape"]
    pk = dom["picks"]
    flow = dom["domain"] & np.isfinite(dom["A"]) & (dom["A"] >= 2000.0)
    edt = distance_transform_edt(~flow)
    out: dict[str, np.ndarray] = {}
    rec: dict[str, Any] = {"n": 64, "smoothed_D8_equals_a24": same, "per_pick": []}
    lat_all = []
    for i in range(64):
        r, c = int(pk["row"][i]), int(pk["col"][i])
        up = []
        k = r * nx + c
        seen = {k}
        while True:
            d = int(best[k])
            if d < 0 or d in seen:
                break
            seen.add(d)
            up.append((d // nx, d % nx))
            k = d
        down, _dd = path_1m(sm["FD"], r, c, max_m=AXIS_DOWN_M)
        cells = np.array(up[::-1] + [(r, c)] + [tuple(q) for q in down[1:].astype(int).tolist()], dtype=np.int32)
        step = np.hypot(np.diff(cells[:, 0]), np.diff(cells[:, 1]))
        dist = np.concatenate([[0.0], np.cumsum(step)])
        ip = len(up)
        below = dist - dist[ip]
        sel = (below >= 50.0) & (below <= AXIS_DOWN_M)
        lat = edt[cells[sel, 0], cells[sel, 1]]
        lat_all.append(lat)
        pid = int(pk["id"][i])
        out[f"cells_{pid}"], out[f"dist_{pid}"] = cells, dist.astype(np.float32)
        rec["per_pick"].append({"pick_id": pid, "i_pick": ip, "L_above_m": float(dist[ip]), "len_below_m": float(dist[-1] - dist[ip]), "n_cells": int(cells.shape[0]),
                                "lateral_median_m": float(np.median(lat)) if lat.size else None})
    lat = np.concatenate(lat_all)
    p = {str(q): float(np.percentile(lat, q)) for q in (50, 75, 90, 95)}
    r_tol = float(np.clip(np.ceil(p["90"]), 3.0, 12.0))
    L = np.array([q["L_above_m"] for q in rec["per_pick"]])
    t1 = table1()
    rec.update({"lateral_pct_m": p, "r_tol_m": r_tol, "L_above": {"median": float(np.median(L)), "q25": float(np.percentile(L, 25)), "q75": float(np.percentile(L, 75)), "mean": float(L.mean())},
                "table1_L": {"median": float(np.median(t1["L"])), "q25": float(np.percentile(t1["L"], 25)), "q75": float(np.percentile(t1["L"], 75))},
                "n_axis_shorter_than_300m_below": int(sum(q["len_below_m"] < AXIS_DOWN_M - 2 for q in rec["per_pick"]))})
    np.savez_compressed(out_path("heads", "axes.npz"), **out)
    dump(json_ready(rec), out_path("heads", "axes.json"))
    print(f"axes: L above the pick median {rec['L_above']['median']:.0f} m ({rec['L_above']['q25']:.0f}-{rec['L_above']['q75']:.0f}); Table 1 L median {rec['table1_L']['median']:.0f}; lateral distance "
          f"to the lidar flow lines 50/75/90/95th {p['50']:.1f}/{p['75']:.1f}/{p['90']:.1f}/{p['95']:.1f} m -> tolerance r = {r_tol:g} m; {rec['n_axis_shorter_than_300m_below']} axes end before 300 m "
          f"[{time.time() - t0:.0f} s]", flush=True)


def load_axes() -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    z = np.load(out_path("heads", "axes.npz"))
    rec = load_json(out_path("heads", "axes.json"))
    ax = {}
    for q in rec["per_pick"]:
        pid = q["pick_id"]
        ax[pid] = {"cells": z[f"cells_{pid}"].astype(int), "dist": z[f"dist_{pid}"].astype(float), "i_pick": q["i_pick"]}
    return ax, rec


# ----------------------------------------------------------------------------- stage: selfcons

def stage_selfcons(dom: dict[str, Any], t0: float) -> None:
    b, C = scale()
    rec = dom["rec"]
    K0 = float(rec["measured"]["K0"])
    lo, hi, _Kb, _Db = bounds_box(rec)
    prof = domain_profiler(dom)
    keep = dom["poly"][prof.gd["rev_j"], prof.gd["rev_i"]]
    Zs = np.load(a23_out("fits", "fixed_surfaces.npz"))["PF_C"].astype(float)
    prev = dom["net_C"]
    n_first = None
    its: list[dict[str, Any]] = []
    status, cycle_len = "max_iter", None
    surfaces: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    print(f"self-consistent split model: b* {b} m, C* {C:.1f} m2; start = the Addendum 23 fitted split surface (876 m2 mask, {int(prev.sum()):,} cells) [{time.time() - t0:.0f} s]", flush=True)
    for it in range(1, SC_ITER_MAX + 1):
        ms = mask_from_surface(Zs, dom, b, C)
        mask = ms["mask"]
        n = int(mask.sum())
        change = float((mask ^ prev).sum() / max(int(prev.sum()), 1))
        if n == 0:
            its.append({"iteration": it, "n_mask": 0, "n_heads": ms["n_heads"], "change": change})
            status = "drift_no_channels"
            break
        red = reduce_mask(prof, mask, M)
        T = terms_of(red, prof.Z_obs_flat, keep)
        f = fit_terms(T, U, K0, lo, hi)["free_KD"]
        Zs, holes = partitioned_surface(prof, red, f["K"], f["D"], dom["Z"])
        h = hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()
        its.append({"iteration": it, "n_mask": n, "n_heads": ms["n_heads"], "change": change, "K": f["K"], "K_over_K0": f["K"] / K0, "D": f["D"], "mse_poly": f["mse"], "where": f["where"],
                    "surface_holes": holes, "hash": h[:16]})
        surfaces.append(Zs.astype(np.float32))
        masks.append(mask)
        n_first = n_first or n
        print(f"iteration {it}: {ms['n_heads']} heads, mask {n:,} cells ({change:.2%} changed), K/K0 {f['K'] / K0:.3f}, D {f['D']:.4g} ({f['where']}), misfit {f['mse']:.1f} m2 [{time.time() - t0:.0f} s]", flush=True)
        if change < SC_ITER_TOL:
            status = "converged"
            break
        earlier = [dom["net_C"]] + masks[:-2]              # every mask before the previous one (index 0 = the starting 876 m2 mask)
        rep = [j for j, mk in enumerate(earlier) if (mask ^ mk).sum() / max(int(mk.sum()), 1) < SC_ITER_TOL]
        if rep:
            cycle_len = it - rep[-1]                       # iteration `it` repeats (within the tolerance) the mask of iteration rep[-1]
            status = "cycle"
            break
        if n < 0.25 * n_first or n > 4.0 * n_first:
            status = "drift_no_channels" if n < n_first else "drift_channels_everywhere"
            break
        prev = mask
    use = None
    if status == "converged":
        use = len(masks) - 1
    elif status == "cycle":
        last = list(range(max(len(masks) - cycle_len, 0), len(masks)))
        use = min(last, key=lambda j: its[j]["mse_poly"])
    elif status == "max_iter":
        use = len(masks) - 1
    out = {"b_star": b, "C_star": C, "status": status, "cycle_length": cycle_len, "n_iterations": len(its), "iterations": its, "used_iteration": (use + 1) if use is not None else None,
           "start": {"n_mask": int(dom["net_C"].sum()), "K_over_K0": 0.8930082247845739, "D": 0.019762597061187125, "mse_poly": 415.9677473572363},
           "note_max_iter": "20 iterations without convergence or an exact cycle: the last iteration is used and flagged" if status == "max_iter" else None}
    if use is not None:
        np.save(out_path("heads", "selfcons_surface.npy"), surfaces[use])
        np.save(out_path("heads", "selfcons_mask.npy"), np.packbits(masks[use]))
        out["used"] = its[use]
    np.savez_compressed(out_path("heads", "selfcons_masks_all.npz"), **{f"it{j + 1}": np.packbits(mk) for j, mk in enumerate(masks)})
    dump(json_ready(out), out_path("heads", "selfcons.json"))
    print(f"self-consistent: {status}{'' if cycle_len is None else f' (length {cycle_len})'} after {len(its)} iterations; used iteration {out['used_iteration']} [{time.time() - t0:.0f} s]", flush=True)


# ----------------------------------------------------------------------------- stage: starts

def near(cond: np.ndarray, r_cells: float) -> np.ndarray:
    """True where some True cell of ``cond`` lies within r_cells (centre to centre)."""
    from scipy.ndimage import distance_transform_edt
    if not cond.any():
        return np.zeros(cond.shape, dtype=bool)
    return distance_transform_edt(~cond) <= r_cells + 1e-9


def walk(c: np.ndarray, dist: np.ndarray) -> int | None:
    """Index of the first axis cell where the condition holds there and over the next HOLD_M of path; None if there is none."""
    idx = np.nonzero(c)[0]
    for i in idx.tolist():
        j = int(np.searchsorted(dist, dist[i] + HOLD_M + 1e-9, side="right"))
        if c[i:j].all():
            return i
    return None


def ad_condition_1m(Zad: np.ndarray, dom: dict[str, Any], K: float) -> np.ndarray:
    nr, nc, good = receiver_rc(dom["FD"])
    rr, cc = np.indices(dom["shape"])
    d = np.hypot(nr - rr, nc - cc).astype(float)
    S = np.full(dom["shape"], np.nan)
    ok = good & dom["domain"]
    S[ok] = (Zad[ok] - Zad[nr[ok], nc[ok]]) / d[ok]
    with np.errstate(invalid="ignore"):
        return K * np.power(dom["A"], M) * S


def summarise(signed: np.ndarray, at_divide: np.ndarray, no_channel: np.ndarray) -> dict[str, Any]:
    v = signed[np.isfinite(signed)]
    n = signed.size
    out: dict[str, Any] = {"n_axes": int(n), "n_with_start": int(v.size), "n_at_divide": int(at_divide.sum()), "n_no_channel": int(no_channel.sum())}
    if v.size:
        out.update({"median": float(np.median(v)), "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75)), "mean": float(v.mean()), "median_abs": float(np.median(np.abs(v))),
                    "within25": float(np.sum(np.abs(v) <= 25.0) / n), "within50": float(np.sum(np.abs(v) <= 50.0) / n), "sign_test": sign_test(v)})
    else:
        out.update({"median": None, "q25": None, "q75": None, "mean": None, "median_abs": None, "within25": 0.0, "within50": 0.0, "sign_test": None})
    fail = out["n_at_divide"] + out["n_no_channel"]
    out["H1"] = {"median_abs_ok": bool(out["median_abs"] is not None and out["median_abs"] <= H1_MEDIAN_MAX_M), "within50_ok": bool(out["within50"] >= H1_WITHIN50_MIN),
                 "fail_axes_ok": bool(fail < H1_MAX_FAIL_AXES), "n_fail_axes": int(fail)}
    out["H1"]["holds"] = bool(out["H1"]["median_abs_ok"] and out["H1"]["within50_ok"] and out["H1"]["fail_axes_ok"])
    return out


def stage_starts(dom: dict[str, Any], t0: float) -> None:
    from scipy.stats import ks_2samp
    b, C = scale()
    ax, arec = load_axes()
    r_tol = float(arec["r_tol_m"])
    fr0, fc0 = box_origin(dom)
    Lb = lidar_b(b)
    pp = pd.read_parquet(out_path("scale", "picks.parquet"))
    pp = pp[pp.b == b].set_index("pick_id")
    T_picks = pp["T"].to_numpy()
    K0 = float(dom["rec"]["measured"]["K0"])
    # ---- condition grids on the 1 m box (before the tolerance)
    cond: dict[str, np.ndarray] = {}
    info: dict[str, Any] = {}
    ad = load_json(a23_out("fits", "AD.json"))["optimum_poly"]
    E = ad_condition_1m(np.load(a23_out("fits", "AD_surfaces.npz"))["AD"].astype(float), dom, ad["K"])
    cond["AD"] = np.nan_to_num(E, nan=-np.inf) >= AD_SHARE * U
    for s in AD_SHARE_SENS:
        cond[f"AD_share{s:g}"] = np.nan_to_num(E, nan=-np.inf) >= s * U
    info["AD"] = {"K": ad["K"], "K_over_K0": ad["K"] / K0, "D": ad["D"], "share_of_domain_cells_meeting": float(cond["AD"][dom["domain"]].mean())}
    cond["PF_C"] = dom["net_C"]
    sc = load_json(out_path("heads", "selfcons.json"))
    if sc.get("used_iteration") is not None and not sc["status"].startswith("drift"):
        cond["SC"] = np.unpackbits(np.load(out_path("heads", "selfcons_mask.npy")))[: dom["Z"].size].reshape(dom["shape"]).astype(bool)
    info["SC"] = {"status": sc["status"], "used_iteration": sc.get("used_iteration")}
    nl = mask_from_surface(np.load(a26_surface("A1", 0.5613213631233236)).astype(float), dom, b, C)
    cond["NL1"] = nl["mask"]
    info["NL1"] = {"n_heads": nl["n_heads"], "n_mask": int(nl["mask"].sum())}
    ob = mask_from_surface(dom["Z"], dom, b, C)
    cond["obs_rule"] = ob["mask"]
    info["obs_rule"] = {"n_heads": ob["n_heads"], "n_mask": int(ob["mask"].sum())}
    info["PF_C"] = {"n_mask": int(dom["net_C"].sum())}
    np.savez_compressed(out_path("heads", "masks.npz"), **{k: np.packbits(v) for k, v in cond.items() if not k.startswith(("AD", "SC_it"))})
    # every iteration's mask of the self-consistent split model (the iteration need not settle: the spread over iterations is reported)
    sc_all = np.load(out_path("heads", "selfcons_masks_all.npz"))
    sc_keys = sorted(sc_all.files, key=lambda q: int(q[2:]))
    for q in sc_keys:
        cond[f"SC_{q}"] = np.unpackbits(sc_all[q])[: dom["Z"].size].reshape(dom["shape"]).astype(bool)
    # ---- the coarse AD grids
    coarse: dict[str, dict[str, Any]] = {}
    for dx in (2, 4, 8):
        G = load_grid(dx)
        f = load_json(a26_path("fits", f"dx{dx}_AD.json"))["optimum_poly"]
        Zg = np.load(a26_path("fits", f"dx{dx}_AD_surface.npz"))["AD"].astype(float)
        nr, nc, good = receiver_rc(G["FD"])
        rr, cc = np.indices(G["shape"])
        d = np.hypot(nr - rr, nc - cc) * dx
        S = np.full(G["shape"], np.nan)
        ok = good & G["domain"] & np.isfinite(Zg)
        ok &= np.isfinite(Zg[np.clip(nr, 0, G["shape"][0] - 1), np.clip(nc, 0, G["shape"][1] - 1)])
        S[ok] = (Zg[ok] - Zg[nr[ok], nc[ok]]) / d[ok]
        with np.errstate(invalid="ignore"):
            Eg = f["K"] * np.power(G["A"], M) * S
        coarse[f"AD_dx{dx}"] = {"E": np.nan_to_num(Eg, nan=-np.inf), "dx": dx, "x0": G["x0"], "y1": G["y1"], "shape": G["shape"]}
        info[f"AD_dx{dx}"] = {"K": f["K"], "K_over_K0": f["K"] / K0, "D": f["D"]}
    a24pp = {q["pick_id"]: q for q in load_json(os.path.join(A24, "parta", "parta.json"))["per_pick"]}
    print(f"conditions ready: tolerance r = {r_tol:g} m, b* {b} m, C* {C:.1f}; AD condition met on {info['AD']['share_of_domain_cells_meeting']:.2%} of domain cells; one-pass nonlinear mask "
          f"{info['NL1']['n_mask']:,} cells ({info['NL1']['n_heads']} heads); lidar through the rule {info['obs_rule']['n_mask']:,} cells ({info['obs_rule']['n_heads']} heads) [{time.time() - t0:.0f} s]", flush=True)

    def read_T(r: int, c: int) -> tuple[float, float, float]:
        R, Cc = (fr0 + r) // b - Lb["R0"], (fc0 + c) // b - Lb["C0"]
        hr, hc = head_cell(Lb["A"], R, Cc)
        a, s = float(Lb["A"][hr, hc]), float(Lb["S"][hr, hc])
        return a, s, (a * max(s, 0.0) ** 2 if np.isfinite(s) else 0.0)

    def run(key: str, tol: float, share: float | None = None) -> list[dict[str, Any]]:
        rows = []
        if key in coarse:
            g = coarse[key]
            cn = near(g["E"] >= (share if share is not None else AD_SHARE) * U, max(tol, g["dx"]) / g["dx"])
        elif key != "obs12":
            cn = near(cond[key], tol)
        for pid, a in ax.items():
            cells, dist, ip = a["cells"], a["dist"], a["i_pick"]
            if key == "obs12":
                s = a24pp[pid]["signed_field_m"]
                i = None if s is None else int(np.argmin(np.abs(dist - (dist[ip] - s))))
            elif key in coarse:
                g = coarse[key]
                x, y = dom["x0"] + cells[:, 1] + 0.5, dom["y1"] - cells[:, 0] - 0.5
                R = np.clip(np.floor((g["y1"] - y) / g["dx"]).astype(int), 0, g["shape"][0] - 1)
                Cc = np.clip(np.floor((x - g["x0"]) / g["dx"]).astype(int), 0, g["shape"][1] - 1)
                i = walk(cn[R, Cc], dist)
            else:
                i = walk(cn[cells[:, 0], cells[:, 1]], dist)
            row: dict[str, Any] = {"model": key, "pick_id": pid, "L_pick_m": float(dist[ip]), "no_channel": i is None, "at_divide": bool(i == 0)}
            if i is None:
                row.update({"signed_m": np.nan, "L_start_m": np.nan, "row": -1, "col": -1, "A_start": np.nan, "S_start": np.nan, "T_start": np.nan})
            else:
                s_m = float(dist[ip] - dist[i]) if key != "obs12" else float(a24pp[pid]["signed_field_m"])
                aa, ss, tt = read_T(int(cells[i, 0]), int(cells[i, 1]))
                row.update({"signed_m": s_m, "L_start_m": float(dist[i]), "row": int(cells[i, 0]), "col": int(cells[i, 1]), "A_start": aa, "S_start": ss, "T_start": tt})
            rows.append(row)
        return rows

    keys = [k for k in MODELS if k in cond or k in coarse or k == "obs12"]
    allrows: list[dict[str, Any]] = []
    out: dict[str, Any] = {"b_star": b, "C_star": C, "r_tol_m": r_tol, "hold_m": HOLD_M, "models": {}, "info": info, "plain": PLAIN, "ideal": IDEAL,
                           "picks": {"T_median": float(np.median(T_picks)), "T_q25": float(np.percentile(T_picks, 25)), "T_q75": float(np.percentile(T_picks, 75)),
                                     "share_in_md_range": float(np.mean((T_picks >= MD_RANGE_T[0]) & (T_picks <= MD_RANGE_T[1]))),
                                     "L_median": arec["L_above"]["median"], "L_q25": arec["L_above"]["q25"], "L_q75": arec["L_above"]["q75"]},
                           "sensitivity": {}}
    t1 = table1()
    out["table1"] = {"T_median": float(np.median(t1["T"])), "T_q25": float(np.percentile(t1["T"], 25)), "T_q75": float(np.percentile(t1["T"], 75)),
                     "share_in_md_range": float(np.mean((t1["T"] >= MD_RANGE_T[0]) & (t1["T"] <= MD_RANGE_T[1]))), "ks_picks_vs_table1": list(map(float, ks_2samp(T_picks, t1["T"]))),
                     "L_median": float(np.median(t1["L"])), "L_q25": float(np.percentile(t1["L"], 25)), "L_q75": float(np.percentile(t1["L"], 75))}

    def measures(rows: list[dict[str, Any]]) -> dict[str, Any]:
        df = pd.DataFrame(rows)
        q = summarise(df.signed_m.to_numpy(), df.at_divide.to_numpy(), df.no_channel.to_numpy())
        Ts = df.T_start.to_numpy()
        Ts = Ts[np.isfinite(Ts)]
        if Ts.size:
            ks = ks_2samp(Ts, T_picks)
            med = float(np.median(Ts))
            q["T"] = {"n": int(Ts.size), "median": med, "q25": float(np.percentile(Ts, 25)), "q75": float(np.percentile(Ts, 75)), "median_over_picks": med / float(np.median(T_picks)),
                      "ks_D": float(ks.statistic), "ks_p": float(ks.pvalue), "share_in_md_range": float(np.sum((Ts >= MD_RANGE_T[0]) & (Ts <= MD_RANGE_T[1])) / len(rows)),
                      "H3_within": bool(H3_RANGE[0] <= med / float(np.median(T_picks)) <= H3_RANGE[1]), "abs_log10_ratio": float(abs(np.log10(max(med, 1e-9) / float(np.median(T_picks)))))}
        Ls = df.L_start_m.to_numpy()
        Ls = Ls[np.isfinite(Ls)]
        if Ls.size:
            q["L"] = {"median": float(np.median(Ls)), "q25": float(np.percentile(Ls, 25)), "q75": float(np.percentile(Ls, 75)), "median_over_picks": float(np.median(Ls) / arec["L_above"]["median"]),
                      "median_over_table1": float(np.median(Ls) / np.median(t1["L"]))}
        return q

    for k in keys:
        rows = run(k, r_tol)
        allrows += rows
        out["models"][k] = measures(rows) | {"plain": PLAIN[k]}
        q = out["models"][k]
        print(f"{PLAIN[k]}: median signed {q['median'] if q['median'] is None else round(q['median'], 1)} m, median |signed| {q['median_abs'] if q['median_abs'] is None else round(q['median_abs'], 1)} m, "
              f"within 25/50 m {q['within25']:.2f}/{q['within50']:.2f}, at the divide {q['n_at_divide']}, no channel {q['n_no_channel']}; A S^2 median "
              f"{q.get('T', {}).get('median', float('nan')):.0f} ({q.get('T', {}).get('median_over_picks', float('nan')):.2f} x the picks'); L median {q.get('L', {}).get('median', float('nan')):.0f} m; "
              f"H-1 {'holds' if q['H1']['holds'] else 'fails'}", flush=True)
    for tol in (r_tol / 2.0, 2.0 * r_tol):
        out["sensitivity"][f"tol_{tol:g}"] = {k: measures(run(k, tol)) for k in keys if k != "obs12"}
    for s in AD_SHARE_SENS:
        out["sensitivity"][f"AD_share_{s:g}"] = {"AD": measures([r | {"model": "AD"} for r in run(f"AD_share{s:g}", r_tol)])} | {k: measures(run(k, r_tol, share=s)) for k in coarse}
    out["SC_by_iteration"] = []
    for q in sc_keys:
        mq = measures(run(f"SC_{q}", r_tol))
        out["SC_by_iteration"].append({"iteration": int(q[2:]), "median": mq["median"], "median_abs": mq["median_abs"], "within25": mq["within25"], "within50": mq["within50"],
                                       "n_at_divide": mq["n_at_divide"], "n_no_channel": mq["n_no_channel"], "T_median_over_picks": mq.get("T", {}).get("median_over_picks"),
                                       "L_median": mq.get("L", {}).get("median"), "H1": mq["H1"]["holds"]})
    print("self-consistent split model by iteration (median signed m / median |signed| / within 50 m / A S^2 ratio): "
          + "; ".join(f"{q['iteration']}: {q['median']:.0f}/{q['median_abs']:.0f}/{q['within50']:.2f}/{q['T_median_over_picks']:.2f}" for q in out["SC_by_iteration"] if q["median"] is not None), flush=True)
    # ---- H-2
    if "SC" in out["models"] and out["models"]["SC"].get("median_abs") is not None and out["models"]["AD"].get("median_abs") is not None:
        sc_m, ad_m = out["models"]["SC"], out["models"]["AD"]
        c1 = bool(sc_m["median_abs"] < ad_m["median_abs"])
        c2 = bool(sc_m["T"]["abs_log10_ratio"] < ad_m["T"]["abs_log10_ratio"]) if "T" in sc_m and "T" in ad_m else False
        out["H2"] = {"median_abs_split": sc_m["median_abs"], "median_abs_AD": ad_m["median_abs"], "distance_clause": c1, "T_log_ratio_split": sc_m.get("T", {}).get("abs_log10_ratio"),
                     "T_log_ratio_AD": ad_m.get("T", {}).get("abs_log10_ratio"), "T_clause": c2, "holds": bool(c1 and c2)}
    else:
        out["H2"] = {"holds": None, "note": "no self-consistent result (or no channel start) to compare"}
    df = pd.DataFrame(allrows)
    df.to_parquet(out_path("heads", "per_pick.parquet"), index=False)
    dump(json_ready(out), out_path("heads", "starts.json"))
    print(f"H-2: {out['H2']} [{time.time() - t0:.0f} s]", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["axes", "selfcons", "starts", "all"])
    a = p.parse_args()
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("heads", "x")))
    dom = load_box()
    print(f"domain {dom['shape']}: {dom['domain'].sum():,} cells [{time.time() - t0:.0f} s]", flush=True)
    if a.stage in ("axes", "all"):
        stage_axes(dom, t0)
    if a.stage in ("selfcons", "all"):
        stage_selfcons(dom, t0)
    if a.stage in ("starts", "all"):
        stage_starts(dom, t0)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
