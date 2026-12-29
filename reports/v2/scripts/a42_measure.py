#!/usr/bin/env python3
"""Addendum 42, Part A and the measures of Part B: one set of 67 divide-to-head paths, the valley start V on every surface, the
predicted incision ratio and the creep supply on the real landscape, and the readings C-1 to C-6 (a42_common.py has the rules).

Surfaces (V on each, same paths):
  LID                     real landscape: the 1 m lidar cut to the domain
  AD_1, AD_2, AD_4, AD_8  mixed model at field values (Addendum 36 Part A, fit/dx<d>_plain.npy, stored)
  ADD_0.0025, ADD_0.0059  mixed model at 4 m with another D (new linear solves here; the stored 4 m surface is reproduced first)
  NL71                    nonlinear split model on its own network (scorecard pass 5)
  NLAD_<d>                Part B: mixed model with nonlinear creep, at its last accepted S_c (read from <run>/solve/ if present)
  report only: LS71 (linear split on its own network, pass 20: "none" by construction in the model; what the smoothing makes of
  it is a control on the measure), LID_2, LID_4, LID_8 (the lidar of the coarse grids), LIDbox (the lidar not cut to the domain)

Outputs <run>/measure/measure.json, tables.md, per_hollow.md, arrays.npz. Exit 2 if the area check of directive section 1 fails.
usage: a42_measure.py [--estimate]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np

from a42_common import (
    AREA_CHECK_FACTOR,
    B,
    BELOW_M,
    C1_SPREAD,
    C5_RANGE,
    CASES,
    D_OTHER,
    MAIN,
    MD_HEAD_AREA,
    S_C,
    SLOPE_NL_MAX,
    SPACINGS_B,
    WINDOW_M,
    D,
    Ledger,
    M,
    U,
    block_products,
    build_paths,
    c36,
    case_key,
    censored_median,
    creep_terms,
    dump,
    json_ready,
    l_c,
    load_json,
    matches,
    out_path,
    quart,
    rpath,
    sample,
    slurm_record,
    smoothed_laplacian,
    valley_start,
)

NAMES = {"LID": "Real landscape (1 m lidar)", "AD_1": "Mixed model, 1 m", "AD_2": "Mixed model, 2 m", "AD_4": "Mixed model, 4 m", "AD_8": "Mixed model, 8 m",
         "ADD_0.0025": "Mixed model, 4 m, D = 0.0025", "ADD_0.0059": "Mixed model, 4 m, D = 0.0059", "NL71": "Nonlinear split model", "LS71": "Linear split model (measured anyway; report only)",
         "LID_2": "Lidar of the 2 m grid (report only)", "LID_4": "Lidar of the 4 m grid (report only)", "LID_8": "Lidar of the 8 m grid (report only)", "LIDbox": "1 m lidar, not cut to the domain (report only)"}
OFFS = np.arange(-156.0, 156.0 + 1e-9, 12.0)                           # figure 2 bins: 12 m wide, centred on multiples of 12 m from the head


def fmt(v: Any, f: str = ".0f") -> str:
    return "none" if v is None else format(v, f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", action="store_true")
    if ap.parse_args().estimate:
        print("ESTIMATE a42 measure: 12 m block routing of the 1 m domain (seconds), two linear solves at 4 m (seconds each), Gaussian smoothing of about 14 surfaces at 3 widths (under 1 min each at 1 m), "
              "67 paths: about 15 min on 2 CPUs = 0.5 core-hours; job limit 1 h.", flush=True)
        return
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("measure", "x")))
    led = Ledger("measure")
    from a24_common import load_box
    dom = load_box()
    domain = dom["domain"]
    fv = c36.field_values()
    K0, ks = fv["K0"], fv["ks"]
    rec: dict[str, Any] = {"fixed": {"U": U, "K0": K0, "D": D, "m": M, "S_c": S_C, "ks": ks, "l_c": l_c(D, K0), "l_c_other": {str(d_): l_c(d_, K0) for d_ in D_OTHER}, "block_m": B}}
    print(f"K0 {K0:.4e}, D {D:.6f}, l_c {rec['fixed']['l_c']:.1f} m ({', '.join(f'{l_c(d_, K0):.1f} m at D {d_}' for d_ in D_OTHER)}) [{time.time() - t0:.0f} s]", flush=True)

    # ---- paths and the area check
    P = block_products(dom)
    paths = build_paths(dom, P)
    use = [p for p in paths if p["usable"]]
    nyb, nxb = P["A"].shape
    A_head = np.array([P["A"].ravel()[p["nodes"][p["ih"]]] for p in paths])
    H_all = np.array([p["H"] for p in paths])
    med_A = float(np.median(A_head))
    fac = max(med_A / MD_HEAD_AREA, MD_HEAD_AREA / med_A)
    rec["paths"] = {"n": len(paths), "n_usable": len(use), "n_zero_length": int((H_all <= 0).sum()), "n_short_below": int(sum(p["below_m"] < BELOW_M - 1e-6 for p in paths)), "n_moved_by_3x3": int(sum(p["moved_by_3x3"] for p in paths)),
                    "H_all": quart(H_all), "H": quart([p["H"] for p in use]), "below_m_min": float(min(p["below_m"] for p in paths)), "not_usable": [p["pick_id"] for p in paths if not p["usable"]]}
    rec["area_check"] = {"median_area_at_heads_m2": med_A, "md_median_m2": MD_HEAD_AREA, "factor": fac, "limit": AREA_CHECK_FACTOR, "passed": bool(fac <= AREA_CHECK_FACTOR), "area": quart(A_head)}
    print(f"paths: {len(paths)}, usable {len(use)}; divide to head median {rec['paths']['H_all']['median']:.0f} m (all), {rec['paths']['H']['median']:.0f} m (usable); "
          f"AREA CHECK: median area at the mapped heads {med_A:.0f} m2 against {MD_HEAD_AREA:.0f}: factor {fac:.2f} ({'passed' if fac <= AREA_CHECK_FACTOR else 'FAILED'}) [{time.time() - t0:.0f} s]", flush=True)
    dump(json_ready(rec), out_path("measure", "measure.json"))
    if not rec["area_check"]["passed"]:
        led.tick()
        sys.exit(2)

    # ---- surfaces
    G = {d_: c36.load_grid(d_) for d_ in (2, 4, 8)}
    surf: dict[str, tuple[np.ndarray, float, float, float]] = {}       # key -> (Z cut to the domain, spacing, x0, y1)
    x0, y1 = dom["x0"], dom["y1"]
    surf["LID"] = (np.where(domain, dom["Z"], np.nan), 1.0, x0, y1)
    surf["LIDbox"] = (np.asarray(dom["Z"], dtype=float), 1.0, x0, y1)
    rec["lidbox_cells_outside_domain"] = int((np.isfinite(dom["Z"]) & ~domain).sum())
    for d_ in (1, 2, 4, 8):
        Z = np.load(rpath("A36_RUN", "fit", f"dx{d_}_plain.npy")).astype(float)
        if d_ == 1:
            surf["AD_1"] = (np.where(domain, Z, np.nan), 1.0, x0, y1)
        else:
            surf[f"AD_{d_}"] = (np.where(G[d_]["valid"], Z, np.nan), float(d_), G[d_]["x0"], G[d_]["y1"])
            surf[f"LID_{d_}"] = (np.where(G[d_]["valid"], G[d_]["Z"], np.nan), float(d_), G[d_]["x0"], G[d_]["y1"])
    from a35_compute import surfaces as a35_surfaces
    Zs = a35_surfaces(dom)
    for k in ("NL71", "LS71"):
        surf[k] = (np.where(domain, Zs[k], np.nan), 1.0, x0, y1)
    del Zs

    # the mixed model at 4 m with two other diffusivities
    ops = c36.Operators(G[4])
    co = c36.coefficients("plain", G[4], K0, {})
    z_chk, sol = ops.solve(co["cK"], co["cD"])
    stored4 = surf["AD_4"][0][ops.rj, ops.ri]
    rec["d_solves"] = {"check_max_abs_diff_from_stored_m": float(np.max(np.abs(z_chk - stored4))), "relief_m": float(stored4.max() - stored4.min()), "solves": {}}
    assert rec["d_solves"]["check_max_abs_diff_from_stored_m"] <= 1e-6 * rec["d_solves"]["relief_m"], rec["d_solves"]
    for d_ in D_OTHER:
        z, sol = ops.solve(co["cK"], np.where(G[4]["valid"], d_, np.nan))
        Zg = ops.to_grid(z)
        surf[f"ADD_{d_}"] = (Zg, 4.0, G[4]["x0"], G[4]["y1"])
        np.save(out_path("measure", f"AD_dx4_D{d_}.npy"), Zg)
        inp = G[4]["poly"] & G[4]["valid"]
        rec["d_solves"]["solves"][str(d_)] = {"D": d_, "l_c": l_c(d_, K0), "residual_rel": sol["residual_rel"], "wall_s": sol["wall_s"], "relief_m": float(np.nanmax(Zg[inp]) - np.nanmin(Zg[inp]))}
    print(f"4 m solves: stored surface reproduced to {rec['d_solves']['check_max_abs_diff_from_stored_m']:.1e} m; D {D_OTHER} solved [{time.time() - t0:.0f} s]", flush=True)
    del ops

    # Part B surfaces, if there
    partb: dict[str, Any] = {}
    for d_ in SPACINGS_B:
        jp, lp = out_path("solve", f"NLAD_dx{d_}.json"), out_path("solve", f"NLAD_dx{d_}_last.npz")
        if not os.path.exists(jp):
            continue
        r = load_json(jp)
        q: dict[str, Any] = {"dx": d_, "status": r["status"], "reached_target": bool(r.get("reached_target")), "last_accepted_S_c": r.get("last_accepted_S_c"), "first_rung": (r.get("rungs") or [None])[0],
                             "n_solves": len(r["steps"]), "n_failed": int(sum(s["verdict"] == "failed" for s in r["steps"])), "n_iter": int(sum(s["n_iter"] for s in r["steps"])), "solve_wall_s": float(sum(s["wall_s"] for s in r["steps"])),
                             "start_gradient": r.get("start_gradient"), "linear_check": r.get("linear_check")}
        acc = [s for s in r["steps"] if s["verdict"] != "failed"]
        if acc and os.path.exists(lp):
            Lz = np.load(lp)
            assert abs(float(Lz["S_c"]) - acc[-1]["S_c"]) < 1e-12
            Gd = c36.load_grid(1) if d_ == 1 else G[d_]
            Zb = Lz["Z"].astype(float)
            surf[f"NLAD_{d_}"] = (np.where(Gd["valid"], Zb, np.nan), float(d_), Gd["x0"], Gd["y1"])
            NAMES[f"NLAD_{d_}"] = f"Mixed model with nonlinear creep, {d_} m" + ("" if q["reached_target"] else f" (stopped at S_c {acc[-1]['S_c']:.3g})")
            last = acc[-1]
            q["last_accepted_S_c"] = last["S_c"]                      # also right while the solve is still running
            q |= {"verdict_last": last["verdict"], "stop_reason_last": last["stop_reason"], "rel_residual": last["rel_residual"], "mass_rel_error": last["mass_rel_error"], "clip_share_all": last["clip"]["share_all"],
                  "clip_share_excluding": last["clip"]["share_excluding"], "max_slope_over_Sc": last["max_slope_over_Sc"]}
            q |= partb_measures(Zb, Gd, dom, ks, d_)
        partb[str(d_)] = q
    rec["partb"] = partb

    # ---- V on every surface, every case
    V: dict[str, dict[str, list[float | None]]] = {}
    nan_share: dict[str, float] = {}
    lap_main: dict[str, np.ndarray] = {}
    for key, (Z, d_, sx0, sy1) in surf.items():
        V[key] = {}
        for sigma in sorted({c[0] for c in CASES}):
            F = smoothed_laplacian(Z, d_, sx0, sy1, sigma)
            laps = [sample(F, p["x"], p["y"]) for p in use]
            for (sg, run) in CASES:
                if sg != sigma:
                    continue
                V[key][case_key(sg, run)] = [valley_start(p["s"], lp_, run) for p, lp_ in zip(use, laps, strict=True)]
            if case_key(sigma, 24.0) == MAIN:
                nan_share[key] = float(np.mean(np.concatenate([~np.isfinite(lp_) for lp_ in laps])))
                lap_main[key] = np.array([np.interp(OFFS, p["s"] - p["H"], np.where(np.isfinite(lp_), lp_, np.nan), left=np.nan, right=np.nan) for p, lp_ in zip(use, laps, strict=True)])
        m_ = censored_median(V[key][MAIN])
        print(f"V {key}: median {fmt(m_['median'])} m (middle half {fmt(m_['q25'])} to {fmt(m_['q75'])}); none on {m_['n_none']} of {m_['n']}; median over paths with a V {fmt(m_['median_defined'])} m; "
              f"samples without a value {nan_share[key]:.1%} [{time.time() - t0:.0f} s]", flush=True)
    H = np.array([p["H"] for p in use])
    Hq = quart(H)
    # the size of the curvature, not only its sign: each path's mean Laplacian over the 48 m above the head and the 48 m below it (main case)
    up, dn = (OFFS >= -48) & (OFFS < 0), (OFFS > 0) & (OFFS <= 48)
    with np.errstate(invalid="ignore"):
        import warnings
        warnings.simplefilter("ignore", RuntimeWarning)
        rec["laplacian_size_per_m"] = {k: {"above_head": quart(np.nanmean(v[:, up], axis=1)), "below_head": quart(np.nanmean(v[:, dn], axis=1))} for k, v in lap_main.items()}
    rec["V"] = {k: {c: censored_median(v) for c, v in q.items()} | {"name": NAMES[k], "nan_share_main": nan_share[k]} for k, q in V.items()}

    # hollow by hollow on the real landscape
    v_lid = np.array([np.nan if v is None else v for v in V["LID"][MAIN]])
    okv = np.isfinite(v_lid)
    rec["V_vs_H"] = {"H": Hq, "V": rec["V"]["LID"][MAIN], "H_minus_V": quart((H - v_lid)[okv]), "V_over_H": quart((v_lid / H)[okv]), "n_V_above_head": int((v_lid[okv] < H[okv]).sum()), "n_V_at_or_below_head": int((v_lid[okv] >= H[okv]).sum()),
                     "n_none": int((~okv).sum())}

    # added, not a reading: does the mixed model put V where the real landscape does, hollow by hollow? (rank correlation; share within the "matches" band)
    from scipy.stats import spearmanr
    hb: dict[str, Any] = {}
    for k in V:
        if k == "LID":
            continue
        vk = np.array([np.nan if v is None else v for v in V[k][MAIN]])
        both = np.isfinite(vk) & okv
        pos = both & (vk > 0) & (v_lid > 0)
        rho = spearmanr(v_lid[both], vk[both]) if both.sum() >= 5 else None
        with np.errstate(divide="ignore", invalid="ignore"):
            rr = v_lid[pos] / vk[pos]
        hb[k] = {"n_both": int(both.sum()), "spearman": None if rho is None else float(rho[0]), "p": None if rho is None else float(rho[1]), "share_within_band": float(((rr >= 0.67) & (rr <= 1.5)).sum() / max(len(use), 1)),
                 "n_V_zero": int((vk == 0).sum()), "abs_difference": quart(np.abs(vk - v_lid)[both])}
    rec["hollow_by_hollow"] = hb
    dmap = np.array([np.hypot(p["x_nodes"][p["ih"]] - p["head_xy"][0], p["y_nodes"][p["ih"]] - p["head_xy"][1]) for p in use])
    rec["paths"]["head_block_centre_to_mapped_point_m"] = quart(dmap) | {"max": float(dmap.max()), "min": float(dmap.min())}

    # ---- the balance on the lidar's 12 m blocks
    ct = creep_terms(P["Zf"], float(B), D, S_C)
    Sp = np.where(np.isfinite(P["S"]), np.maximum(P["S"], 0.0), np.nan)
    IU = (K0 * P["A"] ** M * Sp / U).ravel()
    CU = (ct["lin"] / U).ravel()
    nl_ok = np.isfinite(ct["smax"]) & (ct["smax"] < SLOPE_NL_MAX)
    CnU = np.where(nl_ok, ct["nl"] / U, np.nan).ravel()
    smax = ct["smax"].ravel()

    def bal(i_: np.ndarray, c_: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(1.0 + c_ > 0, i_ / (1.0 + c_), np.nan)

    Bl, Bn = bal(IU, CU), bal(IU, CnU)
    fields = {"IU": IU, "CU": CU, "CnU": CnU, "B": Bl, "Bn": Bn}
    win: dict[str, dict[str, list[float]]] = {w: {f: [] for f in fields} for w in ("V_to_H", "head", "above", "below")}
    counts = {"nodes_V_to_H": 0, "nodes_above": 0, "nodes_below": 0, "nodes_lap_nan": 0, "nodes_all": 0, "nodes_supply_not_positive": 0, "nodes_nl_left_out_steep": 0, "nodes_nl_possible": 0, "paths_without_V_above_H": 0}
    binned: dict[str, np.ndarray] = {f: np.full((len(use), OFFS.size), np.nan) for f in ("IU", "SU", "SnU", "B", "Bn")}
    per_hollow: list[dict[str, Any]] = []
    pooled: dict[str, list[float]] = {"above_B": [], "below_B": [], "V_to_H_B": []}
    for ip, p in enumerate(use):
        nd, off_ = p["nodes"], p["s_nodes"] - p["H"]
        keep = p["s_nodes"] <= p["H"] + BELOW_M + 1e-9
        nd, off_ = nd[keep], off_[keep]
        v_ = V["LID"][MAIN][ip]
        sel = {"head": off_ == 0, "above": (off_ >= -WINDOW_M - 1e-9) & (off_ < 0), "below": (off_ > 0) & (off_ <= WINDOW_M + 1e-9),
               "V_to_H": (p["s_nodes"][keep] >= (v_ if v_ is not None else np.inf) - 1e-9) & (off_ < 0)}
        if not sel["V_to_H"].any():
            counts["paths_without_V_above_H"] += 1
        row: dict[str, Any] = {"pick_id": p["pick_id"], "H": p["H"], "V": {k: V[k][MAIN][ip] for k in V}, "A_head": float(P["A"].ravel()[p["nodes"][p["ih"]]]), "S_head": float(Sp.ravel()[p["nodes"][p["ih"]]])}
        for w, mk in sel.items():
            for f, arr in fields.items():
                x = arr[nd[mk]]
                x = x[np.isfinite(x)]
                win[w][f].append(float(np.median(x)) if x.size else np.nan)
            row[f"B_{w}"] = win[w]["B"][-1]
            row[f"IU_{w}"] = win[w]["IU"][-1]
            row[f"CU_{w}"] = win[w]["CU"][-1]
        for w in ("above", "below", "V_to_H"):
            pooled[f"{w}_B"] += Bl[nd[sel[w]]].tolist()
        counts["nodes_V_to_H"] += int(sel["V_to_H"].sum())
        counts["nodes_above"] += int(sel["above"].sum())
        counts["nodes_below"] += int(sel["below"].sum())
        counts["nodes_all"] += int(nd.size)
        counts["nodes_lap_nan"] += int((~np.isfinite(CU[nd])).sum())
        counts["nodes_supply_not_positive"] += int((np.isfinite(CU[nd]) & (1.0 + CU[nd] <= 0)).sum())
        hol = sel["V_to_H"] | sel["above"]
        counts["nodes_nl_possible"] += int((hol & np.isfinite(smax[nd])).sum())
        counts["nodes_nl_left_out_steep"] += int((hol & np.isfinite(smax[nd]) & (smax[nd] >= SLOPE_NL_MAX)).sum())
        k_ = np.rint(off_ / 12.0).astype(int) + (OFFS.size // 2)
        for j in np.unique(k_[(k_ >= 0) & (k_ < OFFS.size)]).tolist():
            mk = k_ == j
            binned["IU"][ip, j] = np.nanmean(IU[nd[mk]]) if np.isfinite(IU[nd[mk]]).any() else np.nan
            binned["SU"][ip, j] = 1.0 + (np.nanmean(CU[nd[mk]]) if np.isfinite(CU[nd[mk]]).any() else np.nan)
            binned["SnU"][ip, j] = 1.0 + (np.nanmean(CnU[nd[mk]]) if np.isfinite(CnU[nd[mk]]).any() else np.nan)
            binned["B"][ip, j] = np.nanmedian(Bl[nd[mk]]) if np.isfinite(Bl[nd[mk]]).any() else np.nan
            binned["Bn"][ip, j] = np.nanmedian(Bn[nd[mk]]) if np.isfinite(Bn[nd[mk]]).any() else np.nan
        per_hollow.append(row)
    balance: dict[str, Any] = {"counts": counts, "windows": {w: {f: quart(v) for f, v in q.items()} for w, q in win.items()}, "pooled_nodes": {k: quart(v) for k, v in pooled.items()},
                               "nl_share_left_out": counts["nodes_nl_left_out_steep"] / max(counts["nodes_nl_possible"], 1),
                               "implied_laplacian_for_balance_per_m": quart([(i_ - 1.0) * U / D for i_ in win["above"]["IU"]]),
                               "laplacian_above_per_m": quart([c_ * U / D for c_ in win["above"]["CU"]])}
    rec["balance"] = balance
    for w in ("V_to_H", "above", "head", "below"):
        q = balance["windows"][w]
        print(f"balance {w}: I/U {fmt(q['IU']['median'], '.2f')}, C/U {fmt(q['CU']['median'], '.2f')}, B {fmt(q['B']['median'], '.2f')} ({fmt(q['B']['q25'], '.2f')} to {fmt(q['B']['q75'], '.2f')}; {q['B']['n']} paths); "
              f"nonlinear creep: C/U {fmt(q['CnU']['median'], '.2f')}, B {fmt(q['Bn']['median'], '.2f')} ({q['Bn']['n']} paths)", flush=True)

    # ---- readings, for the main case and each sensitivity
    finest = next((d_ for d_ in (1, 2, 4, 8) if partb.get(str(d_), {}).get("reached_target") and f"NLAD_{d_}" in V), None)

    def readings(case: str) -> dict[str, Any]:
        md = lambda k: rec["V"][k][case]["median"]  # noqa: E731
        R: dict[str, Any] = {}
        g = [md(f"AD_{d_}") for d_ in (2, 4, 8)]
        dd = [md(f"ADD_{D_OTHER[0]}"), md("AD_4"), md(f"ADD_{D_OTHER[1]}")]
        spread = (max(g) / min(g)) if all(v is not None and v > 0 for v in g) else None
        grows = bool(all(v is not None for v in dd) and dd[0] < dd[1] < dd[2])
        R["C1"] = {"V_2_4_8": g, "spread": spread, "V_by_D": dd, "grows_with_D": grows, "holds": bool(spread is not None and spread < C1_SPREAD and grows)}
        ok, r = matches(md("LID"), md("AD_4"))
        R["C2"] = {"V_real": md("LID"), "V_mixed_4m": md("AD_4"), "ratio": r, "holds": ok}
        ok, r = matches(md("AD_4"), Hq["median"])
        R["C3"] = {"V_mixed_4m": md("AD_4"), "H": Hq["median"], "ratio": r, "holds": ok}
        if finest is None:
            R["C4"] = {"reading": "UNREADABLE", "holds": None, "reached": {k: q.get("last_accepted_S_c") for k, q in partb.items()}}
        else:
            ok, r = matches(md(f"NLAD_{finest}"), Hq["median"])
            R["C4"] = {"grid_m": finest, "V_nonlinear_mixed": md(f"NLAD_{finest}"), "H": Hq["median"], "ratio": r, "holds": ok, "reading": "holds" if ok else "fails"}
        return R

    R = readings(MAIN)
    ba, bb = balance["windows"]["above"]["B"], balance["windows"]["below"]["B"]
    R["C5"] = {"median_B_above": ba["median"], "middle_half": [ba["q25"], ba["q75"]], "range": list(C5_RANGE), "holds": bool(ba["median"] is not None and C5_RANGE[0] <= ba["median"] <= C5_RANGE[1]),
               "nonlinear_creep_median_B_above": balance["windows"]["above"]["Bn"]["median"], "nonlinear_n_paths": balance["windows"]["above"]["Bn"]["n"]}
    diff = None if (ba["median"] is None or bb["median"] is None) else abs(bb["median"] - ba["median"])
    R["C6"] = {"median_B_above": ba["median"], "median_B_below": bb["median"], "difference": diff, "middle_half_width_above": None if ba["median"] is None else ba["q75"] - ba["q25"],
               "holds": bool(diff is not None and diff > ba["q75"] - ba["q25"]), "below_outside_middle_half_above": bool(bb["median"] is not None and not (ba["q25"] <= bb["median"] <= ba["q75"]))}
    rec["readings"] = R
    rec["readings_sensitivity"] = {c: readings(c) for c in rec["V"]["LID"] if c not in (MAIN, "name", "nan_share_main")}
    c2, c3, c4 = R["C2"]["holds"], R["C3"]["holds"], R["C4"]["holds"]
    rec["outcome"] = ("C-3 or C-4 holds: competition can explain the channel heads" if (c3 or c4) else
                      ("two limits: competition sets where valleys begin, and channels need something more" if c2 else "at field rates, competition sets neither valleys nor channels at this site")) \
        + ("; C-4 unreadable: competition is tested with linear creep only" if c4 is None else "")
    rec["wall_s"] = time.time() - t0
    rec["core_h_used_all"] = led.used()
    dump(json_ready(rec), out_path("measure", "measure.json"))
    np.savez_compressed(out_path("measure", "arrays.npz"), OFFS=OFFS, H=H, pick_id=np.array([p["pick_id"] for p in use]),
                        **{f"V_{k}": np.array([np.nan if v is None else v for v in q[MAIN]]) for k, q in V.items()}, **{f"bin_{k}": v for k, v in binned.items()}, **{f"lap_{k}": v for k, v in lap_main.items()},
                        path_x=np.concatenate([np.append(p["x_nodes"], np.nan) for p in use]), path_y=np.concatenate([np.append(p["y_nodes"], np.nan) for p in use]),
                        head_xy=np.array([[p["x_nodes"][p["ih"]], p["y_nodes"][p["ih"]]] for p in use]), mapped_xy=np.array([p["head_xy"] for p in use]),
                        **{f"Vxy_{k}": np.array([[np.nan, np.nan] if v is None else [np.interp(v, p["s"], p["x"]), np.interp(v, p["s"], p["y"])] for p, v in zip(use, V[k][MAIN], strict=True)]) for k in V})

    # ---- tables
    def vrow(k: str, c: str = MAIN) -> str:
        q = rec["V"][k][c]
        return f"{fmt(q['median'])} ({fmt(q['q25'])} to {fmt(q['q75'])})"

    order = [k for k in ("LID", "AD_1", "AD_2", "AD_4", "AD_8", f"ADD_{D_OTHER[0]}", f"ADD_{D_OTHER[1]}", "NL71") + tuple(f"NLAD_{d_}" for d_ in (8, 4, 2, 1)) + ("LS71", "LID_2", "LID_4", "LID_8", "LIDbox") if k in V]
    md = [f"**Table 1. Valley start V on every surface.** Meters from the divide along the same {len(use)} paths; median (middle half), \"none\" counted as beyond any distance. Mapped heads H: {Hq['median']:.0f} ({Hq['q25']:.0f} to {Hq['q75']:.0f}).\n",
          "| Surface | V, main case (sigma 8 m, 24 m) | paths with no V | median over paths with a V | V ÷ H (medians) | sigma 4 m | sigma 12 m | 12 m of path | 48 m of path |", "|---|---|---|---|---|---|---|---|---|"]
    for k in order:
        q = rec["V"][k][MAIN]
        ratio = "n/a" if q["median"] is None else f"{q['median'] / Hq['median']:.2f}"
        md.append(f"| {NAMES[k]} | {vrow(k)} | {q['n_none']} | {fmt(q['median_defined'])} | {ratio} | " + " | ".join(vrow(k, case_key(*c)) for c in CASES[1:]) + " |")
    md += ["", "**Table 2. V against l_c, mixed model at 4 m.**\n", "| D (m2/yr) | l_c (m) | V median (middle half) (m) | V ÷ l_c |", "|---|---|---|---|"]
    for d_, k in ((D_OTHER[0], f"ADD_{D_OTHER[0]}"), (D, "AD_4"), (D_OTHER[1], f"ADD_{D_OTHER[1]}")):
        q = rec["V"][k][MAIN]
        md.append(f"| {d_:.6g} | {l_c(d_, K0):.1f} | {vrow(k)} | {'n/a' if q['median'] is None else format(q['median'] / l_c(d_, K0), '.2f')} |")
    vh = rec["V_vs_H"]
    md += ["", "**Table 3. V against H on the real landscape, hollow by hollow.**\n", "| Quantity | Median (middle half) | n |", "|---|---|---|",
           f"| H, divide to mapped head (m) | {Hq['median']:.0f} ({Hq['q25']:.0f} to {Hq['q75']:.0f}) | {Hq['n']} |", f"| V (m) | {vrow('LID')} | {len(use)} ({vh['n_none']} none) |",
           f"| H - V (m) | {fmt(vh['H_minus_V']['median'])} ({fmt(vh['H_minus_V']['q25'])} to {fmt(vh['H_minus_V']['q75'])}) | {vh['H_minus_V']['n']} |",
           f"| V ÷ H | {fmt(vh['V_over_H']['median'], '.2f')} ({fmt(vh['V_over_H']['q25'], '.2f')} to {fmt(vh['V_over_H']['q75'], '.2f')}) | {vh['V_over_H']['n']} |",
           f"| V above the head / at or below it | {vh['n_V_above_head']} / {vh['n_V_at_or_below_head']} | |"]
    md += ["", "**Table 4. The balance on the real landscape (12 m blocks).** Each path gives one median per window; median (middle half) over paths.\n",
           "| Window | paths | I/U | C/U | B = I/(U + C) | nonlinear creep: C/U | B | paths |", "|---|---|---|---|---|---|---|---|"]
    for w, lab in (("V_to_H", "Between V and H"), ("above", "Last 50 m above the head"), ("head", "At the mapped head"), ("below", "First 50 m below the head")):
        q = balance["windows"][w]
        cell = lambda s: f"{fmt(s['median'], '.2f')} ({fmt(s['q25'], '.2f')} to {fmt(s['q75'], '.2f')})"  # noqa: E731
        md.append(f"| {lab} | {q['B']['n']} | {cell(q['IU'])} | {cell(q['CU'])} | {cell(q['B'])} | {cell(q['CnU'])} | {cell(q['Bn'])} | {q['Bn']['n']} |")
    md += ["", "**Table 5. Size of the Laplacian along the paths (1/m x 1000), main case.** Each path's mean over the 48 m above and below the mapped head; median (middle half) over paths.\n", "| Surface | 48 m above the head | 48 m below the head |", "|---|---|---|"]
    for k in order:
        q = rec["laplacian_size_per_m"][k]
        md.append(f"| {NAMES[k]} | " + " | ".join(f"{1e3 * q[w]['median']:.1f} ({1e3 * q[w]['q25']:.1f} to {1e3 * q[w]['q75']:.1f})" for w in ("above_head", "below_head")) + " |")
    md += ["", "**Table 6 (added). Does each surface put V where the real landscape does, hollow by hollow?**\n", "| Surface | hollows with a V on both | rank correlation with the real landscape's V (p) | share of the 67 hollows with V within 0.67 to 1.5 x the real one | hollows with V = 0 | median absolute difference (m) |", "|---|---|---|---|---|---|"]
    for k in order:
        if k == "LID":
            continue
        q = hb[k]
        md.append(f"| {NAMES[k]} | {q['n_both']} | {fmt(q['spearman'], '.2f')} ({fmt(q['p'], '.2g')}) | {q['share_within_band']:.2f} | {q['n_V_zero']} | {fmt(q['abs_difference']['median'])} |")
    md += ["", "Readings: " + str(json_ready(R)), "", "Outcome: " + rec["outcome"], "", "Part B: " + str(json_ready(partb))]
    with open(out_path("measure", "tables.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    ph = ["| Hollow | H (m) | V real landscape (m) | V mixed 4 m (m) | V mixed 1 m (m) | V nonlinear split (m) | Area at head (m2) | Slope at head | I/U at head | B last 50 m above | B first 50 m below | B between V and H |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r_ in per_hollow:
        ph.append(f"| {r_['pick_id']} | {r_['H']:.0f} | {fmt(r_['V']['LID'])} | {fmt(r_['V']['AD_4'])} | {fmt(r_['V']['AD_1'])} | {fmt(r_['V']['NL71'])} | {r_['A_head']:.0f} | {r_['S_head']:.2f} | {fmt(None if not np.isfinite(r_['IU_head']) else r_['IU_head'], '.2f')} | "
                  + " | ".join(fmt(None if not np.isfinite(r_[f'B_{w}']) else r_[f'B_{w}'], '.2f') for w in ("above", "below", "V_to_H")) + " |")
    with open(out_path("measure", "per_hollow.md"), "w") as fh:
        fh.write("\n".join(ph) + "\n")
    print("\n".join(md), flush=True)
    print(f"done [{time.time() - t0:.0f} s; {led.used():.2f} core-h used by all a42 processes]", flush=True)


def partb_measures(Z: np.ndarray, G: dict[str, Any], dom: dict[str, Any], ks: float, d_: int) -> dict[str, Any]:
    """Relief in the study area, hillslope gradient / lidar and channel steepness / expected, as a37_measure.py."""
    from a25_common import gradient_sigma
    from a26_measures import resample_to_1m
    from a34b_measure import hillslope_set
    hs = hillslope_set(dom)
    inp = G["poly"] & G["valid"]

    def grad(Zx: np.ndarray) -> float:
        Z1 = Zx if d_ == 1 else resample_to_1m(np.where(G["valid"], Zx, np.nan), G, dom)
        g = gradient_sigma(np.where(np.isfinite(dom["Z"]), Z1, np.nan))[hs]
        return float(np.median(g[np.isfinite(g)]))

    st = c36.steepness(Z, G, ks)
    lin = np.load(rpath("A36_RUN", "fit", f"dx{d_}_plain.npy")).astype(float)
    return {"relief_m": float(np.nanmax(Z[inp]) - np.nanmin(Z[inp])), "relief_lidar_m": float(np.nanmax(G["Z"][inp]) - np.nanmin(G["Z"][inp])), "relief_linear_mixed_m": float(np.nanmax(lin[inp]) - np.nanmin(lin[inp])),
            "gradient_ratio": grad(Z) / grad(G["Z"]), "gradient_ratio_linear_mixed": grad(lin) / grad(G["Z"]), "steepness_ratio": st.get("ratio"), "steepness_ratio_linear_mixed": c36.steepness(lin, G, ks).get("ratio")}


if __name__ == "__main__":
    main()
