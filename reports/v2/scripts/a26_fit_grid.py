#!/usr/bin/env python3
"""Addendum 26, Part B item 3.2: the AD and split fits on one grid (dx = 2, 4 or 8 m; the 1 m results are Addendum 23's), U = 65 m/Myr,
m = 0.33, the Addendum 18 K/D box, misfit inside the polygon on the grid's own cells, outlets fixed and no-flux divides.

  --dx b --model split            the M&D area x slope^2 rule on the 12 m-seeded network of a26_grids.py: K and D by the closed-form box
                                  minimum of the polygon Gram terms (Addendum 25 E item 2); K = K0 variant; the nothing-fitted misfit
  --dx b --model AD [--pilot N]   exactly Addendum 23: AD_N_GRID log-uniform r = K/D, closed-form U/D on the polygon cells, bounded
                                  Brent in log10 r, both objectives from the same LU; --pilot N evaluates N points and prints the estimate
Outputs <run>/fits/dx<b>_<model>.json, dx<b>_<model>_surface.npz, dx<b>_AD_profile.parquet. usage: a26_fit_grid.py --dx b --model split|AD
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a23_common import U, fit_terms, mse_at, partitioned_surface, reduce_mask, terms_of  # noqa: E402
from a26_common import (  # noqa: E402
    AD_N_GRID,
    M,
    bounds_box,
    dump,
    json_ready,
    load_grid,
    out_path,
    slurm_record,
)

from lemcvt.models.ad import advection_diffusion_model  # noqa: E402
from lemcvt.models.common import extract_grid_data  # noqa: E402
from lemcvt.optimize.v2 import ADProfiler, PartitionedProfiler, identifiability  # noqa: E402


def keep_masks(gd, G: dict[str, Any]) -> dict[str, np.ndarray]:
    n = gd["rev_j"].size
    return {"all": np.ones(n, dtype=bool), "poly": G["poly"][gd["rev_j"], gd["rev_i"]]}


def run_split(G: dict[str, Any], t0: float) -> None:
    b = int(G["dx"])
    rec = G["rec"]
    K0 = float(rec["measured"]["K0_1m_reference"])
    D_relief = float(rec["measured"]["D_relief_1m"])
    lo, hi, Kb, Db = bounds_box(rec)
    prof = PartitionedProfiler(G["Z"], G["A"], G["FD"], float(b), U, m_values=[M], outlets=G["outlets"], noflux_outside=True)
    keep = keep_masks(prof.gd, G)
    red = reduce_mask(prof, G["net_C"], M)
    T = {k: terms_of(red, prof.Z_obs_flat, v) for k, v in keep.items()}
    f = fit_terms(T["poly"], U, K0, lo, hi)
    f_all = fit_terms(T["all"], U, K0, lo, hi)["free_KD"]
    fp = f["free_KD"]
    out: dict[str, Any] = {"model": "split", "dx": b, "U": U, "m": M, "K0_reference_1m": K0, "D_relief_1m": D_relief, "K0_this_grid": rec["measured"]["ks"].get("K0"),
                           "bounds_rescaled": {"K": list(Kb), "D": list(Db)}, "n_cells": int(prof.n), "n_cells_poly": int(keep["poly"].sum()), "n_channel": int(red.channel_mask.sum()),
                           "n_channel_no_chi": int(np.sum(red.channel_mask & ~np.isfinite(red.b))),
                           "fit": {"K": fp["K"], "D": fp["D"], "K_over_K0": fp["K"] / K0, "D_over_D_relief": fp["D"] / D_relief, "mse_poly": fp["mse"], "where": fp["where"],
                                   "mse_all_at_poly_fit": mse_at(T["all"], U, fp["K"], fp["D"]), "K_over_K0_this_grid": (fp["K"] / rec["measured"]["ks"]["K0"]) if rec["measured"]["ks"].get("K0") else None},
                           "K_fixed_poly": f["K_fixed"] | {"D_over_D_relief": f["K_fixed"]["D"] / D_relief},
                           "nothing_fitted": {"K": K0, "D": D_relief, "mse_poly": mse_at(T["poly"], U, K0, D_relief), "mse_all": mse_at(T["all"], U, K0, D_relief)},
                           "whole_domain_fit": {"K": f_all["K"], "D": f_all["D"], "mse_all": f_all["mse"], "K_over_K0": f_all["K"] / K0, "mse_poly": mse_at(T["poly"], U, f_all["K"], f_all["D"])},
                           "terms_poly": T["poly"], "terms_all": T["all"]}
    Zs, holes = partitioned_surface(prof, red, fp["K"], fp["D"], G["Z"])
    out["surface_holes"] = holes
    np.savez_compressed(out_path("fits", f"dx{b}_split_surface.npz"), split=Zs.astype(np.float32))
    out["wall_s"] = time.time() - t0
    dump(json_ready(out), out_path("fits", f"dx{b}_split.json"))
    print(f"split {b} m: K/K0 {out['fit']['K_over_K0']:.3f} D {fp['D']:.4g} ({fp['D'] / D_relief:.2f} x relief D; {fp['where']}) mse_poly {fp['mse']:.2f}; channel {red.channel_mask.sum():,} cells "
          f"[{time.time() - t0:.0f} s]", flush=True)


def run_ad(G: dict[str, Any], pilot: int, t0: float) -> None:
    b = int(G["dx"])
    rec = G["rec"]
    K0 = float(rec["measured"]["K0_1m_reference"])
    lo, hi, Kb, Db = bounds_box(rec)
    adm = advection_diffusion_model(G["Z"], G["A"], G["FD"], float(b), M, outlets=G["outlets"], noflux_outside=True)
    gd = extract_grid_data(G["Z"], G["A"], G["FD"], float(b), outlets=G["outlets"], noflux_outside=True)
    obs_all = G["Z"][gd["rev_j"], gd["rev_i"]].astype(float)
    obs_poly = np.where(G["poly"][gd["rev_j"], gd["rev_i"]], obs_all, np.nan)
    pa, pp = ADProfiler(adm, obs_all, U), ADProfiler(adm, obs_poly, U)
    r_lo, r_hi = Kb[0] / Db[1], Kb[1] / Db[0]
    grid = np.logspace(math.log10(r_lo), math.log10(r_hi), AD_N_GRID)
    rows: list[dict[str, Any]] = []
    cache: dict[float, dict[str, Any]] = {}
    walls: list[float] = []

    def evaluate(r: float, kind: str) -> dict[str, Any]:
        r = float(r)
        if r in cache:
            return cache[r]
        red = pa.reduce(r)
        D_lo, D_hi = max(Db[0], Kb[0] / r), min(Db[1], Kb[1] / r)
        q: dict[str, Any] = {"r": r, "kind": kind, "wall_s": red["wall_s"], "feasible": bool(D_lo <= D_hi)}
        if q["feasible"]:
            for lab, prof in (("all", pa), ("poly", pp)):
                y, mse, where = prof.best_y(red, U / D_hi, U / D_lo)
                q.update({f"mse_{lab}": mse, f"D_{lab}": U / y, f"K_{lab}": r * U / y, f"where_{lab}": where})
            q["mse_all_at_poly"] = pa.mse_at(red, U / q["D_poly"])
            q["mse_poly_at_all"] = pp.mse_at(red, U / q["D_all"])
        else:
            q.update({"mse_all": float("inf"), "mse_poly": float("inf")})
        cache[r] = q
        rows.append(q)
        walls.append(red["wall_s"])
        return q

    n_do = pilot if pilot else grid.size
    for i, r in enumerate(grid[:n_do]):
        evaluate(r, "grid")
        if i % 25 == 0 or i == n_do - 1:
            bq = min((q for q in rows if q["feasible"]), key=lambda q: q["mse_poly"], default=None)
            print(f"AD {b} m: {i + 1}/{n_do} r {r:.3e}; best polygon mse {bq['mse_poly'] if bq else None}; {np.mean(walls):.1f} s/eval [{time.time() - t0:.0f} s]", flush=True)
    out: dict[str, Any] = {"model": "AD", "dx": b, "U": U, "m": M, "K0_reference_1m": K0, "K0_this_grid": rec["measured"]["ks"].get("K0"), "r_range": [r_lo, r_hi], "n_grid": AD_N_GRID,
                           "s_per_evaluation": float(np.mean(walls)), "n_cells": int(gd["n"]), "n_cells_poly": int(np.isfinite(obs_poly).sum())}
    if pilot:
        out["pilot"] = {"n_evaluations": len(rows), "expected_evaluations_full": AD_N_GRID + 30, "expected_h_full_run": float(np.mean(walls)) * (AD_N_GRID + 30) / 3600.0}
        print(f"AD {b} m pilot: {len(rows)} evaluations at {out['s_per_evaluation']:.1f} s each -> full run ~ {out['pilot']['expected_h_full_run']:.2f} h", flush=True)
        dump(json_ready(out), out_path("fits", f"dx{b}_AD_pilot.json"))
        return
    from scipy.optimize import minimize_scalar
    opt: dict[str, Any] = {}
    for lab in ("all", "poly"):
        feas = sorted((q for q in rows if q["feasible"] and q["kind"] == "grid"), key=lambda q: q["r"])
        jj = int(np.argmin([q[f"mse_{lab}"] for q in feas]))
        lg = np.log10([q["r"] for q in feas])
        a_, b_ = lg[max(jj - 1, 0)], lg[min(jj + 1, len(lg) - 1)]
        res = minimize_scalar(lambda lr: evaluate(10 ** lr, f"brent_{lab}")[f"mse_{lab}"], bounds=(a_, b_), method="bounded", options={"xatol": 1e-6})
        fin = evaluate(10 ** res.x, f"brent_{lab}")
        best = fin if fin[f"mse_{lab}"] <= feas[jj][f"mse_{lab}"] else feas[jj]
        opt[lab] = {"r": best["r"], "K": best[f"K_{lab}"], "D": best[f"D_{lab}"], "mse": best[f"mse_{lab}"], "where": best[f"where_{lab}"], "brent_nfev": int(res.nfev),
                    "mse_other": best["mse_poly_at_all"] if lab == "all" else best["mse_all_at_poly"]}
    out.update({"optimum_poly": opt["poly"], "optimum_all": opt["all"], "n_evaluations": len(rows), "K_over_K0_poly": opt["poly"]["K"] / K0,
                "K_over_K0_this_grid_poly": (opt["poly"]["K"] / rec["measured"]["ks"]["K0"]) if rec["measured"]["ks"].get("K0") else None,
                "D_at_bound_poly": bool(np.isclose(opt["poly"]["D"], Db[0], rtol=1e-9) or np.isclose(opt["poly"]["D"], Db[1], rtol=1e-9))})
    out["identifiability_poly"] = identifiability([{"r": q["r"], "mse": q["mse_poly"], "K_opt": q["K_poly"], "D_opt": q["D_poly"]} for q in rows if q["feasible"]], "mse", key="r")
    pd.DataFrame(rows).sort_values("r").to_parquet(out_path("fits", f"dx{b}_AD_profile.parquet"), index=False)
    red = pa.reduce(opt["poly"]["r"])
    flat = red["h"] + (U / opt["poly"]["D"]) * red["g"]
    Zs = np.full(G["Z"].shape, np.nan)
    Zs[gd["rev_j"], gd["rev_i"]] = flat
    np.savez_compressed(out_path("fits", f"dx{b}_AD_surface.npz"), AD=Zs.astype(np.float32))
    out["wall_s"] = time.time() - t0
    dump(json_ready(out), out_path("fits", f"dx{b}_AD.json"))
    print(f"AD {b} m: polygon optimum K {opt['poly']['K']:.3e} (K/K0 {out['K_over_K0_poly']:.2f}) D {opt['poly']['D']:.4g} r {opt['poly']['r']:.4g} ({opt['poly']['where']}) mse_poly {opt['poly']['mse']:.2f}; "
          f"whole-domain optimum K {opt['all']['K']:.3e} D {opt['all']['D']:.4g} mse {opt['all']['mse']:.2f} [{time.time() - t0:.0f} s]", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dx", type=int, required=True, choices=[2, 4, 8])
    p.add_argument("--model", required=True, choices=["split", "AD"])
    p.add_argument("--pilot", type=int, default=0)
    a = p.parse_args()
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("fits", "x")))
    G = load_grid(a.dx)
    print(f"grid {a.dx} m {G['shape']}: {G['domain'].sum():,} cells, {G['outlets'].sum()} outlets, {(G['domain'] & G['poly']).sum():,} in the polygon [{time.time() - t0:.0f} s]", flush=True)
    if a.model == "split":
        run_split(G, t0)
    else:
        run_ad(G, a.pilot, t0)


if __name__ == "__main__":
    main()
