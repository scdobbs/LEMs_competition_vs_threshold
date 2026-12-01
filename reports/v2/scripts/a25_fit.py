#!/usr/bin/env python3
"""Addendum 25, Part B items 1-2 (decisions 2.2-2.3): the field-value runs and the misfit against D, both models, on the Addendum 23
domain (four outlets held, no-flux divides, misfit inside the M&D polygon, m = 0.33).

  --model split                                   the four field-value runs (K0, field D; U = 65 / 35, D = 0.0025 / 0.0032) and the
                                                  closed-form profile over D with K re-fitted (one reduction of the 876 m2 network)
  --model AD --stage field                        the four field-value factorisations (r = K0(U) / D, surface h + (U/D) g)
  --model AD --stage pilot                        N_PILOT dense-grid factorisations; prints the time per evaluation and the estimate
  --model AD --stage grid   --task i --ntask n    the remaining grid points, task i of n
  --model AD --stage verify --task i --ntask n    one verification factorisation per D value (parabolic minimum over the grid), task i of n
  --model AD --stage collect                      merge every point; the profile over D (K re-fitted), the K0-fixed curve, the checks
Outputs <run>/fits/: split_field.json, split_field_surfaces.npz, split_profile.parquet; AD_field.json, AD_field_surfaces.npz,
AD_points_*.parquet, AD_points.parquet, AD_profile_D.parquet, AD_K0fixed.parquet, AD.json.
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a25_common import (  # noqa: E402
    FIELD_RUNS,
    N_PILOT,
    R_DENSE,
    U_PRIMARY,
    M,
    a23_fits,
    ad_best_y,
    ad_mse,
    ad_terms,
    bounds_box,
    d_profile_values,
    domain_ad_model,
    domain_profiler,
    dump,
    fixed_values,
    json_ready,
    load_domain,
    out_path,
    parabola_min_log,
    r_grid,
    reduce_mask,
    slurm_record,
    terms_of,
)

from lemcvt.analyses.sensitivity import _fit, _q  # noqa: E402
from lemcvt.optimize.v2 import ADProfiler  # noqa: E402


def keep_masks(gd, dom: dict[str, Any]) -> dict[str, np.ndarray]:
    n = gd["rev_j"].size
    return {"all": np.ones(n, dtype=bool), "poly": dom["poly"][gd["rev_j"], gd["rev_i"]]}


def to_grid(dom: dict[str, Any], gd, flat: np.ndarray) -> tuple[np.ndarray, int]:
    Z = np.full(dom["Z"].shape, np.nan)
    Z[gd["rev_j"], gd["rev_i"]] = flat
    hole = np.isfinite(dom["Z"]) & ~np.isfinite(Z)
    Z[hole] = dom["Z"][hole]
    return Z, int(hole.sum())


# ----------------------------------------------------------------------------- the split model (closed form)

def run_split(dom: dict[str, Any], t0: float) -> None:
    fv = fixed_values(dom)
    rec = dom["rec"]
    lo, hi, Kb, Db = bounds_box(rec)
    prof = domain_profiler(dom)
    red = reduce_mask(prof, dom["net_C"], M)
    keep = keep_masks(prof.gd, dom)
    T = {k: terms_of(red, prof.Z_obs_flat, v) for k, v in keep.items()}
    ref = a23_fits()
    best_split, best_ad = ref["PF_C"]["mse_poly"], ref["AD"]["mse_poly"]
    print(f"split: reduction of the {int(red.channel_mask.sum()):,}-cell 876 m2 network, {T['poly']['n']:,} polygon cells [{time.time() - t0:.0f} s]", flush=True)
    # check: the joint box minimum reproduces the Addendum 23 fit
    xj, yj, wj = _fit(T["poly"], "joint", lo, hi, U_PRIMARY / fv["K0_primary"], None)
    chk = {"mse_joint": _q(T["poly"], xj, yj), "K": U_PRIMARY / xj, "D": U_PRIMARY / yj, "a23_mse": best_split, "a23_K": ref["PF_C"]["K"], "a23_D": ref["PF_C"]["D"]}
    chk["rel_diff_mse"] = abs(chk["mse_joint"] / best_split - 1)
    out: dict[str, Any] = {"model": "split", "fixed": fv, "bounds_rescaled": {"K": list(Kb), "D": list(Db)}, "n_cells_poly": T["poly"]["n"], "n_cells_all": T["all"]["n"],
                           "n_channel": int(red.channel_mask.sum()), "check_a23": chk, "best_split_a23": best_split, "best_AD_a23": best_ad, "runs": {}}
    surfaces: dict[str, np.ndarray] = {}
    x = fv["ks"]                                                    # U/K0 = k_s whatever U is
    for q in (q for q in FIELD_RUNS if q["model"] == "split"):
        y = q["U"] / q["D"]
        mp, ma = _q(T["poly"], x, y), _q(T["all"], x, y)
        flat = red.a + x * red.b + y * red.c
        Z, holes = to_grid(dom, prof.gd, flat)
        surfaces[q["key"]] = Z
        out["runs"][q["key"]] = {"U": q["U"], "D": q["D"], "K0": q["U"] / fv["ks"], "U_over_K": x, "U_over_D": y, "mse_poly": mp, "mse_all": ma, "ratio_own_best": mp / best_split,
                                 "ratio_AD_best": mp / best_ad, "surface_holes": holes, "primary": q["primary"]}
        print(f"split field {q['key']}: U/D {y:.4g} mse_poly {mp:.1f} ({mp / best_split:.2f} x own best, {mp / best_ad:.2f} x AD best) [{time.time() - t0:.0f} s]", flush=True)
    # the profile over D at the primary U, K re-fitted (exact minimum over U/K at fixed U/D inside the K box), and K0 fixed
    Dv, named = d_profile_values(fv)
    rows = []
    for D in Dv:
        y = U_PRIMARY / D
        row: dict[str, Any] = {"D": float(D), "y": y}
        for lab in ("poly", "all"):
            xk, _yk, where = _fit(T[lab], "fix_y", lo, hi, U_PRIMARY / fv["K0_primary"], y)
            row.update({f"mse_{lab}": _q(T[lab], xk, y), f"K_{lab}": U_PRIMARY / xk, f"K_over_K0_{lab}": (U_PRIMARY / xk) / fv["K0_primary"], f"where_{lab}": where,
                        f"mse_K0_{lab}": _q(T[lab], x, y)})
        row["named"] = next((k for k, v in named.items() if abs(v - D) < 1e-15), "")
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_parquet(out_path("fits", "split_profile.parquet"), index=False)
    j = int(np.argmin(df.mse_poly.to_numpy()))
    out["profile"] = {"n_D": int(df.shape[0]), "D_range": list(map(float, (Dv.min(), Dv.max()))), "named": named, "minimum_poly": df.iloc[j].to_dict(),
                      "note": "closed form from the Gram terms; the curve at U = 35 m/Myr is this curve at D x 65/35 (only U/D enters once K is re-fitted)"}
    out["at_field_D"] = {k: df[np.isclose(df.D, v)].iloc[0].to_dict() for k, v in named.items()}
    np.savez_compressed(out_path("fits", "split_field_surfaces.npz"), **{k: v.astype(np.float32) for k, v in surfaces.items()})
    out["wall_s"] = time.time() - t0
    dump(json_ready(out), out_path("fits", "split_field.json"))
    print(f"split: profile minimum at D {df.D[j]:.4g} mse {df.mse_poly[j]:.2f}; check vs a23 rel {chk['rel_diff_mse']:.2e}; done [{time.time() - t0:.0f} s]", flush=True)


# ----------------------------------------------------------------------------- AD

class AD:
    def __init__(self, dom: dict[str, Any]):
        from lemcvt.models.common import extract_grid_data
        self.dom = dom
        self.fv = fixed_values(dom)
        self.adm = domain_ad_model(dom)
        self.gd = extract_grid_data(dom["Z"], dom["A"], dom["FD"], 1.0, outlets=dom["outlets"], noflux_outside=True)
        self.obs = dom["Z"][self.gd["rev_j"], self.gd["rev_i"]].astype(float)
        self.masks = keep_masks(self.gd, dom)
        self.prof = ADProfiler(self.adm, self.obs, U_PRIMARY)
        self.walls: list[float] = []

    def evaluate(self, r: float, kind: str, **extra) -> tuple[dict[str, Any], dict[str, Any]]:
        red = self.prof.reduce(float(r))
        t = ad_terms(self.obs, red, self.masks)
        row: dict[str, Any] = {"r": float(r), "kind": kind, "wall_s": red["wall_s"]}
        for lab in ("poly", "all"):
            row.update({f"n_{lab}": t[lab]["n"], f"gg_{lab}": t[lab]["gg"], f"gr_{lab}": t[lab]["gr"], f"rr_{lab}": t[lab]["rr"]})
            yb, mb = ad_best_y(t[lab])
            row.update({f"ybest_{lab}": yb, f"msebest_{lab}": mb})
        row.update(extra)
        self.walls.append(red["wall_s"])
        return row, red


def terms_from_row(row: pd.Series | dict[str, Any], lab: str) -> dict[str, float]:
    return {"n": row[f"n_{lab}"], "gg": row[f"gg_{lab}"], "gr": row[f"gr_{lab}"], "rr": row[f"rr_{lab}"]}


def load_points(pattern: str = "AD_points_*.parquet") -> pd.DataFrame:
    files = sorted(glob.glob(out_path("fits", pattern)))
    files = [f for f in files if not f.endswith("AD_points.parquet")]
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).sort_values("r").reset_index(drop=True)


def pilot_points() -> np.ndarray:
    dense = np.logspace(math.log10(R_DENSE[0]), math.log10(R_DENSE[1]), R_DENSE[2])
    return dense[:: max(1, R_DENSE[2] // N_PILOT)][:N_PILOT]


def run_ad_field(ad: AD, t0: float) -> None:
    ref = a23_fits()
    best_ad, best_split = ref["AD"]["mse_poly"], ref["PF_C"]["mse_poly"]
    out: dict[str, Any] = {"model": "AD", "fixed": ad.fv, "n_cells": int(ad.gd["rev_j"].size), "n_cells_poly": int(ad.masks["poly"].sum()), "runs": {}}
    rows, surfaces = [], {}
    for q in (q for q in FIELD_RUNS if q["model"] == "AD"):
        K0 = q["U"] / ad.fv["ks"]
        r, y = K0 / q["D"], q["U"] / q["D"]
        row, red = ad.evaluate(r, "field", D_target=q["D"], U_target=q["U"], key=q["key"])
        rows.append(row)
        mp, ma = ad_mse(terms_from_row(row, "poly"), y), ad_mse(terms_from_row(row, "all"), y)
        Z, holes = to_grid(ad.dom, ad.gd, red["h"] + y * red["g"])
        surfaces[q["key"]] = Z
        out["runs"][q["key"]] = {"U": q["U"], "D": q["D"], "K0": K0, "r": r, "U_over_D": y, "mse_poly": mp, "mse_all": ma, "ratio_own_best": mp / best_ad, "ratio_split_best": mp / best_split,
                                 "surface_holes": holes, "primary": q["primary"], "wall_s": row["wall_s"],
                                 "D_refit_at_this_r": {"D": q["U"] / row["ybest_poly"], "mse_poly": row["msebest_poly"]}}
        print(f"AD field {q['key']}: r {r:.4g} U/D {y:.4g} mse_poly {mp:.1f} ({mp / best_ad:.2f} x own best, {mp / best_split:.2f} x split best); {row['wall_s']:.0f} s [{time.time() - t0:.0f} s]", flush=True)
    pd.DataFrame(rows).to_parquet(out_path("fits", "AD_points_field.parquet"), index=False)
    np.savez_compressed(out_path("fits", "AD_field_surfaces.npz"), **{k: v.astype(np.float32) for k, v in surfaces.items()})
    out["s_per_evaluation"] = float(np.mean(ad.walls))
    out["wall_s"] = time.time() - t0
    dump(json_ready(out), out_path("fits", "AD_field.json"))


def run_ad_pilot(ad: AD, t0: float) -> None:
    pts = pilot_points()
    rows = []
    for i, r in enumerate(pts):
        row, _red = ad.evaluate(r, "grid")
        rows.append(row)
        print(f"AD pilot {i + 1}/{pts.size}: r {r:.4g} best-D mse_poly {row['msebest_poly']:.1f} at D {U_PRIMARY / row['ybest_poly']:.4g}; {row['wall_s']:.0f} s (mean {np.mean(ad.walls):.0f}) [{time.time() - t0:.0f} s]", flush=True)
    pd.DataFrame(rows).to_parquet(out_path("fits", "AD_points_pilot.parquet"), index=False)
    n_rest = r_grid().size - pts.size
    Dv, _named = d_profile_values(ad.fv)
    s = float(np.mean(ad.walls))
    est = {"s_per_evaluation": s, "n_grid_remaining": int(n_rest), "n_verify": int(Dv.size), "n_field": 4,
           "estimate_h_wall_single_core": s * (n_rest + Dv.size) / 3600.0, "estimate_core_h_at_2_cpus": 2 * s * (n_rest + Dv.size + 4 + pts.size) / 3600.0}
    dump(json_ready(est), out_path("fits", "AD_pilot.json"))
    print(f"AD pilot: {pts.size} evaluations at {s:.0f} s each -> {n_rest} grid + {Dv.size} verification evaluations ~ {est['estimate_h_wall_single_core']:.2f} h of factorisation; "
          f"whole AD part ~ {est['estimate_core_h_at_2_cpus']:.1f} core-h if serc allocates 2 CPUs per task [{time.time() - t0:.0f} s]", flush=True)


def run_ad_grid(ad: AD, task: int, ntask: int, t0: float) -> None:
    done = set(np.round(np.log10(pilot_points()), 10).tolist())
    rest = np.array([r for r in r_grid() if round(math.log10(r), 10) not in done])
    mine = rest[task::ntask]
    rows = []
    for i, r in enumerate(mine):
        row, _red = ad.evaluate(r, "grid")
        rows.append(row)
        print(f"AD grid task {task}: {i + 1}/{mine.size} r {r:.4g} best-D mse_poly {row['msebest_poly']:.1f} at D {U_PRIMARY / row['ybest_poly']:.4g}; {row['wall_s']:.0f} s (mean {np.mean(ad.walls):.0f}) [{time.time() - t0:.0f} s]", flush=True)
        pd.DataFrame(rows).to_parquet(out_path("fits", f"AD_points_grid_{task}.parquet"), index=False)


def run_ad_verify(ad: AD, task: int, ntask: int, t0: float) -> None:
    pts = load_points()
    pts = pts[pts.kind.isin(["grid"])].sort_values("r").reset_index(drop=True)
    lr = np.log10(pts.r.to_numpy())
    Dv, _named = d_profile_values(ad.fv)
    mine = Dv[task::ntask]
    rows = []
    for i, D in enumerate(mine):
        y = U_PRIMARY / D
        f = np.array([ad_mse(terms_from_row(q, "poly"), y) for _, q in pts.iterrows()])
        j = int(np.argmin(f))
        edge = j == 0 or j == f.size - 1
        if edge:
            r_star = pts.r[j]
        else:
            r_star = 10 ** parabola_min_log(lr[j - 1: j + 2], f[j - 1: j + 2])
        row, _red = ad.evaluate(r_star, "verify", D_target=float(D), grid_min_r=float(pts.r[j]), grid_min_mse_poly=float(f[j]), grid_edge=bool(edge))
        row["mse_poly_at_D"] = ad_mse(terms_from_row(row, "poly"), y)
        rows.append(row)
        print(f"AD verify task {task}: {i + 1}/{mine.size} D {D:.4g}: grid min {f[j]:.2f} at r {pts.r[j]:.4g}; parabola r* {r_star:.4g} -> {row['mse_poly_at_D']:.2f} "
              f"(gain {f[j] - row['mse_poly_at_D']:+.2f}); {row['wall_s']:.0f} s [{time.time() - t0:.0f} s]", flush=True)
        pd.DataFrame(rows).to_parquet(out_path("fits", f"AD_points_verify_{task}.parquet"), index=False)


def run_ad_collect(ad_fv: dict[str, Any], t0: float) -> None:
    pts = load_points()
    pts.to_parquet(out_path("fits", "AD_points.parquet"), index=False)
    ref = a23_fits()
    K0 = ad_fv["K0_primary"]
    Dv, named = d_profile_values(ad_fv)
    rows = []
    for D in Dv:
        y = U_PRIMARY / D
        row: dict[str, Any] = {"D": float(D), "y": y, "named": next((k for k, v in named.items() if abs(v - D) < 1e-15), "")}
        for lab in ("poly", "all"):
            f = np.array([ad_mse(terms_from_row(q, lab), y) for _, q in pts.iterrows()])
            j = int(np.argmin(f))
            grid_only = pts.kind.eq("grid").to_numpy()
            jg = int(np.argmin(np.where(grid_only, f, np.inf)))
            row.update({f"mse_{lab}": float(f[j]), f"r_{lab}": float(pts.r[j]), f"K_{lab}": float(pts.r[j] * D), f"K_over_K0_{lab}": float(pts.r[j] * D / K0), f"kind_{lab}": str(pts.kind[j]),
                        f"mse_gridonly_{lab}": float(f[jg]), f"r_gridonly_{lab}": float(pts.r[jg]), f"verified_gain_{lab}": float(f[jg] - f[j])})
            ver = pts[(pts.kind == "verify") & np.isclose(pts.D_target.fillna(-1), D)]
            row[f"verify_point_mse_{lab}"] = float(ad_mse(terms_from_row(ver.iloc[0], lab), y)) if len(ver) else float("nan")
            row[f"verify_point_r_{lab}"] = float(ver.r.iloc[0]) if len(ver) else float("nan")
            row[f"verify_grid_edge_{lab}"] = bool(ver.grid_edge.iloc[0]) if len(ver) else False
        rows.append(row)
    prof = pd.DataFrame(rows)
    prof.to_parquet(out_path("fits", "AD_profile_D.parquet"), index=False)
    # K = K0, D free: along the grid, D = K0 / r and y = U r / K0
    g = pts[pts.kind == "grid"].sort_values("r")
    k0rows = []
    for _, q in g.iterrows():
        D = K0 / q.r
        y = U_PRIMARY / D
        k0rows.append({"r": float(q.r), "D": float(D), "mse_poly": ad_mse(terms_from_row(q, "poly"), y), "mse_all": ad_mse(terms_from_row(q, "all"), y)})
    k0 = pd.DataFrame(k0rows)
    k0.to_parquet(out_path("fits", "AD_K0fixed.parquet"), index=False)
    # joint optimum from every point as a consistency check against Addendum 23
    jb = int(np.argmin(pts.msebest_poly.to_numpy()))
    chk = {"best_point_mse_poly": float(pts.msebest_poly[jb]), "best_point_r": float(pts.r[jb]), "best_point_D": float(U_PRIMARY / pts.ybest_poly[jb]), "a23_mse": ref["AD"]["mse_poly"],
           "a23_D": ref["AD"]["D"], "rel_diff": float(pts.msebest_poly[jb] / ref["AD"]["mse_poly"] - 1), "note": "the Addendum 23 optimum is a Brent point not on this grid; the grid minimum should be within a few tenths of a percent"}
    jp = int(np.argmin(prof.mse_poly.to_numpy()))
    jk = int(np.argmin(k0.mse_poly.to_numpy()))
    out = {"model": "AD", "fixed": ad_fv, "n_points": int(pts.shape[0]), "n_by_kind": pts.kind.value_counts().to_dict(), "s_per_evaluation": float(pts.wall_s.mean()),
           "factorisation_s_total": float(pts.wall_s.sum()), "r_grid": {"n": int(r_grid().size), "range": [float(r_grid().min()), float(r_grid().max())], "dense": list(R_DENSE),
                                                                         "ratio_dense": float((R_DENSE[1] / R_DENSE[0]) ** (1 / (R_DENSE[2] - 1)))},
           "profile_minimum_poly": prof.iloc[jp].to_dict(), "K0_fixed_minimum_poly": k0.iloc[jk].to_dict(), "check_a23": chk,
           "at_field_D": {k: prof[np.isclose(prof.D, v)].iloc[0].to_dict() for k, v in named.items()},
           "verified_gain_poly": {"max": float(prof.verified_gain_poly.max()), "median": float(prof.verified_gain_poly.median())},
           "n_grid_edge": int(prof.verify_grid_edge_poly.sum()), "wall_s": time.time() - t0}
    dump(json_ready(out), out_path("fits", "AD.json"))
    print(f"AD collect: {pts.shape[0]} points; profile minimum D {prof.D[jp]:.4g} mse {prof.mse_poly[jp]:.2f} K/K0 {prof.K_over_K0_poly[jp]:.2f}; K0-fixed minimum D {k0.D[jk]:.4g} mse {k0.mse_poly[jk]:.1f}; "
          f"check vs a23 {chk['rel_diff']:+.2e}; grid-edge minima {out['n_grid_edge']} [{time.time() - t0:.0f} s]", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["split", "AD"])
    p.add_argument("--stage", default="", choices=["", "field", "pilot", "grid", "verify", "collect"])
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--ntask", type=int, default=1)
    a = p.parse_args()
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("fits", "x")))
    dom = load_domain()
    print(f"domain {dom['shape']}: {dom['domain'].sum():,} cells, {dom['outlets'].sum()} outlets, k_s {dom['rec']['measured']['ks']:.4g} [{time.time() - t0:.0f} s]", flush=True)
    if a.model == "split":
        run_split(dom, t0)
        return
    if a.stage == "collect":
        run_ad_collect(fixed_values(dom), t0)
        return
    ad = AD(dom)
    print(f"AD model built: {ad.gd['rev_j'].size:,} cells [{time.time() - t0:.0f} s]", flush=True)
    if a.stage == "field":
        run_ad_field(ad, t0)
    elif a.stage == "pilot":
        run_ad_pilot(ad, t0)
    elif a.stage == "grid":
        run_ad_grid(ad, a.task, a.ntask, t0)
    elif a.stage == "verify":
        run_ad_verify(ad, a.task, a.ntask, t0)
    else:
        raise SystemExit("AD needs --stage")
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
