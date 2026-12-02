#!/usr/bin/env python3
"""Addendum 27, Part A (directive section 2): the checks that need no new solve, and the collection of the two that do.

  --stage crest    A3: crest curvature on the lidar, on the Addendum 26 A1-A3 best surfaces and on the linear split model at the field
                   D with U = 35 m/Myr (the Addendum 25 surface that matched the lidar's crests), three ways: the 11 m quadratic at
                   the lidar's crest pixels (the Addendum 25-26 reading), Heimsath et al.'s 5 m Laplacian at the same pixels, and the
                   11 m quadratic (and the 5 m Laplacian) on each surface's own crest set. Reading C-W.
  --stage spacing  A4: each grid's own relief D and crest D on the block-mean lidar of 1, 2, 4, 8 m with the Addendum 23 methods,
                   and the Addendum 23 / 26 fitted split D over the relief D and AD D over the crest D.
  --stage collect  A1 and A2 from the continuation chains of a27_nonlinear.py: misfit against K / K0 and its parabola vertex (C-K);
                   the lowest steady S_c under the 0.5, 1 and 2 % interior-clip rules.
Outputs <run>/parta/{crest.json,spacing.json,nonlinear.json}.

Choices made in applying the directive (listed in the report's appendix):
  - A3: surfaces = the Addendum 26 best converged ones (A1 S_c 0.561, A2 0.724, A3 0.561) and, where the A2 chains of this addendum
    give a different floor under the 1 % rule, that surface too. Own crest set = a25_common.own_crest_set (the Addendum 19/23 hilltop
    rules on the surface's own filled D8, inside the polygon). The 5 m Laplacian on the own set is added.
  - A4: the coarse grids are the Addendum 26 ones (their box, D8 and area). The hilltop rule on a grid of spacing dx uses that grid's
    own D8 network at 1e3 m2, slope <= 0.4, the road buffer read at the cell centres from the 1 m road-distance grid, and a
    curvature window of 2 w + 1 cells with w = max(1, round(5 / dx)) (11 m at 1 m; 10 m at 2 m; 12 m at 4 m; 24 m at 8 m, the
    smallest window an 8 m grid has). The mapped-head network on a grid: the Addendum 21 pick seeds mapped to the cell holding them,
    then downstream on that grid's D8. The 1 m row must reproduce the domain record (crest curvature and relief D).
  - A1: the parabola is in K / K0 through the three lowest-misfit converged evaluations (the K = K0 point is the Addendum 26 A1
    evaluation at that S_c); if they do not bracket the vertex it is reported as an extrapolation. C-K is read at S_c = 0.561.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a19_common import hilltop_set, segment_bootstrap_median, segments_of  # noqa: E402
from a21_common import mask_from_entries  # noqa: E402
from a23_common import (  # noqa: E402
    FULL_ORIGIN,
    HILLTOP_A_C,
    N_BOOT_SEG,
    ROAD_BUFFER_HILLTOP_M,
    SEED,
    U,
    a21_path,
    dump,
    json_ready,
    load_domain,
    load_json,
    slurm_record,
)
from a23_common import out_path as a23_out  # noqa: E402
from a25_common import (  # noqa: E402
    crest_sets,
    curvature_a,
    curvature_b_at,
    curvature_b_grid,
    load_field_surfaces,
    own_crest_set,
    segment_median,
)
from a26_common import load_grid  # noqa: E402
from a27_common import CK_RANGE, CLIP_RULES, CW_FACTOR, SC_A1K, a26_path, a26_surface, out_path  # noqa: E402

from lemcvt.analyses.er_star import trace_to_channel  # noqa: E402
from lemcvt.measure.hilltop_curvature import total_curvature  # noqa: E402

# ----------------------------------------------------------------------------- A3

def stage_crest(t0: float) -> None:
    dom = load_domain()
    cs = crest_sets(dom)
    rows, cols, seg_at = cs["rows"], cs["cols"], cs["seg_at"]
    road = dom["road_dist"] <= ROAD_BUFFER_HILLTOP_M
    fs = load_field_surfaces()
    key35 = [k for k in fs if k.startswith("SP") and "35" in k and "25" in k]
    S: dict[str, dict[str, Any]] = {"obs": {"Z": dom["Z"], "plain": "Real landscape (lidar)", "U": None, "D": None}}
    for run, sc, Uv, Dv in (("A1", SC_A1K[0], 65e-6, 0.0025), ("A2", SC_A1K[1], 65e-6, 0.0032), ("A3", SC_A1K[0], 35e-6, 0.0025)):
        S[run] = {"Z": np.load(a26_surface(run, sc)).astype(float), "plain": f"Nonlinear split model {run} (S_c = {sc:.3f})", "U": Uv, "D": Dv, "S_c": sc}
    for extra in sorted(glob.glob(out_path("parta", "floor_*.npy"))):
        k = os.path.basename(extra)[:-4]
        S[k] = {"Z": np.load(extra).astype(float), "plain": k, "U": None, "D": None}
    assert len(key35) == 1, list(fs)
    S["linear_U35"] = {"Z": fs[key35[0]], "plain": "Linear split model at the field D, U = 35 m/Myr (Addendum 25)", "U": 35e-6, "D": 0.0025}
    rec: dict[str, Any] = {"n_lidar_crest_pixels": int(rows.size), "per_surface": {}, "a25_key_linear_U35": key35[0]}
    for k, v in S.items():
        t1 = time.perf_counter()
        Z = v["Z"]
        Ca = curvature_a(Z)
        Cb = curvature_b_grid(Z)
        a_l = segment_median(Ca[rows, cols], seg_at)
        vb = curvature_b_at(Cb, rows, cols)
        okb = np.isfinite(vb)
        b_l = segment_median(vb[okb], seg_at[okb])
        own = own_crest_set(Z, road, dom["poly"])
        om = own.pop("mask")
        orr, occ = np.nonzero(om)
        vbo = curvature_b_at(Cb, orr, occ)
        oko = np.isfinite(vbo)
        seg_o = segments_of(om)[orr, occ]
        b_own = segment_median(vbo[oko], seg_o[oko]) if oko.any() else {"median": None}
        q = {"plain": v["plain"], "U_over_D": (v["U"] / v["D"]) if v["U"] else None, "a_lidar_pixels": a_l, "b_lidar_pixels": b_l | {"n_finite": int(okb.sum())},
             "a_own_crests": {"median": own["C_median"], "ci68": own["ci68"], "n": own["n_in_poly"], "n_segments": own["n_segments"]}, "b_own_crests": b_own | {"n_finite": int(oko.sum())},
             "own_overlap_with_lidar_pixels": int((om & cs["in_poly"]).sum())}
        rec["per_surface"][k] = q
        print(f"{k}: 11 m at lidar pixels {a_l['median']:.5f}; 5 m Laplacian at lidar pixels {b_l['median']:.5f}; own crests ({own['n_in_poly']} px): 11 m {own['C_median']:.5f}, 5 m "
              f"{b_own['median'] if b_own['median'] is None else round(b_own['median'], 5)}; U/D {q['U_over_D']} [{time.perf_counter() - t1:.0f} s]", flush=True)
    lid = rec["per_surface"]["obs"]
    for q in rec["per_surface"].values():
        q["ratio_to_lidar"] = {m: (q[m]["median"] / lid[m]["median"]) if q[m].get("median") and lid[m].get("median") else None for m in ("a_lidar_pixels", "b_lidar_pixels", "a_own_crests", "b_own_crests")}
        q["over_U_over_D"] = {m: (q[m]["median"] / q["U_over_D"]) if q["U_over_D"] and q[m].get("median") else None for m in ("a_lidar_pixels", "b_lidar_pixels", "a_own_crests", "b_own_crests")}
        q["over_own_11m_at_lidar_pixels"] = {m: (q[m]["median"] / q["a_lidar_pixels"]["median"]) if q[m].get("median") else None for m in ("b_lidar_pixels", "a_own_crests", "b_own_crests")}
    a1 = rec["per_surface"]["A1"]
    r_b, r_own = a1["over_own_11m_at_lidar_pixels"]["b_lidar_pixels"], a1["over_own_11m_at_lidar_pixels"]["a_own_crests"]
    rec["C_W"] = {"rule": f"A1: the 5 m Laplacian at the lidar's crest pixels or the 11 m reading on its own crest set >= {CW_FACTOR} x its 11 m reading at the lidar's crest pixels",
                  "reading_11m_lidar_pixels": a1["a_lidar_pixels"]["median"], "ratio_5m": r_b, "ratio_own": r_own, "holds": bool(max(r_b or 0, r_own or 0) >= CW_FACTOR)}
    dump(json_ready(rec), out_path("parta", "crest.json"))
    print(f"C-W: A1 5 m / 11 m at the lidar pixels {r_b:.2f}, own crests / lidar pixels {r_own:.2f} -> {'holds' if rec['C_W']['holds'] else 'fails'} [{time.time() - t0:.0f} s]", flush=True)


# ----------------------------------------------------------------------------- A4

def stage_spacing(t0: float) -> None:
    dom = load_domain()
    x0f, y1f = FULL_ORIGIN
    sd = np.load(a21_path("grid12", "TTV2_seeds.npz"))
    sx, sy = x0f + sd["pick_seed_c"].astype(float) + 0.5, y1f - sd["pick_seed_r"].astype(float) - 0.5
    fits = {1: {"split_D": load_json(a23_out("fits", "fixed.json"))["models"]["PF_C"]["D"], "AD_D": load_json(a23_out("fits", "AD.json"))["optimum_poly"]["D"]}}
    for dx in (2, 4, 8):
        fits[dx] = {"split_D": load_json(a26_path("fits", f"dx{dx}_split.json"))["fit"]["D"], "AD_D": load_json(a26_path("fits", f"dx{dx}_AD.json"))["optimum_poly"]["D"]}
    recd = dom["rec"]["measured"]
    out: dict[str, Any] = {"record_1m": {"D_relief": recd["D_relief"], "crest_C_in_polygon": recd["crest"]["C_ht_Lf_in_polygon"]["median"], "crest_C_all": recd["crest"]["C_ht_Lf"]["median"],
                                         "D_form": recd["crest"]["D_form"], "D_form_in_polygon": recd["crest"]["D_form_in_polygon"]}, "per_dx": {}}
    for dx in (1, 2, 4, 8):
        G = load_grid(dx)
        Z, A, FD, poly = G["Z"], G["A"], G["FD"], G["poly"]
        Z = np.where(G["domain"], Z, np.nan) if dx > 1 else Z
        ny, nx = Z.shape
        w = 5 if dx == 1 else max(1, int(round(5.0 / dx)))
        # roads: the 1 m road distance at the cell centres
        rr, cc = np.indices((ny, nx))
        x, y = G["x0"] + (cc + 0.5) * dx, G["y1"] - (rr + 0.5) * dx
        r1 = np.clip(np.floor(dom["y1"] - y).astype(int), 0, dom["shape"][0] - 1)
        c1 = np.clip(np.floor(x - dom["x0"]).astype(int), 0, dom["shape"][1] - 1)
        road = dom["road_dist"][r1, c1] <= ROAD_BUFFER_HILLTOP_M
        C = -total_curvature(Z, w, float(dx), float(dx))
        hs = hilltop_set(Z, A, FD, float(dx), float(dx), HILLTOP_A_C, w_f=w, road_mask=road, segment_min_px=50, C_at_Lf=C)
        counted = hs["masks"]["roadfree"] & np.isfinite(C) & (C > 1e-9)
        seg = segments_of(counted)
        inp = counted & poly
        cb_all = segment_bootstrap_median(C[counted], seg[counted], N_BOOT_SEG, seed=SEED)
        cb = segment_bootstrap_median(C[inp], seg[inp], N_BOOT_SEG, seed=SEED)
        # the mapped-head network on this grid
        pr = np.floor((G["y1"] - sy) / dx).astype(int)
        pc = np.floor((sx - G["x0"]) / dx).astype(int)
        on = (pr >= 0) & (pr < ny) & (pc >= 0) & (pc < nx)
        on &= G["domain"][np.clip(pr, 0, ny - 1), np.clip(pc, 0, nx - 1)]
        net = mask_from_entries(pr[on], pc[on], A, FD)
        rows, cols = np.nonzero(inp)
        trc = trace_to_channel(Z, net.astype(float), FD, float(dx), float(dx), rows, cols, 0.5)
        used = trc["reached"] & (trc["L_H"] > 0) & (trc["R"] > 0)
        Dr = np.where(used, U * trc["L_H"] ** 2 / (2 * np.where(trc["R"] > 0, trc["R"], np.nan)), np.nan)
        rb = segment_bootstrap_median(Dr, seg[rows, cols], N_BOOT_SEG, seed=SEED)
        D_crest_all, D_crest_poly = U / cb_all["median"], U / cb["median"]
        q = {"dx": dx, "window_m": (2 * w + 1) * dx, "n_crest": int(counted.sum()), "n_crest_in_polygon": int(inp.sum()), "crest_C": cb_all, "crest_C_in_polygon": cb, "D_crest": D_crest_all,
             "D_crest_in_polygon": D_crest_poly, "n_pick_seeds": int(on.sum()), "n_mapped_network": int(net.sum()), "n_used": int(used.sum()),
             "L_H_median_m": float(np.median(trc["L_H"][used])), "R_median_m": float(np.median(trc["R"][used])), "D_relief": rb, "split_D": fits[dx]["split_D"], "AD_D": fits[dx]["AD_D"],
             "split_D_over_relief_D": fits[dx]["split_D"] / rb["median"], "AD_D_over_crest_D": fits[dx]["AD_D"] / D_crest_all, "AD_D_over_crest_D_in_polygon": fits[dx]["AD_D"] / D_crest_poly,
             "split_D_over_1m_relief_D": fits[dx]["split_D"] / recd["D_relief"], "AD_D_over_1m_crest_D": fits[dx]["AD_D"] / recd["crest"]["D_form"]}
        out["per_dx"][str(dx)] = q
        print(f"{dx} m: crest {int(counted.sum())} px ({int(inp.sum())} in polygon), window {q['window_m']} m, C {cb_all['median']:.5f} -> crest D {D_crest_all:.5f} (in polygon {D_crest_poly:.5f}); "
              f"relief D {rb['median']:.5f} (L_H {q['L_H_median_m']:.0f} m, R {q['R_median_m']:.1f} m, n {int(used.sum())}); split D / relief D {q['split_D_over_relief_D']:.2f}, "
              f"AD D / crest D {q['AD_D_over_crest_D']:.3f} [{time.time() - t0:.0f} s]", flush=True)
    q1 = out["per_dx"]["1"]
    out["check_1m"] = {"D_relief_rel_diff": q1["D_relief"]["median"] / recd["D_relief"] - 1, "crest_C_rel_diff": q1["crest_C"]["median"] / recd["crest"]["C_ht_Lf"]["median"] - 1,
                       "n_crest_in_polygon_record": recd["crest"]["n_counted_in_polygon"]}
    print(f"1 m check against the domain record: relief D {out['check_1m']['D_relief_rel_diff']:+.2e}, crest C {out['check_1m']['crest_C_rel_diff']:+.2e}", flush=True)
    dump(json_ready(out), out_path("parta", "spacing.json"))


# ----------------------------------------------------------------------------- A1, A2

def parabola3(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    p = np.polyfit(x, y, 2)
    if p[0] <= 0:
        return {"vertex": None, "note": "the three points are not convex"}
    v = float(-p[1] / (2 * p[0]))
    return {"vertex": v, "min": float(np.polyval(p, v)), "bracketed": bool(x.min() <= v <= x.max()), "points_x": x.tolist(), "points_y": y.tolist()}


def stage_collect(t0: float) -> None:
    out: dict[str, Any] = {"A1": {}, "A2": {}}
    a26 = {r: pd.read_parquet(a26_path("nl", f"{r}_rows.parquet")) for r in ("A1", "A2", "A3")}
    # "A1": the directive's chain (each step from the previous converged surface as it is); "A1_carried": the added chain whose start is
    # carried to the new channel elevations (see a27_nonlinear.py)
    for key, prefix in (("A1", "A1K"), ("A1_carried", "A1Kc")):
        out[key] = {}
        for sc in SC_A1K:
            base = a26["A1"][np.abs(np.log(a26["A1"].S_c / sc)) < 1e-9].iloc[0]
            rows = [{"K_over_K0": 1.0, "mse_poly": float(base.mse_poly), "mse_all": float(base.mse_all), "outcome": base.outcome, "converged": bool(base.converged),
                     "frac_clipped_interior": float(base.frac_clipped_interior), "n_iter": int(base.n_iter), "kind": "Addendum 26 A1", "value_from": None, "wall_s": 0.0, "flux_rel_error": float(base.flux_rel_error)}]
            ended = {}
            for d in ("down", "up"):
                p = out_path("nl", f"{prefix}_sc{sc:.6g}_{d}_rows.parquet")
                if os.path.exists(p):
                    df = pd.read_parquet(p)
                    rows += df[["K_over_K0", "mse_poly", "mse_all", "outcome", "converged", "frac_clipped_interior", "n_iter", "kind", "value_from", "wall_s", "flux_rel_error"]].to_dict("records")
                    okk = df[df.converged]
                    ended[d] = float(okk.K_over_K0.min() if d == "down" else okk.K_over_K0.max()) if len(okk) else 1.0
            df = pd.DataFrame(rows).sort_values("K_over_K0")
            res: dict[str, Any] = {"S_c": sc, "rows": df.to_dict("records"), "reached": ended, "n_evaluations_new": int(len(df) - 1), "n_not_converged": int((~df.converged).sum()),
                                   "wall_h": float(df.wall_s.sum() / 3600.0), "max_mass_rel_error": float(np.nanmax(np.abs(df.flux_rel_error[df.converged])))}
            for label, sel in (("converged", df.outcome == "converged"), ("newton_converged", df.converged)):
                g = df[sel].drop_duplicates("K_over_K0")
                if len(g) >= 3:
                    best3 = g.nsmallest(3, "mse_poly").sort_values("K_over_K0")
                    res[f"parabola_{label}"] = parabola3(best3.K_over_K0.to_numpy(), best3.mse_poly.to_numpy()) | {"n_points_available": int(len(g)), "best_point": g.nsmallest(1, "mse_poly")[["K_over_K0", "mse_poly"]].iloc[0].to_dict()}
                else:
                    res[f"parabola_{label}"] = {"vertex": None, "note": f"only {len(g)} points", "n_points_available": int(len(g))}
            out[key][f"{sc:.6g}"] = res
            pv = res["parabola_converged"]
            print(f"{key} S_c {sc:.4g}: {len(df)} evaluations, {res['n_not_converged']} not converged, reached {ended}; best K/K0 (parabola through the three best converged) {pv.get('vertex')}", flush=True)
        v = out[key][f"{SC_A1K[0]:.6g}"]["parabola_converged"].get("vertex")
        out["C_K" if key == "A1" else "C_K_carried"] = {"rule": f"best K / K0 at S_c = {SC_A1K[0]:.3f} within {CK_RANGE[0]}-{CK_RANGE[1]}", "value": v, "holds": (bool(CK_RANGE[0] <= v <= CK_RANGE[1]) if v is not None else None)}
    for run in ("A1", "A2", "A3"):
        cols = ["S_c", "mse_poly", "mse_all", "outcome", "converged", "frac_clipped_interior", "n_iter", "stop_reason", "wall_s", "flux_rel_error"]
        old = a26[run][a26[run].S_c < 2.5][cols].assign(source="Addendum 26")
        p = out_path("nl", f"{run}S_rows.parquet")
        new = pd.read_parquet(p)[cols + ["kind"]].assign(source="Addendum 27 chain") if os.path.exists(p) else pd.DataFrame(columns=cols + ["kind", "source"])
        df = pd.concat([old, new], ignore_index=True).sort_values("S_c", ascending=False)
        res = {"rows_new": new.sort_values("S_c", ascending=False).to_dict("records"), "n_new": int(len(new)), "n_new_not_converged": int((~new.converged.astype(bool)).sum()) if len(new) else 0,
               "chain_lowest_S_c": float(new.S_c.min()) if len(new) else None, "wall_h": float(new.wall_s.sum() / 3600.0) if len(new) else 0.0, "rules": {}, "reruns": {}}
        for target in (0.664948, 0.610941, 0.561321):
            hit = new[np.abs(np.log(new.S_c.astype(float) / target)) < 1e-5] if len(new) else new
            if len(hit):
                h = hit[hit.converged.astype(bool)].iloc[0] if hit.converged.astype(bool).any() else hit.iloc[0]
                res["reruns"][f"{target:.3f}"] = {"converged": bool(h.converged), "mse_poly": float(h.mse_poly), "frac_clipped_interior": float(h.frac_clipped_interior), "outcome": h.outcome}
        for rule in CLIP_RULES:
            st = df[df.converged.astype(bool) & (df.frac_clipped_interior < rule)]
            if len(st):
                lo = st.loc[st.S_c.idxmin()]
                be = st.loc[st.mse_poly.idxmin()]
                above = df[df.converged.astype(bool) & (df.frac_clipped_interior >= rule)]
                res["rules"][f"{rule:g}"] = {"floor_S_c": float(lo.S_c), "floor_mse_poly": float(lo.mse_poly), "floor_clip": float(lo.frac_clipped_interior), "floor_source": lo.source,
                                             "best_S_c": float(be.S_c), "best_mse_poly": float(be.mse_poly), "first_S_c_over_rule": float(above.S_c.max()) if len(above) else None,
                                             "resolved": bool(len(above) > 0)}
        out["A2"][run] = res
        print(f"A2 {run}: {len(new)} chain evaluations ({res['n_new_not_converged']} not converged), lowest S_c {res['chain_lowest_S_c']}; floors " +
              "; ".join(f"{float(k):.1%}: S_c {v_['floor_S_c']:.4f} misfit {v_['floor_mse_poly']:.1f}" for k, v_ in res["rules"].items()), flush=True)
    dump(json_ready(out), out_path("parta", "nonlinear.json"))
    print(f"C-K: {out['C_K']}; with the carried start: {out['C_K_carried']} [{time.time() - t0:.0f} s]", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["crest", "spacing", "collect"])
    a = p.parse_args()
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("parta", "x")))
    {"crest": stage_crest, "spacing": stage_spacing, "collect": stage_collect}[a.stage](t0)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
