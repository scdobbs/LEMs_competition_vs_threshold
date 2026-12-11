#!/usr/bin/env python3
"""Addendum 36, paste a36-4: Pelletier's fix (A4) on one consistent surface, the smoothed lidar of a36c_prep.py.

On each grid, from the smoothed surface only: the fill, the D8 receivers, D8 areas and slopes of the steady solve and of the measure;
the D-infinity areas (richdem; a36b_dinf.py s) of the f test, its bilinear d/2 step and w. The grid's held cells are held at the
smoothed (filled) surface's elevation; the domain mask and the study area are unchanged; K0 is unchanged (1 m lidar k_s).

Routing of the smoothed surface: a priority flood with the package's rule, seeded at the held cells only and confined to the domain
(flood_from; the package's routine seeds at every cell next to no-data), then the package's D8 receivers and areas. The checks: every domain cell that is not held has a receiver inside the domain, and the D8 areas arriving at the held
cells add up to the domain's area.

Rows:  S0 the smoothed lidar itself (measured; no solve);  S1 plain AD on the smoothed routing;
       S2 A4, p = 2m, c = 0.01: valley cells (f < 1.2) K0 c^p (A_Dinf/w)^p with w = c sqrt(A_Dinf), diffusion D d/w; hillslope cells
          K0 c^p (A_Dinf/d)^p, diffusion D;
       S3 as S2 with the smoothed surface's D8 area in place of A_Dinf in the incision coefficient (f test and w stay D-infinity);
       S2_c005.
Overlap of the valley cells with net_C: exact, and within max(3 m, one cell); share within 3 m of a road (Addendum 23 road cells).
--estimate prints the cost estimate. Outputs <run>/fit/dx<d>_a4f.json, dx<d>_a4f_surfaces.npz, dx<d>_a4f_arrays.npz.
usage: a36d_fit.py [--dx d]
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a36_common import KS_A_MIN, SPACINGS, D, M, Operators, dump, field_values, json_ready, load_grid, out_path, overlap, receiver_drop, slurm_record, steepness  # noqa: E402
from a36_fit import measures_1m  # noqa: E402
from a36c_fit import P, valley_test  # noqa: E402

TOL_M = 3.0
RUNS = {"S1": {"kind": "plain"}, "S2": {"kind": "a4", "c": 0.01, "area": "dinf"}, "S3": {"kind": "a4", "c": 0.01, "area": "d8"}, "S2_c005": {"kind": "a4", "c": 0.005, "area": "dinf"}}


def flood_from(Z: np.ndarray, dom: np.ndarray, seeds: np.ndarray, dx: float) -> np.ndarray:
    """The package's priority flood (Barnes et al. 2014, aggradation 1e-12 dx x distance multiplier), seeded at the given cells only
    and confined to the domain. The package's own routine seeds at every cell next to no-data, which here would drain the domain
    across its whole edge."""
    import heapq
    ny, nx = Z.shape
    z = np.where(dom, Z, np.nan).astype(np.float64).tolist()
    closed = (~dom).tolist()
    heap: list[tuple[float, int, int, int]] = []
    n = 0
    for r, c in zip(*np.nonzero(seeds & dom)):
        closed[r][c] = True
        n += 1
        heap.append((z[r][c], n, int(r), int(c)))
    heapq.heapify(heap)
    nb = [(-1, -1, 2 ** 0.5), (-1, 0, 1.0), (-1, 1, 2 ** 0.5), (0, -1, 1.0), (0, 1, 1.0), (1, -1, 2 ** 0.5), (1, 0, 1.0), (1, 1, 2 ** 0.5)]
    inc = 1e-12 * dx
    while heap:
        e, _, r, c = heapq.heappop(heap)
        for dr, dc, mult in nb:
            rr, cc = r + dr, c + dc
            if 0 <= rr < ny and 0 <= cc < nx and not closed[rr][cc]:
                if z[rr][cc] <= e:
                    z[rr][cc] = e + inc * mult
                closed[rr][cc] = True
                n += 1
                heapq.heappush(heap, (z[rr][cc], n, rr, cc))
    out = np.array(z)
    assert np.isfinite(out[dom]).all()
    return out


def route_smoothed(Zs: np.ndarray, G: dict[str, Any]) -> dict[str, Any]:
    from lemcvt.hydro.d8 import d8_area, d8_flow_direction
    d = float(G["dx"])
    dom, fixed = G["valid"], G["fixed"]
    Zf = flood_from(Zs, dom, fixed, d)
    Zp = np.pad(Zf, 2, constant_values=np.nan)                     # two no-data rows and columns: the D8 port skips comparisons in the last two
    FD = d8_flow_direction(Zp, outlets=np.pad(fixed, 2))
    A = d8_area(FD, Zp, d)
    FD, A = FD[2:-2, 2:-2].astype(np.uint8), np.where(dom, A[2:-2, 2:-2], np.nan)
    from a23_common import receiver_rc
    nr, nc, good = receiver_rc(FD)
    ny, nx = dom.shape
    inside = good & dom[np.clip(nr, 0, ny - 1), np.clip(nc, 0, nx - 1)]
    stranded = dom & ~fixed & ~inside
    chk = {"n_no_receiver": int(stranded.sum()), "area_at_held_m2": float(np.nansum(A[fixed])), "domain_area_m2": float(dom.sum() * d * d), "fill_max_m": float(np.nanmax(Zf - Zs)),
           "n_filled_gt_1cm": int(np.nansum((Zf - Zs) > 0.01)), "largest_area_is_held": bool(fixed.ravel()[int(np.nanargmax(np.where(dom, A, -1)))])}
    chk["area_budget_rel"] = chk["area_at_held_m2"] / chk["domain_area_m2"] - 1.0
    return {"Zf": Zf, "FD": FD, "A": A, "check": chk}


def near(mask_a: np.ndarray, mask_b: np.ndarray, tol_cells: float) -> np.ndarray:
    """Cells of a within tol_cells of a cell of b."""
    from scipy.ndimage import distance_transform_edt
    return mask_a & (distance_transform_edt(~mask_b) <= tol_cells + 1e-9)


def road_distance(G: dict[str, Any], d: int) -> np.ndarray | None:
    """Distance (m) from each cell of the grid to the nearest Addendum 23 road cell: at 1 m the stored field; on a coarse grid the
    smallest 1 m value inside the cell (infinite outside the 1 m domain box)."""
    from a23_common import load_domain
    dom1 = load_domain()
    rd = dom1["road_dist"]
    if not np.isfinite(rd).any():
        return None
    if d == 1:
        return rd
    fr, fc = dom1["rec"]["box"]["full_rows"], dom1["rec"]["box"]["full_cols"]
    br, bc = G["rec"]["box"]["full_rows_b"], G["rec"]["box"]["full_cols_b"]
    ny, nx = G["Z"].shape
    big = np.full((ny * d, nx * d), np.inf, dtype=np.float32)
    r0, c0 = fr[0] - br[0] * d, fc[0] - bc[0] * d                  # the 1 m box's corner inside this grid's box, in 1 m cells
    rs, cs = max(r0, 0), max(c0, 0)
    re, ce = min(r0 + rd.shape[0], ny * d), min(c0 + rd.shape[1], nx * d)
    big[rs:re, cs:ce] = rd[rs - r0: re - r0, cs - c0: ce - c0]
    return big.reshape(ny, d, nx, d).min(axis=(1, 3))


def subset_ratio(Z: np.ndarray, Gs: dict[str, Any], sub: np.ndarray, ks_ref: float) -> dict[str, Any]:
    """The channel steepness ratio on a subset of the measured cells."""
    S, ok = receiver_drop(Z, Gs)
    sel = ok & sub
    s, a = S[sel], Gs["A"][sel]
    pos = s > 0
    return {"n_cells": int(sel.sum()), "n_nonpositive": int((~pos).sum()), "ratio": float(np.exp((np.log(s[pos]) + M * np.log(a[pos])).mean())) / ks_ref if pos.sum() >= 3 else None}


def main() -> None:
    if "--estimate" in sys.argv:
        print(f"estimate: {len(RUNS)} solves per grid; at 1 m {len(RUNS)} x 105 s = {len(RUNS) * 105 / 60:.0f} min; routing of the smoothed surfaces, the coarse grids and the measures 6 min: "
              f"about 13 min x 2 CPUs = 0.45 core-hours (stop at 3)", flush=True)
        return
    only = int(sys.argv[sys.argv.index("--dx") + 1]) if "--dx" in sys.argv else None
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("fit", "x")))
    fv = field_values()
    K0, ks_ref = fv["K0"], fv["ks"]
    for d in (8, 4, 2, 1):
        if only and d != only:
            continue
        assert d in SPACINGS
        G = load_grid(d)
        v, net = G["valid"], G["net_C"]
        Zs = np.load(out_path("dinf", f"dx{d}_Zs.npy"))
        R = route_smoothed(Zs, G)
        print(f"{d} m smoothed routing: {R['check']} [{time.time() - t0:.0f} s]", flush=True)
        assert abs(R["check"]["area_budget_rel"]) < 0.01 and R["check"]["n_no_receiver"] <= 0.001 * v.sum(), R["check"]
        Gs = dict(G)
        Gs.update({"Z": R["Zf"], "A": R["A"], "FD": R["FD"]})
        inp = G["poly"] & v
        big = inp & (Gs["A"] >= KS_A_MIN) & ~G["fixed"]
        big_lidar = inp & (G["A"] >= KS_A_MIN) & ~G["fixed"]
        x = valley_test(d, "s", v)
        Ad, valley = x["A"], x["valley"]
        tol_cells = max(TOL_M, float(d)) / d
        rdist = road_distance(G, d)
        lab_in, net_in = valley & inp, net & inp
        ov = overlap(valley, net, G)
        ov.update({"tolerance_m": max(TOL_M, float(d)), "share_of_labeled_within_tol_of_network": float(near(lab_in, net, tol_cells).sum() / max(lab_in.sum(), 1)),
                   "share_of_network_within_tol_of_labeled": float(near(net_in, valley, tol_cells).sum() / max(net_in.sum(), 1)),
                   "share_of_labeled_within_3m_of_road": float((lab_in & (rdist <= max(TOL_M, 0.0))).sum() / max(lab_in.sum(), 1)) if rdist is not None else None,
                   "share_of_all_cells_within_3m_of_road": float((inp & (rdist <= TOL_M)).sum() / inp.sum()) if rdist is not None else None,
                   "share_of_all_cells_within_tol_of_network": float(near(inp, net, tol_cells).sum() / inp.sum()),
                   "share_of_own_channel_cells_labeled": float(valley[big].mean()), "share_of_labeled_within_tol_of_own_channel_cells": float(near(lab_in, v & (Gs["A"] >= KS_A_MIN), tol_cells).sum() / max(lab_in.sum(), 1)),
                   "share_of_own_channel_cells_within_tol_of_labeled": float(near(big, valley, tol_cells).sum() / max(big.sum(), 1))})
        ar = Ad[big] / Gs["A"][big]
        rec: dict[str, Any] = {"dx": d, "p": P, "routing_check": R["check"], "n_ks_cells": int(big.sum()), "n_ks_cells_lidar_routing": int(big_lidar.sum()),
                               "share_of_ks_cells_also_lidar_ks_cells": float((big & big_lidar).sum() / max(big.sum(), 1)), "share_of_ks_cells_on_network": float((big & net).sum() / max(big.sum(), 1)),
                               "dinf_over_d8_area_on_ks_cells": {"median": float(np.median(ar)), "p05": float(np.percentile(ar, 5)), "p95": float(np.percentile(ar, 95))},
                               "label": ov, "n_valley": int(valley.sum()), "runs": {}}
        ref1: dict[str, Any] = {}
        if d == 1:
            from a25_common import gradient_sigma
            from a34b_measure import hillslope_set
            hs = hillslope_set(G["a23"])
            g0 = gradient_sigma(G["Z"])[hs]
            ref1 = {"hs": hs, "lidar_gradient": float(np.median(g0[np.isfinite(g0)]))}
        s0 = {"run": "S0", "steepness": steepness(R["Zf"], Gs, ks_ref), "on_valley_ks_cells": subset_ratio(R["Zf"], Gs, big & valley, ks_ref), "off_valley_ks_cells": subset_ratio(R["Zf"], Gs, big & ~valley, ks_ref)}
        if d == 1:
            s0.update(measures_1m(R["Zf"], G, ref1))
        rec["runs"]["S0"] = s0
        print(f"{d} m S0 (smoothed lidar): k_s ratio {s0['steepness']['ratio']:.4g} on {s0['steepness']['n_cells']} cells; D-inf/D8 area on them median {np.median(ar):.3f} p05 {np.percentile(ar, 5):.4f}; "
              f"labeled {ov['share_labeled']:.4f}; on network exact {ov['share_of_labeled_on_network']:.3f}, within tol {ov['share_of_labeled_within_tol_of_network']:.3f}; network found exact "
              f"{ov['share_of_network_labeled']:.3f}, within tol {ov['share_of_network_within_tol_of_labeled']:.3f}; near road {ov['share_of_labeled_within_3m_of_road']}", flush=True)
        ops = Operators(Gs)
        surfaces = {}
        z_plain = None
        for run, q0 in RUNS.items():
            if q0["kind"] == "plain":
                cK = K0 * Gs["A"] ** M
                cD = np.where(v, D, np.nan)
                q: dict[str, Any] = {"run": run}
            else:
                c = q0["c"]
                w = np.where(valley, c * np.sqrt(Ad), float(d))
                Ause = Ad if q0["area"] == "dinf" else Gs["A"]
                cK = K0 * c ** P * (Ause / w) ** P
                if q0["area"] == "dinf":
                    assert np.allclose(cK[valley], K0 * Ad[valley] ** M, rtol=1e-10)
                cD = np.where(valley, D * d / w, D)
                wide = valley & (w > d)
                wv = big & valley
                q = dict(q0) | {"run": run, "n_valley_w_gt_d": int(wide.sum()), "share_valley_w_gt_d": float(wide.sum() / max(valley.sum(), 1)),
                                "w_valley_quantiles_m": [float(t) for t in np.percentile(w[valley], [5, 25, 50, 75, 95, 100])],
                                "w_on_valley_ks_cells": {"n": int(wv.sum()), "median": float(np.median(w[wv])) if wv.any() else None,
                                                         "quantiles": [float(t) for t in np.percentile(w[wv], [5, 25, 50, 75, 95])] if wv.any() else None}}
            cK, cD = np.where(v, cK, np.nan), np.where(v, cD, np.nan)
            z, sol = ops.solve(cK, cD)
            Z = ops.to_grid(z)
            if run == "S1":
                z_plain = z
            q["solve"] = sol
            q["vs_S1"] = {"max_abs_m": float(np.abs(z - z_plain).max())}
            q["steepness"] = steepness(Z, Gs, ks_ref)
            q["on_valley_ks_cells"] = subset_ratio(Z, Gs, big & valley, ks_ref)
            q["off_valley_ks_cells"] = subset_ratio(Z, Gs, big & ~valley, ks_ref)
            if d == 1:
                q.update(measures_1m(Z, G, ref1))
            surfaces[run] = Z.astype(np.float32)
            rec["runs"][run] = q
            st = q["steepness"]
            print(f"{d} m {run}: k_s ratio {st['ratio']:.4g} (median form {st['ratio_median']:.4g}; {st['n_nonpositive']} of {st['n_cells']} S<=0)"
                  + (f"; relief {q['relief_m']:.0f} m gradient ratio {q['gradient_ratio']:.3g}" if d == 1 else "") + f" [{time.time() - t0:.0f} s]", flush=True)
            dump(json_ready(rec), out_path("fit", f"dx{d}_a4f.json"))
        np.savez_compressed(out_path("fit", f"dx{d}_a4f_surfaces.npz"), **surfaces)
        np.savez_compressed(out_path("fit", f"dx{d}_a4f_arrays.npz"), Zf=R["Zf"].astype(np.float32), A_d8=R["A"].astype(np.float32), FD=R["FD"], valley=np.packbits(valley), shape=np.array(v.shape))
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
