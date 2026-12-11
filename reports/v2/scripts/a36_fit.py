#!/usr/bin/env python3
"""Addendum 36, Part A and the controls: every run of a36_common.RUN_ORDER on one grid (d = 1, 2, 4 or 8 m).

Per run: the per-cell coefficients (a36_common.coefficients), one sparse LU solve, the channel steepness ratio (measure 1), the
largest difference from the plain AD surface of the same grid (F-1), for the labeling fixes the labeled share and its overlap with the
split network (measure 3, F-3), and at 1 m the relief in the study area and the scorecard's hillslope gradient over the lidar's
(measure 2). The split control is the linear split model on the grid's 876 m2-rule network. The lidar of each grid is measured the
same way as a reference row.

--estimate prints the cost estimate (directive section 6) from the Addendum 25 timing and exits.
Outputs <run>/fit/dx<d>.json, dx<d>_surfaces.npz (float32), dx<d>_plain.npy (float64, the SPACE start), dx<d>_labels.npz.
usage: a36_fit.py --dx 1|2|4|8 [--runs a,b,...]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a36_common import (  # noqa: E402
    KS_A_MIN,
    RUN_ORDER,
    SPACINGS,
    D,
    M,
    Operators,
    U,
    coefficients,
    dump,
    field_values,
    json_ready,
    load_grid,
    load_json,
    out_path,
    overlap,
    slurm_record,
    steepness,
)


def estimate() -> None:
    a25 = load_json(os.path.join(os.environ.get("LEMCVT_RESULTS", "/home/groups/hilley/lemcvt_results"), os.environ["A25_RUN"], "fits", "AD_field.json"))
    s1 = a25["s_per_evaluation"]                       # one factorisation and two solves of the 1 m domain (3.15 M cells)
    n_solve = len(RUN_ORDER)
    # LU cost grows faster than the cell count; the coarse grids together are taken as half the 1 m cost
    solve_s = n_solve * s1 * 1.5
    other_s = 1800.0                                   # the d/2 routing for Pelletier's ratio, the measures, the split reductions
    cpus = 2
    print(f"estimate: {n_solve} runs x {s1:.0f} s at 1 m (Addendum 25 timing) x 1.5 for the 2, 4 and 8 m grids = {solve_s / 3600:.2f} h; routing and measures {other_s / 3600:.2f} h; "
          f"at {cpus} CPUs: {cpus * (solve_s + other_s) / 3600:.1f} core-hours (guard 40)", flush=True)


def measures_1m(Z: np.ndarray, G: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
    from a25_common import gradient_sigma
    inp = G["poly"] & G["valid"]
    g = gradient_sigma(np.where(G["valid"], Z, np.nan))[ref["hs"]]
    g = g[np.isfinite(g)]                              # as a34b_measure.py: cells whose smoothed gradient touches the domain edge drop out
    return {"relief_m": float(np.nanmax(Z[inp]) - np.nanmin(Z[inp])), "z_min": float(np.nanmin(Z[inp])), "z_max": float(np.nanmax(Z[inp])),
            "gradient_median": float(np.median(g)), "gradient_ratio": float(np.median(g) / ref["lidar_gradient"])}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dx", type=int, choices=SPACINGS)
    p.add_argument("--runs", default="")
    p.add_argument("--estimate", action="store_true")
    p.add_argument("--remeasure", action="store_true")
    a = p.parse_args()
    if a.estimate:
        estimate()
        return
    t0 = time.time()
    d = a.dx
    slurm_record(os.path.dirname(out_path("fit", "x")))
    fv = field_values()
    K0, ks_ref = fv["K0"], fv["ks"]
    G = load_grid(d)
    runs = [r for r in RUN_ORDER if (not a.runs or r in a.runs.split(","))]
    inp = G["poly"] & G["valid"]
    print(f"grid {d} m: {G['valid'].sum():,} cells, {inp.sum():,} in the study area, {G['fixed'].sum()} held; K0 {K0:.6e} D {D:.6e} U/D {U / D:.6f} [{time.time() - t0:.0f} s]", flush=True)
    rec: dict[str, Any] = {"dx": d, "fixed": fv, "n_cells": int(G["valid"].sum()), "n_poly": int(inp.sum()), "n_held": int(G["fixed"].sum()),
                           "n_ks_cells_A_ge_1e4_poly": int((inp & (G["A"] >= KS_A_MIN)).sum()), "runs": {}}
    rec["lidar"] = steepness(G["Z"], G, ks_ref)
    net = G["net_C"]
    rec["network"] = {"what": "876 m2-rule network (net_C)", "n": int(net.sum()), "n_poly": int((net & inp).sum()), "share_poly": float((net & inp).sum() / inp.sum()),
                      "share_of_ks_cells_on_network": float((net & inp & (G["A"] >= KS_A_MIN)).sum() / max((inp & (G["A"] >= KS_A_MIN)).sum(), 1))}
    ref1: dict[str, Any] = {}
    if d == 1:
        from a25_common import gradient_sigma
        from a34b_measure import hillslope_set
        hs = hillslope_set(G["a23"])
        g0 = gradient_sigma(G["Z"])[hs]
        ref1 = {"hs": hs, "lidar_gradient": float(np.median(g0[np.isfinite(g0)])), "n_finite": int(np.isfinite(g0).sum())}
        assert abs(ref1["lidar_gradient"] - 0.3733) < 5e-4, ref1["lidar_gradient"]   # the scorecard's lidar median
        rec["lidar"].update(measures_1m(G["Z"], G, ref1))
        rec["lidar"]["n_hillslope_cells"] = int(hs.sum())
        print(f"lidar: gradient median {ref1['lidar_gradient']:.4f} on {hs.sum():,} hillslope cells; relief {rec['lidar']['relief_m']:.1f} m [{time.time() - t0:.0f} s]", flush=True)
    print(f"lidar on this grid: k_s ratio {rec['lidar'].get('ratio')} ({rec['lidar']['n_cells']} cells)", flush=True)
    if a.remeasure:
        # the 1 m measures again from the stored surfaces (float32: one step is 0.0005 m at 7,000 m, against gradients of order 1)
        assert d == 1
        rec = load_json(out_path("fit", "dx1.json"))
        S = np.load(out_path("fit", "dx1_surfaces.npz"))
        rec["lidar"].update(measures_1m(G["Z"], G, ref1))
        rec["lidar"]["n_hillslope_cells_finite"] = ref1["n_finite"]
        for run in S.files:
            m1 = measures_1m(S[run].astype(float), G, ref1)
            rec["runs"][run].update(m1)
            rec["runs"][run]["measures_1m_from"] = "stored float32 surface"
            print(f"1 m {run}: relief {m1['relief_m']:.0f} m gradient ratio {m1['gradient_ratio']:.4g}", flush=True)
        dump(json_ready(rec), out_path("fit", "dx1.json"))
        return
    ops = Operators(G)
    print(f"operators built: {ops.n:,} unknowns [{time.time() - t0:.0f} s]", flush=True)
    cache: dict[str, Any] = {}
    surfaces: dict[str, np.ndarray] = {}
    labels: dict[str, np.ndarray] = {}
    z_plain = None
    for run in runs:
        t1 = time.time()
        q: dict[str, Any] = {"run": run}
        if run == "split":
            from a23_common import partitioned_surface, reduce_mask
            from lemcvt.optimize.v2 import PartitionedProfiler
            prof = PartitionedProfiler(G["Z"], G["A"], G["FD"], float(d), U, m_values=[M], outlets=G["fixed"], noflux_outside=True)
            red = reduce_mask(prof, net, M)
            Z, holes = partitioned_surface(prof, red, K0, D, G["Z"])
            q.update({"n_channel": int(red.channel_mask.sum()), "surface_holes": int(holes)})
            labels["split"] = net
            q["label"] = overlap(net, net, G)
        else:
            co = coefficients(run, G, K0, cache)
            z, sol = ops.solve(co["cK"], co["cD"])
            Z = ops.to_grid(z)
            q.update(co["info"])
            q["solve"] = sol
            if run == "plain":
                z_plain = z
                np.save(out_path("fit", f"dx{d}_plain.npy"), Z)
            if z_plain is not None:
                dz = np.abs(z - z_plain)
                q["vs_plain"] = {"max_abs_m": float(dz.max()), "max_rel": float((dz / np.maximum(np.abs(z_plain), 1.0)).max()), "identical_bits": bool(np.array_equal(z, z_plain)),
                                 "cK_identical_bits": bool(np.array_equal(co["cK"][G["valid"]], cache["cK_plain"][G["valid"]]) and np.array_equal(co["cD"][G["valid"]], cache["cD_plain"][G["valid"]])) if "cK_plain" in cache else None}
            if run == "plain":
                cache["cK_plain"], cache["cD_plain"] = co["cK"], co["cD"]
                q["vs_plain"]["cK_identical_bits"] = True
            if co["label"] is not None:
                labels[run] = co["label"]
                q["label"] = overlap(co["label"], net, G)
                if run.startswith("A4_"):
                    wide = co["label"] & inp & ((q["c"] * np.sqrt(G["A"])) > d)
                    q["label"]["n_valley_w_gt_d_poly"] = int(wide.sum())
                    q["label"]["share_valley_w_gt_d_poly"] = float(wide.sum() / max((co["label"] & inp).sum(), 1))
        q["steepness"] = steepness(Z, G, ks_ref)
        if d == 1:
            q.update(measures_1m(Z, G, ref1))
        surfaces[run] = Z.astype(np.float32)
        rec["runs"][run] = q
        st = q["steepness"]
        print(f"{d} m {run}: k_s ratio {st.get('ratio', float('nan')):.4g} (median {st.get('ratio_median', float('nan')):.4g}, package {st.get('ratio_package_domain', float('nan')):.4g}; "
              f"{st['n_cells']} cells, {st['n_nonpositive']} S<=0); vs plain max {q.get('vs_plain', {}).get('max_abs_m')}; "
              + (f"labeled {q['label']['share_labeled']:.4f}, of network labeled {q['label']['share_of_network_labeled']:.3f}, of labeled on network {q['label']['share_of_labeled_on_network']:.3f}; " if "label" in q else "")
              + (f"relief {q['relief_m']:.0f} m gradient ratio {q['gradient_ratio']:.3g}; " if d == 1 else "")
              + f"{time.time() - t1:.0f} s [{time.time() - t0:.0f} s]", flush=True)
        dump(json_ready(rec), out_path("fit", f"dx{d}.json"))
    if d == 1 and "plain" in surfaces:
        z25 = np.load(os.path.join(os.environ.get("LEMCVT_RESULTS", "/home/groups/hilley/lemcvt_results"), os.environ["A25_RUN"], "fits", "AD_field_surfaces.npz"))["AD_f35_25"]
        dz = np.abs(surfaces["plain"].astype(float) - z25.astype(float))[G["valid"]]
        rec["check_a25_AD_f35_25"] = {"max_abs_m": float(np.nanmax(dz)), "median_abs_m": float(np.nanmedian(dz)), "z_max": float(np.nanmax(z25[G["valid"]])), "note": "both float32; at 7,000 m one float32 step is 0.0005 m"}
        print(f"check against Addendum 25 AD_f35_25: max |dz| {rec['check_a25_AD_f35_25']['max_abs_m']:.4g} m", flush=True)
    if "pel" in cache:
        np.savez_compressed(out_path("fit", f"dx{d}_pelletier.npz"), f=cache["pel"]["f"].astype(np.float32), A_half_max=cache["pel"]["A_half_max"].astype(np.float32))
    np.savez_compressed(out_path("fit", f"dx{d}_surfaces.npz"), **surfaces)
    np.savez_compressed(out_path("fit", f"dx{d}_labels.npz"), shape=np.array(G["Z"].shape), **{k: np.packbits(v) for k, v in labels.items()})
    rec["wall_s"] = time.time() - t0
    dump(json_ready(rec), out_path("fit", f"dx{d}.json"))
    print(f"grid {d} m done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
