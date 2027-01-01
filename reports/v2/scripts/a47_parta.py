#!/usr/bin/env python3
"""Addendum 47, directive 2 (Part A): can a steady hillslope join the channel cells of each network? No solve; no mapped head.

Channel elevations are known before the hillslopes are solved (the profile k_s A^-m integrated up from the held outlets).
Nonlinear creep cannot hold a slope above S_c, so a channel cell that stands more than S_c x distance above another channel
cell cannot be joined to it by a steady hillslope. For every threshold of both cases: a lowest-cost pass over the domain from
all channel cells and held outlet cells, each starting at its own elevation, cost S_c x step length over 8 neighbours; a
channel cell breaks the rule if the lowest cost reaching it is under its own elevation (a47_common's docstring, Part A).

Writes <run>/parta/<key>.json and .npz (the cells that break the rule, their excess, partner and distance) and parta/parta.json.
usage: a47_parta.py [--cases A B] [--thresholds T ...]
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Any

import numpy as np

import a47_common as c
from a47_common import dump, json_ready, load_json


def base_graph(gd: dict, S_c: float):
    """8-neighbour graph over the valid cells, cost S_c x length, as an (n + 1) x (n + 1) matrix whose last node is the common start."""
    from scipy.sparse import coo_matrix
    n = gd["n"]
    idx_map, ri, rj = gd["idx_map"], gd["rev_i"], gd["rev_j"]
    Ny, Nx = gd["Ny"], gd["Nx"]
    dx = float(gd["dx"])
    rows, cols, vals = [], [], []
    k = np.arange(n)
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        i, j = ri + di, rj + dj
        ok = (i >= 0) & (i < Nx) & (j >= 0) & (j < Ny)
        nk = np.full(n, -1, dtype=np.int64)
        nk[ok] = idx_map[j[ok], i[ok]]
        ok = nk >= 0
        rows.append(k[ok])
        cols.append(nk[ok])
        vals.append(np.full(int(ok.sum()), S_c * dx * float(np.hypot(di, dj))))
    return coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n + 1, n + 1)).tocsr()


def one_network(base, gd: dict, z_fixed: np.ndarray, src: np.ndarray, chan: np.ndarray, poly_flat: np.ndarray) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    n = gd["n"]
    s = np.flatnonzero(src)
    zs = z_fixed[s]
    z0 = float(zs.min()) - 1.0                                       # every start edge is positive
    start = coo_matrix((zs - z0, (np.full(s.size, n), s)), shape=(n + 1, n + 1)).tocsr()
    dist, pred = dijkstra(base + start, directed=True, indices=n, return_predecessors=True)
    cost = dist[:n] + z0
    anc = pred[:n].astype(np.int64)
    root = anc == n
    anc[root] = np.flatnonzero(root)                                 # a cell reached straight from the start is its own partner
    for _ in range(40):
        nxt = anc[anc]
        if (nxt == anc).all():
            break
        anc = nxt
    ch = np.flatnonzero(chan)
    excess = z_fixed[ch] - cost[ch]
    bad = excess > c.PARTA_TOL_M
    cells, ex, partner = ch[bad], excess[bad], anc[ch[bad]]
    dxm = float(gd["dx"])
    dist_m = np.hypot((gd["rev_i"][cells] - gd["rev_i"][partner]) * dxm, (gd["rev_j"][cells] - gd["rev_j"][partner]) * dxm)
    path_m = (cost[cells] - z_fixed[partner]) / (base.data[0] / dxm) if cells.size else np.zeros(0)
    lo, hi = c.PARTA_BINS_M
    bins = {"under_5m": dist_m < lo, "5_to_12m": (dist_m >= lo) & (dist_m <= hi), "over_12m": dist_m > hi}
    rec: dict[str, Any] = {"n_channel": int(ch.size), "n_sources": int(s.size), "n_break": int(cells.size), "share_break": float(cells.size / max(ch.size, 1)), "max_excess_m": float(ex.max()) if ex.size else 0.0,
                           "median_excess_m": float(np.median(ex)) if ex.size else 0.0, "n_break_study_area": int(poly_flat[cells].sum()), "n_partner_is_outlet": int((~chan[partner]).sum())}
    for name, b in bins.items():
        rec[name] = {"n": int(b.sum()), "max_excess_m": float(ex[b].max()) if b.any() else 0.0, "median_excess_m": float(np.median(ex[b])) if b.any() else 0.0}
    rec["max_distance_m"] = float(dist_m.max()) if dist_m.size else 0.0
    rec["n_excess_over_1m"] = int((ex > 1.0).sum())
    rec["over_12m_excess_over_1m"] = int(((ex > 1.0) & bins["over_12m"]).sum())
    return rec, {"cells": cells, "excess": ex.astype(np.float32), "partner": partner, "dist_m": dist_m.astype(np.float32), "path_m": path_m.astype(np.float32)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cases", nargs="*", default=["A", "B"])
    p.add_argument("--thresholds", type=float, nargs="*", default=None)
    a = p.parse_args()
    from lemcvt.models.common import extract_grid_data, precompute_channel_network
    t0 = time.time()
    c.slurm_record(c.out_path("parta", "x")[:-2])
    led = c.Ledger("parta")
    G = c.c46.load_grid(1)
    g12 = c.c46.grid12()
    gd = extract_grid_data(G["Z"], G["A"], G["FD"], float(G["dx"]), outlets=G["fixed"], noflux_outside=True)
    rj, ri = gd["rev_j"], gd["rev_i"]
    base = base_graph(gd, c.S_C)
    poly_flat = (G["poly"] & G["domain"])[rj, ri]
    print(f"graph: {gd['n']:,} cells, {base.nnz:,} steps [{time.time() - t0:.0f} s]", flush=True)
    allrec: dict[str, Any] = {}
    for case in a.cases:
        v = c.case_values(case)
        Zc, _down, _k_out, bc_inds, bc_vals = precompute_channel_network(gd, c.c46.M, c.c46.U, v["K0"])
        held = np.zeros(gd["n"], dtype=bool)
        held[bc_inds] = True
        zf = Zc.copy()
        zf[bc_inds] = bc_vals[bc_inds]
        if case == "A":                                              # the profile used here is the one in Addendum 46's surfaces
            old = np.load(c.p46("surfaces", f"{c.key46(650.0)}_nl.npz"))["Z"][rj, ri]
            net650 = c.network(G, g12, "A", 650.0)["net"][rj, ri]
            dmax = float(np.max(np.abs(old[net650] - zf[net650])))
            assert dmax < 1e-3, dmax
            print(f"case A: channel elevations equal those of the Addendum 46 surface at 650 m2 (largest difference {dmax:.1e} m)", flush=True)
        thr_list = c.thresholds_of(case) + (list(c.B_TOP_EXTRA) if case == "B" else [])
        for thr in sorted(set(thr_list)):
            if a.thresholds and thr not in a.thresholds:
                continue
            key = c.key_of(case, thr)
            pj = c.out_path("parta", f"{key}.json")
            if os.path.exists(pj):
                allrec[key] = load_json(pj)
                continue
            N = c.network(G, g12, case, thr)
            chan = N["net"][rj, ri]
            rec, arr = one_network(base, gd, zf, chan | held, chan, poly_flat)
            sr = c.solve_record(case, thr)
            rec |= {"case": case, "threshold": thr, "S_c": c.S_C, "ks": v["ks"], "n_starts": N["rec"]["n_starts"], "A_start": N["rec"]["A_start"], "share_removed": N["rec"]["share_removed"],
                    "solve_status_at_part_A": sr["status"] if sr else "not run"}
            np.savez_compressed(c.out_path("parta", f"{key}.npz"), **arr)
            dump(json_ready(rec), pj)
            allrec[key] = rec
            print(f"{key}: {rec['n_channel']:,} channel cells, {rec['n_break']:,} break the rule ({rec['share_break']:.1%}); largest excess {rec['max_excess_m']:.2f} m; pairs under 5 m {rec['under_5m']['n']:,} "
                  f"(max {rec['under_5m']['max_excess_m']:.2f} m), 5 to 12 m {rec['5_to_12m']['n']:,} (max {rec['5_to_12m']['max_excess_m']:.2f}), over 12 m {rec['over_12m']['n']:,} (max {rec['over_12m']['max_excess_m']:.2f}); "
                  f"Addendum 46 or 47 solve: {rec['solve_status_at_part_A']} [{time.time() - t0:.0f} s]", flush=True)
            led.tick()
    dump(json_ready({"rows": allrec, "time": c.stamp()}), c.out_path("parta", "parta.json"))
    print(f"done [{time.time() - t0:.0f} s; ledger {led.used():.2f} core-h]", flush=True)


if __name__ == "__main__":
    main()
