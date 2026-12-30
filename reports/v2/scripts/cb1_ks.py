#!/usr/bin/env python3
"""Coos Bay step 1, item 4: channel steepness at m = 0.33 by the Addendum 23 estimator, on Tennessee Valley and Coos Bay.

Main value: `lemcvt.measure.phase6_inputs.ks_at_theta` (pooled through-origin chi-z over the network above 1e3 m2, basins =
the domain's fixed outlets), called exactly as a23_domain.measured_inputs calls it. For --site TTV the script stops unless
that call returns the stored 4.859 (domain.json) to 1e-9 relative.

Interval: bootstrap over tributaries, not cells. In each basin the trunk is the path from the outlet that follows the
largest drainage area upstream; every sub-network that joins the trunk is one tributary; the trunk is one more unit. A unit's
moments are the sums of chi^2 and chi*z over its pixels (chi and z from the basin outlet, as in the main estimator), so the
units' sums give the main value exactly (asserted). Units are resampled with replacement.
Check on the interval: the same bootstrap with each tributary referred to its own junction (chi and z from the trunk pixel
it joins), which removes the path a tributary shares with the trunk.

Sensitivities: best-fit m (pooled through-origin objective, `audits.estimators`); k_s above 1e5 m2 (same estimator); k_s on
links whose channel slope is under 0.10 (slope over REACH_M downstream along the network; k_s = sum dz / sum dchi over those
links, beside the same ratio over all links).
Also writes the binned slope-area data for the figure.

usage: cb1_ks.py --site TTV|CB --npz DOMAIN.npz --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lemcvt.hydro import d8_receiver_arrays  # noqa: E402
from lemcvt.measure.audits import MIN_CHI_RANGE_M, MIN_PIXELS_PER_BASIN, MIN_RELIEF_M, THETA_REF_CHI, basin_moments, estimators  # noqa: E402
from lemcvt.measure.chi import channel_network, chi_for_thetas, relative_elevation  # noqa: E402
from lemcvt.measure.phase6_inputs import ks_at_theta  # noqa: E402

M = 0.33
KS_A_C = 1e3
SEED = 20261124                 # a23_common.SEED
N_BOOT_BASIN = 200              # as a23_domain
N_BOOT_TRIB = 5000
REACH_M = 20.0
LOW_SLOPE = 0.10
THETAS = np.round(np.arange(0.00, 0.901, 0.01), 3)
TTV_STORED = 4.859088009578339


def label_upstream(FD, seeds_flat):
    """Label every cell by the seed it drains to (-1 if none)."""
    ny, nx = FD.shape
    r_to, c_to, good = d8_receiver_arrays(FD)
    recv = np.where(good, r_to * nx + c_to, -1).ravel()
    n = ny * nx
    order = np.argsort(recv, kind="stable")
    rs = recv[order]
    start = np.searchsorted(rs, np.arange(n), "left")
    end = np.searchsorted(rs, np.arange(n), "right")
    lab = np.full(n, -1, np.int64)
    for s in seeds_flat.tolist():
        lab[s] = s
        stack = [s]
        while stack:
            k = stack.pop()
            for d in order[start[k]:end[k]].tolist():
                if lab[d] < 0:
                    lab[d] = s
                    stack.append(d)
    return lab.reshape(ny, nx)


def kept_basins(net, chi_ref, zrel):
    """The basins the main estimator keeps (audits.basin_moments filters) and the pixels it uses (outlet pixel excluded)."""
    use = np.zeros(net.n_pixels, bool)
    kept = []
    for o in net.outlet_index:
        idx = np.nonzero(net.basin == o)[0]
        idx = idx[idx != o]
        if idx.size >= MIN_PIXELS_PER_BASIN and zrel[idx].max() >= MIN_RELIEF_M and chi_ref[idx].max() >= MIN_CHI_RANGE_M:
            use[idx] = True
            kept.append(int(o))
    return use, kept


def tributary_units(net):
    """unit id per pixel: the basin outlet index for trunk pixels, the tributary's lowest pixel otherwise."""
    n = net.n_pixels
    rec = net.receiver
    best = np.full(n, -1, np.int64)                       # the donor with the largest area
    best_a = np.full(n, -np.inf)
    for i in range(n):
        r = rec[i]
        if r >= 0 and net.area[i] > best_a[r]:
            best_a[r] = net.area[i]
            best[r] = i
    trunk = np.zeros(n, bool)
    for o in net.outlet_index:
        k = int(o)
        while k >= 0:
            trunk[k] = True
            k = int(best[k])
    unit = np.full(n, -1, np.int64)
    for i in range(n):                                    # BFS order: a receiver comes before its donors
        if trunk[i]:
            unit[i] = net.basin[i]
        elif trunk[rec[i]]:
            unit[i] = i
        else:
            unit[i] = unit[rec[i]]
    return unit, trunk


def unit_sums(unit, use, *cols):
    u, inv = np.unique(unit[use], return_inverse=True)
    return u, [np.bincount(inv, weights=c[use], minlength=u.size) for c in cols]


def boot_ratio(num, den, n_boot, seed):
    rng = np.random.default_rng(seed)
    nu = num.size
    bs = np.empty(n_boot)
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, nu, nu), minlength=nu)
        bs[i] = (num * w).sum() / (den * w).sum()
    return {"value": float(num.sum() / den.sum()), "ci68": [float(np.percentile(bs, 16)), float(np.percentile(bs, 84))],
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n_units": int(nu),
            "n_eff_units": float(den.sum() ** 2 / (den ** 2).sum()), "share_largest_unit": float(den.max() / den.sum()), "n_boot": n_boot}


def trib_ks(Z, A, FD, a_c, seed):
    """Tributary bootstrap of the pooled through-origin k_s above a_c, outlet-referred (the main estimator) and junction-referred."""
    net = channel_network(Z, A, FD, a_c, 1.0, 1.0)
    chi = chi_for_thetas(net, np.array([M]))[:, 0]
    chi_ref = chi_for_thetas(net, np.array([THETA_REF_CHI]))[:, 0]
    zrel = relative_elevation(net)
    use, kept = kept_basins(net, chi_ref, zrel)
    unit, trunk = tributary_units(net)
    u, (sxx, sxy) = unit_sums(unit, use, chi * chi, chi * zrel)
    out = {"A_c": a_c, "n_px": int(use.sum()), "n_basins_kept": len(kept), "outlet_referred": boot_ratio(sxy, sxx, N_BOOT_TRIB, seed)}
    # junction-referred: subtract chi and z of the trunk pixel the tributary joins
    base = np.where(trunk, -1, net.receiver[np.maximum(unit, 0)])
    cj = np.where(base >= 0, chi - chi[np.maximum(base, 0)], chi)
    zj = np.where(base >= 0, zrel - zrel[np.maximum(base, 0)], zrel)
    u2, (jxx, jxy) = unit_sums(unit, use, cj * cj, cj * zj)
    out["junction_referred"] = boot_ratio(jxy, jxx, N_BOOT_TRIB, seed)
    with np.errstate(invalid="ignore", divide="ignore"):
        per = jxy / jxx
    is_trib = ~np.isin(u2, net.outlet_index)
    big = is_trib & (np.bincount(np.unique(unit[use], return_inverse=True)[1]) >= 50)
    out["per_tributary_ks_junction"] = {"n_tributaries": int(is_trib.sum()), "n_with_50_px": int(big.sum()),
                                        "pct_5_25_50_75_95_of_those": [float(np.nanpercentile(per[big], q)) for q in (5, 25, 50, 75, 95)] if big.any() else None}
    # link form and the low-slope subset
    rec = net.receiver
    has = use & (rec >= 0)
    dz = np.where(has, net.z - net.z[np.maximum(rec, 0)], 0.0)
    dchi = np.where(has, chi - chi[np.maximum(rec, 0)], 0.0)
    k, dist = np.arange(net.n_pixels), np.zeros(net.n_pixels)
    for _ in range(int(REACH_M * 2)):                     # walk downstream until REACH_M of path or the outlet
        nxt = rec[k]
        go = (nxt >= 0) & (dist < REACH_M)
        dist = np.where(go, dist + net.link_length[k], dist)
        k = np.where(go, nxt, k)
    with np.errstate(invalid="ignore", divide="ignore"):
        s_reach = np.where(dist > 0, (net.z - net.z[k]) / dist, np.nan)
    low = has & (s_reach < LOW_SLOPE)
    _, (dz_u, dchi_u) = unit_sums(unit, has, dz, dchi)
    out["links_all"] = boot_ratio(dz_u, dchi_u, N_BOOT_TRIB, seed) | {"n_links": int(has.sum())}
    if low.sum() >= 50:
        _, (dz_l, dchi_l) = unit_sums(unit, low, dz, dchi)
        ok = dchi_l > 0
        out["links_low_slope"] = boot_ratio(dz_l[ok], dchi_l[ok], N_BOOT_TRIB, seed) | {
            "n_links": int(low.sum()), "share_of_links": float(low.sum() / has.sum()), "slope_limit": LOW_SLOPE, "reach_m": REACH_M,
            "area_pct_5_50_95_m2": [float(np.percentile(net.area[low], q)) for q in (5, 50, 95)],
            "share_on_trunks": float(trunk[low].mean())}
    else:
        out["links_low_slope"] = {"value": None, "n_links": int(low.sum()), "share_of_links": float(low.sum() / max(has.sum(), 1)), "slope_limit": LOW_SLOPE, "reach_m": REACH_M}
    out["reach_slope_pct_5_25_50_75_95"] = [float(np.nanpercentile(s_reach[has], q)) for q in (5, 25, 50, 75, 95)]
    return out, net, s_reach, has


def slope_area_bins(Z, A, FD):
    """Median slope (drop over 10 D8 steps downstream on the routed surface) in log-area bins, all domain cells."""
    ny, nx = Z.shape
    r_to, c_to, good = d8_receiver_arrays(FD)
    valid = np.isfinite(Z) & np.isfinite(A)
    rr, cc = np.nonzero(valid)
    r, c = rr.copy(), cc.copy()
    dist = np.zeros(rr.size)
    for _ in range(10):
        g = good[r, c]
        nr, ncc = np.where(g, r_to[r, c], r), np.where(g, c_to[r, c], c)
        g &= np.isfinite(Z[nr, ncc])
        nr, ncc = np.where(g, nr, r), np.where(g, ncc, c)
        dist += np.where(g, np.hypot(nr - r, ncc - c), 0.0)
        r, c = nr, ncc
    with np.errstate(invalid="ignore", divide="ignore"):
        S = (Z[rr, cc] - Z[r, c]) / dist
    a = A[rr, cc]
    ok = np.isfinite(S) & (dist >= 5)
    edges = 10 ** np.arange(0.0, np.log10(np.nanmax(a)) + 0.125, 0.125)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = S[ok & (a >= lo) & (a < hi)]
        if s.size >= 30:
            rows.append([float(np.sqrt(lo * hi)), int(s.size)] + [float(np.percentile(s, q)) for q in (25, 50, 75)])
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True, choices=["TTV", "CB"])
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    D = np.load(a.npz)
    Z, A, FD = D["Z"].astype(float), D["A"].astype(float), D["FD"].astype(np.uint8)
    shape = Z.shape
    outlets = np.unpackbits(D["outlets_bits"])[: shape[0] * shape[1]].reshape(shape).astype(bool)
    labels = label_upstream(FD, np.flatnonzero(outlets.ravel()))
    rec = {"site": a.site, "npz": a.npz, "m": M, "n_domain_cells": int(np.isfinite(A).sum()), "n_outlets": int(outlets.sum()),
           "outlet_areas_m2": sorted(A[outlets].tolist(), reverse=True)}
    main_ks = {}
    for a_c in (KS_A_C, 1e4, 1e5):
        r = ks_at_theta(Z, A, FD, 1.0, 1.0, M, a_c, labels, n_boot=N_BOOT_BASIN, seed=SEED)
        r.pop("_moments", None)
        main_ks[f"{a_c:g}"] = r
    rec["ks_a23_estimator"] = main_ks
    ks = main_ks["1000"]["ks"]
    print(f"{a.site}: k_s {ks:.6f} at m {M}, A >= 1e3 ({main_ks['1000']['n_basins']} basins, {main_ks['1000']['n_px']} px) [{time.time() - t0:.0f} s]", flush=True)
    if a.site == "TTV":
        rel = abs(ks / TTV_STORED - 1)
        rec["reproduction"] = {"stored": TTV_STORED, "now": ks, "relative_difference": rel, "pass": bool(rel < 1e-9)}
        if rel >= 1e-9:
            json.dump(rec, open(os.path.join(a.out, f"ks_{a.site}.json"), "w"), indent=1)
            print(f"STOP: 4.859 does not reproduce (now {ks!r})")
            return 2
        print(f"reproduction: stored {TTV_STORED!r}, now {ks!r}, relative difference {rel:.1e}: PASS", flush=True)
    rec["tributary"] = {}
    for a_c in (KS_A_C, 1e5):
        tr, net, s_reach, has = trib_ks(Z, A, FD, a_c, SEED)
        rel = abs(tr["outlet_referred"]["value"] / main_ks[f"{a_c:g}"]["ks"] - 1)
        assert rel < 1e-9, (a_c, tr["outlet_referred"]["value"], main_ks[f"{a_c:g}"]["ks"])
        rec["tributary"][f"{a_c:g}"] = tr
        o = tr["outlet_referred"]
        print(f"  A >= {a_c:g}: k_s {o['value']:.3f}, tributary bootstrap 95 % {o['ci95'][0]:.3f}-{o['ci95'][1]:.3f} ({o['n_units']} units, n_eff {o['n_eff_units']:.1f}); "
              f"junction-referred {tr['junction_referred']['value']:.3f} ({tr['junction_referred']['ci95'][0]:.3f}-{tr['junction_referred']['ci95'][1]:.3f}); "
              f"links all {tr['links_all']['value']:.3f}; low slope {tr['links_low_slope'].get('value')} (n {tr['links_low_slope']['n_links']}) [{time.time() - t0:.0f} s]", flush=True)
    # best-fit m
    net = channel_network(Z, A, FD, KS_A_C, 1.0, 1.0)
    est = estimators(basin_moments(net, THETAS, labels), THETAS, n_boot=N_BOOT_BASIN, seed=SEED)
    p = est["pooled"]
    j33 = int(np.argmin(np.abs(THETAS - M)))
    rec["best_fit_m"] = {"pooled_theta_star": p["theta_star"], "ks_at_theta_star": p["ks"], "theta_ci95_basin_bootstrap": p.get("theta_ci95"),
                         "equal_weight_theta_star": est["equal"]["theta_star"], "ssr_at_star_over_ssr_at_0.33": float(min(p["ssr_total"]) / p["ssr_total"][j33]),
                         "thetas": THETAS.tolist(), "ssr_total": p["ssr_total"], "ks_at_theta": p["ks_at_theta"], "n_basins": est["n_basins"]}
    print(f"  best-fit m {p['theta_star']} (equal-weight {est['equal']['theta_star']}), k_s there {p['ks']:.4g}", flush=True)
    rec["slope_area_bins"] = {"columns": ["A_m2", "n", "S_q25", "S_median", "S_q75"], "rows": slope_area_bins(Z, A, FD)}
    rec["wall_s"] = time.time() - t0
    os.makedirs(a.out, exist_ok=True)
    json.dump(rec, open(os.path.join(a.out, f"ks_{a.site}.json"), "w"), indent=1)
    print("wrote", os.path.join(a.out, f"ks_{a.site}.json"), f"[{time.time() - t0:.0f} s]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
