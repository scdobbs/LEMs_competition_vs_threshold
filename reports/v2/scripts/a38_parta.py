#!/usr/bin/env python3
"""Addendum 38, Part A (directive section 2, paste a38-4): the model surfaces at one site, at the site's field values
(<A38 run>/setup/<site>/setup.json: U = E, K0, m, Perron's D, S_c from E*-R*, C_site), on the paste a38-4 domain at 1 m.

  --run AD    the AD model's steady surface at K0 and D: one sparse LU solve of U - K0 A^m dz/dL + D laplacian(z) = 0 with the
              package's AD stencils (a36_common.Operators; Addendum 36 showed this route reproduces Addendum 25's surface).
  --run LS    the linear split model on its own network (Addendum 28's loop): pass 0 on the lidar's network under C_site, then
              heads by the area x slope2 rule (12 m blocks, C_site) on the last surface, traced down the lidar's 1 m D8; stop
              when under 0.5 % of network cells change, on a cycle, or after 20 passes.
  --run NL    the nonlinear split model on its own network (Addendum 32's loop with the minimum-area rule), at most 10 passes.
              First the continuation of paste a37-2 on the lidar's network less its cells under A_min: from the linear surface,
              first rung 1.5 x its largest gradient, 12 equal steps in log S_c to the target, a failed step halved up to 4
              times. If the target is not reached, S_c is the last accepted value (the directive's fallback) and A_min is
              recomputed with it. Pass 0 is then the lidar's network less the cells under the final A_min.
              --D and --tag give the D sensitivity run (paste a38-4 item 5).
Rules kept from the TTV loops: acceptance of a solve (converged by the package's Newton test; or relative residual <= 1e-5 and
|mass-balance error| <= 1e-4, flagged), one retry per pass through 1.3, 1.2, 1.1, 1.0 x S_c (TTV: 0.65, 0.60, 0.55, 0.50 for
0.50), Addendum 28's smooth correction for the start of a pass, Newton cap 60, "share changed" and the cycle rule. The mass
tolerance of the a34c-10 addendum is not used. Resumable. Outputs <A38 run>/parta/<site>/.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a38_common import B_STAR, SITES, dump, json_ready, load_domain, load_json, out_path, slurm_record  # noqa: E402

SUB = "setup"
ITER_TOL = 0.005
LS_MAX_PASSES = 20
NL_MAX_PASSES = 10
NEWTON_CAP = 60
SC_LINEAR = 1e12
SC0_FACTOR = 1.5
N_GEOMETRIC = 12
MAX_HALVINGS = 4
LINEAR_FROM_FACTOR = 16.0
RETRY_FACTORS = (1.3, 1.2, 1.1, 1.0)
FLAG_MAX_REL_RESIDUAL = 1e-5
FLAG_MAX_MASS_ERROR = 1e-4


def pa(site: str, *parts: str) -> str:
    return out_path("parta", site, *parts)


def model_domain(site: str) -> dict[str, Any]:
    """The paste a38-4 domain as the models use it. A domain cell that has no path through 4-connected domain cells to the main
    body (a one-cell-wide D8 thread at a tile outlet) is held at its lidar elevation with the outlets: the hillslope equation has
    no neighbour to tie it to, and the linear system is singular with it free (AP: one cell; GM: none)."""
    from scipy.ndimage import label
    dom = load_domain(site, SUB)
    lab, n = label(dom["domain"], structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool))
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    sizes[0] = 0
    extra = dom["domain"] & (lab != int(sizes.argmax())) & ~dom["outlets"]
    dom["outlets"] = dom["outlets"] | extra
    dom["n_isolated_cells_held"] = int(extra.sum())
    return dom


def context(site: str) -> tuple[dict[str, Any], dict[str, Any]]:
    dom = model_domain(site)
    print(f"{site}: {dom['n_isolated_cells_held']} isolated domain cells held with the outlets ({int(dom['outlets'].sum())} held cells)", flush=True)
    fv = load_json(out_path(SUB, site, "setup.json"))["field_values"]
    return dom, fv


def share_changed(a: np.ndarray, b_prev: np.ndarray) -> float:
    return float((a ^ b_prev).sum() / max(int(b_prev.sum()), 1))


def mhash(mask: np.ndarray) -> str:
    return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()[:16]


def verdict(converged: bool, rr: float | None, me: float | None) -> str:
    if converged:
        return "converged"
    ok = rr is not None and np.isfinite(rr) and rr <= FLAG_MAX_REL_RESIDUAL and me is not None and np.isfinite(me) and abs(me) <= FLAG_MAX_MASS_ERROR
    return "accepted_flagged" if ok else "failed"


def cpus() -> int:
    return int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))


def filled(dom: dict[str, Any], Z: np.ndarray) -> tuple[np.ndarray, int]:
    hole = np.isfinite(dom["Z"]) & ~np.isfinite(Z)
    Zf = Z.copy()
    Zf[hole] = dom["Z"][hole]
    return Zf, int(hole.sum())


def mse_study(dom: dict[str, Any], Z: np.ndarray) -> float:
    d = (Z - dom["Z"])[dom["poly"] & dom["domain"]]
    d = d[np.isfinite(d)]
    return float(d @ d / d.size)


# ----------------------------------------------------------------------------- AD

def run_ad(site: str, t0: float) -> None:
    from a36_common import Operators
    from scipy.sparse import diags
    from scipy.sparse.linalg import splu
    dom, fv = context(site)
    U, K0, D, m = fv["U"], fv["K0"], fv["D"], fv["m"]
    ops = Operators({"dx": 1.0, "Z": dom["Z"], "A": dom["A"], "FD": dom["FD"], "fixed": dom["outlets"]})
    k = (K0 * dom["A"] ** m)[ops.rj, ops.ri]
    assert np.isfinite(k).all()
    t1 = time.perf_counter()
    Mx = (D * ops.M_diff0 + diags(k) @ ops.M_adv0 + ops.I_bc).tocsc()
    b = U * ops.b_U
    b[ops.bc_inds] = ops.bc_vals[ops.bc_inds]
    z = splu(Mx).solve(b)
    res = Mx @ z - b
    Z, holes = filled(dom, ops.to_grid(z))
    np.save(pa(site, "AD.npy"), Z.astype(np.float32))
    cells = dom["poly"] & dom["domain"]
    rec = {"site": site, "U": U, "K0": K0, "D": D, "m": m, "n_unknown": int(ops.n), "wall_s": time.perf_counter() - t1, "residual_rel": float(np.linalg.norm(res) / np.linalg.norm(b)),
           "surface_holes": holes, "mse_study_area": mse_study(dom, Z), "relief_study_area_m": float(np.nanmax(Z[cells]) - np.nanmin(Z[cells])), "z_max_m": float(np.nanmax(Z)),
           "lidar_relief_study_area_m": float(np.nanmax(dom["Z"][cells]) - np.nanmin(dom["Z"][cells])), "job": os.environ.get("SLURM_JOB_ID"), "cpus": cpus()}
    dump(json_ready(rec), pa(site, "AD.json"))
    print(f"{site} AD: solved {ops.n:,} unknowns in {rec['wall_s']:.0f} s, residual {rec['residual_rel']:.1e}; relief in the study area {rec['relief_study_area_m']:.0f} m "
          f"(lidar {rec['lidar_relief_study_area_m']:.0f} m) [{time.time() - t0:.0f} s]", flush=True)


# ----------------------------------------------------------------------------- the linear split loop

def run_ls(site: str, t0: float) -> None:
    from a22_common import partitioned_surface, reduce_mask
    from a27_heads import mask_from_surface

    from lemcvt.optimize.v2 import PartitionedProfiler
    dom, fv = context(site)
    U, K0, D, m, C = fv["U"], fv["K0"], fv["D"], fv["m"], fv["C_site_m2"]
    prof = PartitionedProfiler(dom["Z"], dom["A"], dom["FD"], 1.0, U, m_values=[m], outlets=dom["outlets"], noflux_outside=True)
    n0 = dom["net_C_site"]
    masks: dict[int, np.ndarray] = {}
    rec: dict[str, Any] = {"site": site, "run": "LS", "U": U, "K0": K0, "D": D, "m": m, "C_m2": C, "passes": [], "status": "running", "max_passes": LS_MAX_PASSES, "cpus": cpus(), "job": os.environ.get("SLURM_JOB_ID")}
    Zs = None
    for k in range(0, LS_MAX_PASSES + 1):
        if k == 0:
            mask, n_heads = n0, None
        else:
            ms = mask_from_surface(Zs, dom, B_STAR, C)
            mask, n_heads = ms["mask"], ms["n_heads"]
        row: dict[str, Any] = {"pass": k, "n_heads_rule": n_heads, "n_mask": int(mask.sum()), "change": None if k == 0 else share_changed(mask, masks[k - 1]), "hash": mhash(mask)}
        if int(mask.sum()) == 0:
            rec["passes"].append(row)
            rec["status"] = "no_channels"
            break
        t1 = time.perf_counter()
        red = reduce_mask(prof, mask, m)
        Zs, holes = partitioned_surface(prof, red, K0, D, dom["Z"])
        Zs = Zs.astype(np.float32).astype(float)
        row.update({"wall_s": time.perf_counter() - t1, "surface_holes": holes, "mse_study_area": mse_study(dom, Zs)})
        np.save(pa(site, f"LS_it{k}.npy"), Zs.astype(np.float32))
        masks[k] = mask
        rec["passes"].append(row)
        print(f"{site} LS pass {k}: {n_heads} heads, network {row['n_mask']:,} cells" + ("" if k == 0 else f" ({row['change']:.2%} changed)") + f", misfit {row['mse_study_area']:.1f} m2, {row['wall_s']:.0f} s "
              f"[{time.time() - t0:.0f} s]", flush=True)
        if k >= 1 and row["change"] < ITER_TOL:
            rec["status"] = "settled"
        elif k >= 2:
            rep = [j for j in range(0, k - 1) if share_changed(mask, masks[j]) < ITER_TOL]
            if rep:
                rec["status"], rec["cycle_length"], rec["cycle_repeats_pass"] = "cycle", k - rep[-1], rep[-1]
        if rec["status"] != "running":
            break
    else:
        rec["status"] = "max_passes"
    ps = [q for q in rec["passes"] if "mse_study_area" in q]
    if rec["status"] == "cycle":
        used = min(ps[-rec["cycle_length"]:], key=lambda q: q["mse_study_area"])["pass"]
    else:
        used = ps[-1]["pass"] if ps else None
    rec["scored_pass"] = used
    rec["flagged"] = rec["status"] not in ("settled", "cycle")
    rec["core_h"] = sum(q.get("wall_s", 0.0) for q in rec["passes"]) / 3600.0 * cpus()
    np.savez_compressed(pa(site, "LS_masks.npz"), **{f"it{k}": np.packbits(v) for k, v in sorted(masks.items())})
    dump(json_ready(rec), pa(site, "LS.json"))
    print(f"{site} LS: {rec['status']} after pass {ps[-1]['pass']}; scored pass {used} [{time.time() - t0:.0f} s]", flush=True)


# ----------------------------------------------------------------------------- the nonlinear split loop

def run_nl(site: str, tag: str, D_override: float | None, guard: float, max_passes: int, t0: float) -> None:
    import pandas as pd
    from a26_common import adjacency_to_fixed_valid
    from a27_heads import mask_from_surface
    from a32_common import apply_min_area, channel_tops

    from lemcvt.models.common import precompute_channel_network, solve_hillslope_diffusion
    from lemcvt.models.nonlinear_newton import d_eff, flux_to_fixed
    from lemcvt.models.partitioned_nonlinear import partitioned_threshold_model_nonlinear
    dom, fv = context(site)
    U, K0, m, C, ks = fv["U"], fv["K0"], fv["m"], fv["C_site_m2"], fv["ks"]
    D = float(D_override) if D_override else fv["D"]
    S_target = float(fv["S_c_erstar"])
    name = f"NL{tag}"
    shape = dom["shape"]
    poly = dom["poly"] & dom["domain"]
    f = partitioned_threshold_model_nonlinear(dom["Z"], dom["A"], dom["FD"], 1.0, m, U, K0, outlets=dom["outlets"], noflux_outside=True)
    gd = f.grid_data
    n = gd["n"]
    rj, ri = gd["rev_j"], gd["rev_i"]
    zc_all, _ds, k_out, bc_inds, _bcv = precompute_channel_network(gd, m, U, K0)
    obs = dom["Z"][rj, ri].astype(float)
    json_path, rows_path = pa(site, f"{name}.json"), pa(site, f"{name}_rows.parquet")
    rec: dict[str, Any] = load_json(json_path) if os.path.exists(json_path) else {"site": site, "run": name, "status": "running", "continuation": {"steps": [], "status": "running"}, "passes": []}
    rec.update({"U": U, "K0": K0, "ks": ks, "D": D, "m": m, "C_m2": C, "S_c_target": S_target, "newton_cap": NEWTON_CAP, "guard_core_h": guard, "max_passes": max_passes})
    rows: list[dict[str, Any]] = pd.read_parquet(rows_path).to_dict("records") if os.path.exists(rows_path) else []

    def used_core_h() -> float:
        return sum(float(r["wall_s"]) * float(r.get("cpus", 1)) for r in rows) / 3600.0

    def flat(Zg: np.ndarray) -> np.ndarray:
        return np.asarray(Zg, dtype=float)[rj, ri]

    def grid(z: np.ndarray) -> np.ndarray:
        Zg = np.full(shape, np.nan)
        Zg[rj, ri] = z
        return filled(dom, Zg)[0]

    def hill_of(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cm = mask[rj, ri].copy()
        cm[k_out] = True
        fixed = cm.copy()
        fixed[bc_inds] = True
        hmask = ~fixed
        hs = np.nonzero(hmask)[0]
        h2r = np.full(n, -1, dtype=int)
        h2r[hs] = np.arange(hs.size)
        return cm, hmask, hs, h2r

    def carried(z_prev: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Addendum 28's smooth correction (a34d_nl_loop.carried, unchanged)."""
        cm, hmask, hs, h2r = hill_of(mask)
        g = np.zeros(n)
        g[cm] = zc_all[cm] - z_prev[cm]
        h = solve_hillslope_diffusion(gd, hs, h2r, hmask, 1.0, g, cm, bc_inds, np.zeros(n), 0.0)
        z0 = z_prev.copy()
        z0[hs] += h[hs]
        return z0, {"n_new_channel": int((np.abs(g) > 1e-3).sum()), "max_abs_change_at_channel_m": float(np.abs(g).max()), "max_abs_carry_m": float(np.abs(h[hs]).max())}

    def solve(S_c: float, mask: np.ndarray, z_init: np.ndarray | None, label: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray]:
        t1 = time.perf_counter()
        f(0.0, D, float(S_c), solver="newton", form="flux", z_init=z_init, channel_mask=mask, clip="tangent", newton_max_iter=NEWTON_CAP)
        wall = time.perf_counter() - t1
        hs, z, nw, out = f.last_hillslope_indices, f.last_z_flat.copy(), f.last_newton or {}, f.last_outcome
        hm = np.zeros(n, dtype=bool)
        hm[hs] = True
        cm = ~hm
        s = f.compute_slopes(z, hs)
        De, _dD, clipped = d_eff(s, D, S_c, "tangent")
        interior = ~adjacency_to_fixed_valid(gd, hs, hm)
        fx = flux_to_fixed(gd, hs, hm, De, z, z, cm, z)
        in_poly = poly[rj[hs], ri[hs]]
        d = (z - obs)[poly[rj, ri]]
        row = label | {"S_c": float(S_c), "converged": bool(out["converged"]), "stop_reason": out["stop_reason"], "n_iter": int(out["n_iter"]), "rel_residual": nw.get("rel_residual"),
                       "flux_rel_error": float(fx["total"] / (U * fx["hillslope_area"]) - 1.0), "frac_clipped_interior": float(np.mean(clipped[interior])) if interior.any() else 0.0,
                       "frac_clipped_interior_study_area": float(np.mean(clipped[interior & in_poly])) if (interior & in_poly).any() else 0.0,
                       "max_slope_over_Sc": float(s.max() / S_c), "max_slope": float(s.max()), "n_hillslope": int(hs.size), "n_channel": int(mask.sum()), "mse_study_area": float(d @ d / d.size),
                       "wall_s": wall, "cpus": cpus(), "job": os.environ.get("SLURM_JOB_ID"), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        row["verdict"] = verdict(row["converged"], row["rel_residual"], row["flux_rel_error"])
        rows.append(row)
        pd.DataFrame(rows).to_parquet(rows_path, index=False)
        print(f"{site} {name} {label}: S_c {S_c:.6g}: {row['verdict']} (Newton {row['stop_reason']}, {row['n_iter']} it, {wall:.0f} s); relative residual {row['rel_residual']:.1e}; mass {row['flux_rel_error']:+.1e}; "
              f"interior cells at the limit {row['frac_clipped_interior']:.3%}; largest slope {row['max_slope_over_Sc']:.3f} S_c; misfit {row['mse_study_area']:.1f} m2 [{time.time() - t0:.0f} s; {used_core_h():.2f} core-h]", flush=True)
        return row, z

    n0 = dom["net_C_site"]
    am_target = float((ks / S_target) ** (1.0 / m))
    # ---- the continuation on the lidar's network (paste a37-2)
    cont = rec["continuation"]
    last_path = pa(site, f"{name}_cont_last.npz")
    net_c, cut_c = apply_min_area(n0, dom, am_target)
    cont.update({"A_min_target_m2": am_target, "n_network": int(net_c.sum()), "n_removed_min_area": int(cut_c.sum())})
    print(f"{site} {name}: U {U:.3g}, K0 {K0:.4g}, m {m}, D {D:.4g}, target S_c {S_target:.4f}; A_min (target) = ({ks:.4f} / {S_target:.4f})^(1/{m}) = {am_target:.1f} m2; lidar network {int(n0.sum()):,} cells, "
          f"{int(cut_c.sum()):,} under A_min; {n:,} cells [{time.time() - t0:.0f} s]", flush=True)
    if cont["status"] == "running":
        acc = [s for s in cont["steps"] if s["verdict"] != "failed"]
        if acc and os.path.exists(last_path):
            z = np.load(last_path)["z"]
            cur: float | None = acc[-1]["S_c"]
        else:
            row, z = solve(SC_LINEAR, net_c, None, {"stage": "linear_start"})
            hs0 = f.last_hillslope_indices
            gmax = float(f.compute_slopes(z, hs0).max())
            s0 = SC0_FACTOR * gmax
            cont["start_gradient_max"] = gmax
            cont["rungs"] = [float(s0 * (S_target / s0) ** (k / N_GEOMETRIC)) for k in range(N_GEOMETRIC)] + [S_target] if s0 > S_target else [S_target]
            cur = None
        rungs = cont["rungs"]
        print(f"{site} {name}: ladder first rung {rungs[0]:.4f} = {SC0_FACTOR} x {cont['start_gradient_max']:.4f}; rungs " + ", ".join(f"{r:.4g}" for r in rungs), flush=True)
        i = 0 if cur is None else next((k for k, r in enumerate(rungs) if r < cur * (1 - 1e-12)), len(rungs))
        halv = 0
        while i < len(rungs):
            target = rungs[i]
            frm = cur if cur is not None else LINEAR_FROM_FACTOR * rungs[0]
            trial = target if halv == 0 else float(np.exp(np.log(frm) + (np.log(target) - np.log(frm)) / 2 ** halv))
            if used_core_h() >= guard:
                cont["status"] = "stopped_by_guard"
                break
            row, z_new = solve(trial, net_c, z, {"stage": "continuation", "rung": i, "halvings": halv})
            cont["steps"].append({q: row[q] for q in ("S_c", "verdict", "converged", "stop_reason", "n_iter", "rel_residual", "flux_rel_error", "frac_clipped_interior", "max_slope_over_Sc", "wall_s", "rung", "halvings")})
            if row["verdict"] == "failed":
                halv += 1
                dump(json_ready(rec), json_path)
                if halv > MAX_HALVINGS:
                    cont["status"] = "stopped_failed_step"
                    cont["failed_rung"] = float(target)
                    break
                continue
            z, cur = z_new, trial
            np.savez_compressed(last_path, z=z, S_c=np.array(cur))
            if halv == 0:
                i += 1
            halv = 0
            dump(json_ready(rec), json_path)
        if cont["status"] == "running":
            cont["status"] = "reached_target"
        cont["last_accepted_S_c"] = cur
        dump(json_ready(rec), json_path)
    if cont.get("last_accepted_S_c") is None or cont["status"] == "stopped_by_guard":
        rec["status"] = "no_accepted_step" if cont.get("last_accepted_S_c") is None else "stopped_by_guard"
        dump(json_ready(rec), json_path)
        print(f"{site} {name}: continuation {cont['status']}; loop not started", flush=True)
        return
    S_c = float(cont["last_accepted_S_c"])
    fallback = bool(S_c > S_target * (1 + 1e-9))
    am = float((ks / S_c) ** (1.0 / m))
    rec.update({"S_c": S_c, "S_c_from_fallback": fallback, "A_min_m2": am})
    print(f"{site} {name}: continuation {cont['status']}; S_c used {S_c:.4f} ({'FALLBACK: the lowest reachable, not the E*-R* value' if fallback else 'the E*-R* value'}); A_min {am:.1f} m2 "
          f"[{time.time() - t0:.0f} s]", flush=True)

    # ---- the own-network loop
    masks_path = pa(site, f"{name}_masks.npz")
    masks: dict[int, np.ndarray] = {}
    if os.path.exists(masks_path):
        zz = np.load(masks_path)
        masks = {int(k[2:]): np.unpackbits(zz[k])[: shape[0] * shape[1]].reshape(shape).astype(bool) for k in zz.files}
    passes = rec["passes"]
    if rec["status"] not in ("running", "max_passes"):
        print(f"{site} {name}: already finished ({rec['status']})", flush=True)
        return
    rec["status"] = "running"
    retry = [fac * S_c for fac in RETRY_FACTORS]
    z_prev = flat(np.load(pa(site, f"{name}_it{passes[-1]['pass']}.npy")).astype(float)) if passes else np.load(last_path)["z"]
    Zs = grid(z_prev)
    for k in range(len(passes), max_passes + 1):
        if k == 0:
            raw, n_heads = n0, None
        else:
            ms = mask_from_surface(Zs, dom, B_STAR, C)
            raw, n_heads = ms["mask"], ms["n_heads"]
        mask, cut = apply_min_area(raw, dom, am)
        prow: dict[str, Any] = {"pass": k, "n_heads_rule": n_heads, "n_tops": int(channel_tops(mask, dom).size), "n_raw": int(raw.sum()), "n_removed_min_area": int(cut.sum()), "n_mask": int(mask.sum()),
                                "change": None if k == 0 else share_changed(mask, masks[k - 1]), "hash": mhash(mask)}
        print(f"{site} {name} pass {k}: {'the lidar network' if k == 0 else str(n_heads) + ' heads by the rule'}, {prow['n_raw']:,} cells, {prow['n_removed_min_area']:,} removed by the minimum-area rule, network "
              f"{prow['n_mask']:,} cells" + ("" if k == 0 else f", {prow['change']:.2%} changed") + f" [{time.time() - t0:.0f} s]", flush=True)
        if int(mask.sum()) == 0:
            passes.append(prow)
            rec["status"] = "no_channels"
            break
        z_start, cinfo = carried(z_prev, mask)
        prow["carry"] = cinfo
        accepted = None
        z_from = z_start
        for attempt, sc in [(1, S_c)] + [(2, s) for s in retry]:
            if used_core_h() >= guard:
                rec["status"] = "stopped_by_guard"
                break
            if attempt == 2 and sc == retry[0]:
                z_from = z_start
            row, z_new = solve(sc, mask, z_from, {"stage": "loop", "pass": k, "attempt": attempt})
            z_from = z_new
            if (attempt == 1 or sc == retry[-1]) and row["verdict"] != "failed":
                accepted = (row, z_new)
                break
        if rec["status"] == "stopped_by_guard":
            rec["stopped_pass"] = prow
            break
        if accepted is None:
            rec["status"] = "solve_failed_after_retry"
            rec["stopped_pass"] = prow
            break
        row, z_prev = accepted
        prow.update({q: row[q] for q in ("verdict", "attempt", "stop_reason", "n_iter", "rel_residual", "flux_rel_error", "frac_clipped_interior", "frac_clipped_interior_study_area", "max_slope_over_Sc", "mse_study_area")})
        prow["core_h_used"] = used_core_h()
        Zs = grid(z_prev).astype(np.float32).astype(float)
        z_prev = flat(Zs)
        np.save(pa(site, f"{name}_it{k}.npy"), Zs.astype(np.float32))
        masks[k] = mask
        passes.append(prow)
        if k >= 1 and prow["change"] < ITER_TOL:
            rec["status"] = "settled"
        elif k >= 2:
            rep = [j for j in range(0, k - 1) if share_changed(mask, masks[j]) < ITER_TOL]
            if rep:
                rec["status"], rec["cycle_length"], rec["cycle_repeats_pass"] = "cycle", k - rep[-1], rep[-1]
        np.savez_compressed(masks_path, **{f"it{q}": np.packbits(v) for q, v in sorted(masks.items())})
        dump(json_ready(rec), json_path)
        if rec["status"] != "running":
            break
    else:
        rec["status"] = "max_passes"
    st = rec["status"]
    if st == "cycle":
        used = min(passes[-rec["cycle_length"]:], key=lambda q: q["mse_study_area"])["pass"]
    else:
        used = passes[-1]["pass"] if passes else None
    rec["scored_pass"] = used
    rec["flagged"] = st not in ("settled", "cycle") or any(q.get("verdict") != "converged" for q in passes)
    rec["core_h_solves"] = used_core_h()
    dump(json_ready(rec), json_path)
    print(f"{site} {name}: {st} after pass {passes[-1]['pass'] if passes else None}; scored pass {used}; {used_core_h():.2f} core-h of solves [{time.time() - t0:.0f} s]", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--site", required=True, choices=list(SITES))
    p.add_argument("--run", required=True, choices=["AD", "LS", "NL"])
    p.add_argument("--D", type=float, default=0.0)
    p.add_argument("--tag", default="")
    p.add_argument("--guard", type=float, default=38.0)
    p.add_argument("--max-passes", type=int, default=NL_MAX_PASSES)
    a = p.parse_args()
    t0 = time.time()
    slurm_record(os.path.dirname(pa(a.site, "x")))
    if a.run == "AD":
        run_ad(a.site, t0)
    elif a.run == "LS":
        run_ls(a.site, t0)
    else:
        assert bool(a.D) == bool(a.tag), "--D and --tag go together"
        run_nl(a.site, a.tag, a.D or None, a.guard, a.max_passes, t0)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
