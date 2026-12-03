#!/usr/bin/env python3
"""Addendum 28, the self-consistent runs with nothing re-fitted (directive section 4.1).

  --run SCF   the linear split model at the Addendum 23 fit (K = 0.893 K0, D = 0.0198 m2/yr), its channel network found on its
              own surface each pass (start: the Addendum 23 split surface and its 876 m2 mask).
  --run NSC   the split model with nonlinear hillslopes at U = 65 m/Myr, D = 0.0025 m2/yr, K = K0, S_c = 0.561 (start: the
              Addendum 26 A1 surface and its mask), with the S_c ladder of the directive when an iteration has no steady solution.
Each iteration: heads on the current model surface with the Addendum 27 rule (12 m, C* = 876.3 m2), seeded on the lidar 1 m D8,
the model solved on the new mask. Stop: fewer than 0.5 % of mask cells changed, a cycle, or 20 iterations. Both runs are resumable
(one record per iteration, every iteration's mask and surface kept; NSC also one row per evaluation) and print an estimate first.
Outputs <A28 run>/selfcons/<run>.json, <run>_masks.npz, <run>_it<k>.npy (surfaces, float32), NSC_rows.parquet.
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
from a23_common import (  # noqa: E402
    M,
    U,
    domain_profiler,
    dump,
    json_ready,
    load_json,
    mse_at,
    partitioned_surface,
    reduce_mask,
    slurm_record,
    terms_of,
)
from a23_common import out_path as a23_out  # noqa: E402
from a24_common import load_box  # noqa: E402
from a27_common import a26_surface  # noqa: E402
from a27_heads import mask_from_surface  # noqa: E402
from a28_common import (  # noqa: E402
    B_STAR,
    ITER_MAX,
    ITER_TOL,
    NSC_GUARD_CORE_H,
    NSC_SC,
    NSC_SC_MAX_STEPS,
    NSC_SC_STEP,
    S_PER_NEWTON_ITER,
    SCF_D,
    SCF_K_OVER_K0,
    c_star,
    out_path,
    stamp,
    unpack,
)


def share_changed(a: np.ndarray, b_prev: np.ndarray) -> float:
    return float((a ^ b_prev).sum() / max(int(b_prev.sum()), 1))


class Run:
    """The iteration record of one self-consistent run on disk (resumable)."""

    def __init__(self, name: str, shape: tuple[int, int]):
        self.name, self.shape = name, shape
        self.json = out_path("selfcons", f"{name}.json")
        self.npz = out_path("selfcons", f"{name}_masks.npz")
        self.rec: dict[str, Any] = load_json(self.json) if os.path.exists(self.json) else {"run": name, "status": "running", "iterations": []}
        self.masks: dict[int, np.ndarray] = {}
        if os.path.exists(self.npz):
            z = np.load(self.npz)
            self.masks = {int(k[2:]): unpack(z[k], shape) for k in z.files}

    def surface_path(self, it: int) -> str:
        return out_path("selfcons", f"{self.name}_it{it}.npy")

    def save(self) -> None:
        np.savez_compressed(self.npz, **{f"it{k}": np.packbits(v) for k, v in sorted(self.masks.items())})
        dump(json_ready(self.rec), self.json)


def loop(run: Run, dom: dict[str, Any], mask0: np.ndarray, Z0: np.ndarray, solve, C: float, t0: float) -> None:
    """solve(it, mask, Z_prev_grid) -> (record, Z_grid) or (record, None) when the run must stop."""
    run.masks.setdefault(0, mask0)
    its = run.rec["iterations"]
    if run.rec["status"] != "running":
        print(f"{run.name}: already finished ({run.rec['status']})", flush=True)
        return
    Zs = np.load(run.surface_path(its[-1]["iteration"])).astype(float) if its else Z0
    for it in range(len(its) + 1, ITER_MAX + 1):
        ms = mask_from_surface(Zs, dom, B_STAR, C)
        mask = ms["mask"]
        n = int(mask.sum())
        change = share_changed(mask, run.masks[it - 1])
        row: dict[str, Any] = {"iteration": it, "n_heads": ms["n_heads"], "n_mask": n, "change": change, "hash": hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()[:16], "time": stamp()}
        if n == 0:
            its.append(row)
            run.rec["status"] = "no_channels"
            break
        extra, Znew = solve(it, mask, Zs)
        row.update(extra)
        if Znew is None:
            its.append(row)
            run.masks[it] = mask
            run.rec["status"] = extra.get("stop", "stopped")
            break
        Zs = Znew
        np.save(run.surface_path(it), Zs.astype(np.float32))
        run.masks[it] = mask
        its.append(row)
        print(f"{run.name} iteration {it}: {row['n_heads']} heads, mask {n:,} cells ({change:.2%} changed), misfit {row['mse_poly']:.1f} m2"
              + (f", S_c {row['S_c']:.4f} ({row['n_sc_steps']} steps up), interior clipped {row['frac_clipped_interior']:.3%}" if "S_c" in row else "") + f" [{time.time() - t0:.0f} s]", flush=True)
        if change < ITER_TOL:
            run.rec["status"] = "converged"
        else:
            rep = [j for j in range(0, it - 1) if share_changed(mask, run.masks[j]) < ITER_TOL]
            if rep:
                run.rec["status"], run.rec["cycle_length"], run.rec["cycle_repeats_iteration"] = "cycle", it - rep[-1], rep[-1]
        run.save()
        if run.rec["status"] != "running":
            break
    else:
        run.rec["status"] = "max_iter"
    if run.rec["status"] == "running":
        run.rec["status"] = "max_iter"
    st = run.rec["status"]
    done = [q for q in its if "mse_poly" in q]
    if st == "converged":
        used = done[-1]["iteration"]
    elif st == "cycle":
        last = done[-run.rec["cycle_length"]:]
        used = min(last, key=lambda q: q["mse_poly"])["iteration"]
    else:
        used = done[-1]["iteration"] if done else None
    run.rec["used_iteration"] = used
    run.rec["flagged"] = st not in ("converged", "cycle")
    run.rec["n_iterations"] = len(its)
    run.save()
    print(f"{run.name}: {st}{'' if st != 'cycle' else ' (length ' + str(run.rec['cycle_length']) + ')'} after {len(its)} iterations; scored iteration {used} [{time.time() - t0:.0f} s]", flush=True)


# ----------------------------------------------------------------------------- SCF

def run_scf(dom: dict[str, Any], C: float, t0: float) -> None:
    K0 = float(dom["rec"]["measured"]["K0"])
    K, D = SCF_K_OVER_K0 * K0, SCF_D
    prof = domain_profiler(dom)
    keep = dom["poly"][prof.gd["rev_j"], prof.gd["rev_i"]]
    Z0 = np.load(a23_out("fits", "fixed_surfaces.npz"))["PF_C"].astype(float)
    run = Run("SCF", dom["shape"])
    run.rec.update({"K": K, "K_over_K0": SCF_K_OVER_K0, "D": D, "U": U, "C_star": C, "start": {"n_mask": int(dom["net_C"].sum()), "mse_poly": 415.9677473572363}})
    print(f"ESTIMATE SCF: up to {ITER_MAX} iterations x ~35 s (one reduction and one surface each, as the Addendum 27 self-consistent run) = ~12 min, 1 CPU", flush=True)

    def solve(it: int, mask: np.ndarray, _Zprev: np.ndarray):
        red = reduce_mask(prof, mask, M)
        T = terms_of(red, prof.Z_obs_flat, keep)
        Zs, holes = partitioned_surface(prof, red, K, D, dom["Z"])
        d = (Zs - dom["Z"])[dom["poly"] & dom["domain"]]
        return {"mse_poly": float(mse_at(T, U, K, D)), "mse_poly_from_surface": float(np.mean(d * d)), "surface_holes": holes}, Zs.astype(np.float32).astype(float)

    loop(run, dom, dom["net_C"], Z0, solve, C, t0)


# ----------------------------------------------------------------------------- NSC

def run_nsc(dom: dict[str, Any], C: float, t0: float, name: str = "NSC") -> None:
    """name NSC: an evaluation is accepted when it is steady (Newton converged and under 1 % of interior cells at the clip, the Addendum 26
    rule). name NSCL (added variant, the directive's words read literally): accepted as soon as Newton converges, whatever the clip share."""
    from a26_common import domain_nonlinear_model, evaluate_nonlinear, keep_masks, run_parameters, to_grid_filled

    from lemcvt.models.common import precompute_channel_network, solve_hillslope_diffusion
    prm = run_parameters(dom, "A1")
    f = domain_nonlinear_model(dom, prm["U"], prm["K0"])
    gd = f.grid_data
    n = gd["n"]
    zc_all, _ds, k_out, bc_inds, _bc_vals = precompute_channel_network(gd, M, prm["U"], prm["K0"])
    keep = keep_masks(gd, dom)
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    run = Run(name, dom["shape"])

    def accepted(row: dict[str, Any]) -> bool:
        return bool(row["converged"]) if name == "NSCL" else row["outcome"] == "converged"
    run.rec.update({"accept_rule": "newton_converged" if name == "NSCL" else "steady_under_1pct_clip", "U": prm["U"], "D": prm["D"], "K": prm["K0"], "K_over_K0": 1.0, "S_c_held": NSC_SC, "C_star": C, "start": {"n_mask": int(dom["net_C"].sum()), "surface": a26_surface("A1", NSC_SC)}})
    rows_path = out_path("selfcons", f"{name}_rows.parquet")
    rows: list[dict[str, Any]] = pd.read_parquet(rows_path).to_dict("records") if os.path.exists(rows_path) else []
    est = ITER_MAX * 2.0 * 10 * S_PER_NEWTON_ITER / 3600.0
    print(f"ESTIMATE {name}: up to {ITER_MAX} iterations x ~2 evaluations (the S_c ladder is used when 0.561 is not steady) x ~10 Newton iterations x {S_PER_NEWTON_ITER:.0f} s = {est:.1f} h wall, "
          f"{est * cpus:.1f} core-h at {cpus} CPU; an evaluation that does not converge costs 25 iterations; guard {NSC_GUARD_CORE_H:.0f} core-h", flush=True)

    def flat(Zg: np.ndarray) -> np.ndarray:
        return np.asarray(Zg, dtype=float)[gd["rev_j"], gd["rev_i"]]

    def carried(z_prev: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """The previous surface plus the harmonic extension of the change at the new channel cells (see a28_common)."""
        cm = mask[gd["rev_j"], gd["rev_i"]].copy()
        cm[k_out] = True
        fixed = cm.copy()
        fixed[bc_inds] = True
        hmask = ~fixed
        hs = np.nonzero(hmask)[0]
        h2r = np.full(n, -1, dtype=int)
        h2r[hs] = np.arange(hs.size)
        g = np.zeros(n)
        g[cm] = zc_all[cm] - z_prev[cm]
        h = solve_hillslope_diffusion(gd, hs, h2r, hmask, 1.0, g, cm, bc_inds, np.zeros(n), 0.0)
        z0 = z_prev.copy()
        z0[hs] += h[hs]
        return z0, {"n_new_channel": int((np.abs(g) > 1e-3).sum()), "max_abs_change_at_channel_m": float(np.abs(g).max()), "max_abs_carry_m": float(np.abs(h[hs]).max())}

    def solve(it: int, mask: np.ndarray, Zprev: np.ndarray):
        used_h = sum(r["wall_s"] for r in rows) * cpus / 3600.0
        z_start, cinfo = carried(flat(Zprev), mask)
        print(f"{name} iteration {it}: carried start ready ({cinfo}) [{time.time() - t0:.0f} s]", flush=True)
        z_from, from_label = z_start, "carried"
        try_path = out_path("selfcons", f"{name}_it{it}_try.npy")
        mhash = hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()[:16]
        for step in range(0, NSC_SC_MAX_STEPS + 1):
            S_c = NSC_SC * NSC_SC_STEP ** step
            done = [r for r in rows if r["iteration"] == it and r["sc_step"] == step and r.get("mask_hash") == mhash]
            if done:
                row = done[0]
                last_of_it = [r for r in rows if r["iteration"] == it and r.get("mask_hash") == mhash][-1]
                Zg = np.load(try_path).astype(float) if (row["converged"] and row is last_of_it and os.path.exists(try_path)) else None
                if accepted(row) and Zg is None:
                    raise SystemExit(f"{name} iteration {it}: a steady evaluation is recorded but its surface is missing")
            else:
                if used_h > NSC_GUARD_CORE_H:
                    return {"stop": "guard_core_hours", "core_h_used": used_h}, None
                r0, Z = evaluate_nonlinear(f, dom, prm["D"], S_c, mask, keep, z_from, prm["U"])
                Zg, holes = to_grid_filled(dom, Z)
                row = r0 | {"iteration": it, "sc_step": step, "start": from_label, "surface_holes": holes, "mask_hash": mhash,
                            "time": stamp(), "job": os.environ.get("SLURM_JOB_ID")}
                rows.append(row)
                pd.DataFrame(rows).to_parquet(rows_path, index=False)
                used_h += row["wall_s"] * cpus / 3600.0
                Zg = Zg.astype(np.float32).astype(float)
                if row["converged"]:
                    np.save(try_path, Zg.astype(np.float32))
                print(f"{name} iteration {it}, S_c {S_c:.6g} (step {step}, from {from_label}): {row['outcome']} (Newton {'converged' if row['converged'] else 'NOT converged'}, {row['stop_reason']}) in "
                      f"{row['n_iter']} it, {row['wall_s']:.0f} s; interior clipped {row['frac_clipped_interior']:.4%}; mse_poly {row['mse_poly']:.2f}; mass {row['flux_rel_error']:+.1e}; "
                      f"{used_h:.1f} core-h used [{time.time() - t0:.0f} s]", flush=True)
            if accepted(row):
                if os.path.exists(try_path):
                    os.remove(try_path)
                return {"mse_poly": row["mse_poly"], "mse_all": row["mse_all"], "S_c": S_c, "n_sc_steps": step, "frac_clipped_interior": row["frac_clipped_interior"], "n_newton": row["n_iter"],
                        "flux_rel_error": row["flux_rel_error"], "carry": cinfo, "core_h_used": used_h}, Zg
            if row["converged"] and Zg is not None:
                z_from, from_label = flat(Zg), f"S_c step {step}"
            else:
                z_from, from_label = z_start, "carried"
        return {"stop": "no_steady_solution_within_ladder", "S_c_last": S_c, "carry": cinfo, "core_h_used": used_h}, None

    Z0 = np.load(a26_surface("A1", NSC_SC)).astype(float)
    loop(run, dom, dom["net_C"], Z0, solve, C, t0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, choices=["SCF", "NSC", "NSCL"])
    a = p.parse_args()
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("selfcons", "x")))
    dom = load_box()
    C = c_star()
    print(f"domain {dom['shape']}: {dom['domain'].sum():,} cells; b* {B_STAR} m, C* {C:.3f} m2 (held from Addendum 27) [{time.time() - t0:.0f} s]", flush=True)
    if a.run == "SCF":
        run_scf(dom, C, t0)
    else:
        run_nsc(dom, C, t0, a.run)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
