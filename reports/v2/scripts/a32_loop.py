#!/usr/bin/env python3
"""Addendum 32, the run (directive section 2): the nonlinear split model (flux form, tangent clip, U = 65 m/Myr, D = 0.0025 m2/yr,
K = K0, S_c = 0.561321, the Addendum 23 domain options; nothing re-fitted) solved on the channel network it finds on its own
surface, with the minimum-area rule applied to every network it is solved on.

  pass 0     the lidar's network (Addendum 23 mask, 20,995 cells) less its cells under A_min; solved from the Addendum 26 A1 surface
  pass k     heads on the surface of pass k-1 by the Addendum 27 rule (12 m, 876.3 m2), traced down the lidar's 1 m D8, the
             minimum-area rule, then the solve (start: the previous surface with Addendum 28's smooth correction)
Solve acceptance, retry, stop, cycle and guard rules are in a32_common's docstring. Resumable: one row per solve
(<run>/loop/NLS_rows.parquet), one record per finished pass (NLS.json), every pass's network before and after the rule
(NLS_masks.npz, NLS_raw_masks.npz), surface (NLS_it<k>.npy, float32) and cells at the limit (NLS_clip.npz); the last iterate of
the newest unfinished solve chain is kept in NLS_try.npy. Prints an estimate first. 1 CPU.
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
from a23_common import M, dump, json_ready, load_json, slurm_record  # noqa: E402
from a24_common import load_box  # noqa: E402
from a27_common import a26_surface  # noqa: E402
from a27_heads import mask_from_surface  # noqa: E402
from a28_common import B_STAR, ITER_MAX, ITER_TOL, NSC_SC, c_star, unpack  # noqa: E402
from a32_common import (  # noqa: E402
    FLAG_MAX_MASS_ERROR,
    FLAG_MAX_REL_RESIDUAL,
    GUARD_CORE_H,
    N0_EXPECT,
    NEWTON_CAP,
    RETRY_LADDER,
    RUN_NAME,
    S_PER_NEWTON_ITER,
    a_min,
    apply_min_area,
    channel_tops,
    out_path,
    stamp,
)


def share_changed(a: np.ndarray, b_prev: np.ndarray) -> float:
    return float((a ^ b_prev).sum() / max(int(b_prev.sum()), 1))


def mhash(mask: np.ndarray) -> str:
    return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()[:16]


def judge(row: dict[str, Any]) -> str:
    if row["converged"]:
        return "converged"
    rr, me = row.get("rel_residual"), row.get("flux_rel_error")
    if rr is not None and np.isfinite(rr) and rr <= FLAG_MAX_REL_RESIDUAL and me is not None and np.isfinite(me) and abs(me) <= FLAG_MAX_MASS_ERROR:
        return "accepted_flagged"
    return "failed"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--newton-max-iter", type=int, default=NEWTON_CAP)
    p.add_argument("--max-passes", type=int, default=ITER_MAX)
    p.add_argument("--solver", choices=["newton", "ptc"], default="newton", help="ptc (added variant, run name NLP): the pseudo-transient solver of a32_ptc.py")
    p.add_argument("--dt0", type=float, default=10.0)
    a = p.parse_args()
    assert (a.solver == "ptc") == (RUN_NAME == "NLP"), "run name NLS is the package's Newton; NLP is the pseudo-transient variant (set A32_RUN_NAME)"
    if a.solver == "ptc":
        import a32_ptc
        a32_ptc.install(a.dt0)
    cap = a.newton_max_iter
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("loop", "x")))
    n_solves = a.max_passes + 1
    est = (n_solves * (0.5 * 9 + 0.5 * 45) * S_PER_NEWTON_ITER + n_solves * 120) / 3600.0
    worst = n_solves * cap * S_PER_NEWTON_ITER / 3600.0
    print(f"ESTIMATE: up to {n_solves} passes (pass 0 and {a.max_passes} more), one solve each on 1 CPU at ~{S_PER_NEWTON_ITER:.0f} s per Newton iteration (Addendum 29: warm-started solves that converge take 7 to 9 "
          f"iterations, 500 to 650 s; a stalled solve 38 to {cap} iterations, 48 to 76 min). Half converging and half stalling at ~45 iterations, plus ~2 min of head finding and bookkeeping per pass: "
          f"{est:.1f} h wall = core-h. Worst case without retries, every solve to the cap of {cap}: {worst:.1f} h. A retry adds up to four solves. Guard: stop before a solve once {GUARD_CORE_H:.0f} core-h of "
          f"solves are used. Resumable.", flush=True)

    from a26_common import domain_nonlinear_model, keep_masks, run_parameters, to_grid_filled
    from a29_pilot import evaluate
    from a29c_steep_channel import floor_mask

    from lemcvt.models.common import precompute_channel_network, solve_hillslope_diffusion
    dom = load_box()
    C = c_star()
    prm = run_parameters(dom, "A1")
    am, ks = a_min(dom)
    n0 = dom["net_C"].copy()
    assert int(n0.sum()) == N0_EXPECT, int(n0.sum())
    floor = floor_mask(dom, n0)
    poly = dom["poly"] & dom["domain"]
    scopes = {"study_area": poly, "domain": np.ones(dom["shape"], dtype=bool)}
    f = domain_nonlinear_model(dom, prm["U"], prm["K0"])
    gd = f.grid_data
    n = gd["n"]
    keep = keep_masks(gd, dom)
    zc_all, _ds, k_out, bc_inds, _bc_vals = precompute_channel_network(gd, M, prm["U"], prm["K0"])
    print(f"domain {dom['shape']}: {int(dom['domain'].sum()):,} cells; head rule {B_STAR} m, {C:.3f} m2; A_min {am:.2f} m2 (k_s {ks:.4f}, S_c {NSC_SC:.6f}); U {prm['U']:.3g}, D {prm['D']:.4g}, K0 {prm['K0']:.4g}; "
          f"valley floor {int(floor.sum()):,} cells [{time.time() - t0:.0f} s]", flush=True)

    def flat(Zg: np.ndarray) -> np.ndarray:
        return np.asarray(Zg, dtype=float)[gd["rev_j"], gd["rev_i"]]

    def carried(z_prev: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Addendum 28's smooth correction (a28_selfcons.run_nsc.carried, unchanged): the previous surface plus the harmonic extension
        of the change at the channel cells. Cells that leave the network are hillslope here and keep their elevation."""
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

    json_path, rows_path = out_path("loop", f"{RUN_NAME}.json"), out_path("loop", f"{RUN_NAME}_rows.parquet")
    masks_path, raw_path, clip_path = out_path("loop", f"{RUN_NAME}_masks.npz"), out_path("loop", f"{RUN_NAME}_raw_masks.npz"), out_path("loop", f"{RUN_NAME}_clip.npz")
    try_path = out_path("loop", f"{RUN_NAME}_try.npy")
    rec: dict[str, Any] = load_json(json_path) if os.path.exists(json_path) else {"run": RUN_NAME, "status": "running", "passes": []}
    rec.update({"U": prm["U"], "D": prm["D"], "K": prm["K0"], "ks": ks, "S_c": NSC_SC, "A_min_m2": am, "C_star": C, "b_star": B_STAR, "newton_cap": cap, "retry_ladder": list(RETRY_LADDER),
                "flag_max_rel_residual": FLAG_MAX_REL_RESIDUAL, "flag_max_mass_error": FLAG_MAX_MASS_ERROR, "iter_tol": ITER_TOL, "max_passes": a.max_passes, "solver": a.solver, "ptc_dt0_yr": a.dt0 if a.solver == "ptc" else None, "start_surface": a26_surface("A1", NSC_SC)})
    rows: list[dict[str, Any]] = pd.read_parquet(rows_path).to_dict("records") if os.path.exists(rows_path) else []

    def load_bits(path: str) -> dict[int, np.ndarray]:
        if not os.path.exists(path):
            return {}
        z = np.load(path)
        return {int(k[2:]): unpack(z[k], dom["shape"]) for k in z.files}
    masks, raws = load_bits(masks_path), load_bits(raw_path)
    clips: dict[str, np.ndarray] = dict(np.load(clip_path)) if os.path.exists(clip_path) else {}

    def surface_path(k: int) -> str:
        return out_path("loop", f"{RUN_NAME}_it{k}.npy")

    def save() -> None:
        np.savez_compressed(masks_path, **{f"it{k}": np.packbits(v) for k, v in sorted(masks.items())})
        np.savez_compressed(raw_path, **{f"it{k}": np.packbits(v) for k, v in sorted(raws.items())})
        dump(json_ready(rec), json_path)

    def used_core_h() -> float:
        return sum(float(r["wall_s"]) for r in rows) / 3600.0

    def limit_shares(g_clip: np.ndarray, g_int: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for scope, s in scopes.items():
            it, c = g_int & s, g_clip & g_int & s
            h, fl = it & ~floor, it & floor
            out[scope] = {"n_interior": int(it.sum()), "n_interior_hillslope": int(h.sum()), "n_interior_floor": int(fl.sum()), "n_limit": int(c.sum()), "n_limit_hillslope": int((c & ~floor).sum()),
                          "n_limit_floor": int((c & floor).sum()), "share_all": float(c.sum() / max(int(it.sum()), 1)), "share_hillslope": float((c & ~floor).sum() / max(int(h.sum()), 1)),
                          "share_floor": float((c & floor).sum() / max(int(fl.sum()), 1))}
        return out

    def one_solve(k: int, attempt: int, S_c: float, mask: np.ndarray, mh: str, z_from: np.ndarray, from_label: str) -> tuple[dict[str, Any], np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """One evaluation (or its stored row on resume). Returns (row, Z grid float64 or None when only the row is stored, clip, interior)."""
        key = f"{S_c:.6g}"
        done = [r for r in rows if r["pass"] == k and r["attempt"] == attempt and r["key"] == key and r["mask_hash"] == mh]
        if done:
            return done[0], None, None, None
        r0, Z, g_clip, g_int = evaluate(f, dom, prm["D"], S_c, mask, keep, z_from, prm["U"], cap)
        nw = f.last_newton or {}
        its = [h for h in nw.get("iterations", []) if "update_max_abs" in h]
        Zg, holes = to_grid_filled(dom, Z)
        row = r0 | {"pass": k, "attempt": attempt, "key": key, "start": from_label, "surface_holes": holes, "mask_hash": mh, "last_update_max_abs_m": its[-1]["update_max_abs"] if its else None,
                    "time": stamp(), "job": os.environ.get("SLURM_JOB_ID")}
        row["verdict"] = judge(row)
        np.save(try_path, Zg)
        rows.append(row)
        pd.DataFrame(rows).to_parquet(rows_path, index=False)
        print(f"pass {k}, attempt {attempt}, S_c {key} (from {from_label}): {row['verdict']} (Newton {row['stop_reason']}) in {row['n_iter']} it, {row['wall_s']:.0f} s; relative residual {row['rel_residual']:.2e}; "
              f"mass {row['flux_rel_error']:+.1e}; last update {row['last_update_max_abs_m']}; interior at the limit {row['frac_clipped_interior']:.4%}; misfit {row['mse_poly']:.2f}; {used_core_h():.1f} core-h used "
              f"[{time.time() - t0:.0f} s]", flush=True)
        return row, Zg, g_clip, g_int

    def solve_pass(k: int, mask: np.ndarray, Zprev: np.ndarray) -> tuple[dict[str, Any], np.ndarray | None]:
        mh = mhash(mask)
        z_start, cinfo = carried(flat(Zprev), mask)
        print(f"pass {k}: start ready ({cinfo}) [{time.time() - t0:.0f} s]", flush=True)
        chain = [(1, NSC_SC)] + [(2, s) for s in RETRY_LADDER]
        z_from, from_label = z_start, "the previous pass's surface with the smooth correction"
        last: tuple[dict[str, Any], np.ndarray | None, np.ndarray | None, np.ndarray | None] | None = None
        solves: list[dict[str, Any]] = []
        for i, (attempt, S_c) in enumerate(chain):
            stored = [r for r in rows if r["pass"] == k and r["attempt"] == attempt and r["key"] == f"{S_c:.6g}" and r["mask_hash"] == mh]
            if not stored and used_core_h() > GUARD_CORE_H:
                return {"stop": "guard_core_hours", "core_h_used": used_core_h(), "carry": cinfo, "solves": solves}, None
            if attempt == 2 and i == 1:
                z_from, from_label = z_start, "the previous pass's surface with the smooth correction (retry)"
            row, Zg, g_clip, g_int = one_solve(k, attempt, S_c, mask, mh, z_from, from_label)
            solves.append({q: row[q] for q in ("attempt", "key", "verdict", "converged", "stop_reason", "n_iter", "rel_residual", "flux_rel_error", "last_update_max_abs_m", "wall_s", "start")})
            if Zg is None:
                # a stored row: its iterate is in the try file only if it is the newest row of this pass
                newest = [r for r in rows if r["pass"] == k and r["mask_hash"] == mh][-1]
                if row is newest:
                    if not os.path.exists(try_path):
                        raise SystemExit(f"pass {k}: the newest solve is recorded but its iterate is missing")
                    Zg = np.load(try_path).astype(float)
                    g_clip, g_int = unpack(clips["try_clip"], dom["shape"]), unpack(clips["try_interior"], dom["shape"])
            else:
                clips["try_clip"], clips["try_interior"] = np.packbits(g_clip), np.packbits(g_int)
                np.savez_compressed(clip_path, **clips)
            last = (row, Zg, g_clip, g_int)
            final_of_attempt = attempt == 1 or S_c == RETRY_LADDER[-1]
            if final_of_attempt and row["verdict"] != "failed":
                assert Zg is not None and g_clip is not None and g_int is not None
                sh = limit_shares(g_clip, g_int)
                clips[f"clip_it{k}"], clips[f"interior_it{k}"] = np.packbits(g_clip), np.packbits(g_int)
                np.savez_compressed(clip_path, **clips)
                return {"verdict": row["verdict"], "attempt": attempt, "stop_reason": row["stop_reason"], "n_newton": int(row["n_iter"]), "rel_residual": row["rel_residual"], "flux_rel_error": row["flux_rel_error"],
                        "last_update_max_abs_m": row["last_update_max_abs_m"], "mse_poly": row["mse_poly"], "mse_all": row["mse_all"], "frac_clipped_interior": row["frac_clipped_interior"], "limit": sh,
                        "carry": cinfo, "solves": solves, "core_h_used": used_core_h()}, Zg
            if Zg is not None:
                z_from, from_label = flat(Zg), f"the last iterate at S_c {S_c:.6g}"
            if attempt == 1:
                print(f"pass {k}: the first solve failed the acceptance rule; one retry through S_c {', '.join(f'{s:.6g}' for s in RETRY_LADDER)}", flush=True)
        _ = last
        return {"stop": "solve_failed_after_retry", "carry": cinfo, "solves": solves, "core_h_used": used_core_h()}, None

    passes = rec["passes"]
    if rec["status"] != "running":
        print(f"{RUN_NAME}: already finished ({rec['status']})", flush=True)
        return
    done_passes = [q for q in passes if "mse_poly" in q]
    assert len(done_passes) == len(passes)
    Zs = np.load(surface_path(passes[-1]["pass"])).astype(float) if passes else np.load(a26_surface("A1", NSC_SC)).astype(float)
    for k in range(len(passes), a.max_passes + 1):
        if k == 0:
            raw, n_heads_rule = n0, None
        else:
            ms = mask_from_surface(Zs, dom, B_STAR, C)
            raw, n_heads_rule = ms["mask"], ms["n_heads"]
        mask, cut = apply_min_area(raw, dom, am)
        tops = channel_tops(mask, dom)
        row: dict[str, Any] = {"pass": k, "n_heads_rule": n_heads_rule, "n_tops": int(tops.size), "n_raw": int(raw.sum()), "n_removed_min_area": int(cut.sum()), "n_removed_min_area_study_area": int((cut & poly).sum()),
                               "n_mask": int(mask.sum()), "n_kept": int((mask & n0).sum()), "n_gained": int((mask & ~n0).sum()), "n_lost": int((n0 & ~mask).sum()),
                               "change": None if k == 0 else share_changed(mask, masks[k - 1]), "hash": mhash(mask), "time": stamp()}
        print(f"pass {k}: {'the lidar network' if k == 0 else str(n_heads_rule) + ' heads by the rule'}, {row['n_raw']:,} cells traced, {row['n_removed_min_area']:,} removed by the minimum-area rule "
              f"({row['n_removed_min_area_study_area']:,} inside the study area), network {row['n_mask']:,} cells with {row['n_tops']} upper ends"
              + ("" if k == 0 else f", {row['change']:.2%} changed") + f" [{time.time() - t0:.0f} s]", flush=True)
        if int(mask.sum()) == 0:
            passes.append(row)
            rec["status"] = "no_channels"
            break
        extra, Znew = solve_pass(k, mask, Zs)
        row.update(extra)
        masks[k], raws[k] = mask, raw
        if Znew is None:
            rec["stopped_pass"] = row
            rec["status"] = extra["stop"]
            break
        Zs = Znew.astype(np.float32).astype(float)
        np.save(surface_path(k), Zs.astype(np.float32))
        passes.append(row)
        ls = row["limit"]["study_area"]
        print(f"pass {k} done: {row['verdict']}; misfit {row['mse_poly']:.1f} m2; at the limit inside the study area: hillslope {ls['share_hillslope']:.2%}, floor {ls['share_floor']:.2%} ({ls['n_limit_floor']:,} cells) "
              f"[{time.time() - t0:.0f} s]", flush=True)
        if k >= 1 and row["change"] < ITER_TOL:
            rec["status"] = "settled"
        elif k >= 2:
            rep = [j for j in range(0, k - 1) if share_changed(mask, masks[j]) < ITER_TOL]
            if rep:
                rec["status"], rec["cycle_length"], rec["cycle_repeats_pass"] = "cycle", k - rep[-1], rep[-1]
        save()
        if rec["status"] != "running":
            break
    else:
        rec["status"] = "max_passes"
    st = rec["status"]
    if st == "settled":
        used = passes[-1]["pass"]
    elif st == "cycle":
        used = min(passes[-rec["cycle_length"]:], key=lambda q: q["mse_poly"])["pass"]
    else:
        used = passes[-1]["pass"] if passes else None
    rec["scored_pass"] = used
    rec["flagged"] = st not in ("settled", "cycle")
    rec["n_passes"] = len(passes)
    rec["core_h_solves"] = used_core_h()
    save()
    print(f"{RUN_NAME}: {st}{'' if st != 'cycle' else ' (period ' + str(rec['cycle_length']) + ')'} after pass {passes[-1]['pass'] if passes else None}; scored pass {used}; {used_core_h():.1f} core-h of solves "
          f"[{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
