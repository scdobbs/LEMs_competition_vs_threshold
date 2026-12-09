#!/usr/bin/env python3
"""Scorecard follow-up a34c-10 and its addendum: the nonlinear split model at K0, D = 0.004643 m2/yr (D/U 71 m), S_c = 0.50, solved
on the channel network it finds on its own surface, with the minimum-area rule. This is the Addendum 32 loop (a32_loop.py, copied
here so that the changes are explicit) with:

  1. D 0.004643 and S_c 0.50 in place of 0.0025 and 0.561321; A_min = (k_s / S_c)^(1/m) (asserted 983 +- 5 m2); the retry ladder
     0.65, 0.60, 0.55, 0.50 (Addendum 32: 0.65, 0.60, 0.58, 0.561321); the start of pass 0 is the stored Addendum 34 surface at
     D 0.0050, S_c 0.50 on the lidar's network.
  2. The tolerance of the a34c-10 addendum, applied only when the first solve AND the retry of a pass both fail the Addendum 32
     acceptance rule: of that pass's solves at S_c 0.50 (the first solve and the last of the retry), the one with the smallest
     |mass-balance error| is accepted if its relative residual is <= 1e-5 (the usual limit) and its |mass-balance error| is
     <= 1e-2. Its verdict is "accepted_mass_flagged". If neither qualifies the loop stops as before. S_c, D and K are never changed.
  3. Kept for every solve at S_c 0.50: its surface, its cells at the limit, and each hillslope cell's local imbalance (the residual
     of its steady equation divided by U; their sum over the hillslope cells is minus the mass-balance error times the number of
     cells, which is checked). A first solve made by the pilot (before this was kept) is made again when it is the one to accept.
Everything else is Addendum 32's: heads by the Addendum 27 rule (12 m, 876.3 m2) traced down the lidar's 1 m D8, Addendum 28's
smooth correction for the start, "settled" under 0.5 % of cells changed, a cycle, 20 passes, the 40 core-hour guard, Newton cap 60.
Resumable, and it picks up the rows of the pilot (a34d_loops.py --run NL71 --pilot), which used a32_loop.main itself.
Outputs <A34C run>/du71/NL71*.{json,parquet,npz,npy}. 1 CPU.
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
import a34_common  # noqa: E402,F401  (sets the earlier run-id defaults)
from a23_common import M, dump, json_ready, load_json, slurm_record  # noqa: E402
from a24_common import load_box  # noqa: E402
from a27_heads import mask_from_surface  # noqa: E402
from a28_common import B_STAR, ITER_MAX, ITER_TOL, c_star, unpack  # noqa: E402
from a32_common import (  # noqa: E402
    FLAG_MAX_MASS_ERROR,
    FLAG_MAX_REL_RESIDUAL,
    GUARD_CORE_H,
    N0_EXPECT,
    NEWTON_CAP,
    S_PER_NEWTON_ITER,
    apply_min_area,
    channel_tops,
    stamp,
)
from a34_common import d_tag, sc_key  # noqa: E402
from a34_common import out_path as a34_out  # noqa: E402
from a34d_loops import A_MIN_EXPECT, A_MIN_TOL, D_71, RETRY_71, SC_71, START_D, out_path  # noqa: E402

RUN_NAME = "NL71"
TOL_MASS = 1e-2                       # the a34c-10 addendum
TOL_VERDICT = "accepted_mass_flagged"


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


def tolerated(row: dict[str, Any]) -> bool:
    rr, me = row.get("rel_residual"), row.get("flux_rel_error")
    return bool(rr is not None and np.isfinite(rr) and rr <= FLAG_MAX_REL_RESIDUAL and me is not None and np.isfinite(me) and abs(me) <= TOL_MASS)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--max-passes", type=int, default=ITER_MAX)
    p.add_argument("--estimate", default="")
    a = p.parse_args()
    cap = NEWTON_CAP
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("x")))
    print(f"ESTIMATE NL71: {a.estimate or 'see the job record'} Guard: stop before a solve once {GUARD_CORE_H:.0f} core-h of solves are used. Resumable. ~{S_PER_NEWTON_ITER:.0f} s per Newton iteration on 1 CPU.", flush=True)

    from a26_common import CLIP, domain_nonlinear_model, keep_masks, run_parameters, to_grid_filled
    from a29_pilot import evaluate
    from a29c_steep_channel import floor_mask

    from lemcvt.models.common import precompute_channel_network, solve_hillslope_diffusion
    from lemcvt.models.nonlinear_newton import assemble_flux_system, d_eff
    dom = load_box()
    C = c_star()
    prm = run_parameters(dom, "A1") | {"D": D_71}
    ks = float(prm["ks"])
    am = (ks / SC_71) ** (1.0 / M)
    assert abs(am - A_MIN_EXPECT) < A_MIN_TOL, am
    start_path = a34_out("ladder", f"{d_tag(START_D)}_sc{sc_key(SC_71)}.npy")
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
    print(f"MINIMUM AREA: (k_s / S_c)^(1/m) = ({ks:.4f} / {SC_71:.2f})^(1/{M}) = {am:.1f} m2 (692.5 m2 at S_c 0.561321)", flush=True)
    print(f"domain {dom['shape']}: {int(dom['domain'].sum()):,} cells; head rule {B_STAR} m, {C:.3f} m2; U {prm['U']:.3g}, D {prm['D']:.6f}, K0 {prm['K0']:.4g}; valley floor {int(floor.sum()):,} cells [{time.time() - t0:.0f} s]", flush=True)

    def flat(Zg: np.ndarray) -> np.ndarray:
        return np.asarray(Zg, dtype=float)[gd["rev_j"], gd["rev_i"]]

    def hill_of(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cm = mask[gd["rev_j"], gd["rev_i"]].copy()
        cm[k_out] = True
        fixed = cm.copy()
        fixed[bc_inds] = True
        hmask = ~fixed
        hs = np.nonzero(hmask)[0]
        h2r = np.full(n, -1, dtype=int)
        h2r[hs] = np.arange(hs.size)
        return cm, hmask, hs, h2r

    def carried(z_prev: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Addendum 28's smooth correction (a28_selfcons.run_nsc.carried, unchanged)."""
        cm, hmask, hs, h2r = hill_of(mask)
        g = np.zeros(n)
        g[cm] = zc_all[cm] - z_prev[cm]
        h = solve_hillslope_diffusion(gd, hs, h2r, hmask, 1.0, g, cm, bc_inds, np.zeros(n), 0.0)
        z0 = z_prev.copy()
        z0[hs] += h[hs]
        return z0, {"n_new_channel": int((np.abs(g) > 1e-3).sum()), "max_abs_change_at_channel_m": float(np.abs(g).max()), "max_abs_carry_m": float(np.abs(h[hs]).max())}

    def imbalance(z: np.ndarray, mask: np.ndarray, S_c: float) -> tuple[np.ndarray, float]:
        """Each hillslope cell's residual of the flux-form steady equation divided by U (a grid, NaN elsewhere), and minus its mean
        (which is the mass-balance error of a29_pilot.evaluate: flux into the fixed cells / (U x hillslope area) - 1)."""
        cm, hmask, hs, h2r = hill_of(mask)
        De, _dD, _cl = d_eff(f.compute_slopes(z, hs), prm["D"], S_c, CLIP)
        Mx, b = assemble_flux_system(gd, hs, h2r, hmask, De, z, cm, z, prm["U"])
        F = (Mx @ z[hs] - b) / prm["U"]
        G = np.full(dom["shape"], np.nan, dtype=np.float32)
        G[gd["rev_j"][hs], gd["rev_i"][hs]] = F
        return G, float(-F.mean())

    json_path, rows_path = out_path(f"{RUN_NAME}.json"), out_path(f"{RUN_NAME}_rows.parquet")
    masks_path, raw_path, clip_path = out_path(f"{RUN_NAME}_masks.npz"), out_path(f"{RUN_NAME}_raw_masks.npz"), out_path(f"{RUN_NAME}_clip.npz")
    try_path = out_path(f"{RUN_NAME}_try.npy")
    rec: dict[str, Any] = load_json(json_path) if os.path.exists(json_path) else {"run": RUN_NAME, "status": "running", "passes": []}
    # pick up a record that an earlier job ended: a pilot that ran out of passes, or a pass that failed before the tolerance existed
    if rec["status"] == "max_passes" and len(rec["passes"]) < a.max_passes + 1:
        rec["status"] = "running"
    if rec["status"] == "solve_failed_after_retry" and not rec.get("tolerance_applied_to_stop"):
        rec.setdefault("stops_before_tolerance", []).append({q: rec["stopped_pass"].get(q) for q in ("pass", "n_mask", "change", "stop", "hash")})
        rec.pop("stopped_pass")
        rec["status"] = "running"
    rec.update({"U": prm["U"], "D": prm["D"], "K": prm["K0"], "ks": ks, "S_c": SC_71, "A_min_m2": am, "C_star": C, "b_star": B_STAR, "newton_cap": cap, "retry_ladder": list(RETRY_71),
                "flag_max_rel_residual": FLAG_MAX_REL_RESIDUAL, "flag_max_mass_error": FLAG_MAX_MASS_ERROR, "tolerance_max_mass_error": TOL_MASS, "iter_tol": ITER_TOL, "max_passes": a.max_passes, "solver": "newton",
                "start_surface": start_path})
    rows: list[dict[str, Any]] = pd.read_parquet(rows_path).to_dict("records") if os.path.exists(rows_path) else []

    def load_bits(path: str) -> dict[int, np.ndarray]:
        if not os.path.exists(path):
            return {}
        z = np.load(path)
        return {int(k[2:]): unpack(z[k], dom["shape"]) for k in z.files}
    masks, raws = load_bits(masks_path), load_bits(raw_path)
    clips: dict[str, np.ndarray] = dict(np.load(clip_path)) if os.path.exists(clip_path) else {}

    def surface_path(k: int) -> str:
        return out_path(f"{RUN_NAME}_it{k}.npy")

    def cand_path(k: int, attempt: int) -> str:
        return out_path(f"{RUN_NAME}_cand_p{k}_a{attempt}.npz")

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

    def keep_candidate(k: int, attempt: int, mh: str, mask: np.ndarray, Zg: np.ndarray, g_clip: np.ndarray, g_int: np.ndarray, row: dict[str, Any]) -> None:
        G, me = imbalance(flat(Zg), mask, SC_71)
        print(f"pass {k}, attempt {attempt}: kept as a candidate; mass-balance error from the cell imbalances {me:+.3e} (the solve's {row['flux_rel_error']:+.3e})", flush=True)
        np.savez_compressed(cand_path(k, attempt), Z=Zg, clip=np.packbits(g_clip), interior=np.packbits(g_int), imbalance=G, mask_hash=np.array(mh), mass_from_cells=np.array(me))

    def one_solve(k: int, attempt: int, S_c: float, mask: np.ndarray, mh: str, z_from: np.ndarray, from_label: str, force: bool = False) -> tuple[dict[str, Any], np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        key = f"{S_c:.6g}"
        done = [r for r in rows if r["pass"] == k and r["attempt"] == attempt and r["key"] == key and r["mask_hash"] == mh]
        if done and not force:
            return done[0], None, None, None
        r0, Z, g_clip, g_int = evaluate(f, dom, prm["D"], S_c, mask, keep, z_from, prm["U"], cap)
        nw = f.last_newton or {}
        its = [h for h in nw.get("iterations", []) if "update_max_abs" in h]
        Zg, holes = to_grid_filled(dom, Z)
        row = r0 | {"pass": k, "attempt": attempt if not force else attempt + 10, "key": key, "start": from_label, "surface_holes": holes, "mask_hash": mh, "last_update_max_abs_m": its[-1]["update_max_abs"] if its else None,
                    "time": stamp(), "job": os.environ.get("SLURM_JOB_ID")}
        row["verdict"] = judge(row)
        if not force:
            np.save(try_path, Zg)
        rows.append(row)
        pd.DataFrame(rows).to_parquet(rows_path, index=False)
        print(f"pass {k}, attempt {row['attempt']}, S_c {key} (from {from_label}): {row['verdict']} (Newton {row['stop_reason']}) in {row['n_iter']} it, {row['wall_s']:.0f} s; relative residual {row['rel_residual']:.2e}; "
              f"mass {row['flux_rel_error']:+.1e}; last update {row['last_update_max_abs_m']}; interior at the limit {row['frac_clipped_interior']:.4%}; misfit {row['mse_poly']:.2f}; {used_core_h():.1f} core-h used "
              f"[{time.time() - t0:.0f} s]", flush=True)
        if abs(S_c - SC_71) < 1e-12:
            keep_candidate(k, attempt, mh, mask, Zg, g_clip, g_int, row)
        return row, Zg, g_clip, g_int

    def finish(k: int, row: dict[str, Any], verdict: str, attempt: int, Zg: np.ndarray, g_clip: np.ndarray, g_int: np.ndarray, cinfo: dict[str, Any], solves: list[dict[str, Any]]) -> tuple[dict[str, Any], np.ndarray]:
        sh = limit_shares(g_clip, g_int)
        clips[f"clip_it{k}"], clips[f"interior_it{k}"] = np.packbits(g_clip), np.packbits(g_int)
        np.savez_compressed(clip_path, **clips)
        return {"verdict": verdict, "attempt": attempt, "stop_reason": row["stop_reason"], "n_newton": int(row["n_iter"]), "rel_residual": row["rel_residual"], "flux_rel_error": row["flux_rel_error"],
                "last_update_max_abs_m": row["last_update_max_abs_m"], "mse_poly": row["mse_poly"], "mse_all": row["mse_all"], "frac_clipped_interior": row["frac_clipped_interior"], "limit": sh,
                "carry": cinfo, "solves": solves, "core_h_used": used_core_h()}, Zg

    def solve_pass(k: int, mask: np.ndarray, Zprev: np.ndarray) -> tuple[dict[str, Any], np.ndarray | None]:
        mh = mhash(mask)
        z_start, cinfo = carried(flat(Zprev), mask)
        print(f"pass {k}: start ready ({cinfo}) [{time.time() - t0:.0f} s]", flush=True)
        chain = [(1, SC_71)] + [(2, s) for s in RETRY_71]
        first_label = "the previous pass's surface with the smooth correction"
        z_from, from_label = z_start, first_label
        solves: list[dict[str, Any]] = []
        for i, (attempt, S_c) in enumerate(chain):
            stored = [r for r in rows if r["pass"] == k and r["attempt"] == attempt and r["key"] == f"{S_c:.6g}" and r["mask_hash"] == mh]
            if not stored and used_core_h() > GUARD_CORE_H:
                return {"stop": "guard_core_hours", "core_h_used": used_core_h(), "carry": cinfo, "solves": solves}, None
            if attempt == 2 and i == 1:
                z_from, from_label = z_start, first_label + " (retry)"
            row, Zg, g_clip, g_int = one_solve(k, attempt, S_c, mask, mh, z_from, from_label)
            solves.append({q: row[q] for q in ("attempt", "key", "verdict", "converged", "stop_reason", "n_iter", "rel_residual", "flux_rel_error", "last_update_max_abs_m", "wall_s", "start")})
            if Zg is None:
                newest = [r for r in rows if r["pass"] == k and r["mask_hash"] == mh and r["attempt"] < 10][-1]
                if row is newest:
                    if not os.path.exists(try_path):
                        raise SystemExit(f"pass {k}: the newest solve is recorded but its iterate is missing")
                    Zg = np.load(try_path).astype(float)
                    g_clip, g_int = unpack(clips["try_clip"], dom["shape"]), unpack(clips["try_interior"], dom["shape"])
                    if abs(S_c - SC_71) < 1e-12 and not os.path.exists(cand_path(k, attempt)):
                        keep_candidate(k, attempt, mh, mask, Zg, g_clip, g_int, row)
            else:
                clips["try_clip"], clips["try_interior"] = np.packbits(g_clip), np.packbits(g_int)
                np.savez_compressed(clip_path, **clips)
            final_of_attempt = attempt == 1 or S_c == RETRY_71[-1]
            if final_of_attempt and row["verdict"] != "failed":
                if Zg is None or g_clip is None or g_int is None:
                    raise SystemExit(f"pass {k}: an accepted solve is recorded but its surface is not at hand")
                return finish(k, row, row["verdict"], attempt, Zg, g_clip, g_int, cinfo, solves)
            if Zg is not None:
                z_from, from_label = flat(Zg), f"the last iterate at S_c {S_c:.6g}"
            if attempt == 1:
                print(f"pass {k}: the first solve failed the acceptance rule; one retry through S_c {', '.join(f'{s:.6g}' for s in RETRY_71)}", flush=True)
        # ---- the a34c-10 addendum: both the first solve and the retry failed
        cands = [r for r in rows if r["pass"] == k and r["mask_hash"] == mh and r["attempt"] in (1, 2) and r["key"] == f"{SC_71:.6g}"]
        print(f"pass {k}: the retry failed too. The S_c {SC_71} solves: " + "; ".join(f"attempt {r['attempt']}: relative residual {r['rel_residual']:.2e}, mass {r['flux_rel_error']:+.2e}, {'within' if tolerated(r) else 'outside'} the tolerance"
                                                                                       for r in cands), flush=True)
        ok = sorted((r for r in cands if tolerated(r)), key=lambda r: abs(r["flux_rel_error"]))
        if not ok:
            return {"stop": "solve_failed_after_retry", "tolerance_tried": True, "carry": cinfo, "solves": solves, "core_h_used": used_core_h()}, None
        best = ok[0]
        att = int(best["attempt"])
        if not os.path.exists(cand_path(k, att)) or str(np.load(cand_path(k, att))["mask_hash"]) != mh:
            if att != 1:
                raise SystemExit(f"pass {k}: the retry's last iterate is not at hand")
            print(f"pass {k}: the first solve's surface was not kept (pilot); the same solve is made again", flush=True)
            again, Zg2, c2, i2 = one_solve(k, 1, SC_71, mask, mh, z_start, first_label + " (made again)", force=True)
            assert Zg2 is not None and c2 is not None and i2 is not None
            rel = abs(again["flux_rel_error"] / best["flux_rel_error"] - 1)
            print(f"pass {k}: made again: mass {again['flux_rel_error']:+.3e} against {best['flux_rel_error']:+.3e} the first time (relative difference {rel:.1e}), relative residual {again['rel_residual']:.2e}", flush=True)
            if not tolerated(again):
                return {"stop": "solve_failed_after_retry", "tolerance_tried": True, "repeat_not_within_tolerance": True, "carry": cinfo, "solves": solves, "core_h_used": used_core_h()}, None
            best = again | {"attempt": 1}
        z = np.load(cand_path(k, att))
        Zg, g_clip, g_int = z["Z"].astype(float), unpack(z["clip"], dom["shape"]), unpack(z["interior"], dom["shape"])
        np.save(out_path(f"{RUN_NAME}_imb_it{k}.npy"), z["imbalance"])
        print(f"pass {k}: ACCEPTED UNDER THE TOLERANCE: attempt {att} at S_c {SC_71}, mass balance {best['flux_rel_error']:+.2e}, relative residual {best['rel_residual']:.2e}", flush=True)
        extra, Zout = finish(k, best, TOL_VERDICT, att, Zg, g_clip, g_int, cinfo, solves)
        return extra | {"tolerance": {"max_mass_error": TOL_MASS, "candidates": [{q: r[q] for q in ("attempt", "rel_residual", "flux_rel_error", "n_iter", "stop_reason")} for r in cands]}}, Zout

    passes = rec["passes"]
    if rec["status"] != "running":
        print(f"{RUN_NAME}: already finished ({rec['status']})", flush=True)
        return
    assert all("mse_poly" in q for q in passes)
    Zs = np.load(surface_path(passes[-1]["pass"])).astype(float) if passes else np.load(start_path).astype(float)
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
            rec["tolerance_applied_to_stop"] = bool(extra.get("tolerance_tried"))
            break
        Zs = Znew.astype(np.float32).astype(float)
        np.save(surface_path(k), Zs.astype(np.float32))
        passes.append(row)
        ls = row["limit"]["study_area"]
        print(f"pass {k} done: {row['verdict']}; misfit {row['mse_poly']:.1f} m2; mass {row['flux_rel_error']:+.1e}; at the limit inside the study area: hillslope {ls['share_hillslope']:.2%}, floor {ls['share_floor']:.2%} "
              f"({ls['n_limit_floor']:,} cells) [{time.time() - t0:.0f} s]", flush=True)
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
    rec["flagged"] = st not in ("settled", "cycle") or any(q["verdict"] != "converged" for q in passes)
    rec["n_passes"] = len(passes)
    rec["core_h_solves"] = used_core_h()
    save()
    cum = [float(q["core_h_used"]) for q in passes]
    print("core-hours of solves per pass: " + ", ".join(f"pass {q['pass']}: {c - (cum[i - 1] if i else 0.0):.2f} ({q['verdict']})" for i, (q, c) in enumerate(zip(passes, cum, strict=True))), flush=True)
    print(f"{RUN_NAME}: {st}{'' if st != 'cycle' else ' (period ' + str(rec['cycle_length']) + ')'} after pass {passes[-1]['pass'] if passes else None}; scored pass {used}; {used_core_h():.1f} core-h of solves "
          f"[{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
