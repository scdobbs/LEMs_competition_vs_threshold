#!/usr/bin/env python3
"""Addendum 47, directive 1 (check) and 3.2: solves of the partitioned model with nonlinear creep at 1 m (a47_common's docstring).
No mapped head is read.

  --case A|B --route old|fine --thresholds T [T ...]
        linear solve, then the ladder in S_c ("old": Addendum 46's 12 steps and 4 halvings; "fine": 24 steps and 6 halvings)
  --case A|B --route neighbour|march --chain T_from T1 [T2 ...]
        T1 from the accepted surface of T_from, T2 from T1, and so on. "neighbour": one Newton solve at S_c 0.554, thresholds
        inserted halfway in log on failure (up to 3 per target). "march": implicit time steps to steady state, then the
        package's Newton solve without the time term.
  --case A|B --route lift --chain T_from T1 [T2 ...]
        (Steve's notes on the interim report, 3) from the accepted surface of T_from at S_c 0.554, the channel cells of the new
        network are moved to their target heights in 10 equal steps (failed step halved up to 4 times), steady solve at each.
  --check950    re-solve case A at 950 m2 by the old route into check950/ and compare with the Addendum 46 surface
  --check650 ROUTE   solve case A at 650 m2 from Addendum 46's 738 m2 surface by ROUTE into check650/ and compare
  --trial TAG   write under trials/TAG/ instead of solve/ and surfaces/ (route trials on case A at 440 m2)

Per threshold: solve/<key>.json (every solve and the status), solve/<key>_last.npz (resume file of the ladder routes),
surfaces/<key>_lin.npz (ladder routes) and <key>_nl.npz (float32, as Addendum 46). Resumable: finished thresholds are skipped.
Status: done | failed | stopped_by_guard | running.
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Any

import numpy as np

import a47_common as c
from a47_common import dump, json_ready, load_json

SUB = {"solve": "solve", "surfaces": "surfaces"}


def opath(kind: str, name: str) -> str:
    return c.out_path(*SUB[kind].split("/"), name)


def to_grid(gd: dict, z: np.ndarray, shape: tuple[int, int], fill: Any = np.nan, dtype: Any = float) -> np.ndarray:
    Zg = np.full(shape, fill, dtype=dtype)
    Zg[gd["rev_j"], gd["rev_i"]] = z
    return Zg


def step_row(f, v: dict[str, Any], S_c: float, wall: float) -> tuple[np.ndarray, dict[str, Any]]:
    """The record of the package solve just made (a46_solve.solve_step's row)."""
    from lemcvt.models.nonlinear_newton import d_eff, flux_to_fixed
    gd = f.grid_data
    hs, z_new, nw = f.last_hillslope_indices, f.last_z_flat.copy(), f.last_newton
    hm = np.zeros(gd["n"], dtype=bool)
    hm[hs] = True
    s = f.compute_slopes(z_new, hs)
    De, _dD, clipped = d_eff(s, v["D"], S_c, "tangent")
    fx = flux_to_fixed(gd, hs, hm, De, z_new, z_new, ~hm, z_new)
    exp_ = v["U"] * fx["hillslope_area"]
    row = {"converged": bool(nw["converged"]), "stop_reason": nw["stop_reason"], "n_iter": int(nw["n_iter"]), "rel_residual": float(nw["rel_residual"]), "mass_rel_error": float(fx["total"] / exp_ - 1.0),
           "share_at_clip": float(clipped.sum() / max(int(hs.size), 1)), "max_slope_over_Sc": float(s.max() / S_c), "wall_s": wall, "S_c": float(S_c), "n_unknown": int(hs.size)}
    row["verdict"] = c.verdict(row["converged"], row["rel_residual"], row["mass_rel_error"])
    row["job"] = os.environ.get("SLURM_JOB_ID")
    return z_new, row


def newton_at(f, v: dict[str, Any], net: np.ndarray, S_c: float, z_from: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    t2 = time.perf_counter()
    f(0.0, v["D"], float(S_c), solver="newton", form="flux", z_init=z_from, channel_mask=net, clip="tangent", newton_max_iter=c.NEWTON_CAP)
    return step_row(f, v, S_c, time.perf_counter() - t2)


MSE: dict[str, Any] = {}


def mse_of(z: np.ndarray) -> float | None:
    """Mean squared elevation difference from the lidar over the study-area cells (the main score), for the records of the
    near-solutions (Steve's notes on the lifting route, 4). None before main() has set it up."""
    if not MSE:
        return None
    e = z[MSE["sel"]] - MSE["zl"]
    return float(np.mean(e * e))


def save_state(key: str, gd: dict, z: np.ndarray, label: str, info: dict[str, Any]) -> None:
    """Steve, 2026-12-31: the surface at every kept step, on every route. Every kept state goes to
    $SCRATCH/lemcvt_a47_states/<run>/<solve folder>/<key>/<label>.npz (float32; working files), and the latest one also to
    <solve folder>/<key>_state.npz in the run directory, so that a stopped solve can be taken up from its last kept state."""
    Zg = to_grid(gd, z, MSE["shape"]).astype(np.float32)
    d = os.path.join(os.environ["SCRATCH"], "lemcvt_a47_states", os.path.basename(c.run_dir()), SUB["solve"], key)
    os.makedirs(d, exist_ok=True)
    meta = np.array(repr(json_ready(info | {"label": label, "time": c.stamp()})))
    np.savez_compressed(os.path.join(d, f"{label}.npz"), Z=Zg, meta=meta)
    np.savez_compressed(opath("solve", f"{key}_state.npz"), Z=Zg, meta=meta)


def guard(led: c.Ledger, what: str) -> bool:
    used = led.used()
    if used >= c.GUARD_START_CORE_H:
        print(f"GUARD: {used:.1f} core-h used by all Addendum 47 processes; {what} is not started", flush=True)
        return True
    return False


def finish(rec: dict[str, Any], json_path: str, led: c.Ledger, t0: float) -> dict[str, Any]:
    rec["time"] = c.stamp()
    dump(json_ready(rec), json_path)
    led.tick()
    print(f"{rec['key']}: {rec['status']} (route {rec.get('route')}); {rec.get('n_newton')} Newton iterations, {rec.get('solve_wall_s', 0):.0f} s [{time.time() - t0:.0f} s; {led.used():.2f} core-h]", flush=True)
    return rec


# ----------------------------------------------------------------------------- the ladder routes (old, fine)

def solve_ladder(f, G: dict[str, Any], net: np.ndarray, v: dict[str, Any], key: str, led: c.Ledger, t0: float, n_geo: int, max_halv: int, route: str) -> dict[str, Any]:
    """Linear solve, then the ladder to S_c on the channel mask `net` (a46_solve.solve_one with the two ladder numbers as arguments)."""
    gd = f.grid_data
    rj, ri = gd["rev_j"], gd["rev_i"]
    shape = G["Z"].shape
    target = v["S_c"]
    json_path, last_path = opath("solve", f"{key}.json"), opath("solve", f"{key}_last.npz")
    lin_path, nl_path = opath("surfaces", f"{key}_lin.npz"), opath("surfaces", f"{key}_nl.npz")
    rec: dict[str, Any] = load_json(json_path) if os.path.exists(json_path) else {"key": key, "steps": [], "status": "running"}
    if rec.get("status") in ("done", "failed") and rec.get("route") == route:
        print(f"{key}: already {rec['status']}", flush=True)
        return rec
    if rec.get("route") not in (None, route):
        rec = {"key": key, "steps": [], "status": "running", "earlier_routes": rec.get("earlier_routes", []) + [{k: rec.get(k) for k in ("route", "status", "last_accepted_S_c", "n_newton", "solve_wall_s")}]}
        if os.path.exists(last_path):
            os.remove(last_path)
    rec.update({"route": route, "values": v, "S_c_target": float(target), "n_channel": int(net.sum()), "dx": float(G["dx"]), "newton_cap": c.NEWTON_CAP, "n_geometric": n_geo, "max_halvings": max_halv})
    t1 = time.perf_counter()
    f(0.0, v["D"], c.c46.SC_LINEAR, solver="newton", form="flux", channel_mask=net, clip="tangent", newton_max_iter=c.NEWTON_CAP)
    z = f.last_z_flat.copy()
    hs0 = f.last_hillslope_indices
    s0 = f.compute_slopes(z, hs0)
    rec["linear"] = {"outcome": f.last_outcome["stop_reason"], "wall_s": time.perf_counter() - t1, "max_gradient": float(s0.max()), "p999_gradient": float(np.percentile(s0, 99.9)), "n_unknown": int(hs0.size)}
    if not os.path.exists(lin_path):
        np.savez_compressed(lin_path, Z=to_grid(gd, z, shape).astype(np.float32))
    print(f"{key}: linear solve {rec['linear']['outcome']} in {rec['linear']['wall_s']:.0f} s; {net.sum():,} channel cells, {hs0.size:,} unknown; largest gradient {s0.max():.3f} [{time.time() - t0:.0f} s]", flush=True)
    done = [s for s in rec["steps"] if s["verdict"] != "failed"]
    cur = None
    if done and os.path.exists(last_path):
        L = np.load(last_path)
        assert abs(float(L["S_c"]) - done[-1]["S_c"]) < 1e-12
        z = L["Z"][rj, ri].astype(float)
        cur = done[-1]["S_c"]
        print(f"{key}: resuming after S_c {cur:.6g}", flush=True)
    else:
        rec["steps"] = []
    if rec.get("rungs"):
        rungs = rec["rungs"]
    else:
        s_first = c.c46.SC0_FACTOR * rec["linear"]["max_gradient"]
        rungs = [float(target)] if s_first <= target else [float(s_first * (target / s_first) ** (k / n_geo)) for k in range(n_geo + 1)]
        rungs[-1] = float(target)
    rec["rungs"] = rungs
    i = 0 if cur is None else next((k for k, r in enumerate(rungs) if r < cur * (1 - 1e-12)), len(rungs))
    halv = 0
    rec["status"] = "running"
    while i < len(rungs):
        tgt = rungs[i]
        frm = cur if cur is not None else c.c46.LINEAR_FROM_FACTOR * rungs[0]
        trial = tgt if halv == 0 else float(np.exp(np.log(frm) + (np.log(tgt) - np.log(frm)) / 2 ** halv))
        if guard(led, f"S_c {trial:.6g} of {key}"):
            rec["status"] = "stopped_by_guard"
            break
        rec["in_flight"] = {"S_c": trial, "job": os.environ.get("SLURM_JOB_ID")}
        dump(json_ready(rec), json_path)
        z_new, row = newton_at(f, v, net, trial, z)
        rec.pop("in_flight", None)
        row |= {"rung": i, "target": float(tgt), "halvings": halv}
        rec["steps"].append(row)
        print(f"{key} S_c {trial:.6g}{'' if halv == 0 else f' (rung {tgt:.6g}, step halved {halv} x)'}: {row['verdict']} (Newton {row['stop_reason']}, {row['n_iter']} it, {row['wall_s']:.0f} s); residual {row['rel_residual']:.1e}; "
              f"mass {row['mass_rel_error']:+.1e}; at the clip {row['share_at_clip']:.3%}; max slope {row['max_slope_over_Sc']:.3f} S_c [{time.time() - t0:.0f} s; {led.used():.2f} core-h]", flush=True)
        if row["verdict"] == "failed":
            halv += 1
            dump(json_ready(rec), json_path)
            if halv > max_halv:
                rec["status"] = "failed"
                rec["failed_rung"] = float(tgt)
                break
            continue
        z, cur = z_new, trial
        save_state(key, gd, z, f"Sc_{trial:.6f}", {"route_part": "S_c ladder", "S_c": trial, "rel_residual": row["rel_residual"], "verdict": row["verdict"]})
        np.savez_compressed(last_path, Z=to_grid(gd, z, shape), S_c=np.array(float(trial)))
        if halv == 0:
            i += 1
        halv = 0
        dump(json_ready(rec), json_path)
    acc = [s for s in rec["steps"] if s["verdict"] != "failed"]
    rec["last_accepted_S_c"] = acc[-1]["S_c"] if acc else None
    rec["n_newton"] = int(sum(s["n_iter"] for s in rec["steps"]))
    rec["solve_wall_s"] = float(sum(s["wall_s"] for s in rec["steps"]) + rec["linear"]["wall_s"])
    if acc and abs(acc[-1]["S_c"] - target) < 1e-12:
        rec["status"] = "done"
        rec["flagged"] = bool(acc[-1]["verdict"] == "accepted_flagged")
        rec["final"] = acc[-1]
        np.savez_compressed(nl_path, Z=to_grid(gd, z, shape).astype(np.float32), S_c=np.array(float(target)))
        if os.path.exists(last_path):
            os.remove(last_path)
    return finish(rec, json_path, led, t0)


# ----------------------------------------------------------------------------- route 2: time steps

def march(f, v: dict[str, Any], net: np.ndarray, z_from: np.ndarray, key: str, led: c.Ledger, t0: float, stop_rel: float, ctx: dict[str, Any]) -> tuple[np.ndarray, str]:
    """Implicit Euler steps of dz/dt = F(z) (F = U + div q, the package's residual), one Newton step each: (I/dt - J) d = F,
    with dt = base x (first residual / current residual) (at most x 4 per step); a step whose residual is not finite or grows
    more than 10-fold is repeated with the base quartered. Runs until the relative residual is at or under stop_rel (or dt is
    over 1e12 yr, or the step cap). ctx carries the base, the step count and the records between calls. Returns (surface, why
    it ended). The verdict is not made here: the package's steady Newton solve is."""
    from scipy.sparse import identity
    from scipy.sparse.linalg import spsolve

    from lemcvt.models.nonlinear_newton import HillslopeSystem
    gd = f.grid_data
    f(0.0, v["D"], v["S_c"], solver="newton", form="flux", z_init=z_from, channel_mask=net, clip="tangent", newton_max_iter=0)   # sets the fixed cells; no Newton step
    z = f.last_z_flat.copy()
    hs = f.last_hillslope_indices
    hm = np.zeros(gd["n"], dtype=bool)
    hm[hs] = True
    h2r = np.full(gd["n"], -1, dtype=int)
    h2r[hs] = np.arange(hs.size)
    fixed_vals = z.copy()
    system = HillslopeSystem("flux", gd, hs, h2r, hm, v["D"], v["S_c"], fixed_vals, ~hm, fixed_vals, v["U"], f.compute_slopes, clip="tangent")
    st = system.state(z)
    Id = identity(hs.size, format="csr")
    if "rows" not in ctx:
        b0 = float(ctx.get("base0", c.MARCH_DT0_YR))
        ctx.update({"rows": [{"step": 0, "rel_residual": st["rel"], "share_at_clip": st["frac_clipped"], "mse": mse_of(z)}], "base": b0, "ref": st["normF"], "k": 0, "dt": b0})
        print(f"{key} march: start residual {st['rel']:.2e}, at the clip {st['frac_clipped']:.3%}", flush=True)
    why = "max_steps"
    while ctx["k"] < c.MARCH_MAX_STEPS:
        if st["rel"] <= stop_rel:
            why = "residual"
            break
        if ctx["dt"] >= c.MARCH_DONE_DT:
            why = "dt"
            break
        if guard(led, f"time step {ctx['k'] + 1} of {key}"):
            why = "stopped_by_guard"
            break
        ctx["k"] += 1
        k, dt = ctx["k"], ctx["dt"]
        ta = time.perf_counter()
        J = system.jacobian(z, st)
        d = spsolve((Id / dt - J).tocsc(), st["F"])
        fin = bool(np.all(np.isfinite(d)))
        z_try = z.copy()
        z_try[hs] += d
        st_try = system.state(z_try) if fin else None
        ok = st_try is not None and np.isfinite(st_try["normF"]) and st_try["normF"] <= c.MARCH_REJECT_FACTOR * st["normF"]
        row = {"step": k, "dt_yr": dt, "accepted": bool(ok), "rel_residual": st_try["rel"] if st_try is not None else None, "share_at_clip": st_try["frac_clipped"] if st_try is not None else None,
               "update_max_abs": float(np.max(np.abs(d))) if fin else None, "wall_s": time.perf_counter() - ta}
        ctx["rows"].append(row)
        print(f"{key} march step {k}: dt {dt:.3g} yr, {'ok' if ok else 'rejected'}; residual {row['rel_residual']}; update {row['update_max_abs']}; at the clip {row['share_at_clip']} [{time.time() - t0:.0f} s; {led.used():.2f} core-h]", flush=True)
        if not ok:
            ctx["base"] /= 4.0
            ctx["dt"] = dt / 4.0
            if ctx["dt"] < 1e-3:
                why = "step_too_small"
                break
            continue
        z, st = z_try, st_try
        row["mse"] = mse_of(z)
        save_state(key, gd, z, f"march_{k:04d}", {"route_part": "time step", "step": k, "dt_yr": dt, "rel_residual": st["rel"]})
        ctx["dt"] = min(c.MARCH_GROW_MAX * dt, ctx["base"] * ctx["ref"] / max(st["normF"], 1e-300))
    else:
        why = "max_steps"
    ctx["rel"] = st["rel"]
    return z, why


def march_finish(f, v, net, z0: np.ndarray, key: str, rec: dict[str, Any], json_path: str, led: c.Ledger, t0: float, level0: float, base0: float) -> tuple[np.ndarray, dict[str, Any], float]:
    """Time steps until the residual is under a level, then the package's steady Newton solve; if that is not accepted as
    converged, more time steps from the marched surface to a level 10 times lower, down to 1e-8. The last try may be accepted
    flagged. base0: the first time step (yr). Returns (surface of the last steady solve, its row, wall time of the time steps).
    rec["march_states"] keeps the main score of the last kept states for the record of a near-solution."""
    ctx: dict[str, Any] = {"base0": base0}
    level = level0
    wall_m = 0.0
    while True:
        tm = time.perf_counter()
        z0, why = march(f, v, net, z0, key, led, t0, level, ctx)
        wall_m += time.perf_counter() - tm
        rec.update({"march": ctx["rows"], "march_end": why, "march_wall_s": wall_m, "march_steps": ctx["k"], "march_first_dt_yr": base0})
        if why == "stopped_by_guard":
            rec["status"] = "stopped_by_guard"
            return z0, {"verdict": "failed"}, wall_m
        z_new, row = newton_at(f, v, net, v["S_c"], z0)
        last = why != "residual" or level <= c.MARCH_DONE_REL
        row |= {"after_march_steps": ctx["k"], "march_level": level, "last_try": bool(last), "mse": mse_of(z_new)}
        rec["steps"].append(row)
        save_state(key, f.grid_data, z_new, f"steady_after_{ctx['k']:04d}", {"route_part": "steady solve after time steps", "after_steps": ctx["k"], "rel_residual": row["rel_residual"], "verdict": row["verdict"]})
        print(f"{key} steady Newton after {ctx['k']} time steps (marched residual {ctx['rel']:.1e}): {row['verdict']} ({row['stop_reason']}, {row['n_iter']} it); residual {row['rel_residual']:.1e}; mass {row['mass_rel_error']:+.1e}", flush=True)
        dump(json_ready(rec), json_path)
        if row["verdict"] == "accepted" or last:
            return z_new, row, wall_m
        level /= 10.0


# ----------------------------------------------------------------------------- lift route (Steve's notes on the interim report, 3, and on the lifting route)

LIFT_STEPS, LIFT_HALVINGS = 10, 4
LIFT_PASS_REL, LIFT_PASS_UPDATE_M = 1e-3, 5.0     # an in-between step passes on with a relative residual at most 1e-3 and a last Newton update at most 5 m
LIFT_FINISH_DT0_YR = 1.0                          # first time step of the finish after a stalled final step
LIFT_NEAR_REL = 1e-3                              # a final step that stalls at or under this is "near a solution" and is finished with time steps


def near(rec: dict[str, Any], key: str, z: np.ndarray, row: dict[str, Any], gd: dict) -> None:
    """Steve's notes on the lifting route, 4: a threshold that only reaches a near-solution keeps that surface, labelled "not
    accepted", with its main score and the spread of the main score over the last 10 kept states (time steps and steady solves)."""
    ms = [q["mse"] for q in rec.get("march", []) if q.get("mse") is not None and q.get("accepted", True)][-9:] + [mse_of(z)]
    ms = [m for m in ms if m is not None]
    rec["near_solution"] = {"label": "not accepted", "rel_residual": row.get("rel_residual"), "mass_rel_error": row.get("mass_rel_error"), "mse": mse_of(z), "mse_last_10": ms,
                            "mse_spread": [float(min(ms)), float(max(ms))] if ms else None, "surface": opath("surfaces", f"{key}_near.npz")}
    np.savez_compressed(rec["near_solution"]["surface"], Z=to_grid(gd, z, MSE["shape"]).astype(np.float32), S_c=np.array(float(c.S_C)))
    print(f"{key}: NOT ACCEPTED; near-solution kept (residual {row.get('rel_residual')}, main score {rec['near_solution']['mse']}, spread over the last {len(ms)} states {rec['near_solution']['mse_spread']})", flush=True)


def lift(f, v: dict[str, Any], net: np.ndarray, z_from: np.ndarray, key: str, rec: dict[str, Any], json_path: str, led: c.Ledger, t0: float) -> tuple[np.ndarray, dict[str, Any]]:
    """From an accepted surface at S_c 0.554: the fixed (channel) cells of the new network are moved from their heights on that
    surface to their target heights in 10 equal steps, the steady problem solved at each (package's HillslopeSystem and
    newton_solve, cap 60); a failed step is halved up to 4 times. The last step (target heights) is the package's own solve on
    the new network, so the verdict on the final surface is made exactly as for every other route. Returns (surface, last row)."""
    from lemcvt.models.nonlinear_newton import NEWTON_RTOL, HillslopeSystem, d_eff, flux_to_fixed, newton_solve
    gd = f.grid_data
    S_c = v["S_c"]
    f(0.0, v["D"], S_c, solver="newton", form="flux", z_init=z_from, channel_mask=net, clip="tangent", newton_max_iter=0)   # sets the fixed cells to their targets; no Newton step
    z_t = f.last_z_flat.copy()
    hs = f.last_hillslope_indices
    hm = np.zeros(gd["n"], dtype=bool)
    hm[hs] = True
    h2r = np.full(gd["n"], -1, dtype=int)
    h2r[hs] = np.arange(hs.size)
    fm = ~hm
    dz = z_t[fm] - z_from[fm]
    moved = np.abs(dz) > 1e-3                           # surfaces are stored as float32
    rec["lift"] = {"n_fixed": int(fm.sum()), "n_moved": int(moved.sum()), "largest_rise_m": float(dz.max()), "largest_drop_m": float(dz.min()), "mean_abs_move_m": float(np.abs(dz[moved]).mean()) if moved.any() else 0.0,
                   "steps": LIFT_STEPS, "max_halvings": LIFT_HALVINGS}
    print(f"{key} lift: {fm.sum():,} fixed cells, {moved.sum():,} moved; largest rise {dz.max():.2f} m, largest drop {dz.min():.2f} m; mean move {rec['lift']['mean_abs_move_m']:.2f} m", flush=True)
    z, cur, i, halv = z_from.copy(), 0.0, 1, 0
    sd = os.path.join(os.environ["SCRATCH"], "lemcvt_a47_states", os.path.basename(c.run_dir()), SUB["solve"], key)
    kept = sorted(float(n[5:-4]) for n in os.listdir(sd) if n.startswith("lift_") and n.endswith(".npz")) if os.path.isdir(sd) else []
    kept = [q for q in kept if q < 1.0 and abs(q * LIFT_STEPS - round(q * LIFT_STEPS)) < 1e-9]
    if kept and os.environ.get("A47_LIFT_RESUME") == "1":
        cur = kept[-1]                                           # a stopped trial is taken up from its last kept whole step
        z = np.load(os.path.join(sd, f"lift_{cur:.6f}.npz"))["Z"][gd["rev_j"], gd["rev_i"]].astype(float)
        i = int(round(cur * LIFT_STEPS)) + 1
        rec["lift"]["resumed_from_share"] = float(cur)
        print(f"{key} lift: taken up from the kept state at share {cur:g}", flush=True)
    row: dict[str, Any] = {"verdict": "failed"}
    z_new = z
    while i <= LIFT_STEPS:
        tgt = i / LIFT_STEPS
        trial = tgt if halv == 0 else cur + (tgt - cur) / 2 ** halv
        if guard(led, f"lift share {trial:.4g} of {key}"):
            rec["status"] = "stopped_by_guard"
            break
        if trial >= 1.0:
            z_new, row = newton_at(f, v, net, S_c, z)
        else:
            t2 = time.perf_counter()
            zs = z.copy()
            zs[fm] = z_from[fm] + trial * dz
            system = HillslopeSystem("flux", gd, hs, h2r, hm, v["D"], S_c, zs, fm, zs, v["U"], f.compute_slopes, clip="tangent")
            # an in-between step ends as soon as it meets the pass-on rule (residual at most 1e-3, last update at most 5 m): at 1 m
            # the first two steps ran to the cap of 60 iterations (an hour each) for residuals of 1e-5, which the rule does not ask for
            z_new, nw = newton_solve(system, zs, c.NEWTON_CAP, rtol=LIFT_PASS_REL, utol=LIFT_PASS_UPDATE_M)
            s = f.compute_slopes(z_new, hs)
            De, _dD, clipped = d_eff(s, v["D"], S_c, "tangent")
            fx = flux_to_fixed(gd, hs, hm, De, z_new, z_new, fm, z_new)
            row = {"converged": bool(nw["converged"]), "stop_reason": nw["stop_reason"], "n_iter": int(nw["n_iter"]), "rel_residual": float(nw["rel_residual"]), "mass_rel_error": float(fx["total"] / (v["U"] * fx["hillslope_area"]) - 1.0),
                   "share_at_clip": float(clipped.sum() / max(int(hs.size), 1)), "max_slope_over_Sc": float(s.max() / S_c), "wall_s": time.perf_counter() - t2, "S_c": float(S_c), "n_unknown": int(hs.size), "job": os.environ.get("SLURM_JOB_ID")}
            row["stopped_at_pass_on_rule"] = bool(nw["converged"])
            row["converged"] = bool(nw["converged"] and nw["rel_residual"] <= NEWTON_RTOL)
            row["verdict"] = c.verdict(row["converged"], row["rel_residual"], row["mass_rel_error"])
            ups = [h["update_max_abs"] for h in nw["iterations"] if "update_max_abs" in h]
            row["last_update_m"] = float(ups[-1]) if ups else 0.0
            row["passes_on"] = bool(row["verdict"] != "failed" or (row["rel_residual"] <= LIFT_PASS_REL and row["last_update_m"] <= LIFT_PASS_UPDATE_M))
        row |= {"lift_share": float(trial), "lift_step": i, "halvings": halv, "mse": mse_of(z_new)}
        rec["steps"].append(row)
        print(f"{key} lift share {trial:.4g}{'' if halv == 0 else f' (step {i}, halved {halv} x)'}: {row['verdict']}{' but passes on' if row.get('passes_on') and row['verdict'] == 'failed' else ''} (Newton {row['stop_reason']}, {row['n_iter']} it, {row['wall_s']:.0f} s); residual {row['rel_residual']:.1e}; "
              f"mass {row['mass_rel_error']:+.1e}; at the clip {row['share_at_clip']:.3%}; max slope {row['max_slope_over_Sc']:.3f} S_c [{time.time() - t0:.0f} s; {led.used():.2f} core-h]", flush=True)
        dump(json_ready(rec), json_path)
        if trial >= 1.0 and row["verdict"] == "failed" and row["rel_residual"] <= LIFT_NEAR_REL:
            # the final step stalled near a solution: finish it with time steps from the stalled surface, then the steady solve again
            print(f"{key} lift: the final step stalled at residual {row['rel_residual']:.1e}; finishing with time steps (first step {LIFT_FINISH_DT0_YR:g} yr)", flush=True)
            z_stall = z_new
            z_new, row, wm = march_finish(f, v, net, z_stall, key, rec, json_path, led, t0, min(c.MARCH_TRY_REL, row["rel_residual"] / 10.0), LIFT_FINISH_DT0_YR)
            rec["lift"]["finish_wall_s"] = wm
            if rec["status"] == "stopped_by_guard":
                break
            row |= {"lift_share": 1.0, "lift_step": i, "halvings": halv, "after_finish": True}
            if row["verdict"] == "failed":
                near(rec, key, z_new if row.get("rel_residual", 1.0) <= LIFT_NEAR_REL else z_stall, row, f.grid_data)
                break
        ok_on = row["verdict"] != "failed" if trial >= 1.0 else row["passes_on"]
        if not ok_on:
            halv += 1
            if halv > LIFT_HALVINGS:
                rec["lift"]["failed_share"] = float(tgt)
                break
            continue
        z, cur = z_new, trial
        save_state(key, f.grid_data, z, f"lift_{trial:.6f}", {"route_part": "lift", "share": trial, "rel_residual": row.get("rel_residual"), "verdict": row.get("verdict")})
        if halv == 0:
            i += 1
        halv = 0
    rec["lift"]["last_accepted_share"] = float(cur)
    return z_new, row


# ----------------------------------------------------------------------------- routes 1 and 2 on a chain of thresholds

def load_surface(path: str, gd: dict) -> np.ndarray:
    return np.load(path)["Z"][gd["rev_j"], gd["rev_i"]].astype(float)


def solve_from(f, G, g12, v, case: str, thr: float, z_from: np.ndarray, from_label: str, route: str, led: c.Ledger, t0: float, key: str | None = None) -> tuple[dict[str, Any], np.ndarray | None]:
    """One threshold from a starting surface by route 1 or 2. Returns (record, the accepted flat surface or None)."""
    gd = f.grid_data
    shape = G["Z"].shape
    key = key or c.key_of(case, thr)
    json_path, nl_path = opath("solve", f"{key}.json"), opath("surfaces", f"{key}_nl.npz")
    rec: dict[str, Any] = load_json(json_path) if os.path.exists(json_path) else {"key": key}
    if rec.get("status") == "done" and os.path.exists(nl_path):
        print(f"{key}: already done (route {rec.get('route')})", flush=True)
        return rec, load_surface(nl_path, gd)
    if rec.get("status") == "failed" and rec.get("route") == route and rec.get("from") == from_label:
        print(f"{key}: already failed by route {route} from {from_label}", flush=True)
        return rec, None
    earlier = rec.get("earlier_routes", [])
    if rec.get("route"):
        earlier = earlier + [{k: rec.get(k) for k in ("route", "from", "status", "last_accepted_S_c", "n_newton", "solve_wall_s", "final", "march_end")}]
    net = c.network(G, g12, case, thr)["net"]
    rec = {"key": key, "route": route, "from": from_label, "values": v, "S_c_target": v["S_c"], "n_channel": int(net.sum()), "dx": float(G["dx"]), "newton_cap": c.NEWTON_CAP, "steps": [], "status": "running", "earlier_routes": earlier,
           "interrupted_runs": rec.get("interrupted_runs", []) + ([{"steps": rec.get("steps"), "lift": rec.get("lift"), "march": rec.get("march")}] if rec.get("status") == "running" and rec.get("route") == route else [])}
    if guard(led, key):
        rec["status"] = "stopped_by_guard"
        dump(json_ready(rec), json_path)
        return rec, None
    dump(json_ready(rec), json_path)
    z0 = z_from
    wall_m = 0.0
    n_newton = 0
    if route == "neighbour":
        z_new, row = newton_at(f, v, net, v["S_c"], z0)
        rec["steps"].append(row)
        save_state(key, gd, z_new, "neighbour_end", {"route_part": "steady solve from the neighbor", "rel_residual": row["rel_residual"], "verdict": row["verdict"]})
    elif route == "lift":
        z_new, row = lift(f, v, net, z0, key, rec, json_path, led, t0)
        wall_m = float(rec["lift"].get("finish_wall_s", 0.0))
        if rec["status"] == "stopped_by_guard":
            dump(json_ready(rec), json_path)
            return rec, None
    else:
        # route 2: march until the residual is under a level, try the package's steady Newton solve, and if it is not accepted
        # as converged go on marching from the marched surface to a level 10 times lower. The last try may be accepted flagged.
        z_new, row, wall_m = march_finish(f, v, net, z0, key, rec, json_path, led, t0, c.MARCH_TRY_REL, c.MARCH_DT0_YR)
        if rec["status"] == "stopped_by_guard":
            dump(json_ready(rec), json_path)
            return rec, None
    print(f"{key} from {from_label} ({route}): {row['verdict']} (Newton {row['stop_reason']}, {row['n_iter']} it, {row['wall_s']:.0f} s); residual {row['rel_residual']:.1e}; mass {row['mass_rel_error']:+.1e}; "
          f"at the clip {row['share_at_clip']:.3%}; max slope {row['max_slope_over_Sc']:.3f} S_c [{time.time() - t0:.0f} s; {led.used():.2f} core-h]", flush=True)
    rec["n_newton"] = int(sum(q["n_iter"] for q in rec["steps"]))
    rec["solve_wall_s"] = float(sum(q["wall_s"] for q in rec["steps"]) + wall_m)
    rec["final"] = row
    ok = row["verdict"] != "failed"
    rec["status"] = "done" if ok else "failed"
    rec["last_accepted_S_c"] = v["S_c"] if ok else None
    if ok:
        rec["flagged"] = bool(row["verdict"] == "accepted_flagged")
        np.savez_compressed(nl_path, Z=to_grid(gd, z_new, shape).astype(np.float32), S_c=np.array(float(v["S_c"])))
    finish(rec, json_path, led, t0)
    return rec, (z_new if ok else None)


def chain(f, G, g12, v, case: str, thr_from: float, targets: list[float], route: str, led: c.Ledger, t0: float, inserts: bool) -> None:
    gd = f.grid_data
    p = c.surface_path(case, thr_from)
    if p is None:
        raise SystemExit(f"no accepted surface at {thr_from:g} (case {case}) to start from")
    z = load_surface(p, gd)
    cur = float(thr_from)
    for tgt in targets:
        pending = [float(tgt)]
        n_ins = 0
        while pending:
            t = pending[-1]
            rec, z_new = solve_from(f, G, g12, v, case, t, z, f"{case} {cur:g}", route, led, t0)
            if z_new is not None:
                z, cur = z_new, t
                pending.pop()
                continue
            if rec["status"] == "stopped_by_guard":
                return
            if not inserts or n_ins >= c.MAX_INSERTS:
                print(f"{c.key_of(case, tgt)}: FAILED by route {route} ({n_ins} thresholds inserted); the chain stops here", flush=True)
                return
            mid = float(round(float(np.exp(0.5 * (np.log(cur) + np.log(t))))))
            if mid in (cur, t) or mid in pending:
                print(f"{c.key_of(case, tgt)}: no threshold left to insert between {cur:g} and {t:g}; the chain stops here", flush=True)
                return
            n_ins += 1
            c.add_extra(case, mid, "inserted", f"route 1: {t:g} from {cur:g} failed; insertion {n_ins} for target {tgt:g}")
            print(f"inserting {mid:g} between {cur:g} and {t:g} (insertion {n_ins} of {c.MAX_INSERTS} for {tgt:g})", flush=True)
            pending.append(mid)


def compare(new: np.ndarray, old_path: str, G: dict[str, Any], what: str, out: str, extra: dict[str, Any]) -> dict[str, Any]:
    old = np.load(old_path)["Z"].astype(float)
    d = (new - old)[G["valid"]]
    rms = float(np.sqrt(np.mean(d * d)))
    res = {"what": what, "rms_m": rms, "max_abs_m": float(np.max(np.abs(d))), "n_cells": int(G["valid"].sum()), "limit_m": c.CHECK_RMS_M, "passes": bool(rms <= c.CHECK_RMS_M), "compared_with": old_path, "time": c.stamp()} | extra
    dump(json_ready(res), out)
    print(f"CHECK {what}: root mean square difference {rms:.2e} m (largest {res['max_abs_m']:.2e} m) over {res['n_cells']:,} cells; limit {c.CHECK_RMS_M} m: {'PASSES' if res['passes'] else 'FAILS'}", flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--case", choices=("A", "B"), default="A")
    p.add_argument("--route", choices=("old", "fine", "neighbour", "march", "lift"), default="old")
    p.add_argument("--thresholds", type=float, nargs="*", default=[])
    p.add_argument("--chain", type=float, nargs="*", default=[])
    p.add_argument("--no-inserts", action="store_true")
    p.add_argument("--check950", action="store_true")
    p.add_argument("--check650", default=None)
    p.add_argument("--trial", default=None)
    a = p.parse_args()
    from lemcvt.models.partitioned_nonlinear import partitioned_threshold_model_nonlinear
    t0 = time.time()
    sub = "check950" if a.check950 else "check650" if a.check650 else f"trials/{a.trial}" if a.trial else None
    if sub:
        SUB["solve"], SUB["surfaces"] = f"{sub}/solve", f"{sub}/surfaces"
    if not a.check950 and "A47_DX" not in os.environ:               # directive 1: nothing is solved before the 950 m2 check has passed
        pc = os.path.join(c.run_dir(), "check950", "check.json")
        if not (os.path.exists(pc) and load_json(pc).get("passes")):
            raise SystemExit("the check at 950 m2 (case A) has not passed; no solve is started")
    c.slurm_record(opath("solve", "x")[:-2])
    G = c.c46.load_grid(int(os.environ.get("A47_DX", "1")))     # A47_DX=4: code test on the 4 m grid, in a run directory of its own
    g12 = c.c46.grid12()
    v = c.case_values(a.case)
    led = c.Ledger(f"{a.case}_{a.route}" + (f"_{sub.replace('/', '_')}" if sub else ""))
    f = partitioned_threshold_model_nonlinear(G["Z"], G["A"], G["FD"], float(G["dx"]), c.c46.M, c.c46.U, v["K0"], outlets=G["fixed"], noflux_outside=True)
    gd0 = f.grid_data
    MSE.update({"sel": (G["poly"] & G["valid"])[gd0["rev_j"], gd0["rev_i"]], "shape": G["Z"].shape})
    MSE["zl"] = G["Z"][gd0["rev_j"], gd0["rev_i"]][MSE["sel"]].astype(float)
    print(f"case {a.case}: {G['valid'].sum():,} cells; U {v['U']:.3g}, K {v['K0']:.6e} (k_s {v['ks']:.4f}), D {v['D']:.6e}, S_c {v['S_c']}, A_min {v['A_min']:.1f} m2; route {a.route} [{time.time() - t0:.0f} s; ledger {led.used():.2f} core-h]", flush=True)
    if a.check950:
        assert a.case == "A"
        net = c.network(G, g12, "A", 950.0)["net"]
        rec = solve_ladder(f, G, net, v, "A_T950", led, t0, c.OLD_STEPS, c.OLD_HALVINGS, "old")
        if rec["status"] == "done":
            compare(np.load(opath("surfaces", "A_T950_nl.npz"))["Z"].astype(float), c.p46("surfaces", f"{c.key46(950.0)}_nl.npz"), G, "case A at 950 m2 re-solved by the Addendum 46 route", c.out_path("check950", "check.json"),
                    {"n_newton": rec["n_newton"], "solve_wall_s": rec["solve_wall_s"], "a46_n_newton": load_json(c.p46("solve", f"{c.key46(950.0)}.json"))["n_newton"]})
        else:
            dump({"status": rec["status"], "passes": False, "time": c.stamp()}, c.out_path("check950", "check.json"))
        return
    if a.check650:
        assert a.case == "A"
        z = load_surface(c.p46("surfaces", f"{c.key46(738.0)}_nl.npz"), f.grid_data)
        if a.check650 in ("neighbour", "march", "lift"):
            rec, z_new = solve_from(f, G, g12, v, "A", 650.0, z, "A 738 (Addendum 46)", a.check650, led, t0, key="A_T650")
        else:
            rec = solve_ladder(f, G, c.network(G, g12, "A", 650.0)["net"], v, "A_T650", led, t0, c.FINE_STEPS, c.FINE_HALVINGS, "fine")
        if rec["status"] == "done":
            compare(np.load(opath("surfaces", "A_T650_nl.npz"))["Z"].astype(float), c.p46("surfaces", f"{c.key46(650.0)}_nl.npz"), G, f"case A at 650 m2 by route {a.check650}", c.out_path("check650", f"check_{a.check650}.json"),
                    {"route": a.check650, "n_newton": rec["n_newton"], "solve_wall_s": rec["solve_wall_s"]})
        else:
            dump({"status": rec["status"], "passes": False, "route": a.check650, "time": c.stamp()}, c.out_path("check650", f"check_{a.check650}.json"))
        return
    if a.route in ("old", "fine"):
        n_geo, mh = (c.OLD_STEPS, c.OLD_HALVINGS) if a.route == "old" else (c.FINE_STEPS, c.FINE_HALVINGS)
        for thr in a.thresholds:
            assert not c.is_reused(a.case, thr), f"case A at {thr:g} is reused from Addendum 46, not re-solved"
            solve_ladder(f, G, c.network(G, g12, a.case, thr)["net"], v, c.key_of(a.case, thr), led, t0, n_geo, mh, a.route)
    else:
        assert len(a.chain) >= 2, "--chain T_from T1 [T2 ...]"
        chain(f, G, g12, v, a.case, a.chain[0], [float(t) for t in a.chain[1:]], a.route, led, t0, inserts=(a.route == "neighbour" and not a.no_inserts))
    led.tick()


if __name__ == "__main__":
    main()
