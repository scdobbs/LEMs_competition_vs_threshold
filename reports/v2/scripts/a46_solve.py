#!/usr/bin/env python3
"""Addendum 46, directive 2.3 and 3.2: the partitioned model on one grid for a list of thresholds of one group, each by the
linear solve and then continuation in S_c (a46_common's module docstring). The package's model is called as a37_solve.py calls
it for its control. No mapped head is read.

  --version v1|v2 --dx 1|4 --case main|S1..S4 --thresholds T [T ...]
  --check        directive 2.3: the Addendum 37 control (net_C less its cells under A_min at S_c 0.50, S_c 0.50) made again,
                 compared with the stored surface.

Per threshold: <run>/solve/<key>.json (record: every solve, status), <key>_last.npz (last accepted surface, for resuming),
<run>/surfaces/<key>_lin.npz and <key>_nl.npz (float32 surfaces on the grid). Resumable: accepted steps are skipped.
Status: done (reached the target S_c) | failed (a rung failed after 4 halvings) | stopped_by_guard | running.
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Any

import numpy as np

import a46_common as c
from a46_common import dump, json_ready, load_json, out_path

CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


def to_grid(gd: dict, z: np.ndarray, shape: tuple[int, int], fill: Any = np.nan, dtype: Any = float) -> np.ndarray:
    Zg = np.full(shape, fill, dtype=dtype)
    Zg[gd["rev_j"], gd["rev_i"]] = z
    return Zg


def solve_one(f, G: dict[str, Any], net: np.ndarray, v: dict[str, Any], key: str, led: c.Ledger, t0: float, target: float) -> dict[str, Any]:
    """Linear solve, then the ladder to `target` on the channel mask `net`. Returns the record."""
    from lemcvt.models.nonlinear_newton import d_eff, flux_to_fixed
    gd = f.grid_data
    rj, ri = gd["rev_j"], gd["rev_i"]
    shape = G["Z"].shape
    D = v["D"]
    json_path, last_path = out_path("solve", f"{key}.json"), out_path("solve", f"{key}_last.npz")
    lin_path, nl_path = out_path("surfaces", f"{key}_lin.npz"), out_path("surfaces", f"{key}_nl.npz")
    rec: dict[str, Any] = load_json(json_path) if os.path.exists(json_path) else {"key": key, "steps": [], "status": "running"}
    if rec.get("status") in ("done", "failed") and os.path.exists(lin_path):
        print(f"{key}: already {rec['status']}", flush=True)
        return rec
    rec.update({"values": v, "S_c_target": float(target), "n_channel": int(net.sum()), "dx": float(G["dx"]), "newton_cap": c.NEWTON_CAP})
    t1 = time.perf_counter()
    f(0.0, D, c.SC_LINEAR, solver="newton", form="flux", channel_mask=net, clip="tangent", newton_max_iter=c.NEWTON_CAP)
    z = f.last_z_flat.copy()
    hs0 = f.last_hillslope_indices
    hm0 = np.zeros(gd["n"], dtype=bool)
    hm0[hs0] = True
    s0 = f.compute_slopes(z, hs0)
    rec["linear"] = {"outcome": f.last_outcome["stop_reason"], "wall_s": time.perf_counter() - t1, "max_gradient": float(s0.max()), "p999_gradient": float(np.percentile(s0, 99.9)), "n_unknown": int(hs0.size)}
    if not os.path.exists(lin_path):
        np.savez_compressed(lin_path, Z=to_grid(gd, z, shape).astype(np.float32))
    print(f"{key}: linear solve {rec['linear']['outcome']} in {rec['linear']['wall_s']:.0f} s; {net.sum():,} channel cells, {hs0.size:,} unknown; largest gradient {s0.max():.3f} [{time.time() - t0:.0f} s]", flush=True)
    unknown = to_grid(gd, hm0, shape, False, bool)

    def solve_step(S_c: float, z_from: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        t2 = time.perf_counter()
        f(0.0, D, float(S_c), solver="newton", form="flux", z_init=z_from, channel_mask=net, clip="tangent", newton_max_iter=c.NEWTON_CAP)
        wall = time.perf_counter() - t2
        hs, z_new, nw = f.last_hillslope_indices, f.last_z_flat.copy(), f.last_newton
        hm = np.zeros(gd["n"], dtype=bool)
        hm[hs] = True
        s = f.compute_slopes(z_new, hs)
        De, _dD, clipped = d_eff(s, D, S_c, "tangent")
        fx = flux_to_fixed(gd, hs, hm, De, z_new, z_new, ~hm, z_new)
        exp_ = v["U"] * fx["hillslope_area"]
        row = {"converged": bool(nw["converged"]), "stop_reason": nw["stop_reason"], "n_iter": int(nw["n_iter"]), "rel_residual": float(nw["rel_residual"]), "mass_rel_error": float(fx["total"] / exp_ - 1.0),
               "share_at_clip": float(clipped.sum() / max(int(hs.size), 1)), "max_slope_over_Sc": float(s.max() / S_c), "wall_s": wall}
        return z_new, row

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
    rungs = rec.get("rungs") or c.ladder(rec["linear"]["max_gradient"], target)
    rec["rungs"] = rungs
    i = 0 if cur is None else next((k for k, r in enumerate(rungs) if r < cur * (1 - 1e-12)), len(rungs))
    halv = 0
    rec["status"] = "running"
    while i < len(rungs):
        tgt = rungs[i]
        frm = cur if cur is not None else c.LINEAR_FROM_FACTOR * rungs[0]
        trial = tgt if halv == 0 else float(np.exp(np.log(frm) + (np.log(tgt) - np.log(frm)) / 2 ** halv))
        used = led.used()
        if used >= c.GUARD_START_CORE_H:
            rec["status"] = "stopped_by_guard"
            print(f"GUARD: {used:.1f} core-h used by all Addendum 46 processes; S_c {trial:.6g} of {key} is not started", flush=True)
            break
        rec["in_flight"] = {"S_c": trial, "job": os.environ.get("SLURM_JOB_ID"), "core_h_at_start": used}
        dump(json_ready(rec), json_path)
        z_new, row = solve_step(trial, z)
        rec.pop("in_flight", None)
        row |= {"S_c": trial, "rung": i, "target": float(tgt), "halvings": halv, "verdict": c.verdict(row["converged"], row["rel_residual"], row["mass_rel_error"]), "job": os.environ.get("SLURM_JOB_ID")}
        rec["steps"].append(row)
        print(f"{key} S_c {trial:.6g}{'' if halv == 0 else f' (rung {tgt:.6g}, step halved {halv} x)'}: {row['verdict']} (Newton {row['stop_reason']}, {row['n_iter']} it, {row['wall_s']:.0f} s); residual {row['rel_residual']:.1e}; "
              f"mass {row['mass_rel_error']:+.1e}; at the clip {row['share_at_clip']:.3%}; max slope {row['max_slope_over_Sc']:.3f} S_c [{time.time() - t0:.0f} s; {led.used():.2f} core-h]", flush=True)
        if row["verdict"] == "failed":
            halv += 1
            dump(json_ready(rec), json_path)
            if halv > c.MAX_HALVINGS:
                rec["status"] = "failed"
                rec["failed_rung"] = float(tgt)
                break
            continue
        z, cur = z_new, trial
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
        np.savez_compressed(nl_path, Z=to_grid(gd, z, shape).astype(np.float32), S_c=np.array(float(target)))
        if os.path.exists(last_path):
            os.remove(last_path)                              # the resume file is no longer needed
    rec["unknown_cells"] = int(unknown.sum())
    rec["time"] = c.stamp()
    dump(json_ready(rec), json_path)
    led.tick()
    print(f"{key}: {rec['status']}; last accepted S_c {rec['last_accepted_S_c']}; {rec['n_newton']} Newton iterations, {rec['solve_wall_s']:.0f} s [{time.time() - t0:.0f} s]", flush=True)
    return rec


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--version", choices=("v1", "v2"), default="v1")
    p.add_argument("--dx", type=int, choices=(1, 4), default=1)
    p.add_argument("--case", choices=list(c.CASES), default="main")
    p.add_argument("--thresholds", type=float, nargs="*", default=[])
    p.add_argument("--check", action="store_true")
    p.add_argument("--added-index", type=int, default=None, help="solve the k-th threshold added after the first pass (read from <run>/fit/refine_<group>.json)")
    a = p.parse_args()
    from lemcvt.models.partitioned_nonlinear import partitioned_threshold_model_nonlinear
    t0 = time.time()
    c.slurm_record(out_path("solve", "x")[:-2])
    G = c.load_grid(a.dx)
    if a.check:
        import a37_common as c37
        led = c.Ledger("check")
        fv = c.c36.field_values()
        v = {"case": "check", "U": c.U, "m": c.M, "D": c.c36.D, "ks": fv["ks"], "K0": fv["K0"], "S_c": c.CHECK_SC, "A_min": c37.a_min(fv["ks"])}
        valid = G["valid"]
        net = G["net_C"] & valid & ~(G["A"] < v["A_min"])
        f = partitioned_threshold_model_nonlinear(G["Z"], G["A"], G["FD"], float(G["dx"]), c.M, c.U, v["K0"], outlets=G["fixed"], noflux_outside=True)
        rec = solve_one(f, G, net, v, "check_dx1", led, t0, c.CHECK_SC)
        out: dict[str, Any] = {"status": rec["status"], "values": v, "n_channel": int(net.sum())}
        if rec["status"] == "done":
            new = np.load(out_path("surfaces", "check_dx1_nl.npz"))["Z"].astype(float)
            old = np.load(c.rpath("A37_RUN", "solve2", "NSmin_dx1_last.npz"))
            assert abs(float(old["S_c"]) - c.CHECK_SC) < 1e-12
            d = (new - old["Z"])[valid]
            out.update({"rms_m": float(np.sqrt(np.mean(d * d))), "max_abs_m": float(np.max(np.abs(d))), "n_cells": int(valid.sum()), "limit_m": c.CHECK_RMS_M,
                        "passes": bool(np.sqrt(np.mean(d * d)) <= c.CHECK_RMS_M), "a37_n_channel": load_json(c.rpath("A37_RUN", "solve2", "NSmin_dx1.json"))["n_channel"] - load_json(c.rpath("A37_RUN", "solve2", "NSmin_dx1.json"))["n_removed_min_area"],
                        "n_newton": rec["n_newton"], "solve_wall_s": rec["solve_wall_s"]})
            print(f"CHECK 2.3: root mean square difference from the stored Addendum 37 control {out['rms_m']:.2e} m (largest {out['max_abs_m']:.2e} m) over {out['n_cells']:,} cells; limit {c.CHECK_RMS_M} m: "
                  f"{'PASSES' if out['passes'] else 'FAILS'}", flush=True)
        dump(json_ready(out | {"time": c.stamp()}), out_path("check", "check.json"))
        return
    grp = c.group_of(a.version, a.dx, a.case)
    if a.added_index is not None:
        added = sorted(load_json(out_path("fit", f"refine_{grp}.json"))["added"])
        if a.added_index >= len(added):
            print(f"{grp}: only {len(added)} thresholds were added; nothing to do for index {a.added_index}", flush=True)
            return
        a.thresholds = [float(added[a.added_index])]
    led = c.Ledger(grp)
    v = c.case_values(a.case)
    nets = np.load(out_path("networks", f"{grp}.npz"))
    shape = tuple(int(x) for x in nets["shape"])
    assert shape == G["Z"].shape
    f = partitioned_threshold_model_nonlinear(G["Z"], G["A"], G["FD"], float(G["dx"]), c.M, c.U, v["K0"], outlets=G["fixed"], noflux_outside=True)
    print(f"{grp}: {G['valid'].sum():,} cells; U {v['U']:.3g}, K {v['K0']:.6e} (k_s {v['ks']:.4f}), D {v['D']:.6e}, S_c {v['S_c']}, A_min {v['A_min']:.1f} m2; thresholds {a.thresholds} [{time.time() - t0:.0f} s]", flush=True)
    for thr in a.thresholds:
        net = np.unpackbits(nets[f"T{thr:g}"])[: shape[0] * shape[1]].reshape(shape).astype(bool)
        solve_one(f, G, net, v, c.key_of(a.version, a.dx, a.case, thr), led, t0, v["S_c"])
    led.tick()


if __name__ == "__main__":
    main()
