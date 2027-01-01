#!/usr/bin/env python3
"""Addendum 47: the steady residual and the mass-balance error of a kept state (Steve, 2027-01-01, case A at 200 m2).

Both are computed on the steady equation, F = U + div q, with no time term, exactly as the solver's own records are
(a47_solve.step_row): relative residual from the package's HillslopeSystem.state, mass error = flux into the fixed cells /
(U x hillslope area) - 1. The state read is the saved float32 copy, which is also what a stored surface is. The existing
acceptance rule (a47_common.verdict) is applied unchanged: not converged by the Newton tolerances, so "accepted, flagged" if
the relative residual is at most 1e-5 and |mass error| at most 1e-4, else failed.

usage: a47_state_check.py CASE THRESHOLD STATE.npz [--accept]
  --accept   only if the rule accepts it: store the state as the threshold's surface and close its solve record as done, flagged.
             The solve job of that threshold must have been stopped first.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

import a47_common as c
import a47_solve as sv
from a47_common import dump, json_ready, load_json


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("case")
    p.add_argument("threshold", type=float)
    p.add_argument("state")
    p.add_argument("--accept", action="store_true")
    a = p.parse_args()
    from lemcvt.models.nonlinear_newton import HillslopeSystem, d_eff, flux_to_fixed
    from lemcvt.models.partitioned_nonlinear import partitioned_threshold_model_nonlinear
    t0 = time.time()
    led = c.Ledger("state_check")
    G = c.c46.load_grid(1)
    g12 = c.c46.grid12()
    v = c.case_values(a.case)
    key = c.key_of(a.case, a.threshold)
    net = c.network(G, g12, a.case, a.threshold)["net"]
    f = partitioned_threshold_model_nonlinear(G["Z"], G["A"], G["FD"], float(G["dx"]), c.c46.M, c.c46.U, v["K0"], outlets=G["fixed"], noflux_outside=True)
    gd = f.grid_data
    q = np.load(a.state)
    z0 = sv.load_surface(a.state, gd)
    f(0.0, v["D"], v["S_c"], solver="newton", form="flux", z_init=z0, channel_mask=net, clip="tangent", newton_max_iter=0)   # sets the fixed cells; no Newton step
    z = f.last_z_flat.copy()
    hs = f.last_hillslope_indices
    hm = np.zeros(gd["n"], dtype=bool)
    hm[hs] = True
    h2r = np.full(gd["n"], -1, dtype=int)
    h2r[hs] = np.arange(hs.size)
    system = HillslopeSystem("flux", gd, hs, h2r, hm, v["D"], v["S_c"], z.copy(), ~hm, z.copy(), v["U"], f.compute_slopes, clip="tangent")
    st = system.state(z)
    s = f.compute_slopes(z, hs)
    De, _dD, clipped = d_eff(s, v["D"], v["S_c"], "tangent")
    fx = flux_to_fixed(gd, hs, hm, De, z, z, ~hm, z)
    mass = float(fx["total"] / (v["U"] * fx["hillslope_area"]) - 1.0)
    sel = (G["poly"] & G["valid"])[gd["rev_j"], gd["rev_i"]]
    e = z[sel] - G["Z"][gd["rev_j"], gd["rev_i"]][sel].astype(float)
    row = {"converged": False, "stop_reason": "state check; no Newton step", "n_iter": 0, "rel_residual": float(st["rel"]), "mass_rel_error": mass, "share_at_clip": float(clipped.sum() / max(int(hs.size), 1)),
           "max_slope_over_Sc": float(s.max() / v["S_c"]), "wall_s": time.time() - t0, "S_c": float(v["S_c"]), "n_unknown": int(hs.size), "mse": float(np.mean(e * e)), "mean_error": float(np.mean(e)),
           "state": a.state, "state_meta": str(q["meta"]) if "meta" in q else None, "state_dtype": str(q["Z"].dtype), "job": os.environ.get("SLURM_JOB_ID"), "time": c.stamp()}
    row["verdict"] = c.verdict(False, row["rel_residual"], row["mass_rel_error"])
    print(f"{key} state {os.path.basename(a.state)} ({row['state_meta']}): steady relative residual {row['rel_residual']:.3e}; mass error {mass:+.3e}; at the clip {row['share_at_clip']:.3%}; "
          f"max slope {row['max_slope_over_Sc']:.3f} S_c; main score {row['mse']:.1f} m2, mean error {row['mean_error']:+.2f} m; existing rule: {row['verdict']} [{time.time() - t0:.0f} s]", flush=True)
    dump(json_ready(row), c.out_path("solve", f"{key}_state_check.json"))
    if a.accept:
        if row["verdict"] != "accepted_flagged":
            raise SystemExit(f"{key}: the existing rule does not accept this state ({row['verdict']}); nothing is stored")
        jp = c.out_path("solve", f"{key}.json")
        rec = load_json(jp)
        assert rec.get("status") == "running", rec.get("status")
        rec["steps"].append(row)
        rec.update({"status": "done", "flagged": True, "final": row, "last_accepted_S_c": v["S_c"], "n_newton": int(sum(r.get("n_iter", 0) for r in rec["steps"])),
                    "solve_wall_s": float(sum(r.get("wall_s", 0.0) for r in rec["steps"]) + sum(r.get("wall_s", 0.0) for r in rec.get("march", []))),
                    "closed_by": "Steve, 2027-01-01: the kept state during the time-step finish meets the existing flagged rule; it is stored and the solve is stopped", "time": c.stamp()})
        np.savez_compressed(c.out_path("surfaces", f"{key}_nl.npz"), Z=sv.to_grid(gd, z, G["Z"].shape).astype(np.float32), S_c=np.array(float(v["S_c"])))
        dump(json_ready(rec), jp)
        print(f"{key}: stored as accepted, flagged", flush=True)
    led.tick()


if __name__ == "__main__":
    main()
