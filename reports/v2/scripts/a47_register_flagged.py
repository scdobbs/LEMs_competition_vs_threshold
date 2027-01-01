"""Addendum 47: register the case B surface at 200 m2 as "accepted, flagged".

The lifting route's finish (a47_solve.march_finish) goes on with time steps after a steady solve that is accepted flagged,
to try for full convergence. For case B at 200 m2 the steady solve after 23 time steps met the unchanged acceptance rule
(relative residual 2.7e-8 <= 1e-5, mass error +4.6e-5 <= 1e-4); the time steps after it stalled (step 0.007 yr) and job
57624837 was cancelled. Steve, 2027-01-01, on case A at 200 m2: a surface that meets the existing rule is marked
"accepted, flagged", saved, and the solve stops. This script does that for the kept state of that steady solve: it checks
the recorded numbers against the rule, copies the kept surface to surfaces/B_T200_nl.npz and closes the solve record.
Nothing is solved here.
"""
from __future__ import annotations

import ast
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a47_common as c  # noqa: E402

KEY, LABEL, JOB = "B_T200", "steady_after_0023", "57624837"


def main() -> None:
    run = c.run_dir()
    jp = os.path.join(run, "solve", f"{KEY}.json")
    out = os.path.join(run, "surfaces", f"{KEY}_nl.npz")
    rec = c.load_json(jp)
    if rec.get("status") == "done" and os.path.exists(out):
        raise SystemExit(f"{KEY} is already registered")
    row = rec["steps"][-1]
    st = np.load(os.path.join(os.environ["SCRATCH"], "lemcvt_a47_states", os.path.basename(run), "solve", KEY, f"{LABEL}.npz"))
    meta = ast.literal_eval(str(st["meta"]))
    # the kept state must be the one of the last recorded steady solve, and that solve must meet the unchanged rule
    assert row["after_march_steps"] == meta["after_steps"] == 23 and meta["rel_residual"] == row["rel_residual"], (row, meta)
    assert c.verdict(row["converged"], row["rel_residual"], row["mass_rel_error"]) == "accepted_flagged" == row["verdict"] == meta["verdict"]
    assert not np.isclose(row["rel_residual"], 0.0) and row["rel_residual"] <= 1e-5 and abs(row["mass_rel_error"]) <= 1e-4
    np.savez_compressed(out, Z=st["Z"].astype(np.float32), S_c=np.array(float(c.S_C)))
    row |= {"lift_share": 1.0, "lift_step": 10, "halvings": 0, "after_finish": True}
    rec["final"] = row
    rec["status"] = "done"
    rec["flagged"] = True
    rec["last_accepted_S_c"] = float(c.S_C)
    rec["n_newton"] = int(sum(q["n_iter"] for q in rec["steps"]))
    rec["solve_wall_s"] = float(sum(q["wall_s"] for q in rec["steps"]) + rec.get("march_wall_s", 0.0))
    rec["registered"] = {"by": "a47_register_flagged.py", "state": LABEL, "time": c.stamp(),
                         "why": f"the steady solve after 23 time steps met the acceptance rule as flagged; the time steps after it stalled (61 more steps, down to 0.007 yr) and job {JOB} was cancelled"}
    rec["time"] = c.stamp()
    c.dump(c.json_ready(rec), jp)
    print(f"{KEY}: registered as accepted, flagged (residual {row['rel_residual']:.1e}, mass {row['mass_rel_error']:+.1e}, main score {row['mse']:.1f}) -> {out}")


if __name__ == "__main__":
    main()
