#!/usr/bin/env python3
"""Scorecard follow-up a34c-10: the two split models at the scorecard's field values (K0, Heimsath's D scaled to 65 m/Myr,
D = 0.0025 x 65 / 35 = 0.004643 m2/yr, D/U 71 m), each solved on the channel network it finds on its own surface.

  --run LS71   the linear split model: the Addendum 28 self-consistent loop (a28_selfcons.loop, unchanged) with K = K0 and
               D = 0.004643. Start: the stored steady surface at these values on the lidar's network (Addendum 25 SP_f35_25, the
               same U/K and U/D; asserted in a34c_measure) and the lidar's network (Addendum 23, 20,995 cells).
  --run NL71   the nonlinear split model: the Addendum 32 loop (a32_loop.main, unchanged, with its minimum-area rule) with
               D = 0.004643 and S_c = 0.50 in place of 0.0025 and 0.561321. Start: the stored Addendum 34 surface at D 0.0050,
               S_c 0.50 on the lidar's network (the nearest stored D). A_min = (k_s / S_c)^(1/m), asserted 983 +- 5 m2.
  --pilot      LS71: pass 1 only. NL71: pass 0 (the lidar's network less the cells under A_min) and pass 1 (the first pass on
               its own network). The same command without --pilot resumes from the pilot and runs to the loop's own stop rule.

Choices made here (listed in the report):
  - The loops' own rules are kept: heads by the Addendum 27 rule (12 m, 876.3 m2), traced down the lidar's 1 m D8; stop when
    under 0.5 % of network cells change, on a cycle, or after 20 passes; for NL71 the Addendum 32 acceptance rule, Newton cap 60,
    one retry per pass, 40 core-hour guard.
  - NL71's retry ladder: Addendum 32 stepped S_c 0.65, 0.60, 0.58 and then the held value; with the held value 0.50 the ladder is
    0.65, 0.60, 0.55, 0.50 (four solves, the last one judged).
The earlier loops' code is reused by setting their module constants here; no Addendum 28 or 32 file is changed.
Outputs <A34C run>/du71/{LS71.json, LS71_masks.npz, LS71_it<k>.npy, NL71.json, NL71_rows.parquet, NL71_masks.npz, NL71_it<k>.npy, ...}.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a34_common  # noqa: E402,F401  (sets the earlier run-id defaults)
from a23_common import M, U, dump, json_ready, load_json, slurm_record  # noqa: E402
from a34_common import D_FIELD, U_CHANNEL, U_RIDGE, d_tag, sc_key  # noqa: E402
from a34_common import out_path as a34_out  # noqa: E402
from a34c_measure import run_dir  # noqa: E402

D_71 = D_FIELD * U_CHANNEL / U_RIDGE          # 0.004643 m2/yr
SC_71 = 0.50
RETRY_71 = (0.65, 0.60, 0.55, SC_71)
A_MIN_EXPECT, A_MIN_TOL = 983.0, 5.0
START_D = 0.0050
assert abs(U - U_CHANNEL) < 1e-18 and abs(D_71 / U - 71.43) < 0.01


def out_path(*parts: str) -> str:
    p = os.path.join(run_dir(), "du71", *parts[1:] if parts and parts[0] in ("selfcons", "loop") else parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def reopen(path: str, key: str, n_max: int, ended: str) -> None:
    """A pilot ends with the loop's 'ran out of passes' status; the full run picks the record up again."""
    if os.path.exists(path):
        rec = load_json(path)
        if rec.get("status") == ended and len(rec[key]) < n_max + (1 if key == "passes" else 0):
            rec["status"] = "running"
            dump(json_ready(rec), path)


def run_linear(pilot: bool) -> None:
    import a28_selfcons as s
    from a23_common import domain_profiler, mse_at, partitioned_surface, reduce_mask, terms_of
    from a24_common import load_box
    from a25_common import out_path as a25_out
    from a28_common import ITER_MAX, c_star
    t0 = time.time()
    s.out_path = out_path
    s.ITER_MAX = 1 if pilot else ITER_MAX
    reopen(out_path("LS71.json"), "iterations", s.ITER_MAX, "max_iter")
    print(f"ESTIMATE LS71: {'pass 1 only' if pilot else 'up to ' + str(ITER_MAX) + ' passes'} at about 35 s a pass (the Addendum 28 linear loop) plus 1 min of loading: "
          f"{'2 min' if pilot else '13 min'} on 1 CPU.", flush=True)
    dom = load_box()
    C = c_star()
    K0 = float(dom["rec"]["measured"]["K0"])
    prof = domain_profiler(dom)
    keep = dom["poly"][prof.gd["rev_j"], prof.gd["rev_i"]]
    r35 = load_json(a25_out("fits", "split_field.json"))["runs"]["SP_f35_25"]
    assert abs(r35["U_over_D"] / (U / D_71) - 1) < 1e-12 and abs(r35["U_over_K"] / (U / K0) - 1) < 1e-9, (r35["U_over_D"], U / D_71, r35["U_over_K"], U / K0)
    Z0 = np.load(a25_out("fits", "split_field_surfaces.npz"))["SP_f35_25"].astype(float)
    run = s.Run("LS71", dom["shape"])
    run.rec.update({"K": K0, "K_over_K0": 1.0, "D": D_71, "U": U, "D_over_U_m": D_71 / U, "C_star": C, "start": {"n_mask": int(dom["net_C"].sum()), "mse_poly": r35["mse_poly"], "surface": "Addendum 25 SP_f35_25"}})
    wall: list[float] = []

    def solve(it: int, mask: np.ndarray, _Zprev: np.ndarray):
        t1 = time.time()
        red = reduce_mask(prof, mask, M)
        T = terms_of(red, prof.Z_obs_flat, keep)
        Zs, holes = partitioned_surface(prof, red, K0, D_71, dom["Z"])
        d = (Zs - dom["Z"])[dom["poly"] & dom["domain"]]
        wall.append(time.time() - t1)
        return {"mse_poly": float(mse_at(T, U, K0, D_71)), "mse_poly_from_surface": float(np.mean(d * d)), "surface_holes": holes, "wall_s": wall[-1]}, Zs.astype(np.float32).astype(float)

    t_loop = time.time()
    s.loop(run, dom, dom["net_C"], Z0, solve, C, t0)
    n = max(len(wall), 1)
    per = (time.time() - t_loop) / n
    print(f"LS71: {len(wall)} pass(es) this job, {per:.0f} s a pass with the head finding ({per / 3600:.4f} core-h on 1 CPU); status {run.rec['status']}"
          + (f". PILOT ESTIMATE for the whole loop: up to {ITER_MAX} passes x {per:.0f} s = {ITER_MAX * per / 3600:.2f} core-h." if pilot else ""), flush=True)


def run_nonlinear(pilot: bool) -> None:
    import a26_common
    import a32_loop as q
    from a28_common import ITER_MAX
    n_max = 1 if pilot else ITER_MAX
    start = a34_out("ladder", f"{d_tag(START_D)}_sc{sc_key(SC_71)}.npy")
    assert os.path.exists(start), start
    rp = a26_common.run_parameters

    def run_parameters(dom: dict[str, Any], key: str) -> dict[str, Any]:
        prm = rp(dom, key)
        assert key == "A1" and abs(prm["U"] - U) < 1e-18 and prm["K"] == prm["K0"]
        return prm | {"D": D_71}

    def a_min(dom: dict[str, Any]) -> tuple[float, float]:
        ks = float(rp(dom, "A1")["ks"])
        am = (ks / SC_71) ** (1.0 / M)
        assert abs(am - A_MIN_EXPECT) < A_MIN_TOL, am
        print(f"MINIMUM AREA: (k_s / S_c)^(1/m) = ({ks:.4f} / {SC_71:.2f})^(1/{M}) = {am:.1f} m2 (692.5 m2 at S_c 0.561321)", flush=True)
        return am, ks

    a26_common.run_parameters = run_parameters
    q.NSC_SC, q.RETRY_LADDER, q.RUN_NAME, q.out_path, q.a_min = SC_71, RETRY_71, "NL71", out_path, a_min
    q.a26_surface = lambda *_a: start
    reopen(out_path("NL71.json"), "passes", n_max, "max_passes")
    if pilot:
        print("ESTIMATE NL71 pilot: pass 0 and pass 1. Addendum 32 took 0.40 core-h for pass 0 and 1.35 core-h for pass 1 (a failed first solve and the four-solve retry): about 1.8 core-h expected on 1 CPU; "
              "worst case 6 solves to the cap of 60 iterations at 76 s = 7.6 h.", flush=True)
    sys.argv = ["a32_loop.py", "--max-passes", str(n_max)]
    q.main()
    rec = load_json(out_path("NL71.json"))
    ps = rec["passes"]
    cum = [float(p["core_h_used"]) for p in ps]
    each = [c - (cum[i - 1] if i else 0.0) for i, c in enumerate(cum)]
    print("NL71 core-hours of solves per pass: " + ", ".join(f"pass {p['pass']}: {e:.2f} ({len(p['solves'])} solve(s), {p['verdict']})" for p, e in zip(ps, each, strict=True)) + f"; status {rec['status']}", flush=True)
    if pilot and len(ps) == 2:
        per = each[1] + 120.0 / 3600.0
        print(f"PILOT ESTIMATE for the whole NL71 loop: pass 1 cost {each[1]:.2f} core-h; up to {ITER_MAX - 1} more passes at that cost plus 2 min of head finding each = {(ITER_MAX - 1) * per:.1f} core-h more "
              f"(the loop's own guard stops it before a solve once 40 core-h of solves are used).", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, choices=["LS71", "NL71"])
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    os.makedirs(os.path.join(run_dir(), "du71"), exist_ok=True)
    slurm_record(os.path.join(run_dir(), "du71"))
    print(f"a34c-10 {a.run}{' pilot' if a.pilot else ''}: U {U:.3g} m/yr, D {D_71:.6f} m2/yr (D/U {D_71 / U:.1f} m), K = K0" + (f", S_c {SC_71}" if a.run == "NL71" else ""), flush=True)
    (run_linear if a.run == "LS71" else run_nonlinear)(a.pilot)


if __name__ == "__main__":
    main()
