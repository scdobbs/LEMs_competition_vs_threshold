#!/usr/bin/env python3
"""Addendum 34, Part A (directive section 1): the nonlinear split model on the lidar's network with D free. One job per D:

  --D <value>        the S_c ladder 1.00 ... 0.45 stepping down at this D (U = 65 m/Myr, K = K0, flux form, tangent clip, the
                     Addendum 23 domain options), each solve from the last converged solve at this D (the first from the Addendum
                     26 A1 surface), Newton cap an argument (default 60). At D = 0.0025 the check solve at S_c 0.561321 is made
                     after the 0.58 step.
  --index <i>        the same, D = D_LADDER[i] (for a job array)
Resumable: one row per solve (<run>/ladder/<D tag>_rows.parquet), the surface of every Newton-converged solve
(<D tag>_sc<S_c>.npy, float32) and the cells at the limit of every solve (<D tag>_clip.npz, packed bits). Prints an estimate
first; stops before a solve when the summed core-hours of Part A (every D, and the K check) pass the guard. 1 CPU.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a23_common import slurm_record  # noqa: E402
from a24_common import load_box  # noqa: E402
from a26_common import domain_nonlinear_model, keep_masks, run_parameters, to_grid_filled  # noqa: E402
from a27_common import a26_surface  # noqa: E402
from a28_common import NSC_SC  # noqa: E402
from a29_pilot import evaluate  # noqa: E402
from a29c_steep_channel import floor_mask  # noqa: E402
from a34_common import (  # noqa: E402
    CHECK_AFTER_SC,
    CHECK_SC,
    D_FIELD,
    D_LADDER,
    GUARD_CORE_H,
    N0_EXPECT,
    NEWTON_CAP,
    S_PER_NEWTON_ITER,
    SC_LADDER,
    d_tag,
    out_path,
    sc_key,
    stamp,
)


def part_a_core_h() -> float:
    tot = 0.0
    for p in glob.glob(out_path("ladder", "*_rows.parquet")) + glob.glob(out_path("kcheck", "*_rows.parquet")):
        try:
            tot += float(pd.read_parquet(p, columns=["wall_s"]).wall_s.sum())
        except Exception:  # noqa: BLE001  (another job is writing the file)
            pass
    return tot / 3600.0


def limit_shares(g_clip: np.ndarray, g_int: np.ndarray, poly: np.ndarray, floor: np.ndarray) -> dict[str, Any]:
    """Shares of interior hillslope cells at the limit: this addendum's rule (study area, valley floor excluded), the study area with
    the floor, the floor alone, and Addendum 26's rule (every interior hillslope cell of the domain)."""
    it = g_int & poly
    h, fl = it & ~floor, it & floor
    c = g_clip & g_int
    return {"n_int_hill_sa": int(h.sum()), "n_lim_hill_sa": int((c & h).sum()), "share_hill_sa": float((c & h).sum() / max(int(h.sum()), 1)),
            "n_int_floor_sa": int(fl.sum()), "n_lim_floor_sa": int((c & fl).sum()), "share_floor_sa": float((c & fl).sum() / max(int(fl.sum()), 1)),
            "share_all_sa": float((c & it).sum() / max(int(it.sum()), 1)),
            "n_int_domain": int(g_int.sum()), "n_lim_domain": int(c.sum()), "share_a26_rule": float(c.sum() / max(int(g_int.sum()), 1))}


def main() -> None:
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--D", type=float)
    g.add_argument("--index", type=int)
    p.add_argument("--newton-max-iter", type=int, default=NEWTON_CAP)
    a = p.parse_args()
    D = float(D_LADDER[a.index]) if a.index is not None else float(a.D)
    assert any(abs(D - d) < 1e-12 for d in D_LADDER), D
    cap = a.newton_max_iter
    tag = d_tag(D)
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("ladder", "x")))
    is_check_D = abs(D - D_FIELD) < 1e-12
    n_solves = len(SC_LADDER) + int(is_check_D)
    exp = n_solves * 1100.0 / 3600.0
    worst = n_solves * cap * S_PER_NEWTON_ITER / 3600.0
    print(f"ESTIMATE {tag}: {n_solves} solves, Newton cap {cap}, ~{S_PER_NEWTON_ITER:.0f} s per Newton iteration on 1 CPU. The Addendum 29 pilot on this network averaged 1,100 s per solve (10 solves, 3.0 h); "
          f"at that rate: {exp:.1f} h wall = core-h for this D, {exp * len(D_LADDER):.0f} core-h for the 11 values of D (the directive expected 15 to 30). Worst case, every "
          f"solve to the cap, {worst:.1f} h. Guard: {GUARD_CORE_H:.0f} core-h over Part A (every D); resumable.", flush=True)

    dom = load_box()
    prm = run_parameters(dom, "A1")
    assert abs(prm["U"] - 65e-6) < 1e-12 and abs(prm["D"] - D_FIELD) < 1e-12, prm
    mask = dom["net_C"].copy()
    assert int(mask.sum()) == N0_EXPECT, int(mask.sum())
    floor = floor_mask(dom, mask)
    poly = dom["poly"] & dom["domain"]
    f = domain_nonlinear_model(dom, prm["U"], prm["K0"])
    gd = f.grid_data
    keep = keep_masks(gd, dom)
    print(f"domain {dom['shape']}: {int(dom['domain'].sum()):,} cells, network {int(mask.sum()):,}, valley floor {int(floor.sum()):,}; U {prm['U']:.3g}, D {D:.4g}, K0 {prm['K0']:.4g} [{time.time() - t0:.0f} s]", flush=True)

    def flat(Zg: np.ndarray) -> np.ndarray:
        return np.asarray(Zg, dtype=float)[gd["rev_j"], gd["rev_i"]]

    rows_path = out_path("ladder", f"{tag}_rows.parquet")
    clip_path = out_path("ladder", f"{tag}_clip.npz")
    rows: list[dict[str, Any]] = pd.read_parquet(rows_path).to_dict("records") if os.path.exists(rows_path) else []
    clips: dict[str, np.ndarray] = dict(np.load(clip_path)) if os.path.exists(clip_path) else {}
    z_from, from_label = flat(np.load(a26_surface("A1", NSC_SC)).astype(float)), "the Addendum 26 A1 surface"

    def solve(S_c: float, kind: str, order: int) -> dict[str, Any] | None:
        key = sc_key(S_c)
        done = [r for r in rows if r["key"] == key and r["kind"] == kind]
        if done:
            return done[0]
        used = part_a_core_h()
        if used > GUARD_CORE_H:
            print(f"GUARD: {used:.1f} core-h used by Part A; stopping before S_c {key}", flush=True)
            return None
        r0, Z, g_clip, g_int = evaluate(f, dom, D, S_c, mask, keep, z_from, prm["U"], cap)
        nw = f.last_newton or {}
        its = [h for h in nw.get("iterations", []) if "update_max_abs" in h]
        Zg, holes = to_grid_filled(dom, Z)
        row = r0 | limit_shares(g_clip, g_int, poly, floor) | {"tag": tag, "key": key, "kind": kind, "order": order, "start": from_label, "surface_holes": holes,
                                                                "last_update_max_abs_m": its[-1]["update_max_abs"] if its else None, "time": stamp(), "job": os.environ.get("SLURM_JOB_ID")}
        if row["converged"]:
            np.save(out_path("ladder", f"{tag}_sc{key}.npy"), Zg.astype(np.float32))
        clips[f"clip_{key}"] = np.packbits(g_clip)
        clips["interior"] = np.packbits(g_int)
        np.savez_compressed(clip_path, **clips)
        rows.append(row)
        pd.DataFrame(rows).to_parquet(rows_path, index=False)
        print(f"{tag} S_c {key} ({kind}, from {from_label}): Newton {'converged' if row['converged'] else 'NOT converged'} ({row['stop_reason']}) in {row['n_iter']} it, {row['wall_s']:.0f} s; at the limit: "
              f"hillslope in the study area {row['share_hill_sa']:.4%}, Addendum 26's rule {row['share_a26_rule']:.4%}; misfit {row['mse_poly']:.2f}; mass {row['flux_rel_error']:+.1e}; Part A {part_a_core_h():.1f} core-h "
              f"[{time.time() - t0:.0f} s]", flush=True)
        return row

    stopped = False
    for i, S_c in enumerate(SC_LADDER):
        row = solve(S_c, "ladder", i)
        if row is None:
            stopped = True
            break
        if row["converged"]:
            z_from, from_label = flat(np.load(out_path("ladder", f"{tag}_sc{sc_key(S_c)}.npy")).astype(float)), f"S_c {sc_key(S_c)}"
        if is_check_D and abs(S_c - CHECK_AFTER_SC) < 1e-12:
            c = solve(CHECK_SC, "check", i)
            if c is None:
                stopped = True
                break
            print(f"CHECK at D {D_FIELD}: S_c {CHECK_SC:.6f} -> Addendum 26's rule {c['share_a26_rule']:.4%} (expected 0.89 %), misfit {c['mse_poly']:.2f} (expected 550.6), converged {c['converged']}", flush=True)
    lad = [r for r in rows if r["kind"] == "ladder"]
    ok = [r for r in lad if r["converged"] and r["share_hill_sa"] <= 0.01]
    low = min((r["S_c"] for r in ok), default=None)
    print(f"{tag}: {'STOPPED BY THE GUARD; ' if stopped else ''}{sum(r['converged'] for r in lad)} of {len(lad)} ladder solves converged; S_c,1% {low}; {sum(r['wall_s'] for r in rows) / 3600:.2f} core-h at this D "
          f"[{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
