#!/usr/bin/env python3
"""Addendum 27, Part A checks A1 and A2 (directive section 2): the nonlinear split model of Addendum 26 on the Addendum 23 domain,
stepped by continuation.

  --stage kchain --sc 0.561321|0.723728 --direction down|up
        A1: K / K0 from 1.0 in steps of 0.05 (down to 0.70 or up to 1.40) at U = 65, D = 0.0025, each step from the previous
        Newton-converged surface.
  --stage scchain --run A1|A2|A3
        A2: S_c from 0.723728 down in equal log steps of at most 2 % through the Addendum 26 grid values, until the first
        Newton-converged evaluation with an interior clipped share >= 2 % (or S_c 0.40).
The halving rule (both stages): after a non-converged evaluation the step is halved and tried again from the same converged surface;
at most two halvings per ladder target, a third failure ends the chain. Both stages are resumable (one parquet row per evaluation,
keyed by the value and the value it started from; every Newton-converged surface kept as float32) and print an estimate first.
Outputs <A27 run>/nl/<chain>_rows.parquet, <A27 run>/surfaces/<chain>_<value>.npy.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a26_common import (  # noqa: E402
    CLIP,
    FORM,
    NEWTON_MAX_ITER_DOMAIN,
    domain_nonlinear_model,
    evaluate_nonlinear,
    keep_masks,
    load_domain,
    run_parameters,
    slurm_record,
    to_grid_filled,
)
from a27_common import (  # noqa: E402
    CLIP_RULES,
    K_DOWN_TO,
    K_STEP,
    K_UP_TO,
    MAX_HALVINGS,
    S_PER_NEWTON_ITER,
    SC_CHAIN_MIN,
    SC_CHAIN_START,
    SC_GRID,
    SC_STEP,
    a26_surface,
    out_path,
    stamp,
)


class Chain:
    """One continuation chain in a coordinate x (K / K0, or ln S_c): rows on disk, the path of the current converged surface."""

    def __init__(self, name: str, solve: Callable[[float, np.ndarray], tuple[dict[str, Any], np.ndarray]], load: Callable[[str], np.ndarray],
                 x0: float, z0_path: str, label: Callable[[float], float], stop: Callable[[dict[str, Any]], bool] | None = None):
        self.name, self.solve, self.load, self.label, self.stop = name, solve, load, label, stop
        self.path = out_path("nl", f"{name}_rows.parquet")
        self.rows: list[dict[str, Any]] = pd.read_parquet(self.path).to_dict("records") if os.path.exists(self.path) else []
        self.x, self.z_path = x0, z0_path
        self.t0 = time.time()

    def surface_path(self, x: float) -> str:
        return out_path("surfaces", f"{self.name}_{self.label(x):.6g}.npy")

    def evaluate(self, x: float, kind: str, target: bool) -> dict[str, Any]:
        for r in self.rows:
            if abs(r["x"] - x) < 1e-10 and abs(r["x_from"] - self.x) < 1e-10:
                return r
        row, Zf = self.solve(x, self.load(self.z_path))
        row.update({"chain": self.name, "x": float(x), "x_from": float(self.x), "value": self.label(x), "value_from": self.label(self.x), "kind": kind, "ladder_target": bool(target),
                    "time": stamp(), "job": os.environ.get("SLURM_JOB_ID")})
        if row["converged"]:
            np.save(self.surface_path(x), Zf.astype(np.float32))
        self.rows.append(row)
        pd.DataFrame(self.rows).to_parquet(self.path, index=False)
        print(f"{self.name} {row['value']:.6g} from {row['value_from']:.6g} ({kind}): {row['outcome']} (Newton {'converged' if row['converged'] else 'NOT converged'}, {row['stop_reason']}) in "
              f"{row['n_iter']} it, {row['wall_s']:.0f} s; interior clipped {row['frac_clipped_interior']:.4%}; mse_poly {row['mse_poly']:.2f} all {row['mse_all']:.2f}; "
              f"mass {row['flux_rel_error']:+.1e} [{time.time() - self.t0:.0f} s]", flush=True)
        return row

    def run(self, targets: list[float]) -> str:
        for t in targets:
            step, fails = t - self.x, 0
            while True:
                at_target = abs(t - self.x) <= abs(step) * (1 + 1e-9)
                nxt = t if at_target else self.x + step
                row = self.evaluate(nxt, "step" if fails == 0 else f"halved_{fails}", at_target)
                if row["converged"]:
                    self.x, self.z_path = nxt, self.surface_path(nxt)
                    if self.stop is not None and self.stop(row):
                        return f"stop condition met at {self.label(nxt):.6g}"
                    if at_target:
                        break
                else:
                    fails += 1
                    if fails > MAX_HALVINGS:
                        return f"target {self.label(t):.6g} not reached after {MAX_HALVINGS} halvings; the chain ends at {self.label(self.x):.6g}"
                    step /= 2.0
        return "every ladder target reached"


def make_solver(dom: dict[str, Any], run: str):
    """solve(K / K0, S_c, z_init_flat) with one model per K (the model caches the channel solution for its K)."""
    prm = run_parameters(dom, run)
    cache: dict[float, Any] = {}

    lin: dict[float, np.ndarray] = {}

    def model(k: float):
        if k not in cache:
            cache.clear()
            cache[k] = domain_nonlinear_model(dom, prm["U"], prm["K0"] * k)
        return cache[k]

    def linear_flat(k: float) -> np.ndarray:
        """The linear split surface at this K (flat): its difference between two K values is the harmonic extension of the change of
        the channel elevations over the hillslopes (the source term U / D cancels)."""
        if k not in lin:
            f = model(k)
            f(0.0, prm["D"], 1.0e12, solver="newton", form=FORM, z_init=None, channel_mask=dom["net_C"], clip=CLIP, newton_max_iter=NEWTON_MAX_ITER_DOMAIN)
            lin[k] = np.array(f.last_z_flat, dtype=float)
        return lin[k]

    def solve(k: float, S_c: float, z0: np.ndarray, k_from: float | None = None) -> tuple[dict[str, Any], np.ndarray]:
        if k_from is not None and k_from != k:
            base = linear_flat(k_from)
            z0 = z0 + (linear_flat(k) - base)              # the previous surface carried to the new channel elevations
        f = model(k)
        row, Z = evaluate_nonlinear(f, dom, prm["D"], S_c, dom["net_C"], keep_masks(f.grid_data, dom), z0, prm["U"])
        Zf, holes = to_grid_filled(dom, Z)
        row.update({"run": run, "K": prm["K0"] * k, "K_over_K0": float(k), "surface_holes": holes})
        return row, Zf

    f0 = domain_nonlinear_model(dom, prm["U"], prm["K0"])
    gd = f0.grid_data
    cache[1.0] = f0

    def load(path: str) -> np.ndarray:
        return np.load(path).astype(float)[gd["rev_j"], gd["rev_i"]]

    return solve, load


def stage_kchain(dom: dict[str, Any], S_c: float, direction: str, carried: bool = False) -> None:
    S_c = float(SC_GRID[int(np.argmin(np.abs(SC_GRID - S_c)))])
    sign = -1.0 if direction == "down" else 1.0
    n_t = int(round(((1.0 - K_DOWN_TO) if direction == "down" else (K_UP_TO - 1.0)) / K_STEP))
    targets = [round(1.0 + sign * K_STEP * (i + 1), 10) for i in range(n_t)]
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    est_h = n_t * 10 * S_PER_NEWTON_ITER / 3600.0
    print(f"ESTIMATE kchain S_c {S_c:.6g} {direction}: {n_t} ladder targets x ~10 Newton iterations x {S_PER_NEWTON_ITER:.0f} s = {est_h:.2f} h wall, {est_h * cpus:.1f} core-h at {cpus} CPUs "
          f"(a non-converged evaluation costs up to 25 iterations and adds a halved step)", flush=True)
    solve, load = make_solver(dom, "A1")
    holder: list[Chain] = []
    if carried:
        # added after the directive's chain failed at its first step (see the report): the start is the previous converged surface
        # plus the change of the linear split surface between the two K values, so the hillslopes start on the new channel elevations
        ch = Chain(f"A1Kc_sc{S_c:.6g}_{direction}", lambda k, z0: solve(round(k, 10), S_c, z0, k_from=round(holder[0].x, 10)), load, 1.0, a26_surface("A1", S_c), lambda x: round(x, 10))
    else:
        ch = Chain(f"A1K_sc{S_c:.6g}_{direction}", lambda k, z0: solve(round(k, 10), S_c, z0), load, 1.0, a26_surface("A1", S_c), lambda x: round(x, 10))
    holder.append(ch)
    print(f"{'A1Kc (carried start)' if carried else 'A1K'} S_c {S_c:.6g} {direction}: {ch.run(targets)}", flush=True)


def sc_targets() -> list[float]:
    """S_c from the start downward: equal log steps of at most SC_STEP between consecutive Addendum 26 grid values (so each grid value
    is evaluated exactly), down to SC_CHAIN_MIN."""
    anchors = [float(v) for v in sorted(SC_GRID, reverse=True) if SC_CHAIN_MIN * (1 - 1e-9) <= v <= SC_CHAIN_START * (1 + 1e-9)]
    out: list[float] = []
    for hi, lo in zip(anchors[:-1], anchors[1:], strict=True):
        n = math.ceil(math.log(hi / lo) / -math.log(1.0 - SC_STEP) - 1e-9)
        out += [float(hi * (lo / hi) ** (i / n)) for i in range(1, n + 1)]
    return out


def stage_scchain(dom: dict[str, Any], run: str) -> None:
    targets = sc_targets()
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    n_exp = sum(1 for s in targets if s >= 0.45)
    est_h = n_exp * 7 * S_PER_NEWTON_ITER / 3600.0
    print(f"ESTIMATE scchain {run}: ~{n_exp} steps (to S_c ~0.45, where the interior clipped share is expected to pass 2 %) x ~7 Newton iterations x {S_PER_NEWTON_ITER:.0f} s = "
          f"{est_h:.2f} h wall, {est_h * cpus:.1f} core-h at {cpus} CPUs", flush=True)
    solve, load = make_solver(dom, run)
    ch = Chain(f"{run}S", lambda x, z0: solve(1.0, float(math.exp(x)), z0), load, math.log(SC_CHAIN_START), a26_surface(run, SC_CHAIN_START), lambda x: float(math.exp(x)),
               stop=lambda row: row["frac_clipped_interior"] >= max(CLIP_RULES))
    print(f"{run} S_c chain: {ch.run([math.log(s) for s in targets])}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["kchain", "scchain"])
    p.add_argument("--sc", type=float, default=0.561321)
    p.add_argument("--direction", default="down", choices=["down", "up"])
    p.add_argument("--run", default="A1", choices=["A1", "A2", "A3"])
    p.add_argument("--carried", action="store_true", help="K chain: carry the start surface to the new channel elevations (added variant)")
    a = p.parse_args()
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("nl", "x")))
    dom = load_domain()
    print(f"domain {dom['shape']}: {dom['domain'].sum():,} cells, {dom['outlets'].sum()} outlets, 876 m2 network {dom['net_C'].sum():,} cells [{time.time() - t0:.0f} s]", flush=True)
    if a.stage == "kchain":
        stage_kchain(dom, a.sc, a.direction, a.carried)
    else:
        stage_scchain(dom, a.run)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
