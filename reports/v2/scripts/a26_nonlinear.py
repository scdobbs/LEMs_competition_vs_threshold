#!/usr/bin/env python3
"""Addendum 26, Part A (section 2.3): the split model (M&D area x slope^2 rule, 876 m2 network) with flux-form nonlinear hillslopes on
the Addendum 23 domain, D at the field value, K = K0 (A1-A3, A5) or fitted (A4), S_c swept and refined. Newton with the tangent clip
(N15), continuation from the previous converged S_c, every evaluation checkpointed.

  --run A1|A2|A3 --stage pilot [--n-pilot 5]   the first evaluations of the S_c list (the linear check first), the time per evaluation
                                                and the core-hour estimate for the whole of Part A (printed and written)
  --run A1|A2|A3 --stage grid                   the rest of the S_c list (resumable: done values are skipped, z_init from the nearest
                                                converged larger S_c); the stop rule; the steady floor (two no-steady outcomes in a row
                                                end the descent)
  --run A1|A2|A3 --stage refine                 parabolic refinement in log S_c around the grid minimum (REFINE_MAX evaluations)
  --run A4 --stage a4                           K / K0 on A4_K_GRID at the A1 best S_c and its grid neighbours, refined
  --run A1 --stage a5                           A5: the A1 evaluation at the E*-R* S_c alone (the descent's steady floor skips it), started
                                                from the nearest converged surface
  --stage collect                               nl/summary.json: best points, the linear check against Addendum 25, A5 = A1 at the
                                                E*-R* S_c, the stop-rule record
Outputs <run>/nl/<run>_rows.parquet (one row per evaluation), <run>/surfaces/<run>_sc<S_c>[_k<K/K0>].npy (float32 grids),
<run>/nl/pilot_<run>.json, <run>/nl/summary.json.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a26_common import (  # noqa: E402
    A4_K_GRID,
    PART_A_BUDGET_CORE_H,
    REFINE_MAX,
    RUNS,
    SC_GRID,
    SC_LADDER,
    SC_LINEAR,
    SC_RUNS,
    STOP_NOT_CONVERGED_FRAC,
    domain_nonlinear_model,
    dump,
    evaluate_nonlinear,
    json_ready,
    keep_masks,
    load_domain,
    load_json,
    out_path,
    parabola_min_log,
    references,
    run_parameters,
    slurm_record,
    surface_path,
    to_grid_filled,
)

NO_STEADY_FLOOR_RUN = 2             # consecutive no_steady_solution outcomes that end the descent in S_c


def rows_path(run: str) -> str:
    return out_path("nl", f"{run}_rows.parquet")


def load_rows(run: str) -> pd.DataFrame:
    p = rows_path(run)
    return pd.read_parquet(p) if os.path.exists(p) else pd.DataFrame()


def erstar_sc() -> float | None:
    p = out_path("erstar", "erstar.json")
    if not os.path.exists(p):
        return None
    return float(load_json(p)["primary"]["S_c_fit"]["S_c"])


def sc_list(include_erstar: bool = True) -> list[float]:
    """The linear check, the continuation ladder (16 -> 3.0), then the grid (2.0 -> 0.4) with the E*-R* value, descending."""
    vals = list(SC_GRID)
    e = erstar_sc() if include_erstar else None
    if e is not None and not any(abs(np.log(e / v)) < 1e-6 for v in vals):
        vals.append(e)
    return [SC_LINEAR] + sorted(SC_LADDER, reverse=True) + sorted(vals, reverse=True)


def is_grid(S_c: float) -> bool:
    return S_c <= SC_GRID.max() * (1 + 1e-9)


class Runner:
    def __init__(self, run: str, dom: dict[str, Any], K_over_K0: float | None = None):
        self.run, self.dom = run, dom
        self.prm = run_parameters(dom, run)
        self.K_over_K0 = K_over_K0
        self.K = self.prm["K0"] * (1.0 if K_over_K0 is None else K_over_K0)
        self.f = domain_nonlinear_model(dom, self.prm["U"], self.K)
        self.keep = keep_masks(self.f.grid_data, dom)
        self.net = dom["net_C"]
        self.rows: list[dict[str, Any]] = load_rows(run).to_dict("records") if os.path.exists(rows_path(run)) else []
        self.t0 = time.time()

    # ------------------------------------------------------------------ bookkeeping
    def _mine(self, rows: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        rows = self.rows if rows is None else rows
        k = 1.0 if self.K_over_K0 is None else self.K_over_K0
        return [r for r in rows if abs(float(r.get("K_over_K0", 1.0)) - k) < 1e-9]

    def done(self, S_c: float) -> dict[str, Any] | None:
        for r in self._mine():
            if abs(np.log(r["S_c"] / S_c)) < 1e-9:
                return r
        return None

    def save(self) -> None:
        pd.DataFrame(self.rows).to_parquet(rows_path(self.run), index=False)

    def z_init_for(self, S_c: float) -> tuple[np.ndarray | None, float | None]:
        """The converged surface at the nearest S_c (in log) among this K's rows, preferring larger S_c (the descent's direction)."""
        conv = [r for r in self._mine() if r["outcome"] == "converged" and abs(np.log(r["S_c"] / S_c)) > 1e-9]
        if not conv:
            return None, None
        conv.sort(key=lambda r: (0 if r["S_c"] > S_c else 1, abs(np.log(r["S_c"] / S_c))))
        r = conv[0]
        p = surface_path(self.run, r["S_c"], self.K_over_K0)
        if not os.path.exists(p):
            return None, None
        Z = np.load(p).astype(float)
        gd = self.f.grid_data
        return Z[gd["rev_j"], gd["rev_i"]], float(r["S_c"])

    # ------------------------------------------------------------------ one evaluation
    def evaluate(self, S_c: float, kind: str, use_init: bool = True) -> dict[str, Any]:
        z0, from_sc = self.z_init_for(S_c) if use_init else (None, None)
        row, Z = evaluate_nonlinear(self.f, self.dom, self.prm["D"], S_c, self.net, self.keep, z0, self.prm["U"])
        row.update({"run": self.run, "kind": kind, "K": self.K, "K_over_K0": 1.0 if self.K_over_K0 is None else self.K_over_K0, "init_from_S_c": from_sc,
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "job": os.environ.get("SLURM_JOB_ID")})
        Zf, holes = to_grid_filled(self.dom, Z)
        row["surface_holes"] = holes
        np.save(surface_path(self.run, S_c, self.K_over_K0), Zf.astype(np.float32))
        self.rows.append(row)
        self.save()
        print(f"{self.run} S_c {S_c:.5g}{'' if self.K_over_K0 is None else f' K/K0 {self.K_over_K0:.3g}'} ({kind}): {row['outcome']} (a9 {row['outcome_a9']}) in {row['n_iter']} it ({row['stop_reason']}, "
              f"{row['t_per_iter_s']:.0f} s/it, init {'linear' if from_sc is None else f'S_c {from_sc:.4g}'}); clipped all {row['frac_clipped_all']:.4f} / interior {row['frac_clipped_interior']:.4f}; "
              f"max ratio {row['max_slope_ratio']:.3f}; mse_poly {row['mse_poly']:.1f} all {row['mse_all']:.1f}; mass {row['flux_rel_error']:+.1e}; {row['wall_s']:.0f} s "
              f"(jacobian {row['t_jacobian_mean_s'] or 0:.0f} + solve {row['t_solve_mean_s'] or 0:.0f} + line search {row['t_line_search_mean_s'] or 0:.0f} s per iteration; steps {row['line_search_steps']}) [{time.time() - self.t0:.0f} s]", flush=True)
        return row

    def stop_rule(self) -> dict[str, Any] | None:
        mine = self._mine()
        n = len(mine)
        nc = sum(r["outcome"] == "not_converged" for r in mine)
        if n and nc / n > STOP_NOT_CONVERGED_FRAC:
            return {"n": n, "not_converged": nc, "frac": nc / n}
        return None

    # ------------------------------------------------------------------ stages
    def descend(self, targets: list[float], n_max: int | None = None) -> dict[str, Any]:
        info: dict[str, Any] = {"n_evaluated": 0, "stopped": None, "floor": None}
        floor_run = 0
        for S_c in targets:
            if n_max is not None and info["n_evaluated"] >= n_max:
                break
            if self.done(S_c) is not None:
                continue
            r = self.evaluate(S_c, "linear_check" if S_c >= SC_LINEAR else ("ladder" if not is_grid(S_c) else "grid"))
            info["n_evaluated"] += 1
            st = self.stop_rule()
            if st:
                info["stopped"] = st | {"after_S_c": S_c}
                print(f"{self.run}: STOP RULE ({st['not_converged']} of {st['n']} evaluations not converged)", flush=True)
                break
            floor_run = floor_run + 1 if r["outcome"] == "no_steady_solution" else 0
            if floor_run >= NO_STEADY_FLOOR_RUN:
                lower = [v for v in targets if v < S_c and self.done(v) is None]
                info["floor"] = {"S_c": S_c, "skipped_below": lower}
                print(f"{self.run}: {NO_STEADY_FLOOR_RUN} no-steady outcomes in a row at S_c {S_c:.4g}; {len(lower)} lower values skipped", flush=True)
                break
        return info

    def refine(self) -> dict[str, Any]:
        info: dict[str, Any] = {"n_evaluated": 0, "steps": []}
        for _ in range(REFINE_MAX):
            conv = sorted([r for r in self._mine() if r["outcome"] == "converged" and is_grid(r["S_c"])], key=lambda r: r["S_c"])
            if len(conv) < 3:
                info["note"] = "fewer than three converged points"
                break
            sc = np.array([r["S_c"] for r in conv])
            ms = np.array([r["mse_poly"] for r in conv])
            j = int(np.argmin(ms))
            if j == 0 or j == sc.size - 1:
                info["note"] = f"minimum at the edge of the converged range (S_c {sc[j]:.4g})"
                break
            lx = np.log(sc[j - 1: j + 2])
            x_star = parabola_min_log(lx, ms[j - 1: j + 2])
            S_new = float(np.exp(x_star))
            if any(abs(np.log(S_new / v)) < 0.005 for v in sc):
                info["note"] = f"parabola vertex within 0.5 % of an evaluated S_c ({S_new:.5g})"
                break
            r = self.evaluate(S_new, "refine")
            info["n_evaluated"] += 1
            info["steps"].append({"S_c": S_new, "mse_poly": r["mse_poly"], "outcome": r["outcome"], "bracket": sc[j - 1: j + 2].tolist()})
            if r["outcome"] != "converged":
                info["note"] = f"refinement point {S_new:.5g} {r['outcome']}"
                break
        return info


def best_of(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    conv = [r for r in rows if r["outcome"] == "converged" and is_grid(r["S_c"])]
    return min(conv, key=lambda r: r["mse_poly"]) if conv else None


def stage_pilot(run: str, n_pilot: int, dom: dict[str, Any]) -> None:
    R = Runner(run, dom)
    targets = sc_list()
    info = R.descend(targets, n_max=n_pilot)
    rows = R._mine()
    nl = [r for r in rows if r["S_c"] < SC_LINEAR]
    walls = np.array([r["wall_s"] for r in nl])
    its = np.array([r["n_iter"] for r in nl])
    first = nl[0] if nl else None
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    ladder = [r for r in nl if r["kind"] == "ladder"]
    cont = [r for r in nl if r["kind"] != "ladder" and r.get("init_from_S_c") is not None]
    w_cont = float(np.mean([r["wall_s"] for r in cont])) if cont else float(np.mean([r["wall_s"] for r in ladder[1:]])) if len(ladder) > 1 else float(walls.mean())
    w_first = float(sum(r["wall_s"] for r in ladder)) if ladder else (float(first["wall_s"]) if first else w_cont)   # the ladder as a whole is the cost of reaching the grid
    n_grid = len([v for v in targets if is_grid(v)])
    per_run = w_first + n_grid * w_cont + REFINE_MAX * w_cont
    n_a4 = int(A4_K_GRID.size * 4 + 2)
    est = {"run": run, "n_pilot": int(len(rows)), "n_nonlinear": int(len(nl)), "n_ladder": int(len(ladder)), "cpus": cpus, "wall_first_from_linear_s": w_first, "wall_continuation_mean_s": w_cont,
           "iter_mean": float(its.mean()) if its.size else None, "s_per_iter": float(walls.sum() / max(its.sum(), 1)), "n_grid_per_run": n_grid, "refine_max": REFINE_MAX,
           "wall_per_run_h": per_run / 3600.0, "core_h_per_run": cpus * per_run / 3600.0,
           "core_h_A1_A2_A3": 3 * cpus * per_run / 3600.0, "n_a4": n_a4, "core_h_A4": cpus * n_a4 * w_cont / 3600.0,
           "rows": rows, "descend": info}
    est["core_h_part_A"] = est["core_h_A1_A2_A3"] + est["core_h_A4"] + cpus * walls.sum() / 3600.0
    est["core_h_without_A2_A4"] = 2 * cpus * per_run / 3600.0 + cpus * walls.sum() / 3600.0
    est["budget"] = PART_A_BUDGET_CORE_H
    est["within_budget"] = bool(est["core_h_part_A"] <= PART_A_BUDGET_CORE_H)
    est["within_budget_without_A2_A4"] = bool(est["core_h_without_A2_A4"] <= PART_A_BUDGET_CORE_H)
    dump(json_ready(est), out_path("nl", f"pilot_{run}.json"))
    print(f"PILOT {run}: {len(nl)} nonlinear evaluations ({len(ladder)} ladder); ladder to the grid {w_first:.0f} s, continuation mean {w_cont:.0f} s ({est['s_per_iter']:.0f} s per Newton iteration, "
          f"{est['iter_mean']:.1f} iterations mean); per run {per_run / 3600:.2f} h wall at {cpus} CPUs -> A1-A3 {est['core_h_A1_A2_A3']:.1f} core-h, A4 ({n_a4} evaluations) "
          f"{est['core_h_A4']:.1f} core-h; Part A {est['core_h_part_A']:.1f} core-h against {PART_A_BUDGET_CORE_H:g} (without A2 and A4: {est['core_h_without_A2_A4']:.1f})", flush=True)


def stage_grid(run: str, dom: dict[str, Any]) -> None:
    R = Runner(run, dom)
    info = R.descend(sc_list())
    dump(json_ready(info | {"stage": "grid", "run": run}), out_path("nl", f"grid_{run}.json"))
    b = best_of(R._mine())
    print(f"{run} grid done: {info['n_evaluated']} new evaluations; best {None if b is None else (round(b['S_c'], 4), round(b['mse_poly'], 1))}; stopped {info['stopped']}; floor {info['floor']}", flush=True)


def stage_refine(run: str, dom: dict[str, Any]) -> None:
    R = Runner(run, dom)
    info = R.refine()
    dump(json_ready(info | {"stage": "refine", "run": run}), out_path("nl", f"refine_{run}.json"))
    b = best_of(R._mine())
    print(f"{run} refine done: {info}; best {None if b is None else (round(b['S_c'], 5), round(b['mse_poly'], 2))}", flush=True)


def stage_a4(dom: dict[str, Any]) -> None:
    """K / K0 on the small grid, S_c at the A1 best and its two grid neighbours, then parabolic refinement in S_c per K and in K."""
    a1 = load_rows("A1")
    conv = a1[(a1.outcome == "converged") & (a1.S_c < SC_LINEAR)].sort_values("S_c")
    if conv.empty:
        raise SystemExit("A4 needs converged A1 rows")
    j = int(np.argmin(conv.mse_poly.to_numpy()))
    sc_best = float(conv.S_c.iloc[j])
    grid = np.array(sorted(set(np.round(SC_GRID, 10))))
    k = int(np.argmin(np.abs(np.log(grid / sc_best))))
    sc_targets = sorted({float(grid[max(k - 1, 0)]), sc_best, float(grid[min(k + 1, grid.size - 1)])}, reverse=True)
    info: dict[str, Any] = {"A1_best_S_c": sc_best, "S_c_targets": sc_targets, "K_grid": A4_K_GRID.tolist(), "per_K": {}}
    for kk in A4_K_GRID:
        R = Runner("A4", dom, K_over_K0=float(kk))
        # continuation from the A1 surfaces at the same S_c (same D, K0 channels) where this K has nothing yet
        for S_c in sc_targets:
            if R.done(S_c) is not None:
                continue
            z0 = None
            p = surface_path("A1", S_c)
            if os.path.exists(p):
                Z = np.load(p).astype(float)
                gd = R.f.grid_data
                z0 = Z[gd["rev_j"], gd["rev_i"]]
            row, Zg = evaluate_nonlinear(R.f, dom, R.prm["D"], S_c, R.net, R.keep, z0, R.prm["U"])
            row.update({"run": "A4", "kind": "a4_grid", "K": R.K, "K_over_K0": float(kk), "init_from_S_c": S_c if z0 is not None else None,
                        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "job": os.environ.get("SLURM_JOB_ID"), "init_note": "A1 surface at this S_c"})
            Zf, holes = to_grid_filled(dom, Zg)
            row["surface_holes"] = holes
            np.save(surface_path("A4", S_c, float(kk)), Zf.astype(np.float32))
            R.rows.append(row)
            R.save()
            print(f"A4 K/K0 {kk:.3g} S_c {S_c:.5g}: {row['outcome']} in {row['n_iter']} it; mse_poly {row['mse_poly']:.1f}; {row['wall_s']:.0f} s", flush=True)
        ref = R.refine()
        info["per_K"][f"{kk:.3g}"] = {"refine": ref, "best": best_of(R._mine())}
    # the parabola in log K through the three best K at their own best S_c
    allrows = load_rows("A4").to_dict("records")
    bestk = {}
    for kk in A4_K_GRID:
        b = best_of([r for r in allrows if abs(float(r["K_over_K0"]) - kk) < 1e-9])
        if b:
            bestk[float(kk)] = b
    ks = np.array(sorted(bestk))
    ms = np.array([bestk[k_]["mse_poly"] for k_ in ks])
    j = int(np.argmin(ms))
    info["K_vertex"] = None
    if 0 < j < ks.size - 1:
        k_star = float(np.exp(parabola_min_log(np.log(ks[j - 1: j + 2]), ms[j - 1: j + 2])))
        if all(abs(np.log(k_star / k_)) > 0.01 for k_ in ks):
            R = Runner("A4", dom, K_over_K0=k_star)
            S_c = bestk[ks[j]]["S_c"]
            p = surface_path("A4", S_c, float(ks[j]))
            gd = R.f.grid_data
            z0 = np.load(p).astype(float)[gd["rev_j"], gd["rev_i"]] if os.path.exists(p) else None
            row, Zg = evaluate_nonlinear(R.f, dom, R.prm["D"], S_c, R.net, R.keep, z0, R.prm["U"])
            row.update({"run": "A4", "kind": "a4_K_vertex", "K": R.K, "K_over_K0": k_star, "init_from_S_c": S_c, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "job": os.environ.get("SLURM_JOB_ID")})
            Zf, holes = to_grid_filled(dom, Zg)
            row["surface_holes"] = holes
            np.save(surface_path("A4", S_c, k_star), Zf.astype(np.float32))
            R.rows.append(row)
            R.save()
            ref = R.refine()
            info["K_vertex"] = {"K_over_K0": k_star, "S_c_start": S_c, "row": row, "refine": ref, "best": best_of(R._mine())}
    else:
        info["K_vertex"] = {"note": f"best K at the edge of the K grid ({ks[j]:.3g})"}
    dump(json_ready(info), out_path("nl", "a4.json"))
    b = best_of(load_rows("A4").to_dict("records"))
    print(f"A4 done: best {None if b is None else (round(b['K_over_K0'], 4), round(b['S_c'], 5), round(b['mse_poly'], 2))}", flush=True)


def stage_a5(dom: dict[str, Any]) -> None:
    e = erstar_sc()
    if e is None:
        raise SystemExit("A5 needs erstar/erstar.json")
    R = Runner("A1", dom)
    if R.done(e) is None:
        R.evaluate(e, "a5")
    r = R.done(e)
    print(f"A5 (A1 at the E*-R* S_c {e:.4f}): {r['outcome']} ({r['stop_reason']}); mse_poly {r['mse_poly']:.1f}; interior clipped {r['frac_clipped_interior']:.4f}", flush=True)


def stage_collect(dom: dict[str, Any]) -> None:
    ref = references()
    prm = {k: run_parameters(dom, k) for k in RUNS}
    out: dict[str, Any] = {"runs": {}, "references": {"best_split": ref["best_split"], "best_AD": ref["best_AD"]}, "parameters": prm, "S_c_grid": SC_GRID.tolist(),
                           "S_c_erstar": erstar_sc()}
    for run in SC_RUNS + ["A4"]:
        df = load_rows(run)
        if df.empty:
            out["runs"][run] = {"status": "no rows"}
            continue
        rows = df.to_dict("records")
        rec: dict[str, Any] = {"n_evaluations": int(len(rows)), "counts": {k: int((df.outcome == k).sum()) for k in ("converged", "no_steady_solution", "not_converged")},
                               "counts_a9": {k: int((df.outcome_a9 == k).sum()) for k in ("converged", "no_steady_solution", "not_converged")},
                               "frac_not_converged": float((df.outcome == "not_converged").mean()), "wall_s_total": float(df.wall_s.sum()),
                               "best": best_of(rows), "max_mass_rel_error": float(np.nanmax(np.abs(df.flux_rel_error[df.converged]))) if df.converged.any() else None,
                               "n_newton_converged": int(df.converged.sum()), "max_mass_rel_error_all": float(np.nanmax(np.abs(df.flux_rel_error))),
                               "stop_rule": (load_json(out_path("nl", f"grid_{run}.json")).get("stopped") if os.path.exists(out_path("nl", f"grid_{run}.json")) else None),
                               "floor": (load_json(out_path("nl", f"grid_{run}.json")).get("floor") if os.path.exists(out_path("nl", f"grid_{run}.json")) else None)}
        # the directive's stop rule (2.3), applied to the finished record as well: for A4 the stage did not test it between K values
        if rec["frac_not_converged"] > STOP_NOT_CONVERGED_FRAC:
            rec["stop_rule_post"] = {"n": int(len(rows)), "not_converged": rec["counts"]["not_converged"], "frac": rec["frac_not_converged"]}
        if run == "A4":
            rec["n_converged_K_not_K0"] = int(((df.outcome == "converged") & (np.abs(df.K_over_K0 - 1.0) > 1e-9)).sum())
            rec["K_fitted"] = bool(rec["n_converged_K_not_K0"] >= 2 and "stop_rule_post" not in rec)
        lin = [r for r in rows if r["S_c"] >= SC_LINEAR]
        if lin and run in SC_RUNS:
            key = {"A1": "SP_f65_25", "A2": "SP_f65_32", "A3": "SP_f35_25"}[run]
            a25 = ref["split_field_runs"][key]["mse_poly"]
            rec["linear_check"] = {"mse_poly": lin[0]["mse_poly"], "a25_mse_poly": a25, "rel_diff": lin[0]["mse_poly"] / a25 - 1, "outcome": lin[0]["outcome"], "stop_reason": lin[0]["stop_reason"]}
        b = rec["best"]
        if b:
            rec["best_ratio_split"] = b["mse_poly"] / ref["best_split"]
            rec["best_ratio_AD"] = b["mse_poly"] / ref["best_AD"]
        if run == "A1" and out["S_c_erstar"] is not None:
            e = out["S_c_erstar"]
            hit = [r for r in rows if abs(np.log(r["S_c"] / e)) < 1e-6]
            rec["A5"] = hit[0] if hit else None
        out["runs"][run] = rec
    dump(json_ready(out), out_path("nl", "summary.json"))
    for run, rec in out["runs"].items():
        b = rec.get("best")
        print(f"{run}: {rec.get('counts')}; best {None if not b else (round(b['S_c'], 5), round(b['mse_poly'], 2), round(b.get('K_over_K0', 1.0), 3))}; linear check {rec.get('linear_check', {}).get('rel_diff')}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="A1", choices=list(RUNS))
    p.add_argument("--stage", required=True, choices=["pilot", "grid", "refine", "a4", "a5", "collect"])
    p.add_argument("--n-pilot", type=int, default=5)
    a = p.parse_args()
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("nl", "x")))
    dom = load_domain()
    print(f"domain {dom['shape']}: {dom['domain'].sum():,} cells, {dom['outlets'].sum()} outlets, 876 m2 network {dom['net_C'].sum():,} cells [{time.time() - t0:.0f} s]", flush=True)
    if a.stage == "pilot":
        stage_pilot(a.run, a.n_pilot, dom)
    elif a.stage == "grid":
        stage_grid(a.run, dom)
    elif a.stage == "refine":
        stage_refine(a.run, dom)
    elif a.stage == "a4":
        stage_a4(dom)
    elif a.stage == "a5":
        stage_a5(dom)
    else:
        stage_collect(dom)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
