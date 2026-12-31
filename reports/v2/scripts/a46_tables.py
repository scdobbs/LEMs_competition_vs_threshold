#!/usr/bin/env python3
"""Addendum 46: the report's tables in markdown, from <run>/fit.json, <run>/heads/heads.json (if present), <run>/check/check.json
and the Addendum 18 summary. Writes <run>/post/tables.md. No solve.
usage: a46_tables.py
"""
from __future__ import annotations

import glob
import os
from typing import Any

import a46_common as c
from a46_common import load_json, out_path


def n0(v: Any) -> str:
    return "n/a" if v is None else f"{v:,.0f}"


def status(r: dict[str, Any]) -> str:
    if r["status"] == "done":
        return "accepted, flagged" if r.get("flagged") else "accepted"
    if r["status"] == "failed":
        return f"failed (last accepted S_c {r['last_accepted_S_c']:.3f})" if r.get("last_accepted_S_c") else "failed"
    return "not finished" if r["status"] in ("running", "stopped_by_guard") else r["status"].replace("_", " ")


def fit_table(g: dict[str, Any]) -> list[str]:
    out = ["| Threshold (m2) | Start area (m2) | Starts | Removed by minimum area | Solve | Misfit (m2) | Second misfit (m2) | Relief / lidar | Gradient / lidar | Linear creep: misfit (m2) | second (m2) | relief | gradient |",
           "| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in g["rows"]:
        nl, ln = r.get("nl"), r.get("lin")
        a = f"{nl['mse']:,.1f} | {nl['mse_second']:.2f} | {nl['relief_ratio']:.2f} | {nl['gradient_ratio']:.2f}" if nl else "none | none | none | none"
        b = f"{ln['mse']:,.0f} | {ln['mse_second']:.1f} | {ln['relief_ratio']:.2f} | {ln['gradient_ratio']:.2f}" if ln else "none | none | none | none"
        out.append(f"| {r['A_crit']:,.0f}{' (added)' if r['added_after_first_pass'] else ''} | {r['A_start']:,.0f} | {r['n_starts']} | {r['share_removed']:.1%} | {status(r)} | {a} | {b} |")
    return out


def best_lines(g: dict[str, Any]) -> list[str]:
    out = ["| Creep | Misfit | Lowest ladder threshold (m2) | Best threshold (m2) | Best start area (m2) | 95 % interval (m2) | Upper / lower | Thresholds within 5 % of the lowest (m2) | Their start areas (m2) |", "| --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- |"]
    for kind in ("nonlinear", "linear"):
        if not g[kind]:
            continue
        for nm in ("main", "second"):
            o = g[kind][nm]
            iv = o.get("interval_A_start")
            w = o["within_5pct"]
            out.append(f"| {kind} | {nm} | {o['lowest_ladder_threshold']:,.0f} | {o['best_threshold']:,.0f} | {o['best_A_start']:,.0f} | {n0(iv[0])} to {n0(iv[1])} | {o['interval_ratio']:.2f} | "
                       f"{w['thresholds'][0]:,.0f} to {w['thresholds'][1]:,.0f} | {w['A_start'][0]:,.0f} to {w['A_start'][1]:,.0f} |")
    return out


def main(interim: dict[str, Any] | None = None) -> None:
    """interim (called by a46_interim.py): a snapshot of the finished solves, before fit.json exists; Part C is left out."""
    fit = interim if interim is not None else load_json(os.path.join(c.run_dir(), "fit.json"))
    L: list[str] = [f"fit.json written {fit['written']}" if interim is None else f"INTERIM snapshot {fit['snapshot']}; fit.json is not written", ""]
    # Part 0
    d = load_json(c.rpath("A18_RUN", "summary", "per_tile_fits.json")) if "A18_RUN" in os.environ else load_json(os.path.join(c.RESULTS_ROOT, "20261119T143945Z_a18_expanded_fits", "summary", "per_tile_fits.json"))
    L += ["## Part 0", "", "| Tile | Fixed D (m2/yr) | Fixed K | Fitted A_crit (m2) | 1 % interval (m2) | Misfit (m2) |", "| --- | ---: | ---: | ---: | --- | ---: |"]
    for k in sorted(d, key=lambda s: int(s.split(":")[0][3:]) if s.startswith("TTV") else 0):
        if not (k.startswith("TTV") and k.endswith(":primary")):
            continue
        t = d[k]
        seen = set()
        for v in ("P1_A", "P1_B"):
            p = t.get(v)
            if not p:
                continue
            sig = (round(p["A_crit"]), round(p["D"], 9))
            if sig in seen:
                continue
            seen.add(sig)
            both = t.get("P1_A") and t.get("P1_B") and round(t["P1_A"]["D"], 9) == round(t["P1_B"]["D"], 9)
            L.append(f"| {k.split(':')[0]} ({'both ends' if both else ('D at L_f = 11 m' if v == 'P1_A' else 'D at L_w')}) | {p['D']:.5f} | {p['K']:.3e} | {p['A_crit']:,.0f} | {p['i1'][0]:,.0f} to {p['i1'][1]:,.0f}"
                     f"{' (' + str(p['i1_n_intervals']) + ' pieces)' if p.get('i1_n_intervals', 1) > 1 else ''} | {p['mse']:.1f} |")
        if not t.get("P1_A") and not t.get("P1_B"):
            L.append(f"| {k.split(':')[0]} | none | | not run (no D for this tile) | | |")
    cp = out_path("check", "check.json")
    if os.path.exists(cp):
        L += ["", "## Check 2.3", "", str(load_json(cp))]
    for grp, g in fit["groups"].items():
        v = g["values"]
        L += ["", f"## {grp}: S_c {v['S_c']}, k_s {v['ks']:.3f}, K {v['K0']:.4e}, D {v['D']:.6f}, A_min {v['A_min']:.0f} m2", ""] + fit_table(g) + [""] + best_lines(g)
        same = [f"{r['A_crit']:,.0f} and the next ({r['differs_from_next_share']:.1%})" for r in g["rows"] if r.get("same_as_next")]
        L += ["", "Neighbouring networks that differ by under 2 % of channel cells: " + ("; ".join(same) if same else "none") + "."]
    L += ["", "## Readings without heads", "", str(fit["readings"])]
    hp = out_path("heads", "heads.json")
    if os.path.exists(hp) and interim is None:
        H = load_json(hp)
        L += ["", "## Part C", ""] + [f"- {k}: {H[k]}" for k in ("heads", "valley_start", "fitted", "F2", "F4", "placement", "placement_stored") if k in H]
    led = sum(float(load_json(p)["core_s"]) for p in glob.glob(out_path("ledger", "*.json"))) / 3600.0
    L += ["", f"Ledger: {led:.1f} core-h"]
    with open(out_path("post", "tables.md" if interim is None else "tables_interim.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
