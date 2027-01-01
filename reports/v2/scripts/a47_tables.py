#!/usr/bin/env python3
"""Addendum 47: the report's tables as markdown, from <run>/fit.json, <run>/parta/parta.json, the solve records and the
check files. Writes <run>/post/tables.md. No mapped head is read."""
from __future__ import annotations

import os

import a47_common as c
from a47_common import load_json

ROUTE_PLAIN = {"old": "Addendum 46 route", "old (Addendum 46)": "Addendum 46 route (reused)", "neighbour": "from the next higher threshold", "march": "time steps", "lift": "lifting route", "fine": "24 steps in S_c"}


def n0(x: float | None) -> str:
    return "none" if x is None else f"{x:,.0f}"


def status_plain(r: dict) -> str:
    if r["status"] == "done":
        return "accepted, flagged" if r.get("flagged") else "accepted"
    if r["status"] == "failed":
        return "no solution found"
    return r["status"].replace("_", " ")


def main() -> None:
    fit = load_json(os.path.join(c.run_dir(), "fit.json"))
    pa = load_json(c.out_path("parta", "parta.json"))["rows"]
    L: list[str] = []
    for case in ("A", "B"):
        g = fit["cases"][case]
        v = g["values"]
        ft = g["fit"]
        L += [f"**Case {case}: {g['label']}** (k_s {v['ks']:.3f}, K {v['K0']:.4e}, A_min {v['A_min']:.0f} m2). Lowest main score {ft['main']['lowest_score']:.1f} m2 at {n0(ft['main']['lowest_threshold'])} m2; "
              f"lowest second score {ft['second']['lowest_score']:.1f} m2 at {n0(ft['second']['lowest_threshold'])} m2.", "",
              "| Threshold (m2) | Solve | Route | Starts | Median start area (m2) | Main score (m2) | ÷ lowest | Second score (m2) | ÷ lowest | Mean error (m) | Relief ÷ lidar | Gradient ÷ lidar | Hillslope cells steeper than S_c | Share of squared error in those cells |",
              "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for r in g["rows"]:
            t = r["threshold"]
            tag = "" if r["origin"] in ("directive", "Addendum 46") else f" ({r['origin']})"
            route = ROUTE_PLAIN.get(str(r.get("route")), str(r.get("route") or "none"))
            if "mse" in r:
                L.append(f"| {n0(t)}{tag} | {status_plain(r)} | {route} | {r['n_starts']} | {n0(r['A_start'])} | {r['mse']:,.1f} | {ft['main']['ratio'][f'{t:g}']:.2f} | {r['second']:,.1f} | {ft['second']['ratio'][f'{t:g}']:.2f} | "
                         f"{r['mean_error']:+.2f} | {r['relief_ratio']:.2f} | {r['gradient_ratio']:.2f} | {100 * r['steep_share_hillslope']:.2f} % | {100 * r['steep_share_sq_error']:.2f} % |")
            else:
                L.append(f"| {n0(t)}{tag} | {status_plain(r)} | {route} | {r.get('n_starts')} | {n0(r.get('A_start'))} | none | none | none | none | none | none | none | none | none |")
        L.append("")
    L += ["**Best values and readings.**", "", "| Case | Score | Best value (m2) | 95 % interval (m2) | Good-fit range (m2) | Best ÷ 1,500 | R-1 | R-2: threshold, ÷ lowest, difference and its 95 % interval (m2) | R-3: threshold, ÷ lowest, difference and its 95 % interval (m2) |",
          "| --- | --- | ---: | --- | --- | ---: | --- | --- | --- |"]
    word = {True: "holds", False: "fails", None: "untested"}
    for case in ("A", "B"):
        ft = fit["cases"][case]["fit"]
        for sc in ("main", "second"):
            o = ft[sc]
            gr = o["good_fit_range"]
            rng = f"{'at or below ' if gr['low_open'] else ''}{n0(gr['low'])} to {'at or above ' if gr['high_open'] else ''}{n0(gr['high'])}"
            r2 = o["R2"]
            s2 = f"{word[r2['holds']]}: {n0(r2['threshold'])}, {r2['ratio']:.2f}, {r2['difference']['difference']:+,.1f} ({r2['difference']['interval'][0]:+,.1f} to {r2['difference']['interval'][1]:+,.1f})" if r2.get("threshold") else "untested"
            r3 = o["R3"]
            s3 = word[r3["holds"]] + ("" if not r3["tests"] else ": " + "; ".join(f"{n0(q['threshold'])}, {q['ratio']:.2f}, {q['difference']['difference']:+,.1f} ({q['difference']['interval'][0]:+,.1f} to {q['difference']['interval'][1]:+,.1f})" for q in r3["tests"]))
            L.append(f"| {case} | {sc} | {n0(o['best_value'])} | {n0(o['interval'][0])} to {n0(o['interval'][1])} | {rng} | {o['best_over_1500']:.2f} | {word[o['R1']['holds']]} | {s2} | {s3} |")
    L += ["", "**Readings.**", ""]
    for sc in ("main", "second"):
        for k in (1, 2, 3):
            q = fit["readings"][sc][f"R{k}"]
            L.append(f"- {sc} score, R-{k}: {q['reading']} (case A {word[q['A']]}, case B {word[q['B']]})")
    L += ["", "**Part A.**", "", "| Case | Threshold (m2) | Solve | Channel cells | Break the rule | Share | Largest excess (m) | Pairs under 5 m (largest excess, m) | 5 to 12 m | Over 12 m | Excess over 1 m |",
          "| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: |"]
    st = {(case, r["threshold"]): status_plain(r) for case in ("A", "B") for r in fit["cases"][case]["rows"]}
    for key in sorted(pa, key=lambda k: (k[0], pa[k]["threshold"])):
        r = pa[key]
        L.append(f"| {r['case']} | {n0(r['threshold'])} | {st.get((r['case'], r['threshold']), 'not run')} | {r['n_channel']:,} | {r['n_break']:,} | {r['share_break']:.1%} | {r['max_excess_m']:.1f} | "
                 f"{r['under_5m']['n']:,} ({r['under_5m']['max_excess_m']:.1f}) | {r['5_to_12m']['n']:,} ({r['5_to_12m']['max_excess_m']:.1f}) | {r['over_12m']['n']:,} ({r['over_12m']['max_excess_m']:.1f}) | {r['n_excess_over_1m']:,} |")
    L += ["", f"Ledger: {c.ledger_total():.1f} core-h."]
    p = c.out_path("post", "tables.md")
    with open(p, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
