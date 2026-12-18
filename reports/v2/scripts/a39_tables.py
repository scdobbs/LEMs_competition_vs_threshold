#!/usr/bin/env python3
"""Addendum 39: the report's tables as markdown, from the stored JSON records only (small files; nothing computed).
  --what dip      the per-bin, per-class tables of Part 2 (2 m version; --ver 1m for the unsmoothed one)
  --what part1    the per-site tables of Part 1 (stored Addendum 38 rows beside the Addendum 39 rows), the loops, the mechanism
  --what ttv      Tennessee Valley's stored bin medians from 200 to 1,000 m2
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a38_common import load_json  # noqa: E402
from a38_common import out_path as a38_out  # noqa: E402
from a39_common import DIP_BINS, NAME, SC_NEW, out_path  # noqa: E402


def f(v: float | None, nd: int = 3) -> str:
    return "" if v is None else f"{v:.{nd}f}"


def dip(ver: str) -> None:
    for site in ("AP", "GM"):
        d = load_json(out_path("dip", site, "dip.json"))
        for key, p in d["versions"][ver]["per_surface"].items():
            print(f"\n**{site}, {p['name']}" + (f" (pass {p['pass']})" if p["pass"] is not None else "") + f"; {ver} version.** Each cell: count; median slope.\n")
            print("| drainage area (m²) | all cells | channel | held or next to held | hillslope within 2 cells of the network | other hillslope | share on or within 2 cells of the network or held |")
            print("|---|---|---|---|---|---|---|")
            for r in p["rows"]:
                c = r["classes"]
                lo, hi = 10 ** (r["bin"] * 0.1), 10 ** ((r["bin"] + 1) * 0.1)
                share = (c["channel"]["n"] + c["held"]["n"] + c["near"]["n"]) / max(r["n"], 1)
                print(f"| {lo:,.0f} to {hi:,.0f} | {r['n']:,}; {f(r['median'])} | " + " | ".join(f"{c[q]['n']:,}; {f(c[q]['median'])}" if c[q]["n"] else "0" for q in ("channel", "held", "near", "other")) + f" | {share:.2f} |")


def part1() -> None:
    for site in ("AP", "GM"):
        M38 = load_json(a38_out("partb", site, "measures.json"))
        S38 = load_json(a38_out("partb", site, "sa.json"))
        t38 = S38["versions"][S38["used"]]["table"]
        rows = [("real landscape", M38["rows"]["LID"], None)]
        for k, lab in (("LS", "linear split, own network"), ("LS0", "linear split, lidar's network (pass 0)"), ("NL", "nonlinear split at the Addendum 38 S_c, own network"), ("NL0", "nonlinear split at the Addendum 38 S_c, pass 0"),
                       ("NLD", "nonlinear split, D 0.0033, own network")):
            if k in M38["rows"]:
                rows.append((lab + (f" (pass {M38['runs'][k.rstrip('0')]['scored_pass']})" if not k.endswith("0") else ""), M38["rows"][k], t38[k]))
        p39 = out_path("partb", site, "measures.json")
        if os.path.exists(p39):
            M39 = load_json(p39)
            S39 = load_json(out_path("partb", site, "sa.json"))
            t39 = S39["versions"][S39["used"]]["table"]
            r = M39["runs"][NAME]
            for k, lab in ((NAME, f"**nonlinear split at S_c {SC_NEW[site]} (test), own network (pass {r.get('scored_pass')}; {r['status']})**"), (f"{NAME}0", f"**nonlinear split at S_c {SC_NEW[site]} (test), pass 0**")):
                if k in M39["rows"]:
                    rows.append((lab, M39["rows"][k], t39[k]))
            print(site, "check", load_json(out_path("partb", site, "check.json")))
        print(f"\n**{site}**\n\n| surface | channel steepness ratio | hillslope gradient ÷ lidar | crest curvature ÷ lidar | relief in the study area (m) | slope–area factor, A < 10⁴ m² | slope–area factor, A ≥ 10⁴ m² |\n|---|---|---|---|---|---|---|")
        for lab, r, t in rows:
            cr = "too few crests" if r["few_crests"] else f"{r['crest_ratio']:.2f}"
            print(f"| {lab} | {r['steepness_ratio']:.2f} | {r['gradient_ratio']:.2f} | {cr} | {r['relief_study_area_m']:.0f} | " + ("| |" if t is None else f"{t['below']['factor']:.2f} | {t['above']['factor']:.2f} |"))
            print(f"    <!-- gradient {r['gradient']:.4f} p16 {r['gradient_p16']:.3f} p84 {r['gradient_p84']:.3f}; crest n {r['n_crest']} ci {r.get('crest_ci68_ratio')} -->")
        pj = out_path("parta", site, f"{NAME}.json")
        if os.path.exists(pj):
            r = load_json(pj)
            c = r["continuation"]
            print(f"\n{site} loop: status {r['status']}; continuation {c['status']} ({len(c['steps'])} steps, {sum(1 for s in c['steps'] if s['verdict'] == 'failed')} failed); S_c {r.get('S_c')}; A_min {r.get('A_min_m2')}; "
                  f"scored {r.get('scored_pass')}; cycle {r.get('cycle_length')} repeats {r.get('cycle_repeats_pass')}; flagged {r.get('flagged')}; core-h {r.get('core_h_solves')}")
            for q in r["passes"]:
                print("   pass", q["pass"], "heads", q["n_heads_rule"], "tops", q["n_tops"], "mask", q["n_mask"], "cut", q["n_removed_min_area"], "change", q["change"], q.get("verdict"), "attempt", q.get("attempt"), "mse", q.get("mse_study_area"),
                      "clip", q.get("frac_clipped_interior_study_area"), "max S/Sc", q.get("max_slope_over_Sc"))
    for site in ("AP", "GM", "TTV"):
        m = load_json(out_path("mechanism", f"{site}.json"))
        print(site, "lidar median", f(m["lidar"]["median"]), "p84", f(m["lidar"]["p84"]), {k: (v["S_c"], round(v["share"], 4)) for k, v in m["lidar"]["share_steeper"].items()},
              "1 m:", {k: round(v["share"], 4) for k, v in m["lidar_1m_unsmoothed"]["share_steeper"].items()}, "models:", {k: {q: round(v["share"], 5) for q, v in s["share_steeper"].items()} for k, s in m.get("models", {}).items()})


def ttv() -> None:
    import a35_common  # noqa: F401
    from a35_common import out_path as a35_out
    sa = load_json(a35_out("sa", "sa.json"))
    for ver in ("2m", "1m"):
        per = sa["versions"][ver]["per_surface"]
        print(f"\nTTV {ver} (used: {sa['used']})\n| drainage area (m²) | lidar: count; median | linear split | nonlinear split | nonlinear ÷ lidar |\n|---|---|---|---|---|")
        for k in DIP_BINS:
            b = {s: next((q for q in per[s]["bins"] if q["bin"] == k), None) for s in ("LID", "LS71", "NL71")}
            print(f"| {10 ** (k * 0.1):,.0f} to {10 ** ((k + 1) * 0.1):,.0f} | " + " | ".join(f"{b[s]['n']:,}; {b[s]['median']:.3f}" for s in ("LID", "LS71", "NL71")) + f" | {b['NL71']['median'] / b['LID']['median']:.2f} |")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--what", required=True, choices=["dip", "part1", "ttv"])
    p.add_argument("--ver", default="2m")
    a = p.parse_args()
    {"dip": lambda: dip(a.ver), "part1": part1, "ttv": ttv}[a.what]()


if __name__ == "__main__":
    main()
