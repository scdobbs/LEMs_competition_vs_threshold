#!/usr/bin/env python3
"""Addendum 26: fill the report's placeholders ({{SLURM}}, {{CAPTIONS}}, {{TABLES}}, {{RULES}}, {{CHECKS}}) from the run's post files and the
Slurm accounting of the job ids in $SCRATCH/lemcvt_jobs/a26/JOBS.txt. No computation. usage: a26_assemble_report.py <report.md> [budget_core_h]
"""
from __future__ import annotations

import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a26_common import FIG_DIR, JOB_DIR, load_json, out_path  # noqa: E402

TITLES = {"fig1_erstar.png": "Figure 1. Is Tennessee Valley's hillslope transport nonlinear?",
          "fig2_misfit_vs_Sc.png": "Figure 2. Does the split model with nonlinear hillslopes fit at the field D?",
          "fig3_crests_vs_steepness.png": "Figure 3. Which surfaces have the real crests and slopes?",
          "fig4_curvature_vs_gradient.png": "Figure 4. Does curvature fall with gradient on the nonlinear surface?",
          "fig5_parameters_vs_spacing.png": "Figure 5. Do the fitted parameters depend on grid spacing?",
          "fig6_misfit_vs_spacing.png": "Figure 6. How does each model's misfit change with grid spacing?",
          "a25_fig4_crest_hillshades_rerendered.png": "Addendum 25 figure 4, re-rendered (housekeeping, directive section 4). What do the crests look like?"}


def slurm_table(budget: float) -> str:
    ids, notes = [], {}
    for line in open(os.path.join(JOB_DIR, "JOBS.txt")):
        m = re.match(r"(?:Submitted batch job )?(\d+)\s*(.*)", line.strip())
        if m:
            ids.append(m.group(1))
            notes[m.group(1)] = m.group(2)
    fields = "JobID,JobName%16,State,Elapsed,Timelimit,AllocCPUS,CPUTimeRAW,MaxRSS"
    out = subprocess.run(["sacct", "-j", ",".join(ids), "-o", fields, "-P", "-n"], check=True, capture_output=True, text=True).stdout
    rows: dict[str, dict] = {}
    for line in out.splitlines():
        p = line.split("|")
        jid = p[0]
        base = jid.split(".")[0]
        r = rows.setdefault(base, {"name": "", "state": "", "elapsed": "", "limit": "", "cpus": "", "cpu_s": 0, "rss": ""})
        if "." not in jid:
            r.update(name=p[1], state=p[2], elapsed=p[3], limit=p[4], cpus=p[5], cpu_s=int(p[6] or 0))
        elif jid.endswith(".batch") and p[7]:
            r["rss"] = p[7]
    total = sum(r["cpu_s"] for r in rows.values()) / 3600
    lines = ["| job id | name | state | elapsed | limit | CPUs | core-h | MaxRSS | what |", "|---|---|---|---|---|---|---|---|---|"]
    for base in sorted(rows, key=lambda s: (int(s.split("_")[0]), s)):
        r = rows[base]
        root = base.split("_")[0]
        lines.append(f"| {base} | {r['name']} | {r['state']} | {r['elapsed']} | {r['limit']} | {r['cpus']} | {r['cpu_s'] / 3600:.3f} | {r['rss']} | {notes.get(root, '')} |")
    lines.append("")
    lines.append(f"Core-hours used (sacct CPU time over every job and array task): **{total:.2f}**; the Part A guard was {budget:g} core-hours.")
    return "\n".join(lines)


def captions_block() -> str:
    cap = load_json(out_path("post", "captions.json"))
    L = []
    for name in sorted(cap, key=lambda n: (n.startswith("a25"), n)):
        c = cap[name]
        size = os.path.getsize(os.path.join(FIG_DIR, name)) / 1e6
        L.append(f"- **{TITLES.get(name, name)}** `figures/a26/{name}` ({size:.2f} MB)\n  - How to read: {c['how']}\n  - What it shows: {c['what']}")
    return "\n".join(L)


def rules_block() -> str:
    R = load_json(out_path("post", "rules.json"))
    L = ["| reading | rule | value | result |", "| --- | --- | --- | --- |"]
    for r in R["rules"]:
        L.append(f"| {r['reading']} | {r['rule']} | {r['value']} | **{r['result']}** |")
    L += ["", "The planner's expectations (directive section 6):", "", "| expectation | as operationalised | value | held |", "| --- | --- | --- | --- |"]
    for e in R["expectations"]:
        L.append(f"| {e['expectation']} | {e['expected']} | {e['value']} | {'–' if e['held'] is None else ('held' if e['held'] else 'not held')} |")
    return "\n".join(L)


def checks_block() -> str:
    met = load_json(out_path("post", "metrics.json"))
    summ = load_json(out_path("nl", "summary.json"))
    ers = load_json(out_path("erstar", "erstar.json"))
    L = []
    for run, chk in (met.get("linear_check") or {}).items():
        if chk:
            L.append(f"- Linear check, {run}: the nonlinear model at S_c = 10¹² ({chk['stop_reason']}, {chk['outcome']}) misfits {chk['mse_poly']:.1f} m² inside the polygon against the Addendum 25 "
                     f"field-value run's {chk['a25_mse_poly']:.1f} (relative difference {chk['rel_diff']:+.1e}).")
    for run, rec in summ["runs"].items():
        if rec.get("max_mass_rel_error") is not None:
            L.append(f"- Mass check, {run}: the hillslope flux into the channel and outlet cells equals U × the hillslope area to a relative {rec['max_mass_rel_error']:.1e} at worst over "
                     f"{rec['n_evaluations']} evaluations (the sum of the hillslope equations at the Newton residual).")
    cv = ers["curve_verification"]
    L.append(f"- The E*–R* curve: the published form against the integrated 1-D steady profile, max relative difference {cv['max_rel_diff']:.1e} over E* = 0.01–50 (tolerance 1e-6); "
             f"linear limit R*/E* → {cv['linear_limit_R_over_E']:.4f}.")
    pil = out_path("nl", "pilot_A1.json")
    if os.path.exists(pil):
        P = load_json(pil)
        L.append(f"- The Part A pilot: {P['n_nonlinear']} nonlinear evaluations; the first (from the linear solution) {P['wall_first_from_linear_s'] / 60:.0f} min, continuation mean "
                 f"{P['wall_continuation_mean_s'] / 60:.0f} min ({P['s_per_iter']:.0f} s per Newton iteration, {P['iter_mean']:.1f} iterations mean); estimate {P['core_h_part_A']:.0f} core-hours for Part A "
                 f"at {P['cpus']} CPUs ({P['core_h_without_A2_A4']:.0f} without A2 and A4) against the guard of {P['budget']:g}.")
    for b, q in (met.get("part_B") or {}).items():
        ad = q.get("AD")
        if ad and b != "1":
            L.append(f"- AD profile at {b} m: {ad['n_evaluations']} factorisations at {ad['s_per_evaluation']:.1f} s; optimum {ad['where']}" + (", D at the box bound" if ad.get("D_at_bound") else "") + ".")
        un = q["grid"].get("unanchored")
        if un:
            L.append(f"- Grid {b} m: {un['n_components_4conn']} 4-connected components of the domain, {un['n_components_without_outlet']} without an outlet ({un['n_cells']} cells held at the observed elevation; "
                     f"{un['n_in_polygon']} in the polygon, {un['n_in_net_C']} on the 876 m² network).")
    return "\n".join(L)


def main() -> None:
    path = sys.argv[1]
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else 150.0
    txt = open(path).read()
    tables = open(out_path("post", "tables.md")).read().replace("\n## ", "\n#### ")
    txt = txt.replace("{{SLURM}}", slurm_table(budget)).replace("{{CAPTIONS}}", captions_block()).replace("{{TABLES}}", tables)
    txt = txt.replace("{{RULES}}", rules_block()).replace("{{CHECKS}}", checks_block())
    assert "{{" not in txt, [m.start() for m in re.finditer(r"\{\{", txt)]
    open(path, "w").write(txt)
    print(f"assembled {path}")


if __name__ == "__main__":
    main()
