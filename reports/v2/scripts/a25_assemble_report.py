#!/usr/bin/env python3
"""Addendum 25: fill the report's placeholders ({{SLURM}}, {{CAPTIONS}}, {{TABLES}}) from the run's post files and the Slurm accounting of
the job ids in $SCRATCH/lemcvt_jobs/a25/JOBS.txt. No computation. usage: a25_assemble_report.py <report.md> [budget_core_h]
"""
from __future__ import annotations

import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a25_common import FIG_DIR, JOB_DIR, load_json, out_path  # noqa: E402

TITLES = {"fig1_crests_vs_steepness.png": "Figure 1. Which surfaces have the real landscape's crests and slopes?", "fig2_misfit_vs_D.png": "Figure 2. How does each model's misfit change with D?",
          "fig3_K_vs_D.png": "Figure 3. What K does each model need at each D?", "fig4_crest_hillshades.png": "Figure 4. What do the crests look like?",
          "fig5_curvature_vs_gradient.png": "Figure 5 (added). Do the real hillslopes have the constant curvature a linear model needs?"}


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
    lines.append(f"Core-hours used (sacct CPU time over every job and array task): **{total:.2f}** against the directive's expected ≤ {budget:g}.")
    return "\n".join(lines)


def captions_block() -> str:
    cap = load_json(out_path("post", "captions.json"))
    L = []
    for name in sorted(cap):
        c = cap[name]
        size = os.path.getsize(os.path.join(FIG_DIR, name)) / 1e6
        L.append(f"- **{TITLES.get(name, name)}** `figures/a25/{name}` ({size:.2f} MB)\n  - How to read: {c['how']}\n  - What it shows: {c['what']}")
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
    SF, AF, AP = load_json(out_path("fits", "split_field.json")), load_json(out_path("fits", "AD.json")), load_json(out_path("fits", "AD_pilot.json"))
    c, a = SF["check_a23"], AF["check_a23"]
    L = [f"- The split model's closed-form joint box minimum from this addendum's reduction reproduces the Addendum 23 fit: {c['mse_joint']:.6f} against {c['a23_mse']:.6f} m² "
         f"(relative difference {c['rel_diff_mse']:.1e}); K {c['K']:.6e} against {c['a23_K']:.6e}, D {c['D']:.6f} against {c['a23_D']:.6f}.",
         f"- The AD grid's best point (misfit at its best D) is {a['best_point_mse_poly']:.2f} m² at r = {a['best_point_r']:.4g}, D = {a['best_point_D']:.5f}, against the Addendum 23 Brent optimum "
         f"{a['a23_mse']:.2f} m² at D = {a['a23_D']:.5f} (relative difference {a['rel_diff']:+.2e}; the Addendum 23 optimum is not a grid point).",
         f"- AD evaluations: {AF['n_points']} factorisations ({AF['n_by_kind']}), {AF['s_per_evaluation']:.0f} s each on average ({AF['factorisation_s_total'] / 3600:.2f} h of factorisation in all); "
         f"the pilot's estimate was {AP['s_per_evaluation']:.0f} s per evaluation and {AP['estimate_core_h_at_2_cpus']:.1f} core-hours for the AD part at 2 allocated CPUs.",
         f"- The parabolic refinement of the AD profile lowered the misfit below the grid minimum by at most {AF['verified_gain_poly']['max']:.3f} m² (median {AF['verified_gain_poly']['median']:.3f}) over the 44 D values; "
         f"{AF['n_grid_edge']} minima sat on the grid's edge.",
         "- Heimsath et al.'s 5 m Laplacian returns exactly 0.02 on a paraboloid of Laplacian 0.02 (unit check in the session log); every split surface measures its U/D to four figures by both crest methods.",
         "- The crest set read from the Addendum 23 record has 2,039 pixels, 1,569 inside the polygon in 285 segments, as the Addendum 23 report states; the lidar's crest curvature inside the polygon is 0.01390 m⁻¹, as the record."]
    return "\n".join(L)


def main() -> None:
    path = sys.argv[1]
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
    txt = open(path).read()
    tables = open(out_path("post", "tables.md")).read().replace("\n## ", "\n#### ")
    txt = txt.replace("{{SLURM}}", slurm_table(budget)).replace("{{CAPTIONS}}", captions_block()).replace("{{TABLES}}", tables)
    txt = txt.replace("{{RULES}}", rules_block()).replace("{{CHECKS}}", checks_block())
    assert "{{" not in txt, [m.start() for m in re.finditer(r"\{\{", txt)]
    open(path, "w").write(txt)
    print(f"assembled {path}")


if __name__ == "__main__":
    main()
