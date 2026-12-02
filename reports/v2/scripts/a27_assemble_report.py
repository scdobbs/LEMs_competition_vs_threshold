#!/usr/bin/env python3
"""Addendum 27: fill the report's placeholders ({{SLURM}}, {{CAPTIONS}}, {{PERPICK}}) from the run's files and the Slurm accounting of the
job ids in $SCRATCH/lemcvt_jobs/a27/JOBS.txt. No computation. usage: a27_assemble_report.py <draft.md> <report.md>
"""
from __future__ import annotations

import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a23_common import load_json  # noqa: E402
from a27_common import FIG_DIR, JOB_DIR, out_path  # noqa: E402

TITLES = {"fig1_scale.png": "Figure 1. Which grid scale reproduces M&D's own head measurements?", "fig2_area_slope.png": "Figure 2. Do the mapped heads follow M&D's area–slope relation at the chosen scale?",
          "fig3_selfconsistent.png": "Figure 3. Does the split model's own channel network settle?", "fig4_signed_distance.png": "Figure 4. How far up or down its hollow does each model start its channel?",
          "fig5_area_slope2_at_starts.png": "Figure 5 (the main figure). What would M&D have measured where each model starts its channels?",
          "fig6_source_basin_length.png": "Figure 6. How long is the unchanneled valley above each model's channel start?", "fig7_map.png": "Figure 7. Where on the ground does each model start its channels?",
          "fig8_part_a.png": "Figure 8. Four checks left from Addendum 26."}
CODES = ["AD", "AD_dx2", "AD_dx4", "AD_dx8", "SC", "PF_C", "NL1", "obs12", "obs_rule"]


def slurm_table() -> str:
    ids, notes = [], {}
    for line in open(os.path.join(JOB_DIR, "JOBS.txt")):
        m = re.match(r"Submitted batch job (\d+)\s*(.*)", line.strip())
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
    part_a = sum(r["cpu_s"] for b, r in rows.items() if r["name"] == "a27_nl" or "a27_parta" in notes.get(b, "")) / 3600
    lines = ["| job id | name | state | elapsed | limit | CPUs | core-h | MaxRSS | what |", "|---|---|---|---|---|---|---|---|---|"]
    for base in sorted(rows, key=lambda s: int(s.split("_")[0])):
        r = rows[base]
        lines.append(f"| {base} | {r['name']} | {r['state']} | {r['elapsed']} | {r['limit']} | {r['cpus']} | {r['cpu_s'] / 3600:.3f} | {r['rss']} | {notes.get(base, '')} |")
    lines.append("")
    lines.append(f"Core-hours used (sacct CPU time over every job): **{total:.2f}**, of which Part A (the nonlinear chains and the crest and spacing measures) {part_a:.2f} and Part B and everything else "
                 f"{total - part_a:.2f}; the directive expected at most 30 for each part.")
    return "\n".join(lines)


def captions_block() -> str:
    cap = load_json(out_path("post", "captions.json"))
    L = []
    for name in sorted(cap):
        c = cap[name]
        size = os.path.getsize(os.path.join(FIG_DIR, name)) / 1e6
        L.append(f"- **{TITLES.get(name, name)}** `figures/a27/{name}` ({size:.2f} MB)\n  - How to read: {c['how']}\n  - What it shows: {c['what']}")
    return "\n".join(L)


def per_pick() -> str:
    df = pd.read_parquet(out_path("heads", "per_pick.parquet"))
    keys = [k for k in CODES if k in set(df.model)]
    pp = pd.read_parquet(out_path("scale", "picks.parquet"))
    b = load_json(out_path("heads", "starts.json"))["b_star"]
    pp = pp[pp.b == b].set_index("pick_id")
    head = "| pick | axis length above the pick (m) | A·S² at the pick (m²) | " + " | ".join(f"{k}: signed (m)" for k in keys) + " | " + " | ".join(f"{k}: A·S² (m²)" for k in keys) + " |"
    L = [head, "|" + "---|" * (3 + 2 * len(keys))]

    def sg(r) -> str:
        if r.no_channel:
            return "none"
        return f"{r.signed_m:+.0f}" + ("ᵈ" if r.at_divide else "")

    for pid in sorted(df.pick_id.unique()):
        g = df[df.pick_id == pid].set_index("model")
        L.append(f"| {pid} | {g.L_pick_m.iloc[0]:.0f} | {pp.loc[pid, 'T']:,.0f} | " + " | ".join(sg(g.loc[k]) for k in keys) + " | " +
                 " | ".join("–" if not np.isfinite(g.loc[k].T_start) else f"{g.loc[k].T_start:,.0f}" for k in keys) + " |")
    return "\n".join(L)


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    s = open(src).read()
    for tag, fn in (("{{SLURM}}", slurm_table), ("{{CAPTIONS}}", captions_block), ("{{PERPICK}}", per_pick)):
        if tag in s:
            s = s.replace(tag, fn())
    left = re.findall(r"\{\{[A-Z_]+\}\}", s)
    assert not left, left
    open(dst, "w").write(s)
    print(f"wrote {dst}: {len(s.splitlines())} lines")


if __name__ == "__main__":
    main()
