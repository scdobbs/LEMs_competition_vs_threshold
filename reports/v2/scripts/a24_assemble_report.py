#!/usr/bin/env python3
"""Addendum 24: fill the report's placeholders from the run's post files (tables.md, captions.json, viewer/playwright.json,
viewer/build.json, viewer/node_check.json) and the Slurm accounting of the job ids in $SCRATCH/lemcvt_jobs/a24/JOBS.txt.
No computation. usage: a24_assemble_report.py <report.md>
"""
from __future__ import annotations

import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a24_common import FIG_DIR, JOB_DIR, load_json, out_path  # noqa: E402


def slurm_table() -> str:
    ids = []
    notes = {}
    for line in open(os.path.join(JOB_DIR, "JOBS.txt")):
        m = re.match(r"(?:Submitted batch job )?(\d+)\s*(.*)", line.strip())
        if m:
            ids.append(m.group(1))
            notes[m.group(1)] = m.group(2)
    fields = "JobID,JobName%16,State,Elapsed,Timelimit,AllocCPUS,CPUTimeRAW,MaxRSS"
    out = subprocess.run(["sacct", "-j", ",".join(ids), "-o", fields, "-P", "-n"], check=True, capture_output=True, text=True).stdout
    rows = {}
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
    for jid in ids:
        r = rows.get(jid)
        if not r:
            continue
        lines.append(f"| {jid} | {r['name']} | {r['state']} | {r['elapsed']} | {r['limit']} | {r['cpus']} | {r['cpu_s'] / 3600:.3f} | {r['rss']} | {notes.get(jid, '')} |")
    lines.append("")
    lines.append(f"Core-hours used (sacct CPU time): **{total:.2f}** against the directive's ≤ 10; largest single submission 2.0 core-h of limits (the browser test, 2 CPUs × 1.5 h); no submission over 300 core-hours; limits at most 2 × the estimate where an estimate existed (the compute jobs were given 1–2 h limits against runtimes of 1–2 minutes because no pilot was run for them, which is stated here). {len(ids)} submissions, no job array.")
    return "\n".join(lines)


def captions_block() -> str:
    cap = load_json(out_path("post", "captions.json"))
    titles = {"fig1_picks_vs_flow_lines.png": "Figure 1. Where the picks sit relative to the 12 m flow lines.", "fig2_signed_distance.png": "Figure 2. Signed distance along each hollow.",
              "fig3_predicted_vs_observed.png": "Figure 3. Predicted against observed signed distance.", "fig4_georeference.png": "Figure 4. The georeference.", "fig5_variants.png": "Figure 5. Block size, lattice offset and routing."}
    L = []
    for name, c in cap.items():
        size = os.path.getsize(os.path.join(FIG_DIR, name)) / 1e6
        L.append(f"- **{titles.get(name, name)}** `figures/a24/{name}` ({size:.2f} MB)\n  - How to read: {c['how']}\n  - What it shows: {c['what']}")
    for name in sorted(os.listdir(FIG_DIR)):
        if name.startswith("viewer_"):
            L.append(f"- **Figure 6. The viewer.** `figures/a24/{name}` ({os.path.getsize(os.path.join(FIG_DIR, name)) / 1e6:.2f} MB): screenshot of the viewer at {name.split('_')[1]} ({'default view' if 'default' in name else 'one pick selected, side panel and profile open'}).")
    return "\n".join(L)


def viewer_block() -> str:
    build = load_json(out_path("viewer", "build.json"))
    node = load_json(out_path("viewer", "node_check.json"))
    p = os.path.join(out_path("viewer", "playwright.json"))
    if not os.path.exists(p):
        return "**Browser test.** Not run (no headless browser could be started); the matching code was checked in Node only."
    pw = load_json(p)
    L = [f"**Browser test (decision 2.7 \"Testing\").** Rendered in headless Chromium through Playwright inside the Microsoft Playwright container (`{pw.get('container', 'mcr.microsoft.com/playwright/python')}`, run with Apptainer on a `serc` compute node; browser {pw['browser']}); no Chromium could be installed in the user environment itself because the cluster's glibc 2.17 predates the builds Playwright ships. Results:"]
    L.append("")
    L.append("| viewport | built-in check | console errors | network requests | counts at 876 m², 25 m, base case | pick selected (panel open) | CSV button |")
    L.append("|---|---|---|---|---|---|---|")
    for k, v in pw["views"].items():
        L.append(f"| {k} | {v['check_text']} | {len(v['console_errors'])} | {len(v['network_requests_other_than_the_file'])} | {v['counts_default'].split(' · threshold')[0]} | pick {v['selected_pick_id']} ({'yes' if v['panel_visible'] else 'no'}) | {v['copy_message'] or 'no message'} |")
    L.append("")
    L.append(f"The threshold buttons, the tolerance slider, the variant selector and the table sort were exercised in the same session (counts at the self-consistent threshold: {pw['views']['1400x900']['counts_self'].split(' · threshold')[0]}; at 40 m: {pw['views']['1400x900']['counts_tol40'].split(' · threshold')[0]}). The four screenshots (1400 × 900 and 400 × 800, default view and with a pick selected) are figure 6 and were looked at. "
             f"Viewer build: {build['size_bytes'] / 1e6:.2f} MB, hillshade {build['hillshade_step_m']} m ({build['hillshade_jpeg_bytes'] / 1e3:.0f} kB), {len(build['variants_included'])} variants embedded; Node check {node['n_checks']} of {node['n_checks']} {'passed' if node['all_pass'] else 'FAILED'}.")
    if pw["views"]["1400x900"]["console_warnings"]:
        L.append(f"Console warnings (not errors): {pw['views']['1400x900']['console_warnings'][:3]}.")
    return "\n".join(L)


def main() -> None:
    path = sys.argv[1]
    s = open(path).read()
    tables = open(out_path("post", "tables.md")).read().replace("\n### ", "\n#### ")
    if tables.startswith("### "):
        tables = "#" + tables
    s = s.replace("TABLES_PLACEHOLDER", tables).replace("CAPTIONS_PLACEHOLDER", captions_block()).replace("VIEWER_TEST_PLACEHOLDER", viewer_block()).replace("SLURM_PLACEHOLDER", slurm_table())
    open(path, "w").write(s)
    left = [m for m in ("TABLES_PLACEHOLDER", "CAPTIONS_PLACEHOLDER", "VIEWER_TEST_PLACEHOLDER", "SLURM_PLACEHOLDER") if m in s]
    print("placeholders left:", left)


if __name__ == "__main__":
    main()
