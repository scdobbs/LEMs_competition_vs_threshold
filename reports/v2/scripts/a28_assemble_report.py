#!/usr/bin/env python3
"""Addendum 28: fill the report's placeholders ({{SLURM}}, {{CAPTIONS}}, {{PERHOLLOW}}, {{CLASSES}}, {{AS2}}, {{ITER_SCF}}, {{ITER_NSC}}, {{NSC_EVALS}},
{{SENS}}, {{FIELD}}, {{V1V2}}) from the run's files and the Slurm accounting of the job ids in $SCRATCH/lemcvt_jobs/a28/JOBS.txt. No
computation. usage: a28_assemble_report.py <draft.md> <report.md>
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
from a28_common import FIG_DIR, JOB_DIR, MODELS, PLAIN, PRIMARY, out_path  # noqa: E402

TITLES = {"fig1_brackets_map.png": "Figure 1. Where are the field brackets?", "fig2_hollows_vs_md.png": "Figure 2. Do the traced hollows look like M&D's deposits?",
          "fig3_bracket_classes.png": "Figure 3 (the main figure). Where does each model start its channels relative to the field bracket?",
          "fig4_position_vs_toe.png": "Figure 4. How far is each start from the head, against how far the fill reaches?",
          "fig5_selfconsistent.png": "Figure 5. Does each split model's own channel network settle?", "fig6_area_slope2_at_starts.png": "Figure 6. What would M&D have measured where each model starts its channels?"}
COREH: dict[str, float] = {}
ORDER = ["OBS"] + PRIMARY + [k for k in MODELS if k not in PRIMARY and k != "OBS"]


def tst() -> dict:
    return load_json(out_path("bracket", "test.json"))


def keys(t: dict) -> list[str]:
    return [k for k in ORDER if k in t["models"]]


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
    COREH["total"] = total
    nsc = sum(r["cpu_s"] for b, r in rows.items() if "--run NSC" in notes.get(b, "")) / 3600
    lines = ["| job id | name | state | elapsed | limit | CPUs | core-h | MaxRSS | what |", "|---|---|---|---|---|---|---|---|---|"]
    for base in sorted(rows, key=lambda s: int(s.split("_")[0])):
        r = rows[base]
        lines.append(f"| {base} | {r['name']} | {r['state']} | {r['elapsed']} | {r['limit']} | {r['cpus']} | {r['cpu_s'] / 3600:.3f} | {r['rss']} | {notes.get(base, '')} |")
    lines.append("")
    lines.append(f"Core-hours used (sacct CPU time over every job): **{total:.2f}**, of which the two nonlinear self-consistent runs {nsc:.2f} (the directive expected 15 to 40, guard 120) and everything else "
                 f"{total - nsc:.2f}.")
    return "\n".join(lines)


def captions_block() -> str:
    cap = load_json(out_path("post", "captions.json"))
    L = []
    for name in sorted(cap):
        c = cap[name]
        size = os.path.getsize(os.path.join(FIG_DIR, name)) / 1e6
        L.append(f"- **{TITLES.get(name, name)}** `figures/a28/{name}` ({size:.2f} MB)\n  - How to read: {c['how']}\n  - What it shows: {c['what']}")
    return "\n".join(L)


def classes() -> str:
    t = tst()
    L = ["| model | too high | at the mapped head | within the fill | retreated | share inside the bracket (head + fill) | median p (m) | middle half of p | median p ÷ T (T ≥ 10 m) | no channel within 300 m | B-1 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in keys(t):
        q = t["models"][k]
        c = q["counts"]
        flag = "" if t["info"].get(k, {}).get("finished", True) else " (run not finished)"
        b1 = ("**holds**" if q["B1"]["holds"] else "**fails**") if k in PRIMARY else ("holds" if q["B1"]["holds"] else "fails")
        pm = "–" if q["p"]["median"] is None else f"{q['p']['median']:+.0f}"
        mh = "–" if q["p"]["median"] is None else f"{q['p']['q25']:+.0f} to {q['p']['q75']:+.0f}"
        pt = "–" if q["p_over_T"]["median"] is None else f"{q['p_over_T']['median']:+.2f} (n {q['p_over_T']['n']})"
        L.append(f"| {PLAIN[k]}{flag} | {c['1']} | {c['2']} | {c['3']} | {c['4']} | {q['share_23']:.2f} | {pm} | {mh} | {pt} | {q['n_no_channel']} | {b1} |")
    return "\n".join(L)


def as2() -> str:
    t = tst()
    L = ["| model | median (m²) | middle half | ÷ the heads' median | KS distance to the heads (p) | share in 500–4,000 m² |", "|---|---|---|---|---|---|"]
    h = t["heads"]
    L.append(f"| the 67 mapped heads | {h['AS2']['median']:,.0f} | {h['AS2']['q25']:,.0f}–{h['AS2']['q75']:,.0f} | 1.00 | – | {h['share_in_md_range']:.2f} |")
    L.append(f"| M&D Table 1 (63 heads) | {t['table1']['AS2']['median']:,.0f} | {t['table1']['AS2']['q25']:,.0f}–{t['table1']['AS2']['q75']:,.0f} | {t['table1']['AS2']['median'] / h['AS2']['median']:.2f} | – | {t['table1']['share_in_md_range']:.2f} |")
    for k in keys(t):
        q = t["models"][k].get("AS2")
        if not q:
            continue
        L.append(f"| {PLAIN[k]} | {q['median']:,.0f} | {q['q25']:,.0f}–{q['q75']:,.0f} | {q['median_over_heads']:.2f} | {q['ks_D']:.2f} ({q['ks_p']:.0e}) | {q['share_in_md_range']:.2f} |")
    return "\n".join(L)


def iter_table(name: str) -> str:
    t = tst()
    if name not in t["selfcons"]:
        return f"(no {name} run)"
    rec = t["selfcons"][name]
    bi = {q["iteration"]: q for q in (t["by_iteration"].get(name) or t["by_iteration"].get(name + "_networks", []))}
    nsc = name in ("NSC", "NSCL")
    head = "| iteration | heads | channel cells | share changed |" + (" S_c used (steps up) | interior cells at the clip | Newton iterations |" if nsc else "") + " misfit (m²) | too high / at head / within fill / retreated | share inside the bracket | median p (m) |"
    L = [head, "|" + "---|" * head.count("|")]
    L[1] = "|" + "---|" * (head.count("|") - 1)
    st = rec["start"]
    L.append(f"| 0 (start) | – | {st['n_mask']:,} | – |" + (" 0.5613 (held) | – | – |" if nsc else "") + f" {st.get('mse_poly', float('nan')):.1f} | – | – | – |" if not nsc else
             f"| 0 (start: the Addendum 26 A1 surface) | – | {st['n_mask']:,} | – | 0.5613 | 0.89 % | – | 550.6 | – | – | – |")
    for q in rec["iterations"]:
        b = bi.get(q["iteration"])
        cls = "–" if b is None else f"{b['counts']['1']} / {b['counts']['2']} / {b['counts']['3']} / {b['counts']['4']}"
        s23 = "–" if b is None else f"{b['share_23']:.2f}"
        pm = "–" if b is None or b["p_median"] is None else f"{b['p_median']:+.0f}"
        if "mse_poly" not in q:
            L.append(f"| {q['iteration']} | {q['n_heads']} | {q['n_mask']:,} | {q['change']:.1%} |" + ((" none steady | – | – |" if name == "NSC" else " none converged | – | – |") if nsc else "") + f" – | {cls} | {s23} | {pm} |")
            continue
        mid = f" {q['S_c']:.4f} ({q['n_sc_steps']}) | {q['frac_clipped_interior']:.2%} | {q['n_newton']} |" if nsc else ""
        L.append(f"| {q['iteration']} | {q['n_heads']} | {q['n_mask']:,} | {q['change']:.1%} |{mid} {q['mse_poly']:.1f} | {cls} | {s23} | {pm} |")
    return "\n".join(L)


def nsc_evals(name: str = "NSC") -> str:
    p = out_path("selfcons", f"{name}_rows.parquet")
    if not os.path.exists(p):
        return "(no evaluations)"
    d = pd.read_parquet(p)
    L = ["| iteration | S_c | step | start | Newton | iterations | wall (s) | interior cells at the clip | class | misfit (m²) | mass-balance error |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in d.itertuples():
        L.append(f"| {r.iteration} | {r.S_c:.4f} | {r.sc_step} | {r.start} | {'converged' if r.converged else 'not converged'} ({r.stop_reason}) | {r.n_iter} | {r.wall_s:.0f} | {r.frac_clipped_interior:.2%} | "
                 f"{'not converged' if not r.converged else {'converged': 'steady', 'no_steady_solution': 'over 1 % at the limit', 'not_converged': 'not converged'}[r.outcome]} | {r.mse_poly:.1f} | {r.flux_rel_error:+.1e} |")
    return "\n".join(L)


def sens() -> str:
    t = tst()
    ks = keys(t)
    cols = [("as read (lateral 5 m, tolerance 10 m, 67 heads)", {k: t["models"][k] for k in ks}), ("tolerance 5 m", t["sensitivity"]["tol_5"]), ("tolerance 15 m", t["sensitivity"]["tol_15"]),
            ("lateral 2.5 m", t["sensitivity"]["lateral_2.5"]), ("lateral 10 m", t["sensitivity"]["lateral_10"]), ("heads 1–64 only", t["sensitivity"]["heads_1_64"])]
    L = ["| model | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for k in ks:
        cells = []
        for _nm, d in cols:
            q = d[k]
            c = q["counts"]
            cells.append(f"{c['1']} / {c['2']} / {c['3']} / {c['4']} ({q['share_23']:.2f})")
        L.append(f"| {PLAIN[k]} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def field() -> str:
    f = load_json(out_path("bracket", "field.json"))
    s = f["summary"]

    def row(lab, q, unit="m", nd=0):
        return f"| {lab} | {q['median']:,.{nd}f} {unit} | {q['q25']:,.{nd}f} to {q['q75']:,.{nd}f} |"

    L = ["| quantity (67 hollows unless stated) | median | middle half |", "|---|---|---|", row("polygon area", s["polygon_area_m2"], "m²"), row("upper hollow (1 m cells = m²)", s["upper_cells"], "m²"),
         row("lower fill", s["lower_cells"], "m²"), row("upslope extent of the hollow above the head", s["upslope_extent_m"]), row("toe distance T", s["T_m"]), row("fill width at the head", s["fill_width_m"]),
         row("M&D Table 1 fill width at the head (63 heads)", f["table1_width"]), row("Addendum 27 axis length above the pick (heads 1–64, version-1 positions)", s["a27_axis_above_m"]),
         row("upslope extent, heads 1–64", s["upslope_extent_m_heads_1_64"]), row("head cell: distance from the head", s["head_cell_dist_m"], "m", 1), row("head cell: lidar 1 m D8 area", s["head_cell_area_m2"], "m²")]
    return "\n".join(L)


def v1v2() -> str:
    f = load_json(out_path("bracket", "field.json"))
    L = ["| head | change | version 1 (E, N) | version 2 (E, N) | moved (m) | origin field |", "|---|---|---|---|---|---|"]
    for q in f["v1_to_v2"]:
        a = "–" if q["x_v1"] is None else f"{q['x_v1']:.2f}, {q['y_v1']:.2f}"
        mv = "–" if q["moved_m"] is None else f"{q['moved_m']:.1f}"
        L.append(f"| {q['pick_id']} | {q['change']} | {a} | {q['x_v2']:.2f}, {q['y_v2']:.2f} | {mv} | {q['origin']} |")
    return "\n".join(L)


def per_hollow() -> str:
    t = tst()
    ks = keys(t)
    f = pd.DataFrame(load_json(out_path("bracket", "field.json"))["per_hollow"]).set_index("pick_id")
    df = pd.read_parquet(out_path("bracket", "per_hollow.parquet"))
    L = ["| head | T (m) | upslope extent (m) | fill width (m) | " + " | ".join(ks) + " |", "|---|---|---|---|" + "---|" * len(ks)]
    piv = {k: df[df.model == k].set_index("pick_id") for k in ks}
    for pid in f.index:
        cells = []
        for k in ks:
            r = piv[k].loc[pid]
            cells.append(("none" if not np.isfinite(r.p_m) else f"{r.p_m:+.0f}") + f" ({int(r['class'])})")
        L.append(f"| {pid} | {f.T_m[pid]:.0f} | {f.upslope_extent_m[pid]:.0f} | {f.fill_width_m[pid]:.0f} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    s = open(src).read()
    for tag, fn in (("{{SLURM}}", slurm_table), ("{{CAPTIONS}}", captions_block), ("{{PERHOLLOW}}", per_hollow), ("{{CLASSES}}", classes), ("{{AS2}}", as2), ("{{ITER_SCF}}", lambda: iter_table("SCF")),
                    ("{{ITER_NSC}}", lambda: iter_table("NSC")), ("{{NSC_EVALS}}", nsc_evals), ("{{ITER_NSCL}}", lambda: iter_table("NSCL")), ("{{NSCL_EVALS}}", lambda: nsc_evals("NSCL")), ("{{SENS}}", sens), ("{{FIELD}}", field), ("{{V1V2}}", v1v2)):
        if tag in s:
            s = s.replace(tag, fn())
    s = s.replace("{{COREH}}", f"{COREH['total']:.1f}")
    left = re.findall(r"\{\{[A-Z_0-9]+\}\}", s)
    assert not left, left
    open(dst, "w").write(s)
    print(f"wrote {dst}: {len(s.splitlines())} lines")


if __name__ == "__main__":
    main()
