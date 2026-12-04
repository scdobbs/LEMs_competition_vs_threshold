#!/usr/bin/env python3
"""Addendum 29: fill the report's placeholders ({{GEOM}}, {{LISTED}}, {{CLASSES}}, {{H1}}, {{DELTA}}, {{DELTA_CSELF}}, {{CSELF}}, {{SCF_CSELF}},
{{PILOT_N0}}, {{PILOT_N1}}, {{PILOT_N2}}, {{PILOT_CAP}}, {{WHERE}}, {{LOST}}, {{PERHOLLOW}}, {{SLURM}}, {{CAPTIONS}}, {{COREH}}, {{PILOT_COREH}}) from
the run's files and the Slurm accounting of the job ids in $SCRATCH/lemcvt_jobs/a29/JOBS.txt. No computation.
usage: a29_assemble_report.py <draft.md> <report.md>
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
from a29_common import FIG_DIR, JOB_DIR, MODELS, PLAIN, PRIMARY, a28_path, out_path  # noqa: E402

TITLES = {"fig1_upper_hollow.png": "Figure 1. Does the new upper hollow capture the bowl above each head?", "fig2_too_high.png": "Figure 2 (the main figure). How often does each model start its channels too high?",
          "fig3_delta_vs_real_landscape.png": "Figure 3. Where does each model start relative to the real landscape in the same hollow?",
          "fig4_self_calibrated_threshold.png": "Figure 4. What does the self-calibrated threshold change?", "fig5_nonlinear_pilot.png": "Figure 5. Is there a steady nonlinear solution on the model's own network?",
          "fig6_clipped_cells.png": "Figure 6. Where are the cells at the slope limit?", "fig7_listed_hollows.png": "Figure 7. Why does the flow version miss part of the bowl in the listed hollows?"}
COREH: dict[str, float] = {}
ORDER = ["OBS"] + PRIMARY + [k for k in MODELS if k not in PRIMARY and k != "OBS"]
NETS = {"N0": "the lidar's network (control)", "N1": "the model's own first-pass network", "N2": "the second-pass network of the added variant"}
CLASS_NAMES = {"U_L": "upper hollow", "lower_fill": "lower fill", "polygon_buffer": "rest of the polygons' 20 m buffer", "near_channel": "within 20 m of a channel, outside those", "elsewhere": "elsewhere"}
# one line per listed hollow, written after looking at Figure 7 (see the report, section 3)
WHY: dict[int, str] = {
    9: "the outline is about twice as wide as the trough: the central trough drains to the line, the two flanks drain out through the polygon's sides",
    11: "the polygon runs 150 m along the slope to the south-west of the head; only the 40 m nearest the head drains to the line, the rest leaves through the long south side",
    14: "a single thread along the axis reaches the line; the broad upper part of the outline is on ground that sheds water out through both sides",
    23: "a 15 m wide polygon whose outline sits a few metres off the lidar's flow line: a third of it leaves the outline and comes back to the line (35 % after leaving)",
    24: "the head line crosses the polygon obliquely; the wedge to its north-east drains to it, the north-west half drains out through the west side",
    27: "the south-west edge leaves the outline and comes back (7 %); the north-east half drains out through the north-east side into the next valley",
    28: "the polygon is a 340 m arc wrapped round a spur; only its lowest tip drains to the head, the rest drains off the spur to other valleys. The geometric version counts 98 % because the whole arc lies on the upslope side of the line",
    30: "a narrow polygon set obliquely to the slope: the south-east half drains to the line, the north-west half drains out through the north-west side",
    31: "a two-lobed polygon: the east lobe's water leaves across the notch between the lobes and then reaches the line (51 % after leaving)",
    42: "a 110 m wide polygon lying across the slope with the head at its east corner; only the corner drains to the line, the rest drains out through the south side",
    53: "the head is at the north-east corner of a 150 m polygon; the near third drains to the line, the south-west two thirds drains out through the south-east side (3 % comes back)",
    56: "the head line is near the polygon's lower end; a wedge just above it drains to it, and the upper two thirds, crossed by a track bend visible in the hillshade, drains out through the sides",
    63: "the triangle just west of the line drains to it; the north-west arm of the polygon drains out through its south side",
    65: "the polygon runs 130 m along the slope north-west of the head, which is at its tip; almost none of it drains to the head line",
}


def score() -> dict:
    return load_json(out_path("score", "score.json"))


def slurm_table() -> str:
    ids, notes = [], {}
    for line in open(os.path.join(JOB_DIR, "JOBS.txt")):
        m = re.match(r"Submitted batch job (\d+)\s*(.*)", line.strip())
        if m:
            ids.append(m.group(1))
            notes[m.group(1)] = m.group(2)
    fields = "JobID,JobName%20,State,Elapsed,Timelimit,AllocCPUS,CPUTimeRAW,MaxRSS"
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
    pilot = sum(r["cpu_s"] for r in rows.values() if r["name"].startswith("a29_pilot")) / 3600
    COREH["total"], COREH["pilot"] = total, pilot
    lines = ["| job id | name | state | elapsed | limit | CPUs | core-h | MaxRSS | what |", "|---|---|---|---|---|---|---|---|---|"]
    for base in sorted(rows, key=lambda s: int(s.split("_")[0])):
        r = rows[base]
        lines.append(f"| {base} | {r['name']} | {r['state'].split()[0]} | {r['elapsed']} | {r['limit']} | {r['cpus']} | {r['cpu_s'] / 3600:.3f} | {r['rss']} | {notes.get(base, '')} |")
    lines.append("")
    lines.append(f"Core-hours used (sacct CPU time over every job): **{total:.2f}**, of which the nonlinear pilot {pilot:.2f} (the directive expected 8 to 15, worst case 45, guard 50) and everything else {total - pilot:.2f}.")
    return "\n".join(lines)


def captions_block() -> str:
    cap = load_json(out_path("post", "captions.json"))
    L = []
    for name in sorted(cap):
        c = cap[name]
        size = os.path.getsize(os.path.join(FIG_DIR, name)) / 1e6
        L.append(f"- **{TITLES.get(name, name)}** `figures/a29/{name}` ({size:.2f} MB)\n  - How to read: {c['how']}\n  - What it shows: {c['what']}")
    return "\n".join(L)


def geom() -> str:
    g = load_json(out_path("hollow", "geom.json"))
    s = g["summary"]

    def row(lab, q, unit="m²", pc=False):
        if pc:
            return f"| {lab} | {q['median']:.0%} | {q['q25']:.0%} to {q['q75']:.0%} |"
        return f"| {lab} | {q['median']:,.0f} {unit} | {q['q25']:,.0f} to {q['q75']:,.0f} |"

    L = ["| quantity (67 hollows) | median | middle half |", "|---|---|---|", row("polygon area (1 m cells)", s["polygon_cells"]), row("Addendum 28 strip", s["strip_cells"]), row("strip, share of the polygon", s["strip_share"], pc=True),
         row("upper hollow, flow version (U_L)", s["UL_cells"]), row("U_L, share of the polygon", s["UL_share"], pc=True), row("upper hollow, geometric version (U_G)", s["UG_cells"]),
         row("U_G, share of the polygon", s["UG_share"], pc=True), f"| U_L ÷ U_G | {s['UL_over_UG']['median']:.2f} | {s['UL_over_UG']['q25']:.2f} to {s['UL_over_UG']['q75']:.2f} |",
         row("lower fill (polygon less U_L)", s["lower_cells"]), row("head line length (the fill width at the head)", s["line_len_m"], "m"), row("upslope extent, to the head line (U_L)", s["extent_UL_m"], "m"),
         row("upslope extent of Addendum 28 (to the head cell, strip)", s["extent_a28_m"], "m")]
    return "\n".join(L)


def listed() -> str:
    g = load_json(out_path("hollow", "geom.json"))
    per = {q["pick_id"]: q for q in g["per_hollow"]}
    L = ["| head | polygon (m²) | strip | U_L | U_G | U_L ÷ U_G | head line (m) | polygon cells outside U_L whose flow reaches the head line after leaving the polygon | why |", "|---|---|---|---|---|---|---|---|---|"]
    for pid in g["listed"]:
        q = per[pid]
        rat = "–" if q["UL_over_UG"] is None else f"{q['UL_over_UG']:.2f}"
        L.append(f"| {pid} | {q['polygon_cells']:,} | {q['strip_cells']:,} ({q['strip_share']:.0%}) | {q['UL_cells']:,} ({q['UL_share']:.0%}) | {q['UG_cells']:,} ({q['UG_share']:.0%}) | {rat} | {q['line_len_m']:.0f} | "
                 f"{q['reach_line_after_leaving']:,} ({q['reach_line_after_leaving'] / q['polygon_cells']:.0%}) | {WHY.get(pid, '{{WHY_' + str(pid) + '}}')} |")
    return "\n".join(L)


def classes() -> str:
    t = score()
    L = ["| model | too high (flow version) | too high (geometric version) | too high with the Addendum 28 strip | at the mapped head | within the fill | retreated | median p (m) | middle half of p | no channel within 300 m | too-high share less the real landscape's | H-1 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in ORDER:
        q = t["models"][k]
        c = q["counts"]
        if k == "OBS":
            ex, v = "–", "reference"
        else:
            h = t["readings"]["H1"][k]
            ex = f"{h['excess']['UL_10']:+.2f}"
            v = ("holds" if h["holds"] else "does not hold") + (", robust" if h["robust"] else (", not robust" if h["holds"] else ""))
            if k in PRIMARY:
                v = f"**{v}**"
        L.append(f"| {PLAIN[k]} | **{c['1']}** | {q['UG']['counts']['1']} | {q['a28_strip_counts']['1']} | {c['2']} | {c['3']} | {c['4']} | {q['p']['median']:+.0f} | {q['p']['q25']:+.0f} to {q['p']['q75']:+.0f} | {q['n_no_channel']} | {ex} | {v} |")
    return "\n".join(L)


def h1() -> str:
    t = score()
    L = ["| model | flow version, 10 m (the reading) | geometric version, 10 m | flow version, 5 m | flow version, 15 m | holds | robust |", "|---|---|---|---|---|---|---|"]

    def cell(mm, ref, path):
        a, b = mm, ref
        for p in path:
            a, b = a[p], b[p]
        return f"{a['counts']['1']} against {b['counts']['1']} ({a['share_1'] - b['share_1']:+.2f})"

    for k in ORDER[1:]:
        h = t["readings"]["H1"][k]
        mm, ref = t["models"][k], t["models"]["OBS"]
        L.append(f"| {PLAIN[k]} | {cell(mm, ref, [])} | {cell(mm, ref, ['UG'])} | {cell(mm, ref, ['tol', '5'])} | {cell(mm, ref, ['tol', '15'])} | {'yes' if h['holds'] else 'no'} | {'yes' if h['robust'] else 'no'} |")
    for k in ("SCF", "NL1"):
        h = t["readings"]["H1_cself"][k]
        mm, ref = t["cself"][k], t["cself"]["OBS"]
        L.append(f"| {PLAIN[k]}, at the self-calibrated threshold (reported) | {cell(mm, ref, [])} | {cell(mm, ref, ['UG'])} | {cell(mm, ref, ['tol', '5'])} | {cell(mm, ref, ['tol', '15'])} | {'yes' if h['holds'] else 'no'} | "
                 f"{'yes' if h['robust'] else 'no'} |")
    return "\n".join(L)


def delta(key: str = "delta") -> str:
    t = score()
    d = t[key]
    L = ["| model | hollows compared (left out) | median Δ (m) | middle half | within 10 m / higher / lower | within 5 m / higher / lower | within 15 m / higher / lower | one start above the head line, the other not |",
         "|---|---|---|---|---|---|---|---|"]
    names = {"OBS_vs_OBS_at_C_star": "Real landscape at the self-calibrated threshold against itself at the field threshold (added)",
             "SCF_vs_OBS_at_C_star": "Linear split model (K and D held) at the self-calibrated threshold against the real landscape at the field threshold (added)",
             "NL1_vs_OBS_at_C_star": "Nonlinear split model, one pass, at the self-calibrated threshold against the real landscape at the field threshold (added)"}
    keys = [k for k in ORDER if k in d and k != "OBS"] + [k for k in d if k not in ORDER]
    for k in keys:
        q = d[k]
        b = q["bands"]
        L.append(f"| {names.get(k, PLAIN.get(k, k))} | {q['n']} ({q['n_left_out']}) | {q['median']:+.0f} | {q['q25']:+.0f} to {q['q75']:+.0f} | " + " | ".join(f"{b[w]['within']} / {b[w]['above']} / {b[w]['below']}" for w in ("10", "5", "15"))
                 + f" | {q['mixed']} |")
    return "\n".join(L)


def cself() -> str:
    t = score()
    cs = load_json(out_path("cself", "cself.json"))
    L = ["| model | threshold | heads found on its surface | channel cells | too high (flow / geometric) | at the mapped head | within the fill | retreated | median p (m) | middle half of p |", "|---|---|---|---|---|---|---|---|---|---|"]
    a28 = load_json(a28_path("bracket", "test.json"))
    for k in ("OBS", "SCF", "NL1"):
        for thr, src in (("field", t["models"]), ("self-calibrated", t["cself"])):
            q = src[k]
            c = q["counts"]
            if k == "SCF":
                it = (a28["selfcons"]["SCF"]["iterations"] if thr == "field" else cs["SCF"]["iterations"])[-1]
                nh, nm = it["n_heads"], it["n_mask"]
            else:
                e = cs[k]["C_star" if thr == "field" else "C_self"]
                nh, nm = e["n_heads"], e["n_mask"]
            L.append(f"| {PLAIN[k]} | {thr} | {nh} | {nm:,} | {c['1']} / {q['UG']['counts']['1']} | {c['2']} | {c['3']} | {c['4']} | {q['p']['median']:+.0f} | {q['p']['q25']:+.0f} to {q['p']['q75']:+.0f} |")
    return "\n".join(L)


def scf_cself() -> str:
    t = score()
    cs = load_json(out_path("cself", "cself.json"))
    bi = {q["iteration"]: q for q in t["SCF_cself_by_iteration"]}
    L = ["| iteration | heads | channel cells | share changed | misfit (m²) | too high / at head / within fill / retreated | median p (m) |", "|---|---|---|---|---|---|---|", "| 0 (start: the Addendum 23 network) | – | 20,995 | – | 416.0 | – | – |"]
    for q in cs["SCF"]["iterations"]:
        b = bi[q["iteration"]]
        c = b["counts"]
        L.append(f"| {q['iteration']} | {q['n_heads']} | {q['n_mask']:,} | {q['change']:.1%} | {q['mse_poly']:.1f} | {c['1']} / {c['2']} / {c['3']} / {c['4']} | {b['p_median']:+.0f} |")
    return "\n".join(L)


def pilot_table(tag: str) -> str:
    pj = load_json(out_path("pilot", "pilot.json"))
    if tag not in pj["networks"]:
        return f"(no solves for {tag})"
    L = ["| S_c | start | Newton | iterations | mass-balance error | interior hillslope cells at the clip | misfit inside the M&D polygon (m²) | wall (s) |", "|---|---|---|---|---|---|---|---|"]
    for r in pj["networks"][tag]["rows"]:
        L.append(f"| {r['S_c']:.6g} | {r['start']} | {'converged' if r['converged'] else 'not converged'} ({r['stop_reason']}) | {r['n_iter']} | {r['flux_rel_error']:+.1e} | {r['frac_clipped_interior']:.2%} | "
                 f"{r['mse_poly']:.1f} | {r['wall_s']:.0f} |")
    return "\n".join(L)


def where() -> str:
    pj = load_json(out_path("pilot", "pilot.json"))
    L = ["| network | S_c | which | interior cells at the clip | " + " | ".join(CLASS_NAMES[c] for c in pj["classes"]) + " | upper hollow + lower fill |", "|---|---|---|---|" + "---|" * (len(pj["classes"]) + 1)]
    for net in ("N0", "N1", "N2"):
        for lab, w in pj["networks"].get(net, {}).get("where", {}).items():
            cells = [f"{w['classes'][c]['count']:,}; {w['classes'][c]['share_of_clipped']:.1%} of the clipped on {w['classes'][c]['share_of_interior_area']:.1%} of the area; **{w['classes'][c]['enrichment']:.2f}**" for c in pj["classes"]]
            L.append(f"| {NETS[net]} | {w['S_c']:.6g} | {'lowest converged' if lab == 'lowest_converged' else 'S_c,1%'} | {w['n_clipped_interior']:,} ({w['share_clipped']:.2%}) | " + " | ".join(cells)
                     + f" | {w['hollows']['share_of_clipped']:.1%} on {w['hollows']['share_of_interior_area']:.1%}; **{w['hollows']['enrichment']:.2f}** |")
    return "\n".join(L)


def lost() -> str:
    pj = load_json(out_path("pilot", "pilot.json"))
    L = ["| network | S_c | hollows that lost channel cells | their share of the clipped cells | their share of the interior hillslope area | share of their cells clipped | other hollows | their share of the clipped cells | "
         "their share of the area | share of their cells clipped |", "|---|---|---|---|---|---|---|---|---|---|"]
    for net in ("N1", "N2"):
        for lab, w in pj["networks"].get(net, {}).get("where", {}).items():
            lo = w.get("lost_vs_other")
            if not lo:
                continue
            a, b = lo["lost"], lo["other"]
            L.append(f"| {NETS[net]} | {w['S_c']:.6g}{'' if lab == 'lowest_converged' else ' (S_c,1%)'} | {lo['n_hollows_lost']} | {a['share_of_clipped']:.1%} | {a['share_of_interior_area']:.1%} | {a['clipped_share_of_its_cells']:.1%} | "
                     f"{lo['n_hollows_other']} | {b['share_of_clipped']:.1%} | {b['share_of_interior_area']:.1%} | {b['clipped_share_of_its_cells']:.1%} |")
    return "\n".join(L)


def per_hollow() -> str:
    g = pd.DataFrame(load_json(out_path("hollow", "geom.json"))["per_hollow"]).set_index("pick_id")
    df = pd.read_parquet(out_path("score", "per_hollow.parquet"))
    cols = [(k, "C_star") for k in ORDER] + [(k, "C_self") for k in ("OBS", "SCF", "NL1")]
    piv = {c: df[(df.model == c[0]) & (df.threshold == c[1])].set_index("pick_id") for c in cols}
    head = "| head | polygon | strip | U_L | U_G | T | extent | " + " | ".join(f"{k}{'' if thr == 'C_star' else ' @C_self'}" for k, thr in cols) + " |"
    L = [head, "|" + "---|" * (7 + len(cols))]
    for pid in g.index:
        cells = []
        for c in cols:
            r = piv[c].loc[pid]
            ref = piv[("OBS", c[1])].loc[pid]
            p = "none" if not np.isfinite(r.p_m) else f"{r.p_m:+.0f}"
            dl = "" if c[0] == "OBS" else (", Δ –" if not (np.isfinite(r.p_m) and np.isfinite(ref.p_m)) else f", Δ {r.p_m - ref.p_m:+.0f}")
            cells.append(f"{p} ({int(r['class'])}{dl})")
        L.append(f"| {pid} | {g.polygon_cells[pid]:,} | {g.strip_cells[pid]:,} | {g.UL_cells[pid]:,} | {g.UG_cells[pid]:,} | {g.T_m[pid]:.0f} | {g.extent_UL_m[pid]:.0f} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    s = open(src).read()
    for tag, fn in (("{{SLURM}}", slurm_table), ("{{CAPTIONS}}", captions_block), ("{{GEOM}}", geom), ("{{LISTED}}", listed), ("{{CLASSES}}", classes), ("{{H1}}", h1), ("{{DELTA}}", delta),
                    ("{{DELTA_CSELF}}", lambda: delta("delta_cself")), ("{{CSELF}}", cself), ("{{SCF_CSELF}}", scf_cself), ("{{PILOT_N0}}", lambda: pilot_table("N0")), ("{{PILOT_N1}}", lambda: pilot_table("N1")),
                    ("{{PILOT_N2}}", lambda: pilot_table("N2")), ("{{PILOT_CAP}}", lambda: pilot_table("N1_cap")), ("{{WHERE}}", where), ("{{LOST}}", lost), ("{{PERHOLLOW}}", per_hollow)):
        if tag in s:
            s = s.replace(tag, fn())
    if "{{COREH}}" in s or "{{PILOT_COREH}}" in s:
        if not COREH:
            slurm_table()
        s = s.replace("{{COREH}}", f"{COREH['total']:.1f}").replace("{{PILOT_COREH}}", f"{COREH['pilot']:.1f}")
    left = re.findall(r"\{\{[A-Za-z_0-9]+\}\}", s)
    assert not left, left
    open(dst, "w").write(s)
    print(f"wrote {dst}: {len(s.splitlines())} lines")


if __name__ == "__main__":
    main()
