#!/usr/bin/env python3
"""Addendum 32: the report's tables as markdown, from the run's stored output (no computation beyond formatting).
Writes <A32 run>/post/tables.md. usage: a32_tables.py
"""
from __future__ import annotations

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a23_common import load_json  # noqa: E402
from a32_common import RUN_NAME, out_path  # noqa: E402

VERDICT = {"converged": "converged", "accepted_flagged": "**accepted and flagged**", "failed": "**failed**"}


def pct(x: float | None, nd: int = 2) -> str:
    return "–" if x is None else f"{100 * x:.{nd}f}%"


def main() -> None:
    rec = load_json(out_path("loop", f"{RUN_NAME}.json"))
    rows = pd.read_parquet(out_path("loop", f"{RUN_NAME}_rows.parquet"))
    P = list(rec["passes"])
    L: list[str] = []
    L += ["TABLE per pass", "", "| pass | heads by the rule | channel cells traced | removed by the minimum-area rule (inside the study area) | channel cells solved on (kept / gained) | upper ends | share changed | solve | Newton iterations | "
          "relative residual | mass-balance error | largest last update (m) | misfit inside the study area (m²) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for q in P:
        L.append(f"| {q['pass']} | {'–' if q['n_heads_rule'] is None else q['n_heads_rule']} | {q['n_raw']:,} | {q['n_removed_min_area']:,} ({q['n_removed_min_area_study_area']:,}) | {q['n_mask']:,} ({q['n_kept']:,} / {q['n_gained']:,}) | "
                 f"{q['n_tops']} | {pct(q['change'])} | {VERDICT[q['verdict']]}{' (retry)' if q['attempt'] == 2 else ''} | {q['n_newton']} | {q['rel_residual']:.1e} | {q['flux_rel_error']:+.1e} | "
                 f"{'–' if q['last_update_max_abs_m'] is None else format(q['last_update_max_abs_m'], '.1e')} | {q['mse_poly']:.1f} |")
    if "stopped_pass" in rec:
        q = rec["stopped_pass"]
        L.append(f"| {q['pass']} (stopped: {q['stop']}) | {q['n_heads_rule']} | {q['n_raw']:,} | {q['n_removed_min_area']:,} ({q['n_removed_min_area_study_area']:,}) | {q['n_mask']:,} ({q['n_kept']:,} / {q['n_gained']:,}) | {q['n_tops']} | "
                 f"{pct(q['change'])} | – | – | – | – | – | – |")
    L += ["", "TABLE limit", "", "| pass | study area: hillslope cells at the limit (share of interior hillslope cells) | study area: valley-floor cells at the limit (share of interior floor cells) | study area: all (share of interior cells) | "
          "domain: hillslope | domain: valley floor | domain: all |", "|---|---|---|---|---|---|---|"]
    for q in P:
        s, d = q["limit"]["study_area"], q["limit"]["domain"]
        L.append(f"| {q['pass']} | {s['n_limit_hillslope']:,} (**{pct(s['share_hillslope'])}**) | {s['n_limit_floor']:,} ({pct(s['share_floor'])}) | {s['n_limit']:,} ({pct(s['share_all'])}) | {d['n_limit_hillslope']:,} ({pct(d['share_hillslope'])}) | "
                 f"{d['n_limit_floor']:,} ({pct(d['share_floor'])}) | {d['n_limit']:,} ({pct(d['share_all'])}) |")
    cp = out_path("post", "control.json")
    if os.path.exists(cp):
        c = load_json(cp)
        s, d = c["study_area"], c["domain"]
        L.append(f"| control (the lidar's network without the rule, Addendum 29) | {s['n_limit_hillslope']:,} (**{pct(s['share_hillslope'])}**) | {s['n_limit_floor']:,} ({pct(s['share_floor'])}) | {s['n_limit']:,} ({pct(s['share_all'])}) | "
                 f"{d['n_limit_hillslope']:,} ({pct(d['share_hillslope'])}) | {d['n_limit_floor']:,} ({pct(d['share_floor'])}) | {d['n_limit']:,} ({pct(d['share_all'])}) |")
    L += ["", "TABLE solves", "", "| pass | attempt | S_c | start | outcome | Newton stop | iterations | relative residual | mass-balance error | largest last update (m) | interior cells at the limit | misfit (m²) | wall (s) | job |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows.to_dict("records"):
        lu = r.get("last_update_max_abs_m")
        L.append(f"| {r['pass']} | {r['attempt']} | {r['key']} | {r['start']} | {VERDICT[r['verdict']]} | {r['stop_reason']} | {r['n_iter']} | {r['rel_residual']:.1e} | {r['flux_rel_error']:+.1e} | "
                 f"{'–' if lu is None or pd.isna(lu) else format(lu, '.1e')} | {pct(r['frac_clipped_interior'])} | {r['mse_poly']:.1f} | {r['wall_s']:.0f} | {r['job']} |")
    L += ["", f"status {rec['status']}; scored pass {rec.get('scored_pass')}; cycle {rec.get('cycle_length')}; solves {len(rows)}; core-h of solves {rows.wall_s.sum() / 3600:.2f}"]
    sp = out_path("score", "score.json")
    if os.path.exists(sp):
        sc = load_json(sp)
        md, plain = sc["models"], sc["plain"]
        ref = md["OBS"]
        L += ["", "TABLE classes", "", "| model | too high | at the mapped head | within the fill | retreated | median p (m) | middle half of p | no channel within 300 m | too-high share less the real landscape's (5 m / 10 m / 15 m tolerance) |",
              "|---|---|---|---|---|---|---|---|---|"]
        order = ["OBS", "AD1", "SCF", "NL1", RUN_NAME]

        def crow(name: str, s: dict) -> str:
            c = s["counts"]
            ex = "–" if s is ref else " / ".join(f"{s['tol'][t]['share_1'] - ref['tol'][t]['share_1']:+.2f}" if t != "10" else f"**{s['share_1'] - ref['share_1']:+.2f}**" for t in ("5", "10", "15"))
            return (f"| {name} | **{c['1']}** | {c['2']} | {c['3']} | {c['4']} | {s['p']['median']:+.0f} | {s['p']['q25']:+.0f} to {s['p']['q75']:+.0f} | {s['n_no_channel']} | {ex} |")
        for k in order:
            L.append(crow(plain[k], md[k]))
        L.append(crow("Nonlinear split model, self-consistent: the network found on the scored surface (descriptive)", sc["next_network"]))
        L += ["", "TABLE delta", "", "| model | hollows compared (left out) | median Δ (m) | middle half | within 5 m / higher / lower | within 10 m / higher / lower | within 15 m / higher / lower | one start above the head line, the other not |",
              "|---|---|---|---|---|---|---|---|"]

        def drow(name: str, d: dict) -> str:
            b = d["bands"]
            return (f"| {name} | {d['n']} ({d['n_left_out']}) | {d['median']:+.0f} | {d['q25']:+.0f} to {d['q75']:+.0f} | " + " | ".join(f"{b[w]['within']} / {b[w]['above']} / {b[w]['below']}" for w in ("5", "10", "15")) + f" | {d['mixed']} |")
        for k in order[1:]:
            L.append(drow(plain[k], md[k]["delta"]))
        L.append(drow("Nonlinear split model, self-consistent: the network found on the scored surface (descriptive)", sc["next_network"]["delta"]))
        L += ["", "TABLE by pass", "", "| pass | channel cells | too high / at head / within fill / retreated | median p (m) | median Δ (m) | within 5 / 10 / 15 m | no channel |", "|---|---|---|---|---|---|---|"]
        for q in sc["by_pass"]:
            c = q["counts"]
            L.append(f"| {q['pass']} | {q['n_mask']:,} | {c['1']} / {c['2']} / {c['3']} / {c['4']} | {q['p_median']:+.0f} | {q['delta_median']:+.0f} | {q['within_5']} / {q['within_10']} / {q['within_15']} | {q['n_no_channel']} |")
        L += ["", "TABLE head areas", "", "| network | upper ends (inside the study area) | 1 m D8 area at the upper ends inside the study area: median (m²) | middle half | share under 1.05 A_min |", "|---|---|---|---|---|"]
        ha = sc["head_areas"]
        names = {"OBS": plain["OBS"], "SCF": plain["SCF"], "NL1": plain["NL1"], RUN_NAME: plain[RUN_NAME], RUN_NAME + "_next": "the same, the network found on the scored surface", RUN_NAME + "_pass0": "pass 0 (the lidar's network with the minimum-area rule)"}
        mh = ha["mapped_heads_head_cell"]
        L.append(f"| The 67 mapped heads (head cell, Addendum 28) | 67 | {mh['median']:.0f} | {mh['q25']:.0f} to {mh['q75']:.0f} | – |")
        for k, nm in names.items():
            a = ha[k]
            L.append(f"| {nm} | {a['n_tops']} ({a['n_tops_study_area']}) | {a['study_area']['median']:.0f} | {a['study_area']['q25']:.0f} to {a['study_area']['q75']:.0f} | {pct(a['share_under_1p05_A_min_study_area'], 0)} |")
        L += ["", "TABLE bands", "", open(out_path("score", "bands.md")).read()]
        per = pd.read_parquet(out_path("score", "per_hollow.parquet"))
        piv = per.pivot(index="pick_id", columns="model", values="p_m")
        cls = per.pivot(index="pick_id", columns="model", values="class")
        L += ["", "TABLE per hollow", "", "| hollow | real landscape p (m) | nonlinear one-pass p | nonlinear self-consistent p | class | Δ against the real landscape (m) | linear self-consistent Δ | nonlinear one-pass Δ |", "|---|---|---|---|---|---|---|---|"]
        cname = {1: "too high", 2: "at the head", 3: "within the fill", 4: "retreated"}

        def f1(v: float) -> str:
            return "–" if pd.isna(v) else f"{v:+.0f}"
        for pid in piv.index:
            o = piv.OBS[pid]
            L.append(f"| {pid} | {f1(o)} | {f1(piv.NL1[pid])} | {f1(piv[RUN_NAME][pid])} | {cname[int(cls[RUN_NAME][pid])]} | {f1(piv[RUN_NAME][pid] - o)} | {f1(piv.SCF[pid] - o)} | {f1(piv.NL1[pid] - o)} |")
        L += ["", f"readings {sc['readings']}"]
    open(out_path("post", "tables.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:60]), flush=True)


if __name__ == "__main__":
    main()
