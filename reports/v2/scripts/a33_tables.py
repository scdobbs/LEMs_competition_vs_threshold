#!/usr/bin/env python3
"""Addendum 33: the report's tables as markdown, from the run's stored output (formatting only; the one derived number is the
share of uplift that a value of R corresponds to on a steady AD surface, R / (1 + R)). Writes <A33 run>/post/tables.md.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a23_common import load_json  # noqa: E402
from a33_common import DXS, PLAIN, out_path  # noqa: E402


def g3(x: float | None) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    if np.isposinf(x):
        return "infinite"
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:.3g}"


def share(r: float) -> str:
    return f"{100 * r / (1 + r):.2f} %"


def main() -> None:
    ru = load_json(out_path("heads", "rules.json"))
    sc = load_json(out_path("heads", "score.json"))
    mis = load_json(out_path("heads", "misfit.json"))
    bands = load_json(out_path("heads", "bands.json"))
    per = pd.read_parquet(out_path("heads", "per_hollow.parquet"))
    md, nets = sc["models"], ru["networks"]
    L: list[str] = []
    pc = ru["percentiles"]
    L += ["TABLE calibration", "", "| quantity | value | the share of uplift it corresponds to on a steady AD surface, R / (1 + R) |", "|---|---|---|"]
    for lab, k in (("5th percentile", "p5"), ("25th percentile", "p25"), ("**R_cal (median)**", "p50"), ("75th percentile", "p75"), ("95th percentile", "p95")):
        L.append(f"| {lab} | {g3(pc[k])} | {share(pc[k])} |")
    L += ["", f"heads with a value {ru['n_heads_defined']}; undefined {ru['heads_undefined']}; infinite {ru['heads_infinite']}", "",
          "TABLE spacings", "", "| AD model fitted at | K ÷ K₀ | D (m²/yr) | R_cal with this K and D | upstream maximum of R on the model's own surface at the mapped heads: median (middle half) | R_cal ÷ that median | "
          "share of head blocks where the model's own value reaches R_cal |", "|---|---|---|---|---|---|---|"]
    for dx in (1,) + DXS:
        o = ru["fits"][str(dx)]
        m = o["MR_at_heads_on_own_surface"]
        L.append(f"| {dx} m | {o['K_over_K0']:.2f} | {o['D']:.5f} | {g3(o['R_cal'])} | {g3(m['median'])} ({g3(m['q25'])} to {g3(m['q75'])}) | {o['R_cal_over_own_median']:.2f} | {o['share_of_heads_own_MR_at_least_R_cal']:.2f} |")

    def crow(k: str) -> str:
        s = md[k]
        c = s["counts"]
        th = s.get("too_high")
        ex = "–" if th is None else f"{th['excess']['5']:+.2f} / **{th['excess']['10']:+.2f}** / {th['excess']['15']:+.2f} (against: {PLAIN[th['against']]}, {th['class1_ref']} of 67)"
        return f"| {PLAIN[k]} | **{c['1']}** | {c['2']} | {c['3']} | {c['4']} | {s['p']['median']:+.0f} | {s['p']['q25']:+.0f} to {s['p']['q75']:+.0f} | {s['n_no_channel']} | {ex} |"

    def drow(k: str) -> str:
        d = md[k]["delta"]
        b = d["bands"]
        return (f"| {PLAIN[k]} | {PLAIN[d['against']]} | {d['n']} ({d['n_left_out']}) | {d['median']:+.0f} | {d['q25']:+.0f} to {d['q75']:+.0f} | "
                + " | ".join(f"{b[w]['within']} / {b[w]['above']} / {b[w]['below']}" for w in ("5", "10", "15")) + f" | {d['mixed']} |")
    chead = ["| surface and rule | too high | at the mapped head | within the fill | retreated | median p (m) | middle half of p | no channel within 300 m | too-high share less the real landscape's under the same rule "
             "(5 m / 10 m / 15 m tolerance) |", "|---|---|---|---|---|---|---|---|---|"]
    dhead = ["| surface and rule | compared with | hollows compared (left out) | median Δ (m) | middle half | within 5 m / higher / lower | within 10 m / higher / lower | within 15 m / higher / lower | "
             "one start above the head line, the other not |", "|---|---|---|---|---|---|---|---|---|"]
    main_rows = ["OBS", "OBSR", "AD1", "ADR", "ADAS", "SCF", "NL1", "NLS"]
    sens_rows = ["OBS453", "OBSR25", "OBSR75", "ADR25", "ADR75", "ADAS453"] + [f"{p}_dx{dx}" for dx in DXS for p in ("AD1", "ADR", "ADR25", "ADR75")]
    L += ["", "TABLE classes", ""] + chead + [crow(k) for k in main_rows]
    L += ["", "TABLE classes sensitivity", ""] + chead + [crow(k) for k in sens_rows]
    L += ["", "TABLE delta", ""] + dhead + [drow(k) for k in main_rows if "delta" in md[k]]
    L += ["", "TABLE delta sensitivity", ""] + dhead + [drow(k) for k in sens_rows if "delta" in md[k]]
    L += ["", "TABLE bands", "", "| points | inside M&D's Table 1 band | below it | above it | inside the same-width band centred on the mapped heads | below it | above it | zero slope (under 0.005) | no channel within 300 m |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k in ["heads"] + main_rows + ["OBS453", "ADAS453"]:
        q = bands["rows"][k]
        a, b = q["table1"], q["centred"]
        L.append(f"| {PLAIN[k]} | {a['inside']} ({a['inside'] / 67:.2f}) | {a['below']} | {a['above']} | {b['inside']} ({b['inside'] / 67:.2f}) | {b['below']} | {b['above']} | {len(q['zero_slope_heads'])} | {len(q['no_channel_heads'])} |")

    def mrow(k: str, kind: str = "seeds") -> str:
        q = mis[k][kind]
        a, o = q["primary"], q["other_direction"]
        src = "its own heads" if a["source"] == "model" else "the mapped heads"
        return (f"| {PLAIN[k]} | {q['n_model_heads']:,} | {src} | {a['n_pairs']:,} | {a['n_no_partner']} | {a['H_m2']:,.0f} | **{a['rms_m']:.0f}** | {a['median_m']:.0f} ({a['q25_m']:.0f} to {a['q75_m']:.0f}) | {a['n_partners_used']} | "
                f"{o['rms_m']:.0f} / {o['median_m']:.0f} ({o['n_no_partner']} without a partner) |")
    mhead = ["| surface and rule | heads inside the study area | source set | pairs | source heads without a partner | H (m²) | root of H (m) | median distance (middle half) (m) | distinct partners used | "
             "other direction: root / median (m) |", "|---|---|---|---|---|---|---|---|---|---|"]
    m_main = ["OBS", "OBS453", "OBSR", "AD1", "ADR", "ADAS", "AD1_dx2", "AD1_dx4", "AD1_dx8", "ADR_dx2", "ADR_dx4", "ADR_dx8", "SCF", "NL1", "NLS"]
    L += ["", "TABLE misfit", ""] + mhead + [mrow(k) for k in m_main]
    L += ["", "TABLE misfit sensitivity", ""] + mhead + [mrow(k) for k in ("OBSR25", "OBSR75", "ADR25", "ADR75", "ADAS453")]
    L += ["", "TABLE misfit upper ends", ""] + mhead + [mrow(k, "tops") for k in m_main]
    m1 = sc["readings"]["M1"]
    L += ["", "TABLE M1", "", "| surface and rule | H (m²) | the real landscape's H under the same rule (m²) | ratio | needed | met |", "|---|---|---|---|---|---|"]
    for k, v in m1["AD"].items():
        L.append(f"| {PLAIN[k]} | {v['H']:,.0f} | {v['H_ref']:,.0f} ({PLAIN[v['against']]}) | **{v['ratio']:.2f}** | at least 2 | {'yes' if v['ok'] else 'no'} |")
    for k, v in m1["split"].items():
        L.append(f"| {PLAIN[k]} | {v['H']:,.0f} | {v['H_ref']:,.0f} ({PLAIN['OBS']}) | **{v['ratio']:.2f}** | at most 1.5 | {'yes' if v['ok'] else 'no'} |")
    L += ["", "TABLE head counts", "", "| surface and rule | threshold | heads the rule finds (domain) | heads inside the study area | upper ends of the channel set (domain) | channel cells (domain) |", "|---|---|---|---|---|---|"]
    for k in sc["order"]:
        q = nets[k]
        L.append(f"| {PLAIN[k]} | {g3(q['threshold'])} | {'–' if q['n_heads_rule'] is None else format(q['n_heads_rule'], ',')} | {q['n_seeds_study_area']:,} | {q['n_tops']:,} | {q['n_mask']:,} |")
    piv = per.pivot(index="pick_id", columns="model", values="p_m")
    cls = per.pivot(index="pick_id", columns="model", values="class")
    dlt = per.pivot(index="pick_id", columns="model", values="delta_m")
    cn = {1: "too high", 2: "at the head", 3: "within the fill", 4: "retreated"}
    hd = pd.DataFrame(ru["per_head"]).set_index("pick_id")

    def f1(v: float) -> str:
        return "–" if pd.isna(v) else f"{v:+.0f}"
    L += ["", "TABLE per hollow", "", "| hollow | upstream maximum of R at the head block (lidar) | real landscape p, area × slope² rule (m) | real landscape p, incision-to-diffusion rule | AD model p, share-of-uplift rule (class; Δ) | "
          "AD model p, incision-to-diffusion rule (class; Δ) | AD model p, area × slope² rule (class; Δ) |", "|---|---|---|---|---|---|---|"]
    for pid in piv.index:
        L.append(f"| {pid} | {g3(float(hd.MR[pid]))} | {f1(piv.OBS[pid])} | {f1(piv.OBSR[pid])} | " + " | ".join(f"{f1(piv[k][pid])} ({cn[int(cls[k][pid])]}; {f1(dlt[k][pid])})" for k in ("AD1", "ADR", "ADAS")) + " |")
    L += ["", f"readings {sc['readings']}"]
    open(out_path("post", "tables.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
