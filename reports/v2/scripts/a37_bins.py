#!/usr/bin/env python3
"""Addendum 37, paste a37-3 item 3 (a diagnostic, no new solve): the channel steepness ratio in drainage-area bins.

For Hergarten's fix with linear diffusion (Addendum 36's stored surfaces) and with nonlinear creep (this addendum's surfaces), both
A_c, on every grid whose nonlinear surface reached S_c 0.50, and the 1 m A_c = 5,000 m2 surface of item 1 at its last accepted S_c:
the same fixed-concavity form as Table 1 (a36_common.steepness: exp(mean(ln S + m ln A)) / k_s on study-area cells that are not
held, S the drop to the D8 receiver over the flow length, cells with S <= 0 dropped and counted), on the cells with A >= A_c, in the
bins A_c to 1e4, 1e4 to 3e4, 3e4 to 1e5 and >= 1e5 m2 (lower edge included, upper edge excluded). For A_c = 10,000 m2 the first bin
is empty by construction. Check: the three upper bins pooled give Table 1's ratio (measure/dx<d>.json).

usage: a37_bins.py   ->  <run>/post/bins.json, bins.md
"""
from __future__ import annotations

import math
import os
from typing import Any

import numpy as np

from a36_common import receiver_drop
from a37_common import M, MODELS, S_C, SPACINGS, a36_out, dump, field_values, json_ready, load_grid, load_json, out_path

EDGES = (1.0e4, 3.0e4, 1.0e5)
PAIRS = (("A5_5000", "H5000", 5000.0), ("A5_10000", "H10000", 10000.0))
EXTRA_1M = ("H5000",)                              # paste a37-3: the 1 m run of item 1 is reported whatever S_c it reached


def bin_names(Ac: float) -> list[str]:
    return [f"{Ac:,.0f} to 10,000", "10,000 to 30,000", "30,000 to 100,000", "100,000 and over"]


def binned(Z: np.ndarray, G: dict[str, Any], Ac: float, ks_ref: float) -> dict[str, Any]:
    S, ok = receiver_drop(Z, G)
    base = ok & G["poly"] & ~G["fixed"] & (G["A"] >= Ac)
    A = G["A"]
    lo = [Ac, *EDGES]
    hi = [*EDGES, math.inf]
    out: dict[str, Any] = {"bins": []}
    pooled: list[np.ndarray] = []
    for k, (a0, a1) in enumerate(zip(lo, hi)):
        sel = base & (A >= a0) & (A < a1)
        s, a = S[sel], A[sel]
        pos = s > 0
        row: dict[str, Any] = {"A_lo": a0, "A_hi": None if math.isinf(a1) else a1, "n_cells": int(sel.sum()), "n_nonpositive": int((~pos).sum()), "ratio": None}
        if pos.sum() >= 3:
            lk = np.log(s[pos]) + M * np.log(a[pos])
            row |= {"ratio": float(np.exp(lk.mean())) / ks_ref, "ratio_median": float(np.median(s[pos] * a[pos] ** M)) / ks_ref, "ln_sd": float(lk.std())}
            if k >= 1:
                pooled.append(lk)
        out["bins"].append(row)
    out["ratio_A_ge_1e4"] = float(np.exp(np.concatenate(pooled).mean())) / ks_ref if pooled else None
    return out


def main() -> None:
    ks_ref = field_values()["ks"]
    rec: dict[str, Any] = {"edges_m2": list(EDGES), "ks_ref": ks_ref, "S_c": S_C, "rows": []}
    for d in SPACINGS:
        G = load_grid(d)
        S36 = np.load(a36_out("fit", f"dx{d}_surfaces.npz"))
        meas = load_json(out_path("measure", f"dx{d}.json"))["rows"]
        for lin, non, Ac in PAIRS:
            sub = "solve2" if os.path.exists(out_path("solve2", f"{non}_dx{d}.json")) else "solve"
            jp, lp = out_path(sub, f"{non}_dx{d}.json"), out_path(sub, f"{non}_dx{d}_last.npz")
            r = load_json(jp) if os.path.exists(jp) else None
            reached = bool(r and r.get("reached_target"))
            use_non = reached or (d == 1 and non in EXTRA_1M and r is not None)
            if not use_non:
                print(f"{d} m, A_c {Ac:g}: the nonlinear run did not reach S_c {S_C} ({'no record' if r is None else 'last accepted ' + format(r['last_accepted_S_c'], '.3g')}); left out with its linear pair", flush=True)
                continue
            b_lin = binned(S36[lin].astype(float), G, Ac, ks_ref)
            L = np.load(lp)
            b_non = binned(L["Z"].astype(float), G, Ac, ks_ref)
            for key, b in ((lin, b_lin), (non, b_non)):
                t1 = meas[key]["steepness"]["ratio"]
                assert abs(b["ratio_A_ge_1e4"] / t1 - 1) < 1e-9, (key, d, b["ratio_A_ge_1e4"], t1)       # the pooled upper bins are Table 1's ratio
            row = {"dx": d, "A_c": Ac, "linear_key": lin, "nonlinear_key": non, "nonlinear_S_c": float(L["S_c"]), "nonlinear_at_target": reached, "linear": b_lin, "nonlinear": b_non,
                   "nonlinear_over_linear": [(n_["ratio"] / l_["ratio"] if (n_["ratio"] and l_["ratio"]) else None) for l_, n_ in zip(b_lin["bins"], b_non["bins"])],
                   "nonlinear_minus_linear": [(n_["ratio"] - l_["ratio"] if (n_["ratio"] and l_["ratio"]) else None) for l_, n_ in zip(b_lin["bins"], b_non["bins"])]}
            rec["rows"].append(row)
            print(f"{d} m, A_c {Ac:g} (nonlinear at S_c {row['nonlinear_S_c']:.3g}): linear " + ", ".join("-" if q["ratio"] is None else f"{q['ratio']:.3f}" for q in b_lin["bins"]) + "; nonlinear "
                  + ", ".join("-" if q["ratio"] is None else f"{q['ratio']:.3f}" for q in b_non["bins"]) + "; cells " + ", ".join(f"{q['n_cells']:,}" for q in b_lin["bins"]), flush=True)
    dump(json_ready(rec), out_path("post", "bins.json"))

    def f(x: float | None, sign: bool = False) -> str:
        return "no cells" if x is None else (f"{x:+.2f}" if sign else f"{x:.2f}")

    Lm: list[str] = ["**Table 7.**\n"]
    for lin, non, Ac in PAIRS:
        names = bin_names(Ac)
        Lm.append(f"A_c = {Ac:,.0f} m²\n")
        Lm.append("| δ (m) | creep law | " + " | ".join(f"{n} m²" for n in names) + " | all cells with A ≥ 10,000 m² (Table 1) | cells per bin (cells with S ≤ 0 dropped) |")
        Lm.append("|" + "---|" * 8)
        for row in [q for q in rec["rows"] if q["A_c"] == Ac]:
            for lab, b in (("linear diffusion", row["linear"]), ("nonlinear creep" + ("" if row["nonlinear_at_target"] else f" (S_c {row['nonlinear_S_c']:.3g})"), row["nonlinear"])):
                Lm.append(f"| {row['dx']} | {lab} | " + " | ".join(f(q["ratio"]) for q in b["bins"]) + f" | {f(b['ratio_A_ge_1e4'])} | " + "; ".join(f"{q['n_cells']:,} ({q['n_nonpositive']:,})" for q in b["bins"]) + " |")
            Lm.append(f"| {row['dx']} | nonlinear − linear | " + " | ".join(f(v, True) for v in row["nonlinear_minus_linear"]) + f" | {f(row['nonlinear']['ratio_A_ge_1e4'] - row['linear']['ratio_A_ge_1e4'], True)} | |")
        Lm.append("")
    open(out_path("post", "bins.md"), "w").write("\n".join(Lm) + "\n")
    print("\n".join(Lm))


if __name__ == "__main__":
    _ = MODELS
    main()
