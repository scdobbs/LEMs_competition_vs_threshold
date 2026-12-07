#!/usr/bin/env python3
"""Follow-up to Addendum 33 (7 Dec): hit rate and accuracy of each surface's channel heads against the 67 mapped heads, from
the stored output of the Addendum 33 run (no model solve). Rules, fixed here before any result was looked at:

  1. Hit rate at X: the share of the 67 mapped heads with at least one of the surface's heads within X m by flow-path distance.
  2. Accuracy at X: the share of the surface's heads inside the M&D study area that are within X m of at least one mapped
     head. A head whose path never meets a mapped head's path (infinite distance) counts as not within X.
  3. X = 50 m (primary); 25 m and 100 m (sensitivities). "Within" is distance <= X.
  4. Carried over unchanged from Addendum 33: the number of heads inside the study area and the all-heads misfit (root of H
     and the median pair distance), read from misfit.json and checked against the stored distance matrix.

Heads, the study-area rule and the distance are Addendum 33's: dist_<row>.npy[i, j] is the flow-path distance on the lidar's
1 m D8 from head i of the surface (inside the study area) to mapped head j, down from each to where their paths first meet.
Writes <A33 run>/hitrate/{table.json, table.md, caption.json} and reports/v2/figures/a33b/fig1_hit_rate_accuracy.png.
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a23_common import dump, load_json  # noqa: E402
from a33_common import PLAIN, out_path, pair_misfit  # noqa: E402

X_PRIMARY, X_SENS = 50.0, (25.0, 100.0)
XS = (25.0, 50.0, 100.0)
MAIN = ["OBS", "AD1", "ADR", "ADAS", "SCF", "NL1", "NLS"]
SENS = ["OBS453"] + [f"{p}_dx{dx}" for p in ("AD1", "ADR") for dx in (2, 4, 8)]
N_MAPPED = 67
FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures", "a33b")
SHORT = {"OBS": "Real landscape,\narea × slope² rule", "AD1": "AD model,\nshare-of-uplift rule", "ADR": "AD model,\nincision-to-diffusion rule", "ADAS": "AD model,\narea × slope² rule",
         "SCF": "Linear split model,\nself-consistent", "NL1": "Nonlinear split model,\none pass", "NLS": "Nonlinear split model,\none pass, minimum-area rule"}
COL = {"OBS": "0.35", "AD1": "#9ecae1", "ADR": "#1f78b4", "ADAS": "#08306b", "SCF": "#b2182b", "NL1": "#ef8a62", "NLS": "#f4a582"}
MARK = {"OBS": "*", "AD1": "o", "ADR": "o", "ADAS": "o", "SCF": "s", "NL1": "s", "NLS": "D"}


def rates(Dm: np.ndarray) -> dict[str, dict[str, float | int]]:
    """Dm[surface head, mapped head]. Rules 1 and 2 of the module docstring."""
    assert Dm.ndim == 2 and Dm.shape[1] == N_MAPPED
    near_mapped = Dm.min(axis=0) if Dm.shape[0] else np.full(N_MAPPED, np.inf)   # for each mapped head, its nearest surface head
    near_model = Dm.min(axis=1)                                                    # for each surface head, its nearest mapped head (inf: no shared path)
    out = {}
    for x in XS:
        hit, ok = int(np.sum(near_mapped <= x)), int(np.sum(near_model <= x))
        out[f"{x:.0f}"] = {"mapped_hit": hit, "hit_rate": hit / N_MAPPED, "heads_within": ok, "accuracy": ok / Dm.shape[0] if Dm.shape[0] else float("nan")}
    return out


def main() -> None:
    mis = load_json(out_path("heads", "misfit.json"))
    rows: dict[str, dict] = {}
    for code in MAIN + SENS:
        Dm = np.load(out_path("heads", f"dist_{code}.npy"))
        s = mis[code]["seeds"]
        assert Dm.shape == (s["n_model_heads"], N_MAPPED), f"{code}: the stored distance matrix does not match misfit.json"
        a = pair_misfit(Dm.astype(float), s["primary"]["source"])
        assert abs(a["rms_m"] - s["primary"]["rms_m"]) < 0.01 and abs(a["median_m"] - s["primary"]["median_m"]) < 0.01, f"{code}: the stored all-heads misfit is not reproduced"
        rows[code] = {"name": PLAIN[code], "n_heads": int(Dm.shape[0]), "n_heads_no_shared_path": int(np.sum(~np.isfinite(Dm.min(axis=1)))), "rates": rates(Dm),
                      "rms_m": s["primary"]["rms_m"], "median_m": s["primary"]["median_m"], "source": s["primary"]["source"]}
        print(code, rows[code], flush=True)
    dump({"X_primary": X_PRIMARY, "X_sens": list(X_SENS), "n_mapped": N_MAPPED, "main": MAIN, "sens": SENS, "rows": rows}, out_path("hitrate", "table.json"))

    def line(k: str) -> str:
        r = rows[k]
        q = r["rates"]
        return (f"| {r['name']} | {r['n_heads']:,} | " + " | ".join(f"{'**' if x == '50' else ''}{q[x]['hit_rate']:.2f}{'**' if x == '50' else ''} ({q[x]['mapped_hit']})" for x in ("25", "50", "100")) + " | "
                + " | ".join(f"{'**' if x == '50' else ''}{q[x]['accuracy']:.2f}{'**' if x == '50' else ''} ({q[x]['heads_within']:,})" for x in ("25", "50", "100")) + f" | {r['rms_m']:.0f} | {r['median_m']:.0f} |")
    head = ["| surface and rule | heads inside the study area | hit rate at 25 m (mapped heads hit, of 67) | hit rate at 50 m | hit rate at 100 m | accuracy at 25 m (its heads near a mapped head) | accuracy at 50 m | "
            "accuracy at 100 m | all-heads misfit, root of H (m) | median pair distance (m) |", "|---|---|---|---|---|---|---|---|---|---|"]
    md = ["TABLE main", ""] + head + [line(k) for k in MAIN] + ["", "TABLE sensitivity", ""] + head + [line(k) for k in SENS]
    open(out_path("hitrate", "table.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)

    # ---- the figure
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14.5, 6.6), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.55})
    # label positions (data coordinates), placed by hand in the empty parts of the panel after looking at the first render; presentation only
    pos = {"OBS": (0.70, 0.42), "AD1": (0.70, 0.17), "ADR": (0.50, 0.06), "ADAS": (0.03, 0.31), "SCF": (0.56, 0.25), "NL1": (0.03, 0.50), "NLS": (0.03, 0.63)}
    for k in MAIN:
        q = rows[k]["rates"]
        ax.plot([q["25"]["hit_rate"], q["50"]["hit_rate"], q["100"]["hit_rate"]], [q["25"]["accuracy"], q["50"]["accuracy"], q["100"]["accuracy"]], color=COL[k], lw=1.6, alpha=0.8, zorder=2)
        ax.scatter(q["50"]["hit_rate"], q["50"]["accuracy"], marker=MARK[k], s=260 if MARK[k] == "*" else 110, color=COL[k], edgecolors="k", linewidths=0.8, zorder=4, clip_on=False)
        ax.annotate(SHORT[k], (q["50"]["hit_rate"], q["50"]["accuracy"]), xytext=pos[k], textcoords="data", fontsize=9, ha="left", va="center", color="k", zorder=5,
                    arrowprops={"arrowstyle": "-", "color": "0.4", "lw": 0.7, "shrinkB": 6})
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(color="0.92", zorder=0)
    ax.set_xlabel("hit rate: share of the 67 mapped heads with one of the surface's heads within 50 m\n(further right is better)")
    ax.set_ylabel("accuracy: share of the surface's heads that are within 50 m of a mapped head\n(higher is better)")
    ax.set_title("heads found, and heads that are not spurious\n(the top-right corner is best)")
    y = np.arange(len(MAIN))[::-1]
    bx.barh(y, [rows[k]["rms_m"] for k in MAIN], color=[COL[k] for k in MAIN], edgecolor="k", linewidth=0.5, height=0.65, zorder=3)
    bx.scatter([rows[k]["median_m"] for k in MAIN], y, marker="D", s=34, color="w", edgecolors="k", linewidths=1.2, zorder=5, label="median pair distance")
    bx.axvline(rows["OBS"]["rms_m"], color="k", ls="--", lw=1.2, zorder=4, label="the real landscape's bar (reference)")
    bx.set_yticks(y)
    bx.set_yticklabels([SHORT[k] for k in MAIN])
    bx.set_xlabel("all-heads misfit: root of the mean squared flow-path distance of the pairs (m)\n(lower is better)")
    bx.set_title("distance between the surface's heads\nand the mapped heads, every head counted")
    bx.grid(axis="x", color="0.92", zorder=0)
    bx.legend(loc="upper right", fontsize=9)
    fig.suptitle("Does each model put its channel heads where the field heads are, and no more of them?", y=1.0, fontsize=13)
    how = ("Each point or bar is one surface with one head rule. Blue circles are the AD model under three rules, red squares and the diamond are the split models under the area × slope² rule at 876 m², and the grey "
           "star is the real lidar under that same rule, which shows what the rule itself can do. Distances are measured along the lidar's 1 m flow paths, down from each of two heads to where their paths first meet. "
           "Left: across, the hit rate, the share of the 67 mapped heads that have one of the surface's heads within 50 m; up, the accuracy, the share of the surface's own heads (inside the M&D study area) that are within "
           "50 m of a mapped head. The short line through each point runs from its values at 25 m (lower left end) to its values at 100 m (upper right end). The top-right corner is best: every mapped head found and no "
           "head without a mapped head near it. A surface that makes many heads moves right and down. Right: the all-heads misfit of Addendum 33, in which every head of the larger set (the surface's heads or the mapped "
           "heads) is paired with the nearest head of the other set; the bar is the root of the mean squared distance of the pairs and the white diamond the median distance. Lower is better. The dashed line marks the "
           "real landscape's bar.")
    what = "; ".join(f"{SHORT[k].replace(chr(10), ' ')}: {rows[k]['n_heads']:,} heads, hit rate {rows[k]['rates']['50']['hit_rate']:.2f} ({rows[k]['rates']['25']['hit_rate']:.2f} at 25 m, "
                     f"{rows[k]['rates']['100']['hit_rate']:.2f} at 100 m), accuracy {rows[k]['rates']['50']['accuracy']:.2f} ({rows[k]['rates']['25']['accuracy']:.2f}, {rows[k]['rates']['100']['accuracy']:.2f}), "
                     f"root of H {rows[k]['rms_m']:.0f} m, median pair distance {rows[k]['median_m']:.0f} m" for k in MAIN) + ". 67 heads were mapped."
    fig.text(0.01, -0.02, f"How to read: {how}\nWhat it shows: {what}", ha="left", va="top", fontsize=9, wrap=True, transform=fig.transFigure)
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, "fig1_hit_rate_accuracy.png"), dpi=160, bbox_inches="tight", facecolor="white")
    dump({"how": how, "what": what}, out_path("hitrate", "caption.json"))


if __name__ == "__main__":
    main()
