#!/usr/bin/env python3
"""Addendum 36: the two figures, in the shared publication style (a35_pubstyle.py).

  fig1_steepness_vs_grid.png   Does any fix make AD's channel steepness independent of grid size? The channel steepness ratio against
                               the grid spacing (log axes), one line per run, plain AD and the split model as references.
  fig2_channel_cells.png       Which cells do the fixes treat as channel? The scorecard's 400 m window (rows 580 to 979, columns 520
                               to 919 of the 1 m domain lattice) three times: Pelletier's valley cells (c = 0.01), Hergarten's
                               A >= A_c cells (A_c = 5,000 m2), the split model's network (the 876 m2-rule network).
PNGs go to reports/v2/figures/a36/; PDFs and grayscale previews to <run>/pub/ (no PDFs in the repo).
usage: a36_figs.py
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a35_pubstyle as ps  # noqa: E402
from a36_common import FIG_DIR, SPACINGS, dump, json_ready, load_grid, load_json, out_path  # noqa: E402

WINDOW = (580, 980, 520, 920)                      # the scorecard window (section 3 of the scorecard report)
STYLE = {  # run: (color, linestyle, marker, legend label)
    "plain": ("#D55E00", "-", "^", "Plain AD (no fix)"),
    "A1": ("#E69F00", "-", "v", "A1 width factor, w = 1 m"),
    "A2_5": ("#56B4E9", ":", "s", "A2 area smoothing, 5 m"),
    "A2_10": ("#56B4E9", "--", "s", "A2 area smoothing, 10 m"),
    "A2_20": ("#56B4E9", "-", "s", "A2 area smoothing, 20 m"),
    "A3": ("#CC79A7", "-", "D", "A3 specific area, a = A/δ"),
    # paste a36-5: the A4 lines of sections 3.5 (superseded) are replaced by section 10's S2, with its control S1, both from tables_a36d.json
    "S2": ("#009E73", "-", "P", "A4 Pelletier (S2), on smoothed lidar"),
    "S1": ("#66C2A5", "--", "^", "Plain AD (S1), on smoothed lidar"),
    "A5_1000": ("0.0", ":", "X", "A5 Hergarten, A$_c$ = 1,000 m²"),
    "A5_5000": ("0.0", "-", "X", "A5 Hergarten, A$_c$ = 5,000 m²"),
    "A5_10000": ("0.0", "--", "X", "A5 Hergarten, A$_c$ = 10,000 m²"),
    "split": ("#0072B2", "-", "o", "Linear split model"),
}


def fig1(T: dict, pdf_dir: str) -> dict:
    fig = plt.figure(figsize=(ps.W2, 9.0 * ps.CM))
    ax = fig.add_axes([0.075, 0.125, 0.56, 0.78])
    ps.log_axes(ax, plain_x=(1, 2, 4, 8))
    x = np.array(SPACINGS, float)
    ax.axhline(1.0, color="0.6", lw=ps.LW_AXIS, zorder=1)
    ax.axhspan(0.8, 1.2, color="0.92", zorder=0, lw=0)
    handles = []
    final = load_json(out_path("post", "tables_a36d.json"))["rows"]
    for run, (c, ls, mk, lab) in STYLE.items():
        r = (final if run in ("S1", "S2") else T["rows"])[run]["ratio"]
        y = np.array([r[str(d)] for d in SPACINGS])
        open_ = ls != "-"
        (h,) = ax.plot(x, y, ls=ls, color=c, lw=ps.LW_DATA, marker=mk, ms=4.2, mfc="w" if open_ else c, mec=c, mew=0.8, zorder=5 if run in ("plain", "split") else 4, label=lab)
        handles.append(h)
    sp = T.get("space") or {}
    for key, q in (sp.get("lines") or {}).items():
        ds = sorted(int(d) for d in q["ratio"])
        (h,) = ax.plot(ds, [q["ratio"][str(d)] for d in ds], ls="-", color="0.5", lw=ps.LW_DATA, marker="*", ms=6, mfc="0.5", mec="0.5", zorder=4, label=q["label"])
        handles.append(h)
    lid = T["lidar"]
    (h,) = ax.plot(x, [lid[str(d)]["ratio"] for d in SPACINGS], ls="none", marker="_", ms=7, mew=1.2, color="0.45", zorder=3, label="Lidar, measured the same way")
    handles.append(h)
    ax.set_xlim(0.85, 9.5)
    ax.set_xlabel("Grid spacing δ (m)")
    ax.set_ylabel("Channel steepness ÷ U/K₀")
    ax.set_title("Does any fix make AD's channel steepness independent of grid size?", fontsize=ps.PT_AXIS, loc="left", pad=4)
    ax.text(9.3, 0.815, "shaded: within 20 % of 1", fontsize=ps.PT_TICK, color="0.35", va="bottom", ha="right")
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.655, 0.52), frameon=False, fontsize=ps.PT_TICK, handlelength=3.2, labelspacing=0.55)
    f = ps.save(fig, FIG_DIR, pdf_dir, "fig1_steepness_vs_grid")
    plt.close(fig)
    return f


def fig2(T: dict, pdf_dir: str) -> dict:
    from a23_common import hillshade
    G = load_grid(1)
    z = np.load(out_path("fit", "dx1_labels.npz"))
    shape = tuple(int(v) for v in z["shape"])

    def bits(k: str) -> np.ndarray:
        return np.unpackbits(z[k])[: shape[0] * shape[1]].reshape(shape).astype(bool)

    r0, r1, c0, c1 = WINDOW
    assert G["poly"][r0:r1, c0:c1].all() and G["valid"][r0:r1, c0:c1].all(), "the window must be inside the study area and the domain"
    hs = hillshade(G["Z"], 1.0)[r0:r1, c0:c1]
    panels = [("A4_c010", "Pelletier (2010): valley cells", "#009E73"), ("A5_5000", "Hergarten (2020): A ≥ 5,000 m²", "0.0"), ("split", "Split model: channel network", "#0072B2")]
    fig, axes = plt.subplots(1, 3, figsize=(ps.W2, 7.0 * ps.CM))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.86, wspace=0.04)
    rec = {"window_rows_cols": list(WINDOW), "panels": {}}
    from matplotlib.colors import to_rgba
    for ax, (key, title, col), letter in zip(axes, panels, "ABC", strict=True):
        lab = bits(key)[r0:r1, c0:c1]
        ax.imshow(hs, cmap="gray", vmin=-0.6, vmax=1.15, interpolation="nearest")
        ov = np.zeros(lab.shape + (4,))
        ov[lab] = to_rgba(col, 1.0)
        ax.imshow(ov, interpolation="nearest")
        share_win = float(lab.mean())
        share_poly = T["rows"][key]["label"]["1"]["share_labeled"]
        ax.set_title(f"{title}\n{100 * share_poly:.1f} % of study-area cells ({100 * share_win:.1f} % here)", fontsize=ps.PT_LABEL, pad=3, linespacing=1.15)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_linewidth(ps.LW_AXIS)
        ax.text(0.02, 0.98, letter, transform=ax.transAxes, fontsize=ps.PT_PANEL, fontweight="bold", va="top", ha="left", bbox={"fc": "w", "ec": "none", "pad": 1.2})
        rec["panels"][key] = {"share_window": share_win, "share_study_area": share_poly, "n_window": int(lab.sum())}
    ax = axes[0]
    ax.plot([20, 120], [382, 382], color="k", lw=1.5, solid_capstyle="butt")
    ax.text(70, 376, "100 m", ha="center", va="bottom", fontsize=ps.PT_TICK, bbox={"fc": "w", "ec": "none", "pad": 0.8})
    fig.suptitle("Which cells do the fixes treat as channel?", fontsize=ps.PT_AXIS, x=0.01, ha="left", y=0.985)
    f = ps.save(fig, FIG_DIR, pdf_dir, "fig2_channel_cells")
    plt.close(fig)
    rec["files"] = f
    return rec


def main() -> None:
    font = ps.apply()
    os.makedirs(FIG_DIR, exist_ok=True)
    pdf_dir = os.path.dirname(out_path("pub", "x"))
    T = load_json(out_path("post", "tables.json"))
    if "fig1" in sys.argv:                          # paste a36-5: Figure 1 alone, Figure 2 untouched
        print(fig1(T, pdf_dir))
        return
    rec = {"font": font, "fig1": fig1(T, pdf_dir), "fig2": fig2(T, pdf_dir)}
    dump(json_ready(rec), out_path("post", "figs.json"))
    print(rec)


if __name__ == "__main__":
    main()
