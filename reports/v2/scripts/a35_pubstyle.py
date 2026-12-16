#!/usr/bin/env python3
"""Paste a35-8 (10 December): the shared style of the publication figures (PNAS sizes). Imported by a35g_pub.py.

Sizes: one column 8.7 cm, two columns 17.8 cm. Font: Arial, else Helvetica, else Liberation Sans (Arial's metric twin), else DejaVu
Sans; `font_used()` reports which was found. Axis labels 7 pt, tick labels 6 pt, direct labels 6.5 pt, panel letters 8 pt bold.
Lines: axes 0.5 pt, data 1.0 pt, whiskers 0.75 pt. Ticks outward, major and minor on log axes. No top or right spine, no grid.
Colors are Okabe-Ito; shapes double the colors. PDF output carries TrueType fonts (pdf.fonttype 42).
"""
from __future__ import annotations

import os
from typing import Any

import matplotlib
import numpy as np

CM = 1.0 / 2.54
W1, W2 = 8.7 * CM, 17.8 * CM
PT_AXIS, PT_TICK, PT_LABEL, PT_PANEL = 7.0, 6.0, 6.5, 8.0
LW_AXIS, LW_DATA, LW_WHISKER, CAP = 0.5, 1.0, 0.75, 1.6
FONTS = ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans")
COLOR = {"LID": "0.0", "LID_heads": "0.40", "NL71": "#009E73", "LS71": "#0072B2", "AD": "#D55E00", "HN": "#CC79A7"}   # HN: Hergarten's fix, nonlinear creep (paste a35-11)
MARKER = {"LID": "D", "NL71": "s", "LS71": "o", "AD": "^", "HN": "h"}
DPI = 600


def font_used() -> dict[str, Any]:
    import matplotlib.font_manager as fm
    have = {}
    for name in FONTS:
        try:
            have[name] = fm.findfont(fm.FontProperties(family=name), fallback_to_default=False)
        except ValueError:
            have[name] = None
    used = next(n for n in FONTS if have[n])
    return {"used": used, "path": have[used], "found": {k: bool(v) for k, v in have.items()}}


def apply() -> dict[str, Any]:
    f = font_used()
    u = f["used"]
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [u], "font.size": PT_LABEL, "mathtext.fontset": "custom", "mathtext.rm": u, "mathtext.it": f"{u}:italic", "mathtext.bf": f"{u}:bold", "mathtext.cal": u, "mathtext.sf": u, "mathtext.tt": u,
        "axes.labelsize": PT_AXIS, "xtick.labelsize": PT_TICK, "ytick.labelsize": PT_TICK, "legend.fontsize": PT_TICK, "axes.linewidth": LW_AXIS, "lines.linewidth": LW_DATA,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.width": LW_AXIS, "ytick.major.width": LW_AXIS, "xtick.minor.width": LW_AXIS, "ytick.minor.width": LW_AXIS,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0, "axes.labelpad": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": DPI, "figure.dpi": 150, "axes.unicode_minus": True})
    return f


def log_axes(ax: Any, plain_x: tuple[float, ...] | None = None) -> None:
    """Log-log axes with major ticks at powers of ten (labeled as powers of ten) and unlabeled minor ticks. plain_x: label these
    x values as plain numbers instead (an axis that spans too few decades for powers of ten to be read)."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogFormatterMathtext, LogLocator, NullFormatter
    ax.set_xscale("log")
    ax.set_yscale("log")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(base=10.0, numticks=12))
        axis.set_major_formatter(LogFormatterMathtext(base=10.0))
        axis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
        axis.set_minor_formatter(NullFormatter())
    if plain_x:
        ax.xaxis.set_major_locator(FixedLocator(list(plain_x)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))


def panel_letter(ax: Any, letter: str, dx: float = -0.19, dy: float = 1.03) -> None:
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=PT_PANEL, fontweight="bold", ha="left", va="bottom")


def whisker_marker(ax: Any, x: tuple[float, float, float], y: tuple[float, float, float], key: str, is_open: bool = False, color: str | None = None, ms: float = 5.0, z: int = 8) -> None:
    c = color or COLOR[key]
    ax.errorbar(x[1], y[1], xerr=[[x[1] - x[0]], [x[2] - x[1]]], yerr=[[y[1] - y[0]], [y[2] - y[1]]], ecolor=c, elinewidth=LW_WHISKER, capsize=CAP, capthick=LW_WHISKER, ls="none", marker="none", zorder=z)
    ax.plot([x[1]], [y[1]], ls="none", marker=MARKER[key], ms=ms, mfc="w" if is_open else c, mec=c if is_open else "w", mew=0.9 if is_open else 0.5, zorder=z + 1)


def save(fig: Any, png_dir: str, pdf_dir: str, stem: str) -> dict[str, str]:
    """A 600 dpi PNG in png_dir; a vector PDF (fonts embedded) and a grayscale preview of the PNG in pdf_dir."""
    import matplotlib.image as mpimg
    os.makedirs(pdf_dir, exist_ok=True)
    png, pdf, gray = os.path.join(png_dir, stem + ".png"), os.path.join(pdf_dir, stem + ".pdf"), os.path.join(pdf_dir, stem + "_gray.png")
    fig.savefig(png, dpi=DPI, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    im = mpimg.imread(png)[..., :3]
    lum = 0.2126 * im[..., 0] + 0.7152 * im[..., 1] + 0.0722 * im[..., 2]
    mpimg.imsave(gray, lum, cmap="gray", vmin=0.0, vmax=1.0, dpi=DPI)
    return {"png": png, "pdf": pdf, "gray": gray}


def luminance(hex_or_grey: str) -> float:
    from matplotlib.colors import to_rgb
    r, g, b = to_rgb(hex_or_grey)
    return float(0.2126 * r + 0.7152 * g + 0.0722 * b)
