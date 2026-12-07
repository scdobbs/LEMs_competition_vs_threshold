#!/usr/bin/env python3
"""Addendum 33 (Tennessee Valley: a field-calibrated head rule for the AD model, and a head misfit over all heads): shared
constants and helpers for the a33_* scripts. Directive
`reports/directives/2026-12-07T1015PST_v2_addendum_33_ttv_ad_head_rules_all_heads_misfit.md`; its section 4 readings are constants
here, fixed before any result. Post-processing on stored surfaces; no model solve; no package code is changed.

Choices made in applying the directive (every one is listed in the report's appendix):
  - R = K A^m S / (D |lap z|) on the head rule's own 12 m grid: block means on the full-site lattice, filled, D8 area A (m2), the
    M&D-style slope S (non-positive S counts as 0, as in area x slope2), lap z by the 5-point stencil on the FILLED 12 m surface
    (the surface the rule's A and S come from). A block with a missing 4-neighbour has no lap z and no R (it never starts a
    channel and passes the upstream maximum through, as blocks without a donor do for area x slope2). lap z = 0 gives R = +inf.
  - The rule uses the upstream maximum of R along the 12 m D8 (the head rule's own procedure with R in place of area x slope2).
  - R_cal: the median over the mapped heads of that upstream maximum, on the lidar with the AD model's 1 m K and D, at the
    12 m block holding each Addendum 28 head cell. +inf counts as a (large) value; heads with no value are listed and left out.
  - On the lidar R scales with K / D, so the calibration with the K and D fitted at 2, 4 or 8 m is R_cal x (K_dx / D_dx) /
    (K_1 / D_1) and the real landscape's network under the R rule is the same at every spacing.
  - The AD surfaces at 2, 4 and 8 m are put on the 1 m box cell by cell (each 1 m cell takes the value of the coarse cell that
    holds its centre) and then go through the same 12 m rule.
  - A network's heads (section 2) are the seeds of the rule that made it, inside the study area. For the share-of-uplift
    rule, and for the Addendum 32 row (whose seeds under the minimum area were removed), they are the upper ends of the
    channel set on the lidar's 1 m D8 (a channel cell that no channel cell drains into). The mapped heads are the 67 Addendum 28
    head cells.
  - Flow-path distance: both heads are followed down the lidar's 1 m D8 to the first cell their paths share; the distance is the
    sum of the two path lengths to that cell (a head on the other's path: the path length between them). Paths end where they
    leave the domain.
  - Pairing: the larger set is the source (the model's heads if the two are equal in number); every source head with a partner
    makes one pair with its nearest head of the other set.
  - M-1 for the share-of-uplift rule, which has no real-landscape counterpart: against the real landscape at 876.3 m2.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("A27_RUN", "20261202T172144Z_a27_ttv_head_test")
os.environ.setdefault("A28_RUN", "20261203T010403Z_a28_ttv_hollow_bracket_test")
os.environ.setdefault("A29_RUN", "20261203T172250Z_a29_ttv_upper_hollow_threshold_nonlinear_pilot")
os.environ.setdefault("A32_RUN", "20261204T162808Z_a32_ttv_nonlinear_selfconsistent")
import a29_common  # noqa: E402,F401
from a23_common import RESULTS_ROOT, SCRATCH, M  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DIRECTIVE = "reports/directives/2026-12-07T1015PST_v2_addendum_33_ttv_ad_head_rules_all_heads_misfit.md"
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a33")
JOB_DIR = os.path.join(SCRATCH, "lemcvt_jobs", "a33")
A31_RUN = os.environ.get("A31_RUN", "20261203T190125Z_a31_ttv_fig4_area_slope")
A32_RUN = os.environ["A32_RUN"]

# readings (directive section 4)
R1_MAX_ABS_P_M = 15.0
R2_MARGIN = 0.3
M1_AD_MIN_RATIO = 2.0
M1_SPLIT_MAX_RATIO = 1.5
R_PCT = (25.0, 50.0, 75.0)
BIG = 1e300                     # stands for +inf inside the upstream maximum
DXS = (2, 4, 8)
AD_K_OVER_K0_EXPECT = 8.58
AD_D_EXPECT = 0.00091

PLAIN = {
    "heads": "Mapped heads (Steve's picks)",
    "OBS": "Real landscape, area × slope² rule at 876 m²",
    "OBS453": "Real landscape, area × slope² rule at 453 m²",
    "OBSR": "Real landscape, incision-to-diffusion rule calibrated at the mapped heads",
    "OBSR25": "Real landscape, incision-to-diffusion rule at the heads' 25th percentile",
    "OBSR75": "Real landscape, incision-to-diffusion rule at the heads' 75th percentile",
    "AD1": "AD model, share-of-uplift rule (incision at least half of uplift)",
    "ADR": "AD model, incision-to-diffusion rule calibrated at the mapped heads",
    "ADR25": "AD model, incision-to-diffusion rule at the heads' 25th percentile",
    "ADR75": "AD model, incision-to-diffusion rule at the heads' 75th percentile",
    "ADAS": "AD model, area × slope² rule at 876 m²",
    "ADAS453": "AD model, area × slope² rule at 453 m²",
    "SCF": "Linear split model, self-consistent, K and D held",
    "NL1": "Nonlinear split model, one pass",
    "NLS": "Nonlinear split model, one pass, with the minimum-area rule",
}
for _dx in DXS:
    PLAIN[f"AD1_dx{_dx}"] = f"AD model fitted at {_dx} m, share-of-uplift rule"
    PLAIN[f"ADR_dx{_dx}"] = f"AD model fitted at {_dx} m, incision-to-diffusion rule (calibrated with its own K and D)"
    PLAIN[f"ADR25_dx{_dx}"] = f"AD model fitted at {_dx} m, incision-to-diffusion rule at the heads' 25th percentile"
    PLAIN[f"ADR75_dx{_dx}"] = f"AD model fitted at {_dx} m, incision-to-diffusion rule at the heads' 75th percentile"

# which real-landscape row each scored row is compared with (the same rule)
REF = {"AD1": "OBS", "ADAS": "OBS", "ADAS453": "OBS453", "SCF": "OBS", "NL1": "OBS", "NLS": "OBS", "OBS453": "OBS", "ADR": "OBSR", "ADR25": "OBSR25", "ADR75": "OBSR75"}
for _dx in DXS:
    REF |= {f"AD1_dx{_dx}": "OBS", f"ADR_dx{_dx}": "OBSR", f"ADR25_dx{_dx}": "OBSR25", f"ADR75_dx{_dx}": "OBSR75"}
# Delta is against the same-rule row, except area x slope2 rows, which the directive sets against the real landscape at 876.3 m2
DELTA_REF = dict(REF) | {"ADAS453": "OBS"}


def run_dir() -> str:
    rid = os.environ.get("A33_RUN")
    if not rid:
        raise SystemExit("A33_RUN is not set")
    path = os.path.join(RESULTS_ROOT, rid)
    os.makedirs(path, exist_ok=True)
    return path


def out_path(*parts: str) -> str:
    p = os.path.join(run_dir(), *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def a32_path(*parts: str) -> str:
    return os.path.join(RESULTS_ROOT, A32_RUN, *parts)


def stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def lap5(Z: np.ndarray, b: float) -> np.ndarray:
    """5-point Laplacian on a grid of spacing b; NaN where the cell or any of its four neighbours is missing."""
    out = np.full(Z.shape, np.nan)
    c = Z[1:-1, 1:-1]
    out[1:-1, 1:-1] = (Z[:-2, 1:-1] + Z[2:, 1:-1] + Z[1:-1, :-2] + Z[1:-1, 2:] - 4.0 * c) / (b * b)
    return out


def ratio_products(P: dict[str, np.ndarray], b: int, K: float, D: float) -> dict[str, np.ndarray]:
    """R = K A^m S / (D |lap z|) on the head rule's 12 m products P (a27_common.md_products), its upstream maximum MR and the
    donors' largest MR (the head rule's M and Mdon with R in place of area x slope2)."""
    from a21_common import receiver_flat

    from lemcvt.analyses.slope_threshold import upstream_max
    A, S = P["A"], P["S"]
    lap = lap5(np.where(P["valid"], P["Zf"], np.nan), float(b))
    ok = np.isfinite(A) & np.isfinite(S) & np.isfinite(lap)
    Spos = np.where(ok & (S > 0), S, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        num = K * np.power(np.where(ok, A, 1.0), M) * Spos
        R = np.where(ok, np.where(lap == 0, np.inf, num / (D * np.abs(lap))), np.nan)
    T = np.where(np.isfinite(R), R, np.where(np.isposinf(R), BIG, np.nan))
    Mx = upstream_max(T, A, P["FD"])
    ny, nx = A.shape
    recv = receiver_flat(P["FD"])
    Mf = Mx.ravel()
    src = np.nonzero((recv >= 0) & np.isfinite(Mf))[0]
    Mdon = np.full(ny * nx, -np.inf)
    np.maximum.at(Mdon, recv[src], Mf[src])
    return {"R": R, "lap": lap, "MR": Mx, "MRdon": Mdon.reshape(ny, nx)}


def unbig(v: Any) -> Any:
    """The upstream maximum with the stand-in for +inf put back."""
    a = np.asarray(v, dtype=float)
    return np.where(a >= BIG / 10, np.inf, a)


def seeds_and_mask(Mx: np.ndarray, Mdon: np.ndarray, C: float, dom: dict[str, Any], b: int, off_r: int, off_c: int) -> dict[str, Any]:
    """a27_heads.mask_from_surface from the criterion on: heads where the upstream maximum first reaches C, each seeded at the
    largest-area 1 m cell of its block, traced down the lidar's 1 m D8."""
    from a21_common import criterion_sets, mask_from_entries
    _ch, hd = criterion_sets(Mx, Mdon, C)
    Rr, Cc = np.nonzero(hd)
    A1 = np.where(dom["domain"], dom["A"], np.nan)
    ny, nx = A1.shape
    rows, cols = [], []
    for rb, cb in zip(Rr.tolist(), Cc.tolist(), strict=True):
        r_lo, c_lo = off_r + rb * b, off_c + cb * b
        sub = A1[r_lo:min(r_lo + b, ny), c_lo:min(c_lo + b, nx)]
        if sub.size == 0 or not np.isfinite(sub).any():
            continue
        k = int(np.nanargmax(sub))
        rows.append(r_lo + k // sub.shape[1])
        cols.append(c_lo + k % sub.shape[1])
    rows_a, cols_a = np.array(rows, dtype=int), np.array(cols, dtype=int)
    mask = mask_from_entries(rows_a, cols_a, dom["A"], dom["FD"]) & dom["domain"]
    return {"mask": mask, "n_heads": int(rows_a.size), "seed_rows": rows_a, "seed_cols": cols_a, "n_channel_coarse": int(_ch.sum())}


def channel_tops(mask: np.ndarray, dom: dict[str, Any]) -> np.ndarray:
    """Flat indices of the channel cells that no channel cell drains into (lidar 1 m D8)."""
    from a21_common import receiver_flat
    recv = receiver_flat(dom["FD"])
    cells = np.flatnonzero(mask)
    r = recv[cells]
    has_donor = np.zeros(mask.size, dtype=bool)
    has_donor[r[r >= 0]] = True
    return cells[~has_donor[cells]]


class FlowDistance:
    """Flow-path distances on the lidar's 1 m D8 from any cell to each of a fixed set of target cells (see the module docstring).
    g_j(c) = d_j(c) if c is on target j's path, else step(c) + g_j(receiver(c)); memoised along the paths walked."""

    def __init__(self, dom: dict[str, Any], targets: np.ndarray) -> None:
        from a21_common import receiver_flat
        ny, nx = dom["shape"]
        self.nx = nx
        recv = receiver_flat(dom["FD"]).astype(np.int64)
        recv[(recv >= 0) & ~dom["domain"].ravel()[np.clip(recv, 0, None)]] = -1
        recv[~dom["domain"].ravel()] = -1
        self.recv = recv
        self.targets = np.asarray(targets, dtype=np.int64)
        self.nt = int(self.targets.size)
        on: dict[int, list[tuple[int, float]]] = {}
        for j, t in enumerate(self.targets.tolist()):
            c, d = int(t), 0.0
            while c >= 0:
                on.setdefault(c, []).append((j, d))
                r = int(recv[c])
                if r < 0:
                    break
                d += self.step(c, r)
                c = r
        self.on = on
        self.memo: dict[int, np.ndarray] = {}

    def step(self, c: int, r: int) -> float:
        return 1.0 if (c // self.nx == r // self.nx or c % self.nx == r % self.nx) else float(np.sqrt(2.0))

    def to_targets(self, cell: int) -> np.ndarray:
        chain: list[int] = []
        c = int(cell)
        while c >= 0 and c not in self.memo:
            chain.append(c)
            c = int(self.recv[c])
        below = self.memo[c] if c >= 0 else np.full(self.nt, np.inf)
        nxt = c
        for c in reversed(chain):
            v = below + (self.step(c, nxt) if nxt >= 0 else 0.0) if nxt >= 0 else np.full(self.nt, np.inf)
            for j, d in self.on.get(c, ()):
                v[j] = d
            self.memo[c] = v
            below, nxt = v, c
        return self.memo[int(cell)]

    def matrix(self, sources: np.ndarray) -> np.ndarray:
        return np.array([self.to_targets(int(s)) for s in np.asarray(sources).tolist()]).reshape(len(sources), self.nt)


def pair_misfit(Dm: np.ndarray, source: str) -> dict[str, Any]:
    """Dm[model head, mapped head]; source = 'model' or 'mapped'. Every source head with a partner is paired with its nearest."""
    D = Dm if source == "model" else Dm.T
    if D.shape[0] == 0 or D.shape[1] == 0:
        return {"source": source, "n_source": int(D.shape[0]), "n_pairs": 0, "n_no_partner": int(D.shape[0]), "H_m2": None, "rms_m": None, "median_m": None, "q25_m": None, "q75_m": None, "n_partners_used": 0}
    near = D.min(axis=1)
    has = np.isfinite(near)
    d = near[has]
    H = float(np.mean(d ** 2)) if d.size else None
    return {"source": source, "n_source": int(D.shape[0]), "n_pairs": int(has.sum()), "n_no_partner": int((~has).sum()), "H_m2": H, "rms_m": None if H is None else float(np.sqrt(H)),
            "median_m": float(np.median(d)) if d.size else None, "q25_m": float(np.percentile(d, 25)) if d.size else None, "q75_m": float(np.percentile(d, 75)) if d.size else None,
            "n_partners_used": int(np.unique(D[has].argmin(axis=1)).size)}
