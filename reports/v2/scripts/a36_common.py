#!/usr/bin/env python3
"""Addendum 36 (Tennessee Valley: the published fixes to the AD model's resolution dependence): shared constants and helpers for the
a36_* scripts. Directive `reports/directives/2026-12-11T1000PST_v2_addendum_36_ttv_published_AD_fixes.md`; its section 0.2 values,
section 1 set-up and section 5 readings are constants here, fixed before any result. No package code and no earlier addendum's file is
changed; the Addendum 23 domain and the Addendum 26 grids are read only.

Every run is the steady state of

    0 = U - cK_i (z_i - z_recv(i)) / dL_i + cD_i laplacian(z)_i

on one grid (spacing d, D8 receivers and areas fixed from that grid's own filled lidar, the grid's outlets held at the lidar's
elevations, no flux across the rest of the domain edge), where the per-cell coefficients cK and cD are what each published fix
changes. The operators are the package's own (lemcvt.models.ad.advection_diffusion_model built with m = 0, so that its advection
stencil is -1/dL and +1/dL and its Dirichlet rows are already imposed); one sparse LU solve per run.

Choices made in applying the directive (all listed in the report's appendix):
  - Grids: d = 1 m is the Addendum 23 domain; d = 2, 4, 8 m are the Addendum 26 grids (a26_grids.py: NaN-aware block means of the
    full-site filled 1 m lidar, pit-filled and D8-routed on the full site at each spacing, the domain rebuilt from the study area's
    exits at each spacing, outlets held at the block-mean lidar elevation; at 8 m one cell without a 4-connected path to an outlet is
    also held). They are what directive section 1 asks for, so they are not rebuilt.
  - D = 0.0025 x 65 / 35 = 0.00464286 m2/yr (the directive's 0.004643), so that U/D is exactly that of Addendum 25's AD_f35_25
    (0.014 1/m) and r = K0/D is the same; the plain AD run at 1 m must reproduce that stored surface.
  - K0 = U / k_s with the 1 m domain's k_s (4.859) on every grid.
  - A1: cK = K0 A^m (w/d), w = 1 m.
  - A2: cK = K0 As^m, As the square moving average of A over the valid domain cells in the window (cells outside the domain carry no
    weight). Window = the odd number of cells nearest width/d (ties upward), so 5, 10, 20 m are 5, 11, 21 cells at 1 m; 3, 5, 11 at
    2 m; 1, 3, 5 at 4 m; 1, 1, 3 at 8 m. One cell is no filter (the run is plain AD and is reported as "no filter").
  - A3: cK = K0 (A/d)^m with d in meters: one coefficient K0 (1 m)^m for every grid, set so that the run is plain AD at 1 m. In terms
    of the plain coefficient this is K d^m held constant (K_equivalent = K0 d^-m). A3L, labeled variant: the directive's sentence read
    literally as two separate steps (a = A/d and K(d) = K0 d^-m), cK = K0 d^-2m A^m.
  - A4: f = A(d) / A(d/2 -> d), A(d/2) from the grid's filled surface interpolated bilinearly to d/2 (cell centers, NaN-aware),
    pit-filled, D8-routed, and the larger area of each 2 x 2 block taken back to the d lattice. Valley where f < 1.2. w = d on hillslope
    cells, w = c sqrt(A) on valley cells (not capped at d; the count of valley cells with w > d is reported). cK = K0 (A/w)^m with w in
    meters (same coefficient as A3), cD = D d/w on valley cells and D elsewhere.
  - A5: cK = K0 A^m sqrt(2 A_c)/d where A >= A_c and 0 elsewhere; cD = D everywhere.
  - Split control: the linear split model (lemcvt PartitionedProfiler) on each grid's 876 m2-rule network (net_C: the Addendum 23
    network at 1 m, the Addendum 26 12 m-seeded networks on the coarse grids) at K0 and D.
  - Channel steepness: on each grid, the cells of the study area with A >= 1e4 m2 that are not held and have a receiver; S = the drop
    to the D8 receiver over the step length on the model surface; k_s = exp(mean(ln S + m ln A)) (the slope-area regression with the
    concavity fixed at m, cells with S <= 0 dropped and counted); ratio = k_s / (U/K0). Beside it: the median of S A^m, and the
    package's resolution-sweep estimator (ks_mod_from_modeled, 10 m vertical interval) over the whole domain.
  - F-2 "varies by less than 20 %": max / min of the ratio over the four grids < 1.2.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("A23_RUN", "20261124T173105Z_a23_ttv_domain_roads_heads_channelization")
os.environ.setdefault("A25_RUN", "20261201T175636Z_a25_ttv_independent_D")
os.environ.setdefault("A26_RUN", "20261201T202633Z_a26_ttv_nonlinear_and_AD_spacing")
from a23_common import RESULTS_ROOT, SCRATCH, dump, json_ready, load_json, slurm_record  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DIRECTIVE = "reports/directives/2026-12-11T1000PST_v2_addendum_36_ttv_published_AD_fixes.md"
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a36")
JOB_DIR = os.path.join(SCRATCH, "lemcvt_jobs", "a36")

# ----------------------------------------------------------------------------- section 0.2 (one parameter set)
U = 6.5e-5                                   # m/yr
M = 0.33
N = 1.0
D = 0.0025 * 65.0 / 35.0                     # 0.00464286 m2/yr: D/U = 71.43 m
SPACINGS = [1, 2, 4, 8]
KS_A_MIN = 1.0e4                             # m2
W_A1 = 1.0                                   # m (Perron et al. 2008: k4 = 1 m, b = 0)
A2_WIDTHS_M = [5.0, 10.0, 20.0]
A4_F_VALLEY = 1.2
A4_C = [0.01, 0.005]
A5_AC = [5000.0, 1000.0, 10000.0]
F2_VARIATION = 1.2                           # max/min of the ratio over the four grids
F2_AT_1M = (0.8, 1.2)

RUN_ORDER = ["plain", "A1", "A2_5", "A2_10", "A2_20", "A3", "A3L", "A4_c010", "A4_c005", "A5_5000", "A5_1000", "A5_10000", "split"]
PLAIN_NAME = {"plain": "Plain AD (no fix)", "A1": "A1 width factor w/δ, w = 1 m (Howard 1994; Perron et al. 2008)",
              "A2_5": "A2 area smoothing, 5 m (Perron et al. 2009)", "A2_10": "A2 area smoothing, 10 m", "A2_20": "A2 area smoothing, 20 m",
              "A3": "A3 specific area a = A/δ (Bonetti et al. 2020)", "A3L": "A3, variant: a = A/δ and K × δ^-m",
              "A4_c010": "A4 Pelletier (2010), c = 0.01", "A4_c005": "A4 Pelletier (2010), c = 0.005",
              "A5_5000": "A5 Hergarten (2020), A_c = 5,000 m²", "A5_1000": "A5 Hergarten (2020), A_c = 1,000 m²", "A5_10000": "A5 Hergarten (2020), A_c = 10,000 m²",
              "split": "Linear split model", "SPACE": "SPACE with linear diffusion (Shobe et al. 2017)"}


def a36_run_dir() -> str:
    rid = os.environ.get("A36_RUN")
    if not rid:
        rid = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_a36_ttv_published_AD_fixes"
        os.environ["A36_RUN"] = rid
    path = os.path.join(RESULTS_ROOT, rid)
    os.makedirs(path, exist_ok=True)
    return path


def out_path(*parts: str) -> str:
    p = os.path.join(a36_run_dir(), *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def load_grid(dx: int) -> dict[str, Any]:
    """The grid of spacing dx (a26_common.load_grid, read only), with K0 from the 1 m domain's k_s and the held cells under 'fixed'."""
    from a26_common import load_grid as _lg
    G = _lg(dx)
    G["fixed"] = G["outlets"]
    G["valid"] = np.isfinite(G["A"])
    assert (G["valid"] == G["domain"]).all()
    return G


def field_values() -> dict[str, float]:
    from a23_common import load_domain
    ks = float(load_domain()["rec"]["measured"]["ks"])
    return {"ks": ks, "K0": U / ks, "U": U, "D": D, "m": M, "D_over_U": D / U}


# ----------------------------------------------------------------------------- the fixes' per-cell pieces

def odd_cells(width_m: float, dx: float) -> int:
    """The odd number of cells nearest width/dx, ties upward, at least 1."""
    x = width_m / dx
    lo = int(np.floor((x - 1.0) / 2.0)) * 2 + 1
    lo = max(lo, 1)
    hi = lo + 2
    return int(lo if (x - lo) < (hi - x) else hi)


def box_mean_valid(A: np.ndarray, n: int) -> np.ndarray:
    """Square moving average over n x n cells; cells outside the domain (NaN) carry no weight; NaN where A is."""
    from scipy.ndimage import uniform_filter
    if n <= 1:
        return A.copy()
    v = np.isfinite(A)
    num = uniform_filter(np.where(v, A, 0.0), size=n, mode="constant", cval=0.0)
    den = uniform_filter(v.astype(float), size=n, mode="constant", cval=0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[~v] = np.nan
    return out


def bilinear_half(Z: np.ndarray) -> np.ndarray:
    """Z on cell centers of spacing d -> cell centers of spacing d/2 by bilinear interpolation (weights 9, 3, 3, 1 over 16), NaN cells
    carrying no weight; a fine cell is NaN where its parent is."""
    ny, nx = Z.shape
    v = np.isfinite(Z)
    Zp = np.pad(np.where(v, Z, 0.0), 1)
    Vp = np.pad(v.astype(float), 1)
    out = np.full((2 * ny, 2 * nx), np.nan)
    for oy, sy in ((0, -1), (1, 1)):
        for ox, sx in ((0, -1), (1, 1)):
            num = np.zeros((ny, nx))
            den = np.zeros((ny, nx))
            for wy, dy in ((0.75, 0), (0.25, sy)):
                for wx, dx_ in ((0.75, 0), (0.25, sx)):
                    sl = (slice(1 + dy, 1 + dy + ny), slice(1 + dx_, 1 + dx_ + nx))
                    num += wy * wx * Zp[sl]
                    den += wy * wx * Vp[sl]
            with np.errstate(invalid="ignore", divide="ignore"):
                q = num / den
            q[~v] = np.nan
            out[oy::2, ox::2] = q
    return out


def pelletier_ratio(G: dict[str, Any]) -> dict[str, np.ndarray]:
    """f = A(d) / max over each 2 x 2 block of A(d/2), with A(d/2) routed on the bilinear d/2 surface (filled, D8)."""
    from a14_bigroute import priority_flood
    from lemcvt.hydro.d8 import d8_area, d8_flow_direction
    d = float(G["dx"])
    Zh = bilinear_half(np.where(G["valid"], G["Z"], np.nan))
    vh = np.isfinite(Zh)
    Zf = priority_flood(np.where(vh, Zh, np.nan), vh, d / 2.0)
    FD = d8_flow_direction(Zf, border="outlets")
    Ah = d8_area(FD, Zf, d / 2.0)
    Ah[~vh] = np.nan
    ny, nx = G["Z"].shape
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        Amax = np.nanmax(Ah.reshape(ny, 2, nx, 2), axis=(1, 3))
    f = G["A"] / Amax
    f[~G["valid"]] = np.nan
    return {"f": f, "A_half_max": Amax}


def coefficients(run: str, G: dict[str, Any], K0: float, cache: dict[str, Any]) -> dict[str, Any]:
    """cK and cD on the grid (NaN outside the domain) for one run, with the run's record (labels, counts, factors)."""
    d = float(G["dx"])
    A = G["A"]
    v = G["valid"]
    cD = np.where(v, D, np.nan)
    info: dict[str, Any] = {}
    label = None
    if run == "plain":
        cK = K0 * A ** M
    elif run == "A1":
        cK = K0 * A ** M * (W_A1 / d)
        info["factor"] = W_A1 / d
    elif run.startswith("A2_"):
        width = float(run.split("_")[1])
        n = odd_cells(width, d)
        cK = K0 * box_mean_valid(A, n) ** M
        info.update({"filter_width_m": width, "filter_cells": n, "no_filter": n == 1})
    elif run == "A3":
        cK = K0 * (A / d) ** M
        info["factor"] = d ** (-M)
    elif run == "A3L":
        cK = K0 * d ** (-M) * (A / d) ** M
        info["factor"] = d ** (-2 * M)
    elif run.startswith("A4_"):
        c = {"c010": 0.01, "c005": 0.005}[run.split("_")[1]]
        if "pel" not in cache:
            cache["pel"] = pelletier_ratio(G)
        f = cache["pel"]["f"]
        valley = v & (f < A4_F_VALLEY)
        w = np.where(valley, c * np.sqrt(A), d)
        cK = K0 * (A / w) ** M
        cD = np.where(valley, D * d / w, cD)
        label = valley
        wide = valley & (w > d)
        info.update({"c": c, "n_valley": int(valley.sum()), "n_valley_w_gt_d": int(wide.sum()), "share_valley_w_gt_d": float(wide.sum() / max(valley.sum(), 1)),
                     "w_valley_quantiles_m": [float(q) for q in np.percentile(w[valley], [5, 25, 50, 75, 95, 100])] if valley.any() else None,
                     "f_quantiles": [float(q) for q in np.nanpercentile(f[v], [5, 25, 50, 75, 95])]})
    elif run.startswith("A5_"):
        Ac = float(run.split("_")[1])
        chan = v & (A >= Ac)
        fac = float(np.sqrt(2.0 * Ac) / d)
        cK = np.where(chan, K0 * A ** M * fac, 0.0)
        label = chan
        info.update({"A_c": Ac, "factor": fac, "n_channel": int(chan.sum())})
    else:
        raise ValueError(run)
    cK = np.where(v, cK, np.nan)
    return {"cK": cK, "cD": cD, "label": label, "info": info}


# ----------------------------------------------------------------------------- the solve

class Operators:
    """The package's AD stencils on one grid with unit coefficients (m = 0): M_diff0 (laplacian), M_adv0 (-(z_i - z_recv)/dL), I_bc."""

    def __init__(self, G: dict[str, Any]):
        from lemcvt.models.ad import advection_diffusion_model
        from lemcvt.models.common import extract_grid_data
        d = float(G["dx"])
        adm = advection_diffusion_model(G["Z"], G["A"], G["FD"], d, 0.0, outlets=G["fixed"], noflux_outside=True)
        self.M_diff0, self.M_adv0, self.I_bc = adm.matrices
        self.bc_inds, self.bc_vals, self.b_U = adm.bc
        self.gd = extract_grid_data(G["Z"], G["A"], G["FD"], d, outlets=G["fixed"], noflux_outside=True)
        self.rj, self.ri = self.gd["rev_j"], self.gd["rev_i"]
        self.n = int(self.gd["n"])
        self.shape = G["Z"].shape

    def solve(self, cK: np.ndarray, cD: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        from scipy.sparse import diags
        from scipy.sparse.linalg import splu
        t0 = time.perf_counter()
        k, dd = cK[self.rj, self.ri], cD[self.rj, self.ri]
        assert np.isfinite(k).all() and np.isfinite(dd).all() and (k >= 0).all() and (dd > 0).all()
        Mx = (diags(dd) @ self.M_diff0 + diags(k) @ self.M_adv0 + self.I_bc).tocsc()
        b = U * self.b_U
        b[self.bc_inds] = self.bc_vals[self.bc_inds]
        z = splu(Mx).solve(b)
        res = Mx @ z - b
        return z, {"wall_s": time.perf_counter() - t0, "residual_max_abs_m_per_yr": float(np.abs(res).max()), "residual_rel": float(np.linalg.norm(res) / np.linalg.norm(b))}

    def to_grid(self, z: np.ndarray) -> np.ndarray:
        Z = np.full(self.shape, np.nan)
        Z[self.rj, self.ri] = z
        return Z


# ----------------------------------------------------------------------------- the measures

def receiver_drop(Z: np.ndarray, G: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """S = (z - z_receiver) / dL along the grid's D8 (NaN where there is no receiver inside the domain) and the has-receiver mask."""
    from a23_common import receiver_rc
    d = float(G["dx"])
    nr, nc, good = receiver_rc(G["FD"])
    ny, nx = Z.shape
    nr_c, nc_c = np.clip(nr, 0, ny - 1), np.clip(nc, 0, nx - 1)
    rr, cc = np.indices(Z.shape)
    ok = good & G["valid"] & G["valid"][nr_c, nc_c]
    dL = d * np.where((nr_c != rr) & (nc_c != cc), np.sqrt(2.0), 1.0)
    with np.errstate(invalid="ignore"):
        S = np.where(ok, (Z - Z[nr_c, nc_c]) / dL, np.nan)
    return S, ok


def steepness(Z: np.ndarray, G: dict[str, Any], ks_ref: float) -> dict[str, Any]:
    """Measure 1: the channel steepness ratio on the study-area cells with A >= 1e4 m2 (concavity fixed at m)."""
    S, ok = receiver_drop(Z, G)
    sel = ok & G["poly"] & (G["A"] >= KS_A_MIN) & ~G["fixed"]
    s, a = S[sel], G["A"][sel]
    pos = s > 0
    out: dict[str, Any] = {"n_cells": int(sel.sum()), "n_nonpositive": int((~pos).sum())}
    if pos.sum() >= 3:
        lk = np.log(s[pos]) + M * np.log(a[pos])
        ks = float(np.exp(lk.mean()))
        out.update({"ks": ks, "ratio": ks / ks_ref, "ks_median_SAm": float(np.median(s * a ** M)), "ratio_median": float(np.median(s * a ** M)) / ks_ref,
                    "ln_ks_sd": float(lk.std()), "ratio_p16": float(np.exp(np.percentile(lk, 16))) / ks_ref, "ratio_p84": float(np.exp(np.percentile(lk, 84))) / ks_ref})
        # the free regression, to show the concavity the surface itself has
        sl, ic = np.polyfit(np.log(a[pos]), np.log(s[pos]), 1)
        out.update({"free_concavity": float(-sl), "free_ks": float(np.exp(ic))})
    # the same cells restricted to the split network (where the split model's channel equation holds exactly)
    seln = sel & G["net_C"]
    sn, an = S[seln], G["A"][seln]
    pn = sn > 0
    out["on_network"] = {"n_cells": int(seln.sum()), "n_nonpositive": int((~pn).sum()),
                         "ratio": float(np.exp((np.log(sn[pn]) + M * np.log(an[pn])).mean())) / ks_ref if pn.sum() >= 3 else None}
    try:
        from lemcvt.measure.slope_area import ks_mod_from_modeled
        kp, r2, npts, _amax = ks_mod_from_modeled(np.where(G["valid"], Z, np.nan), G["A"], G["FD"], float(G["dx"]), M, min_area=KS_A_MIN, vertical_interval=10)
        out.update({"ks_package_domain": float(kp), "ratio_package_domain": float(kp) / ks_ref, "package_r2": float(r2), "package_n": int(npts)})
    except Exception as e:  # the estimator is a check beside the measure, not the measure
        out["package_error"] = repr(e)
    return out


def overlap(label: np.ndarray, net: np.ndarray, G: dict[str, Any]) -> dict[str, Any]:
    """F-3: the labeled cells against the split network, inside the study area."""
    inp = G["poly"] & G["valid"]
    L, Nn = label & inp, net & inp
    both = int((L & Nn).sum())
    return {"n_poly": int(inp.sum()), "n_labeled": int(L.sum()), "share_labeled": float(L.sum() / inp.sum()), "n_network": int(Nn.sum()), "share_network": float(Nn.sum() / inp.sum()),
            "share_of_network_labeled": float(both / max(Nn.sum(), 1)), "share_of_labeled_on_network": float(both / max(L.sum(), 1))}


_ = (dump, json_ready, load_json, slurm_record)
