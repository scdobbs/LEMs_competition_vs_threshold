#!/usr/bin/env python3
"""Addendum 43 (does the mixed model fail under either creep law?): shared constants and helpers for the a43_* scripts.
Directive `reports/directives/2026-12-29_v2_addendum_43_mixed_model_nonlinear_creep.md`; its section 1 measures and section 6
readings are constants here, fixed before any result. No package code and no earlier addendum's file is changed; earlier run
directories are read only.

The model on every grid (the Addendum 42 system, with the site's values in place of Tennessee Valley's):

    0 = U + div( D grad z / (1 - (|grad z| / S_c)^2) ) - K0 A_i^m (z_i - z_recv(i)) / dL_i     on every cell that is not held

a37_common.make_incision_system (the package's flux-form creep operator, tangent clip, Newton) with the plain coefficient
K0 A^m on every cell. Linear creep is the same system at S_c = 1e12, solved by one sparse LU (a36_common.Operators' matrices).

Choices made in applying the directive (all listed in the report's appendix):
  Values
  - TTV: a36_common (U, m, D, K0 = U / k_s with the 1 m domain's k_s) and S_c 0.50. AP and GM: every value from
    <A38 run>/setup/<site>/setup.json (U, m, K0, k_s, Perron's D, S_c from E*-R*: 0.28799 and 0.40013 unrounded).
  Grids
  - TTV: a36_common.load_grid (the Addendum 23 domain and the Addendum 26 grids). AP and GM at 1 m: a38_parta.model_domain (the
    paste a38-4 domain; the isolated AP cell held). AP and GM at 8, 4, 2 m: a43_grids.py.
  Measures (directive section 1), on one surface of one grid
  - Free cells: every domain cell that is not held. Incision at a cell: K0 A^m (z - z_recv) / dL x dx^2, from the solver's own
    advection operator (a37_common.mass_balance). Measure 1 = its sum / (U x the area of the free cells). Measure 2 = (that sum
    + the creep flux into the held cells) / (U x the area of the free cells) - 1 (a37_common.mass_balance, flux_to_fixed).
  - The channel cells of measures 3, 4, 5 and of the steepness: the Addendum 36 set, study-area cells with D8 area >= 1e4 m2
    that are not held and have a receiver inside the domain. The same measures over every such cell of the whole domain are
    stored beside them ("domain").
  - Measure 3: incision is summed down the grid's D8 (cells in order of area); E = 1 - sum / (U A) with A the grid's D8 area.
    The count of channel cells whose D8 area differs from the number of free cells upstream of them is stored.
  - Measure 4, two slopes, both reported: the drop to the D8 receiver over the step (the slope the steepness uses) and the
    solver's cell-centre gradient magnitude (the slope the creep law sees); a cell is at the limit if the slope is over 0.95 S_c.
  - Measure 5: the median over the channel cells of S_c A^m / k_s. The geometric mean (the exact analogue of the steepness
    measure, which is a geometric mean) is stored beside it.
  - Measure 6: relief = highest minus lowest free study-area cell; hillslope gradient = the median 2 m-smoothed gradient on the
    site's interior hillslope cells after bilinear resampling to 1 m (TTV: a34b_measure.hillslope_set; AP, GM:
    a38_measure.hillslope_set), divided by the same grid's lidar; steepness = exp(mean(ln S + m ln A)) / k_s over the channel
    cells with S > 0 (a36_common.steepness with the site's m; on TTV it must equal a36_common.steepness).
  Cost
  - Every process writes elapsed seconds x billed CPUs to <run>/ledger/; a solve starts only while the sum plus the cost of the
    job's previous solve is under GUARD_CORE_H (20, job 57352463 not counted).
"""
from __future__ import annotations

import glob
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _k, _v in {"A34C_RUN": "20261208T203543Z_a34c_ttv_K_D_scorecard", "A35_RUN": "20261210T183455Z_a35_ttv_slope_area_heads_map",
               "A36_RUN": "20261211T181538Z_a36_ttv_published_AD_fixes", "A37_RUN": "20261214T185437Z_a37_ttv_hergarten_nonlinear",
               "A38_RUN": "20261217T165125Z_a38_ap_gm", "A40C_RUN": "20261228T181956Z_a40c_ttv_divide_to_head", "A42_RUN": "20261228T231908Z_a42_ttv_competition"}.items():
    os.environ.setdefault(_k, _v)
import a36_common as c36  # noqa: E402
from a23_common import RESULTS_ROOT, SCRATCH, dump, json_ready, load_json, slurm_record  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a43")
JOB_DIR = os.path.join(SCRATCH, "lemcvt_jobs", "a43")

# ----------------------------------------------------------------------------- fixed before any result (directive 0.4, 1, 3, 6, 8)
SITES = ("TTV", "AP", "GM")
SITE_NAME = {"TTV": "Tennessee Valley", "AP": "Allegheny Plateau", "GM": "Gabilan Mesa"}
S_C_TTV = 0.50
SC_LINEAR = 1e12
CHANNEL_A_MIN = 1.0e4
LIMIT_SHARE = 0.95
SPACINGS = {"TTV": (8, 4, 2, 1), "AP": (8, 4, 2, 1), "GM": (8, 4, 2, 1)}
NL_SPACINGS_B = (8, 4, 2)                 # AP and GM: 8, then 4, then 2 m if the printed estimate is under TWO_M_MAX_CORE_H
TWO_M_MAX_CORE_H = 5.0
GUARD_CORE_H = 20.0
SC0_FACTOR, N_GEOMETRIC, MAX_HALVINGS, LINEAR_FROM_FACTOR, NEWTON_CAP = 1.5, 12, 4, 16.0, 60
CHECK_LIMIT = 1e-8
SHARE_EXPECT = {8: 0.41, 4: 0.28, 2: 0.19}
SHARE_TOL = 0.01
CLOSURE_LIMIT = 1e-6
G1_MAX_SHARE = 0.15
G2_RANGE = (2.21, 2.99)
G3_MIN_RISE = 0.05
G4_FACTOR = 1.5
G5_RANGE = (0.75, 1.1)
READ_DX = 4                               # the grid of G-3 (with 8 m), G-4 and G-5
HEAD_C, HEAD_B = 876.3, 12
AD_HEAD_MEDIANS = {1: 34, 2: 34, 4: 24, 8: 24}
STORED_HEADS = {"LID": ("Real landscape", 98, 5112, 0.46, 147, 0.40), "NL71": ("Nonlinear split", 45, 5616, 0.43, 128, 0.23), "LS71": ("Linear split", 436, 1296, 0.99, 65, 0.21),
                "AD": ("Mixed, linear creep", 320, 720, 1.27, 34, 0.11)}


def run_dir() -> str:
    rid = os.environ.get("A43_RUN")
    if not rid:
        raise SystemExit("A43_RUN is not set")
    assert rid.endswith("_a43_mixed_nonlinear"), rid
    p = os.path.join(RESULTS_ROOT, rid)
    os.makedirs(p, exist_ok=True)
    return p


def out_path(*parts: str) -> str:
    p = os.path.join(run_dir(), *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def rpath(env: str, *parts: str) -> str:
    return os.path.join(RESULTS_ROOT, os.environ[env], *parts)


class Ledger:
    """Elapsed seconds x billed CPUs of this process; used() sums every process's file in <run>/ledger/."""

    def __init__(self, tag: str):
        self.t0 = time.time()
        self.cpus = int((os.environ.get("SLURM_JOB_CPUS_PER_NODE") or os.environ.get("SLURM_CPUS_PER_TASK") or "1").split("(")[0].split(",")[0])
        job = os.environ.get("SLURM_JOB_ID", f"login{os.getpid()}")
        self.path = out_path("ledger", f"{job}_{tag}_{os.getpid()}.json")
        self.tag = tag
        self.tick()

    def tick(self) -> None:
        dump({"tag": self.tag, "core_s": (time.time() - self.t0) * self.cpus, "cpus": self.cpus, "job": os.environ.get("SLURM_JOB_ID")}, self.path)

    def used(self) -> float:
        self.tick()
        return sum(float(load_json(p)["core_s"]) for p in glob.glob(os.path.join(os.path.dirname(self.path), "*.json"))) / 3600.0


# ----------------------------------------------------------------------------- values, grids

def site_values(site: str) -> dict[str, Any]:
    if site == "TTV":
        fv = c36.field_values()
        return {"site": site, "U": c36.U, "m": c36.M, "D": c36.D, "K0": fv["K0"], "ks": fv["ks"], "S_c": S_C_TTV, "source": "a36_common.field_values, S_c 0.50 (Addendum 37)"}
    fv = load_json(rpath("A38_RUN", "setup", site, "setup.json"))["field_values"]
    assert fv["n"] == 1.0
    return {"site": site, "U": float(fv["U"]), "m": float(fv["m"]), "D": float(fv["D"]), "K0": float(fv["K0"]), "ks": float(fv["ks"]), "S_c": float(fv["S_c_erstar"]),
            "source": "<A38 run>/setup/" + site + "/setup.json"}


def dom_1m(site: str) -> dict[str, Any]:
    """The site's 1 m domain record (the lattice the gradient measure resamples to)."""
    if site == "TTV":
        return c36.load_grid(1)["a23"]
    from a38_parta import model_domain
    return model_domain(site)


def grid_dir(site: str, d: int) -> str:
    return out_path("grids", site, f"dx{d}", "x")[:-2]


def load_grid(site: str, d: int) -> dict[str, Any]:
    """One grid in a36_common.load_grid's keys: dx, Z (the lidar on this grid), A, FD (0 on held cells), valid, poly, fixed, x0, y1."""
    if site == "TTV":
        return c36.load_grid(d)
    if d == 1:
        dom = dom_1m(site)
        return {"dx": 1.0, "Z": dom["Z"], "A": dom["A"], "FD": dom["FD"], "domain": dom["domain"], "valid": dom["domain"], "poly": dom["poly"], "fixed": dom["outlets"],
                "x0": dom["x0"], "y1": dom["y1"], "shape": dom["shape"], "rec": dom["rec"]}
    z = np.load(os.path.join(grid_dir(site, d), "grid.npz"))
    rec = load_json(os.path.join(grid_dir(site, d), "grid.json"))
    shape = tuple(z["Z"].shape)

    def bits(k: str) -> np.ndarray:
        return np.unpackbits(z[k])[: shape[0] * shape[1]].reshape(shape).astype(bool)

    dom = bits("domain_bits")
    return {"dx": float(d), "Z": z["Z"].astype(float), "A": z["A"].astype(float), "FD": z["FD"].astype(np.uint8), "domain": dom, "valid": dom, "poly": bits("poly_bits"), "fixed": bits("fixed_bits"),
            "x0": float(rec["box"]["x0"]), "y1": float(rec["box"]["y1"]), "shape": shape, "rec": rec}


def hillslope_cells(site: str, dom: dict[str, Any]) -> np.ndarray:
    if site == "TTV":
        from a34b_measure import hillslope_set
    else:
        from a38_measure import hillslope_set
    return hillslope_set(dom)


# ----------------------------------------------------------------------------- the model on one grid

class Model:
    """The package's stencils and the Addendum 37/42 system on one grid, at one site's values."""

    def __init__(self, site: str, d: int, G: dict[str, Any] | None = None):
        from a37_common import make_incision_system

        from lemcvt.models.partitioned_nonlinear import partitioned_threshold_model_nonlinear
        self.site, self.d = site, int(d)
        self.v = site_values(site)
        self.G = G if G is not None else load_grid(site, d)
        G = self.G
        v = self.v
        self.ops = c36.Operators(G)
        self.f = partitioned_threshold_model_nonlinear(G["Z"], G["A"], G["FD"], float(G["dx"]), v["m"], v["U"], v["K0"], outlets=G["fixed"], noflux_outside=True)
        gd = self.f.grid_data
        self.rj, self.ri = gd["rev_j"], gd["rev_i"]
        assert np.array_equal(self.rj, self.ops.rj) and np.array_equal(self.ri, self.ops.ri)
        self.shape = G["Z"].shape
        self.cK = (v["K0"] * G["A"] ** v["m"])[self.rj, self.ri]
        assert np.isfinite(self.cK).all() and (self.cK > 0).all()
        self.system = make_incision_system(self.f, self.ops.M_adv0, self.cK, v["D"], SC_LINEAR, v["U"])
        self.unknown = G["valid"] & ~G["fixed"]
        assert int(self.unknown.sum()) == int(self.system.hs.size)

    def flat(self, Z: np.ndarray) -> np.ndarray:
        return np.asarray(Z, dtype=float)[self.rj, self.ri]

    def grid(self, z: np.ndarray, fill: float = np.nan) -> np.ndarray:
        Zg = np.full(self.shape, fill)
        Zg[self.rj, self.ri] = z
        return Zg

    def grid_free(self, v_hs: np.ndarray, fill: float = np.nan) -> np.ndarray:
        """A value per free cell (the solver's order) on the grid."""
        Zg = np.full(self.shape, fill)
        Zg[self.rj[self.system.hs], self.ri[self.system.hs]] = v_hs
        return Zg

    def linear_solve(self) -> tuple[np.ndarray, dict[str, float]]:
        """U - K0 A^m dz/dL + D laplacian(z) = 0: one sparse LU (a38_parta.run_ad's lines, float64)."""
        from scipy.sparse import diags
        from scipy.sparse.linalg import splu
        t0 = time.perf_counter()
        ops, v = self.ops, self.v
        Mx = (v["D"] * ops.M_diff0 + diags(self.cK) @ ops.M_adv0 + ops.I_bc).tocsc()
        b = v["U"] * ops.b_U
        b[ops.bc_inds] = ops.bc_vals[ops.bc_inds]
        z = splu(Mx).solve(b)
        res = Mx @ z - b
        return z, {"wall_s": time.perf_counter() - t0, "residual_rel": float(np.linalg.norm(res) / np.linalg.norm(b))}

    def start(self, z: np.ndarray) -> np.ndarray:
        from a37_common import start_vector
        return start_vector(self.system, z)

    def balance(self, z: np.ndarray, S_c: float) -> tuple[dict[str, Any], dict[str, float]]:
        from a37_common import mass_balance
        self.system.S_c = float(S_c)
        z = self.start(z)
        st = self.system.state(z)
        return st, mass_balance(self.system, z, st)

    def incision(self, z: np.ndarray) -> np.ndarray:
        """K0 A^m (z - z_recv) / dL at each free cell (m/yr), on the grid; 0 on held cells, NaN outside the domain."""
        inc = -(self.system.Adv[self.system.hs] @ self.start(z))
        g = self.grid_free(inc)
        g[self.G["fixed"] & self.G["valid"]] = 0.0
        return g


def ladder(max_slope: float, S_c: float) -> list[float]:
    s0 = SC0_FACTOR * float(max_slope)
    if s0 <= S_c:
        return [float(S_c)]
    r = [float(s0 * (S_c / s0) ** (k / N_GEOMETRIC)) for k in range(N_GEOMETRIC + 1)]
    r[-1] = float(S_c)
    return r


# ----------------------------------------------------------------------------- the measures

def receivers(G: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Flat index of each cell's D8 receiver inside the domain (-1 where there is none: held cells, cells outside)."""
    from a23_common import receiver_rc
    nr, nc, good = receiver_rc(G["FD"])
    ny, nx = G["FD"].shape
    nr_c, nc_c = np.clip(nr, 0, ny - 1), np.clip(nc, 0, nx - 1)
    ok = good & G["valid"] & G["valid"][nr_c, nc_c]
    recv = np.where(ok, nr_c * nx + nc_c, -1).ravel()
    return recv, ok


def _accumulate_py(val: np.ndarray, recv: np.ndarray, order: np.ndarray) -> np.ndarray:
    acc = val.copy()
    for c in order:
        r = recv[c]
        if r >= 0:
            acc[r] += acc[c]
    return acc


try:
    import numba

    _accumulate = numba.njit(cache=True)(_accumulate_py)
except Exception:  # numba is a convenience here, not a requirement
    _accumulate = _accumulate_py


def accumulate(G: dict[str, Any], val: np.ndarray) -> np.ndarray:
    """Sum of val over each cell and every cell upstream of it on the grid's D8 (held cells pass nothing on: they have no receiver)."""
    recv, _ok = receivers(G)
    a = np.where(G["valid"], G["A"], np.inf).ravel()
    order = np.argsort(a, kind="stable")
    order = order[: int(G["valid"].sum())].astype(np.int64)
    acc = _accumulate(np.where(G["valid"], val, 0.0).ravel().astype(np.float64), recv.astype(np.int64), order)
    return acc.reshape(G["FD"].shape)


def channel_cells(G: dict[str, Any]) -> dict[str, np.ndarray]:
    _recv, ok = receivers(G)
    dom = ok & (G["A"] >= CHANNEL_A_MIN) & ~G["fixed"]
    return {"study": dom & G["poly"], "domain": dom}


def d8_slope(Z: np.ndarray, G: dict[str, Any]) -> np.ndarray:
    S, _ok = c36.receiver_drop(np.where(G["valid"], Z, np.nan), G)
    return S


def steepness(Z: np.ndarray, G: dict[str, Any], m: float, ks: float, sel: np.ndarray) -> dict[str, Any]:
    S = d8_slope(Z, G)
    s, a = S[sel], G["A"][sel]
    pos = s > 0
    out: dict[str, Any] = {"n_cells": int(sel.sum()), "n_nonpositive": int((~pos).sum())}
    if pos.sum() >= 3:
        lk = np.log(s[pos]) + m * np.log(a[pos])
        out.update({"ks": float(np.exp(lk.mean())), "ratio": float(np.exp(lk.mean())) / ks, "ratio_median": float(np.median(s * a ** m)) / ks})
    return out


def slope_limit_prediction(G: dict[str, Any], v: dict[str, Any]) -> dict[str, Any]:
    """Measure 5: the steepness ratio if every channel cell sat at S_c (no surface is read)."""
    out = {}
    for key, sel in channel_cells(G).items():
        r = v["S_c"] * G["A"][sel] ** v["m"] / v["ks"]
        out[key] = {"n_cells": int(sel.sum()), "median": float(np.median(r)) if r.size else None, "geometric_mean": float(np.exp(np.log(r).mean())) if r.size else None,
                    "q25": float(np.percentile(r, 25)) if r.size else None, "q75": float(np.percentile(r, 75)) if r.size else None}
    return out


def quart(x: np.ndarray) -> dict[str, Any]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0, "median": None, "q25": None, "q75": None}
    q = np.percentile(x, [25, 50, 75])
    return {"n": int(x.size), "median": float(q[1]), "q25": float(q[0]), "q75": float(q[2])}


def gradient_median(Z: np.ndarray, G: dict[str, Any], dom: dict[str, Any], hs: np.ndarray) -> float:
    from a25_common import gradient_sigma
    from a26_measures import resample_to_1m
    Z1 = Z if float(G["dx"]) == 1.0 else resample_to_1m(np.where(G["valid"], Z, np.nan), G, dom)
    g = gradient_sigma(np.where(np.isfinite(dom["Z"]), Z1, np.nan))[hs]
    return float(np.median(g[np.isfinite(g)]))


def measure_surface(mod: Model, Z: np.ndarray, S_c: float | None, dom: dict[str, Any] | None = None, hs: np.ndarray | None = None) -> dict[str, Any]:
    """Measures 1 to 6 of one surface (S_c None: linear creep). The gradient is left out when dom is None."""
    G, v = mod.G, mod.v
    cell = float(G["dx"]) ** 2
    z = mod.flat(Z)
    assert np.isfinite(z).all()
    st, mb = mod.balance(z, SC_LINEAR if S_c is None else S_c)
    out: dict[str, Any] = {"dx": mod.d, "creep": "linear" if S_c is None else "nonlinear", "S_c": S_c, "n_free": int(mod.system.hs.size), "incision_share": mb["incision_share"],
                           "closure": mb["rel_error"], "creep_to_held_share": mb["creep_to_held_m3_yr"] / mb["expected_m3_yr"], "n_incision_negative": mb["n_incision_negative"],
                           "residual_rel": float(st["rel"])}
    inc = mod.incision(z)
    acc = accumulate(G, np.where(np.isfinite(inc), inc, 0.0) * cell)
    n_up = accumulate(G, (G["valid"] & ~G["fixed"]).astype(float)) * cell
    with np.errstate(invalid="ignore", divide="ignore"):
        E = 1.0 - acc / (v["U"] * G["A"])
    S = d8_slope(Z, G)
    grad = mod.grid_free(st["slopes"])
    sets = channel_cells(G)
    for key, sel in sets.items():
        e = E[sel]
        q: dict[str, Any] = {"n_cells": int(sel.sum()), "E": quart(e), "E_share_below_0": float((e < 0).mean()) if e.size else None, "E_share_above_1": float((e > 1).mean()) if e.size else None,
                             "n_area_differs_from_upstream_free_cells": int((np.abs(n_up[sel] - G["A"][sel]) > 0.5 * cell).sum())}
        if S_c is not None:
            q["at_limit_d8_slope"] = float((S[sel] > LIMIT_SHARE * S_c).mean()) if e.size else None
            q["at_limit_solver_gradient"] = float((grad[sel] > LIMIT_SHARE * S_c).mean()) if e.size else None
            q["d8_slope_over_Sc"] = quart(S[sel] / S_c)
            q["solver_gradient_over_Sc"] = quart(grad[sel] / S_c)
        q["steepness"] = steepness(Z, G, v["m"], v["ks"], sel)
        out[key] = q
    free = G["poly"] & G["valid"] & ~G["fixed"]
    out["relief_m"] = float(np.nanmax(Z[free]) - np.nanmin(Z[free]))
    out["relief_with_held_m"] = float(np.nanmax(Z[G["poly"] & G["valid"]]) - np.nanmin(Z[G["poly"] & G["valid"]]))
    if dom is not None and hs is not None:
        out["gradient"] = gradient_median(Z, G, dom, hs)
    return out


def lidar_row(G: dict[str, Any], v: dict[str, Any], dom: dict[str, Any], hs: np.ndarray) -> dict[str, Any]:
    free = G["poly"] & G["valid"] & ~G["fixed"]
    sets = channel_cells(G)
    return {"relief_m": float(np.nanmax(G["Z"][free]) - np.nanmin(G["Z"][free])), "gradient": gradient_median(G["Z"], G, dom, hs),
            "study": {"steepness": steepness(G["Z"], G, v["m"], v["ks"], sets["study"])}, "domain": {"steepness": steepness(G["Z"], G, v["m"], v["ks"], sets["domain"])}}


_ = (json_ready, slurm_record)
