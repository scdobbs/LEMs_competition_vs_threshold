"""Addendum 26, section 2.1: the flux-form nonlinear hillslope model on the Addendum 23 domain route (N15).

Required by the directive:
  1. a 1-D steady nonlinear hillslope against its analytic profile (Roering et al. 2007; 1e-6 relative);
  2. the linear limit (S_c -> infinity) reproducing the linear split solution on a domain to 1e-8 relative;
  3. a mass check: the total hillslope flux into channel and outlet cells equals U x the hillslope area to 1e-8 relative;
  4. the mirror-symmetric no-flux strip of tests/test_domain.py, repeated with nonlinear flux.
Plus: the defaults are unchanged (the edge ring as outlets reproduces the default nonlinear solution bit for bit), an explicit
channel mask equal to ``A >= A_crit`` reproduces the threshold call bit for bit, and a Newton call that starts converged returns its
start.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pytest

from lemcvt.hydro.d8 import d8_receiver_arrays
from lemcvt.models.common import make_boundary_mask
from lemcvt.models.nonlinear_newton import d_eff, flux_to_fixed
from lemcvt.models.partitioned import partitioned_threshold_model
from lemcvt.models.partitioned_nonlinear import partitioned_threshold_model_nonlinear
from synthetic_tile import hydro_from_padded, synthetic_dem
from test_domain import _mirror_strip

U, K, M = 1.0e-4, 2.0e-4, 0.4


# ----------------------------------------------------------------------------- fixtures

def _tile(ny: int, nx: int, seed: int):
    z = synthetic_dem(ny, nx, 1.0, seed=seed)
    zf, fd, area = hydro_from_padded(z, 1.0)
    return zf, area, fd


def _basin_domain(zf, area, fd, pad: int = 2):
    """The basin of the largest-area cell of a tile, embedded in NaN with ``pad`` NaN cells around: a domain with one outlet and
    an irregular no-flux boundary (the Addendum 23 construction on a synthetic tile)."""
    r_to, c_to, good = d8_receiver_arrays(fd)
    ny, nx = zf.shape
    jo, io = np.unravel_index(np.nanargmax(area), area.shape)
    donors: list[list[int]] = [[] for _ in range(ny * nx)]
    for r in range(ny):
        for c in range(nx):
            if good[r, c]:
                donors[int(r_to[r, c]) * nx + int(c_to[r, c])].append(r * nx + c)
    inside = np.zeros(ny * nx, dtype=bool)
    q = deque([int(jo) * nx + int(io)])
    inside[q[0]] = True
    while q:
        k = q.popleft()
        for u in donors[k]:
            if not inside[u]:
                inside[u] = True
                q.append(u)
    inside = inside.reshape(ny, nx)
    Z = np.pad(np.where(inside, zf, np.nan), pad, constant_values=np.nan)
    A = np.pad(np.where(inside, area, np.nan), pad, constant_values=np.nan)
    FD = np.pad(np.where(inside, fd, 0).astype(np.uint8), pad, constant_values=0)
    FD[int(jo) + pad, int(io) + pad] = 0
    out = np.zeros(Z.shape, dtype=bool)
    out[int(jo) + pad, int(io) + pad] = True
    assert inside.sum() > 0.3 * inside.size
    return Z, A, FD, out


@pytest.fixture(scope="module")
def domain():
    zf, area, fd = _tile(48, 44, 5)
    return _basin_domain(zf, area, fd)


def _relief(Z):
    return float(np.nanmax(Z) - np.nanmin(Z))


# ----------------------------------------------------------------------------- 1. the 1-D analytic profile

def roering_profile(x: np.ndarray, U: float, D: float, S_c: float) -> np.ndarray:
    """z(x) - z(0) of the steady flux-form nonlinear hillslope q = -D z' / (1 - (z'/S_c)^2) = U x (Roering et al. 1999, 2007):
    z = (S_c^2 D / 2U) [ln(0.5 (1 + sqrt(1 + u^2))) - sqrt(1 + u^2) + 1], u = 2 U x / (D S_c)."""
    u = 2.0 * U * x / (D * S_c)
    s = np.sqrt(1.0 + u * u)
    return (S_c * S_c * D / (2.0 * U)) * (np.log(0.5 * (1.0 + s)) - s + 1.0)


def _strip_1d(N: int, L: float, U: float, D: float, S_c: float):
    """A 1 x (N + 1) strip: cells 0..N-1 hillslope (centres at (i + 1/2) dx, the crest at the no-flux face x = 0), cell N the fixed
    outlet at its analytic elevation; solved with the flux form and Newton through the domain route."""
    dx = L / N
    x = (np.arange(N + 1) + 0.5) * dx
    z_an = roering_profile(x, U, D, S_c)
    Z0 = np.zeros((1, N + 1))
    Z0[0, N] = z_an[N]
    A = np.ones((1, N + 1))
    A[0, N] = 1e6
    FD = np.ones((1, N + 1), dtype=np.uint8)                   # east
    FD[0, N] = 0
    out = np.zeros((1, N + 1), dtype=bool)
    out[0, N] = True
    f = partitioned_threshold_model_nonlinear(Z0, A, FD, dx, M, U, K, outlets=out, noflux_outside=True)
    # the linear start has a toe slope U L / D = 1.5 above S_c, so 60 % of the cells start clipped; with the flat clip Newton cannot
    # leave the clip (zero derivative there) and ends not converged, with the tangent clip it reaches the unclipped root directly
    Z, mask = f(1e5, D, S_c, solver="newton", form="flux", clip="tangent")
    assert mask.sum() == 1 and f.last_outcome["outcome"] == "converged", f.last_outcome
    assert f.last_newton["iterations"][0]["frac_clipped"] > 0.3
    return Z[0], z_an, dx


def test_1d_profile_matches_roering_analytic():
    U1, D, S_c, L = 1.0e-4, 1.0e-2, 0.6, 150.0                 # u at the toe = 2 U L / (D S_c) = 5: the nonlinearity is engaged
    errs = {}
    for N in (500, 1000, 2000, 4000):
        z, z_an, _dx = _strip_1d(N, L, U1, D, S_c)
        rel = z_an[0] - z_an[-1]                                # the profile's relief
        errs[N] = float(np.max(np.abs(z - z_an)) / rel)
    # second order: the error falls by about 4 per halving, and the finest grid is within 1e-6 of the analytic profile
    assert errs[1000] < errs[500] / 3.0 and errs[2000] < errs[1000] / 3.0 and errs[4000] < errs[2000] / 3.0, errs
    assert errs[4000] <= 1e-6, errs
    toe = (z_an[-2] - z_an[-1]) / (L / 4000)
    assert 0.4 < toe / S_c < 0.95                               # the toe slope is a good fraction of S_c, not the linear value


def test_flat_clip_ladder_matches_tangent_clip():
    """A ladder of S_c with the flat clip (continuation from an unclipped start) reaches the root the tangent clip reaches
    directly from the clipped linear start, to round-off: the two clips have the same unclipped roots."""
    U1, D, S_c, L, N = 1.0e-4, 1.0e-2, 0.6, 150.0, 300
    dx = L / N
    x = (np.arange(N + 1) + 0.5) * dx
    z_an = roering_profile(x, U1, D, S_c)
    Z0 = np.zeros((1, N + 1))
    Z0[0, N] = z_an[N]
    A = np.ones((1, N + 1))
    A[0, N] = 1e6
    FD = np.ones((1, N + 1), dtype=np.uint8)
    FD[0, N] = 0
    out = np.zeros((1, N + 1), dtype=bool)
    out[0, N] = True
    f = partitioned_threshold_model_nonlinear(Z0, A, FD, dx, M, U1, K, outlets=out, noflux_outside=True)
    Zt, _ = f(1e5, D, S_c, solver="newton", form="flux", clip="tangent")
    assert f.last_outcome["outcome"] == "converged" and f.last_newton["clip"] == "tangent"
    z_init = None
    for sc in np.geomspace(3.0, S_c, 10):
        Zl, _ = f(1e5, D, float(sc), solver="newton", form="flux", z_init=z_init, clip="flat")
        assert f.last_outcome["outcome"] == "converged", (sc, f.last_outcome)
        z_init = f.last_z_flat.copy()
    assert np.nanmax(np.abs(Zl - Zt)) <= 1e-9 * (z_an[0] - z_an[-1])


# ----------------------------------------------------------------------------- 2. the linear limit on a domain

def test_linear_limit_reproduces_linear_split_on_domain(domain):
    Z, A, FD, out = domain
    A_crit, D = 60.0, 4.0e-3
    lin, m_lin = partitioned_threshold_model(Z, A, FD, 1.0, M, U, K, outlets=out, noflux_outside=True)(A_crit, D)
    f = partitioned_threshold_model_nonlinear(Z, A, FD, 1.0, M, U, K, outlets=out, noflux_outside=True)
    # S_c = 1e12: D_eff == D bit for bit, the linear solution already satisfies the residual test, nothing moves
    Z12, m12 = f(A_crit, D, 1e12, solver="newton", form="flux")
    assert f.last_newton["stop_reason"] == "tolerance_at_start" and f.last_outcome["outcome"] == "converged"
    np.testing.assert_array_equal(m12, m_lin)
    np.testing.assert_array_equal(Z12, lin)
    # S_c = 1e6: one real Newton step; the solution is the linear one to 1e-8 of the relief (the directive's tolerance)
    Z6, _ = f(A_crit, D, 1e6, solver="newton", form="flux")
    assert f.last_outcome["outcome"] == "converged"
    assert np.nanmax(np.abs(Z6 - lin)) <= 1e-8 * _relief(lin)
    # hillslope cells beside NaN exist on this domain (the no-flux faces are exercised)
    gd = f.grid_data
    hs = f.last_hillslope_indices
    i, j = gd["rev_i"][hs], gd["rev_j"][hs]
    beside_nan = np.zeros(hs.size, dtype=bool)
    for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        beside_nan |= ~gd["valid"][j + dj, i + di]
    assert beside_nan.sum() > 0


# ----------------------------------------------------------------------------- 3. the mass check

@pytest.mark.parametrize("S_c", [1e12, 0.7])
def test_hillslope_flux_into_fixed_cells_equals_U_times_area(domain, S_c):
    Z, A, FD, out = domain
    A_crit, D = 60.0, 4.0e-3
    f = partitioned_threshold_model_nonlinear(Z, A, FD, 1.0, M, U, K, outlets=out, noflux_outside=True)
    _Zs, _mask = f(A_crit, D, S_c, solver="newton", form="flux", clip="tangent")
    assert f.last_outcome["outcome"] == "converged", f.last_outcome
    gd = f.grid_data
    hs = f.last_hillslope_indices
    z = f.last_z_flat
    hmask = np.zeros(gd["n"], dtype=bool)
    hmask[hs] = True
    cm = _mask[gd["rev_j"], gd["rev_i"]]
    De, _dD, clipped = d_eff(f.compute_slopes(z, hs), D, S_c)
    assert not clipped.any()
    if S_c < 1:
        assert np.max(De) / D > 1.2                             # the nonlinearity is engaged
    fx = flux_to_fixed(gd, hs, hmask, De, z, z, cm, z)        # fixed cells hold their values in z_flat
    assert abs(fx["total"] - U * fx["hillslope_area"]) <= 1e-8 * U * fx["hillslope_area"]
    assert np.all(fx["influx"][~(cm | out[gd["rev_j"], gd["rev_i"]])] == 0.0)


# ----------------------------------------------------------------------------- 4. the mirror-symmetric strip, nonlinear flux

def test_mirror_strip_nonlinear_flux():
    N, W = 30, 16
    Z, A, FD = _mirror_strip(N, W)
    Zh, Ah, FDh = Z[:N].copy(), A[:N].copy(), FD[:N].copy()
    out = np.zeros((N, W), dtype=bool)
    out[0, :] = True
    out[:, 0] = out[:, -1] = True
    m, Kc, D, A_crit, S_c = 0.5, 3e-5, 2e-3, 8.0, 3.0              # engaged (D_eff up to 2.6 D), nothing clipped
    f_full = partitioned_threshold_model_nonlinear(Z, A, FD, 1.0, m, U, Kc)
    full, _ = f_full(A_crit, D, S_c, solver="newton", form="flux", clip="tangent")
    assert f_full.last_outcome["outcome"] == "converged", f_full.last_outcome
    f_half = partitioned_threshold_model_nonlinear(Zh, Ah, FDh, 1.0, m, U, Kc, outlets=out, noflux_outside=True)
    half, _ = f_half(A_crit, D, S_c, solver="newton", form="flux", clip="tangent")
    assert f_half.last_outcome["outcome"] == "converged", f_half.last_outcome
    assert np.all(np.isfinite(full)) and np.all(np.isfinite(half))
    De_full = d_eff(f_full.compute_slopes(f_full.last_z_flat, f_full.last_hillslope_indices), D, S_c)[0]
    assert np.max(De_full) / D > 1.2                           # the nonlinearity is engaged
    np.testing.assert_allclose(full[N - 1], full[N], rtol=1e-10)   # the symmetry the identity rests on
    np.testing.assert_allclose(full[:N], half, rtol=1e-9, atol=1e-9 * _relief(full))
    # without the option the flux form still carries nothing across the invalid face, but the slope stencil beside it is one-sided
    # (twice the mirrored gradient), so the identity holds only to the stencil's difference, well above the tolerance
    f_g = partitioned_threshold_model_nonlinear(Zh, Ah, FDh, 1.0, m, U, Kc, outlets=out, noflux_outside=False)
    ghost0, _ = f_g(A_crit, D, S_c, solver="newton", form="flux", clip="tangent")
    assert f_g.last_outcome["outcome"] == "converged"
    assert np.max(np.abs(ghost0 - full[:N])) > 1e-6 * _relief(full)


# ----------------------------------------------------------------------------- defaults and the channel mask

@pytest.mark.parametrize("noflux", [False, True])
def test_edge_ring_as_outlets_is_bit_identical_nonlinear(noflux):
    zf, area, fd = _tile(40, 40, 3)
    ring = make_boundary_mask(np.isfinite(area))
    A_crit, D, S_c = 200.0, 5e-3, 3.0                           # the addendum 9 case: engaged, nothing clipped
    f0 = partitioned_threshold_model_nonlinear(zf, area, fd, 1.0, M, U, K)
    f1 = partitioned_threshold_model_nonlinear(zf, area, fd, 1.0, M, U, K, outlets=ring, noflux_outside=noflux)
    Z0, m0 = f0(A_crit, D, S_c, solver="newton", form="flux")
    Z1, m1 = f1(A_crit, D, S_c, solver="newton", form="flux")
    assert f0.last_outcome["outcome"] == "converged" and f0.last_newton["n_iter"] >= 1
    np.testing.assert_array_equal(Z0, Z1)
    np.testing.assert_array_equal(m0, m1)
    assert f0.last_newton["n_iter"] == f1.last_newton["n_iter"]
    # Picard on the centre form is unchanged by the options too
    P0, _ = f0(A_crit, D, S_c, 30, 1e-6)
    P1, _ = f1(A_crit, D, S_c, 30, 1e-6)
    np.testing.assert_array_equal(P0, P1)


def test_channel_mask_equals_threshold_call(domain):
    Z, A, FD, out = domain
    A_crit, D, S_c = 60.0, 4.0e-3, 0.7
    f = partitioned_threshold_model_nonlinear(Z, A, FD, 1.0, M, U, K, outlets=out, noflux_outside=True)
    Za, ma = f(A_crit, D, S_c, solver="newton", form="flux", clip="tangent")
    assert f.last_outcome["outcome"] == "converged", f.last_outcome
    mask2d = np.isfinite(A) & (A >= A_crit)
    Zb, mb = f(0.0, D, S_c, solver="newton", form="flux", channel_mask=mask2d, clip="tangent")
    np.testing.assert_array_equal(ma, mb)
    np.testing.assert_array_equal(Za, Zb)
    flat = mask2d[f.grid_data["rev_j"], f.grid_data["rev_i"]]
    Zc, _ = f(0.0, D, S_c, solver="newton", form="flux", channel_mask=flat, clip="tangent")
    np.testing.assert_array_equal(Za, Zc)
    with pytest.raises(ValueError, match="channel_mask has shape"):
        f(0.0, D, S_c, solver="newton", form="flux", channel_mask=np.zeros((3, 3), dtype=bool))


def test_continuation_skips_linear_solve_and_matches(domain):
    Z, A, FD, out = domain
    A_crit, D = 60.0, 4.0e-3
    f = partitioned_threshold_model_nonlinear(Z, A, FD, 1.0, M, U, K, outlets=out, noflux_outside=True)
    Z1, _ = f(A_crit, D, 0.8, solver="newton", form="flux", clip="tangent")
    assert f.last_outcome["outcome"] == "converged", f.last_outcome
    z_prev = f.last_z_flat.copy()
    Z2, _ = f(A_crit, D, 0.7, solver="newton", form="flux", z_init=z_prev, clip="tangent")
    assert f.last_newton["initial"] == "z_init" and f.last_outcome["outcome"] == "converged"
    Z3, _ = f(A_crit, D, 0.7, solver="newton", form="flux", clip="tangent")
    assert np.nanmax(np.abs(Z2 - Z3)) <= 1e-8 * _relief(Z3)
    # restarting from the converged solution itself is converged at the start
    f(A_crit, D, 0.7, solver="newton", form="flux", z_init=f.last_z_flat.copy(), clip="tangent")
    assert f.last_newton["stop_reason"] == "tolerance_at_start" and f.last_newton["n_iter"] == 0
