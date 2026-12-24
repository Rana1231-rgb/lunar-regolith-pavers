"""Independent checks on the rectangular assumed-shear plate control."""
import numpy as np
import pytest

from plate_control import KAPPA, MindlinPatch, element, strains
from pavers import structural as st


def test_free_element_has_only_three_rigid_modes():
    a, b = .8, .3
    K, _, _ = element(a, b, .04, 30.e9, .25)
    x, y = np.array([[0., 0.], [a, 0.], [a, b], [0., b]]).T
    assert np.allclose(K, K.T)
    vals = np.linalg.eigvalsh(K)
    assert np.max(np.abs(vals[:3])) < 1.e-12 * vals[-1]
    assert vals[3] > 1.e-7 * vals[-1]
    for c, rx, ry in np.eye(3):
        rigid = np.column_stack((c + rx*x + ry*y, np.full(4, rx), np.full(4, ry))).ravel()
        assert np.linalg.norm(K @ rigid) < 1.e-12 * vals[-1]


def test_constant_curvature_field_has_zero_assumed_shear_and_exact_energy():
    a, b = .8, .3
    K, _, Db = element(a, b, .04, 30.e9, .25)
    x, y = np.array([[0., 0.], [a, 0.], [a, b], [0., b]]).T
    xx, yy, xy = .02, -.03, .007
    w = .5*xx*x**2 + .5*yy*y**2 + xy*x*y
    u = np.column_stack((w, xx*x + xy*y, yy*y + xy*x)).ravel()
    curvature = np.array([-xx, -yy, -2*xy])
    for xi, eta in [(.05, .9), (.5, .5), (.65, .15)]:
        B, H = strains(a, b, xi, eta)
        assert B @ u == pytest.approx(curvature)
        assert H @ u == pytest.approx(np.zeros(2), abs=1.e-14)
    assert u @ K @ u == pytest.approx(a*b * (curvature @ Db @ curvature), rel=1.e-10)


def test_thin_square_against_navier_limit():
    t, E, nu, q = .005, 30.e9, .25, 1.
    patch = MindlinPatch(1, 1, 1., t, E, nu, 1., joint="none", n=24)
    x, y = patch.xy.T
    edge = (x == 0) | (x == 1) | (y == 0) | (y == 1)
    r = patch.solve(patch.strip_load(q, 1.), np.where(edge, 1.e16, 0.), tensionless=False)
    w, moment = st.navier_square_plate(q, 1., t, E, nu)
    assert r.converged
    assert r.w.max() == pytest.approx(w, rel=.005)
    assert r.sigma_max == pytest.approx(6 * moment / t**2, rel=.005)


def test_thick_strip_includes_transverse_shear_deflection():
    """nu=0 gives cylindrical bending between two simply supported edges."""
    t, E, q, L = .20, 30.e9, 1.e4, 1.
    patch = MindlinPatch(1, 1, L, t, E, 0., 1., joint="none", n=24)
    x = patch.xy[:, 0]
    edge = (x == 0) | (x == L)
    r = patch.solve(patch.strip_load(q, L), np.where(edge, 1.e16, 0.), tensionless=False)
    bending = 5 * q * L**4 / (384 * E * t**3 / 12.)
    shear = q * L**2 / (8 * KAPPA * (E/2.) * t)
    assert r.converged
    assert r.w.max() == pytest.approx(bending + shear, rel=.005)
    assert r.w.max() > 1.06 * bending


def test_uniform_pressure_on_two_pavers_equilibrates_without_bending():
    q = st.HEAVY.pressure
    patch = MindlinPatch(2, 1, .25, .05, 30.e9, .25, st.K_COMPACTED, joint="two-way", n=8)
    r = patch.solve(patch.strip_load(q, .5))
    assert r.converged
    assert r.w == pytest.approx(q / st.K_COMPACTED, rel=1.e-6)
    assert r.reaction.sum() == pytest.approx(q * 2 * .25**2, rel=st.BALANCE_TOL)
    assert r.sigma_max < 1.e-4 * q

