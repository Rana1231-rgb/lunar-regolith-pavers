"""Stage 4 tests: the heat solvers against exact textbook solutions."""
import numpy as np
import pytest

from pavers import material as mat, thermal as th

M = mat.Material(0.20)
CP = 900.0


def test_constant_flux_matches_semi_infinite_solution():
    """Surface rise = 2 q sqrt(t/pi) / sqrt(k rho c) (Carslaw and Jaeger)."""
    q, t_end = 2.0e5, 20.0
    res = th.solve_1d(M, 0.10, None, t_end, ground=False, radiate=False, cp_const=CP, q_const=q)
    for t in (1.0, 5.0, 20.0):
        i = np.argmin(abs(res.t - t))
        exact = th.analytic_constant_flux(q, M.k, M.rho, CP, res.t[i])
        assert res.surface[i] - th.T_INITIAL == pytest.approx(exact, rel=0.01)


def test_convection_matches_semi_infinite_solution():
    plume = th.Plume("check", 1500.0, 1.0e6, 1e9)
    res = th.solve_1d(M, 0.10, plume, 10.0, ground=False, radiate=False, cp_const=CP)
    for t in (0.5, 2.0, 10.0):
        i = np.argmin(abs(res.t - t))
        exact = th.analytic_convection(plume.h, M.k, M.rho, CP, res.t[i]) * (plume.T_gas - th.T_INITIAL)
        assert res.surface[i] - th.T_INITIAL == pytest.approx(exact, rel=0.01)


def test_energy_is_conserved():
    """Heat stored = flux x time when nothing is radiated and the back is insulated."""
    q, t_end = 1.0e5, 30.0
    res = th.solve_1d(M, 0.05, None, t_end, ground=False, radiate=False, cp_const=CP, q_const=q)
    stored = np.sum(M.rho * CP * (res.T[-1] - th.T_INITIAL) * res.dz)
    assert stored == pytest.approx(q * t_end, rel=1e-3)


def test_time_to_reach_formula_agrees_with_solver():
    q = 2.0e6
    dT = mat.T_SOFTEN - th.T_INITIAL
    t_hand = th.time_to_reach(dT, q, M.k, M.rho, CP)
    res = th.solve_1d(M, 0.05, None, 2 * t_hand, ground=False, radiate=False, cp_const=CP, q_const=q, n_out=400)
    t_num = np.interp(mat.T_SOFTEN, res.surface, res.t)
    assert t_num == pytest.approx(t_hand, rel=0.03)


def test_radiation_limits_surface_temperature():
    """With the plume on for a long time the surface settles where convection in
    equals radiation plus conduction out, so it stays below the gas temperature."""
    plume = th.Plume("check", 1073.0, 1.0e5, 1e9)
    res = th.solve_1d(M, 0.05, plume, 600.0)
    assert th.T_INITIAL < res.surface[-1] < plume.T_gas
    cold = th.solve_1d(M, 0.05, plume, 600.0, radiate=False)
    assert res.surface[-1] < cold.surface[-1]


def test_surface_cools_after_the_plume_stops():
    plume = th.zone(1.7, duration=5.0)
    res = th.solve_1d(M, 0.05, plume, 60.0)
    i = np.argmin(abs(res.t - 5.0))
    assert res.surface[-1] < res.surface[i] - 200.0


def test_free_plate_stress_is_zero_for_uniform_and_linear_profiles():
    z = np.linspace(0.0005, 0.0495, 50)
    dz = np.full(50, 0.001)
    for dT in (np.full(50, 300.0), 500.0 - 8000.0 * z):
        s = th.free_plate_stress(z, dz, dT, 0.05, 30e9, 11e-6, 0.25)
        assert np.abs(s).max() < 1e-3 * 30e9 * 11e-6 * 300


def test_free_plate_stress_is_self_balancing_and_matches_thin_skin_formula():
    """Thin hot skin (thickness d, rise dT) on a plate t: tension just under the
    skin tends to 4 * (dT d / t) * E alpha / (1 - nu); the skin itself is in compression."""
    t, d, dT, E, a, nu = 0.05, 0.0005, 800.0, 30e9, 11e-6, 0.25
    n = 2000
    dz = np.full(n, t / n)
    z = (np.arange(n) + 0.5) * t / n
    prof = np.where(z < d, dT, 0.0)
    s = th.free_plate_stress(z, dz, prof, t, E, a, nu)
    assert np.sum(s * dz) == pytest.approx(0.0, abs=1e-3)                       # no net force
    assert abs(np.sum(s * (z - t / 2) * dz)) < 1e-6 * E * a * dT * d * t          # no net moment
    assert s[z > d].max() == pytest.approx(4 * dT * d / t * E * a / (1 - nu), rel=0.05)
    assert s[0] < 0


def test_restrained_stress_formula():
    assert th.restrained_stress(100.0, 30e9, 11e-6, 0.25) == pytest.approx(-44e6)


def test_2d_with_closed_joint_equals_1d():
    plume = th.zone(1.7, duration=1e9)
    r2 = th.solve_2d(M, plume, 5.0, side_factor=0.0, n_out=6)
    r1 = th.solve_1d(M, 0.03, plume, 5.0, ground=False, first=5e-5)
    T2 = r2.T[-1, -1, :]                       # column far from the joint
    T1 = np.interp(r2.z, r1.z, r1.T[-1])
    assert T2[:15] == pytest.approx(T1[:15], rel=0.02)


def test_2d_corner_matches_product_solution():
    T1 = 1000.0
    plume = th.Plume("unused", 1000.0, 1.0, 1e9)
    r = th.solve_2d(M, plume, 4.0, cp_const=CP, dirichlet=T1, n_out=5)
    a = M.k / (M.rho * CP)
    X, Z = np.meshgrid(r.x, r.z, indexing="ij")
    exact = th.T_INITIAL + (T1 - th.T_INITIAL) * th.analytic_corner(X, Z, 4.0, a)
    near = (X < 0.01) & (Z < 0.01)
    assert np.abs(r.T[-1] - exact)[near].max() < 0.02 * (T1 - th.T_INITIAL)


def test_plume_numbers_come_from_the_source_table():
    core = th.zone(0.7)
    assert core.q_cold == pytest.approx(19.8788e6)
    assert core.T_gas == pytest.approx(3400 + 273.15)
    assert th.zone(1.7).T_gas < mat.T_SOFTEN < th.zone(1.3).T_gas
