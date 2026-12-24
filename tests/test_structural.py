"""The plate model against textbook solutions and hand calculations."""
import numpy as np
import pytest

from pavers import structural as st


def _edge_mask(patch):
    x, y = patch.xy[:, 0], patch.xy[:, 1]
    L = patch.L
    return np.isclose(x, 0) | np.isclose(x, L) | np.isclose(y, 0) | np.isclose(y, L)


def test_simply_supported_plate_matches_navier():
    """Square plate, simple supports, uniform load (Timoshenko)."""
    a, t, E, nu, q = 1.0, 0.05, 30e9, 0.25, 10e3
    patch = st.PaverPatch(1, 1, a, t, E, nu, k=1.0, joint="none", n=16)
    support = np.where(_edge_mask(patch), 1e16, 0.0)
    res = patch.solve(patch.pressure_load(lambda x, y: q), support=support, tensionless=False)
    w_ref, m_ref = st.navier_square_plate(q, a, t, E, nu)
    assert res.w.max() == pytest.approx(w_ref, rel=0.02)
    assert res.sigma_max == pytest.approx(6 * m_ref / t**2, rel=0.03)


def test_navier_coefficients_match_timoshenko_table():
    """nu = 0.3: w = 0.00406 q a^4 / D, M = 0.0479 q a^2."""
    q, a, t, E, nu = 1.0, 1.0, 0.1, 1.0, 0.3
    w, m = st.navier_square_plate(q, a, t, E, nu)
    assert w * st.flexural_rigidity(E, t, nu) == pytest.approx(0.00406, rel=0.005)
    assert m == pytest.approx(0.0479, rel=0.005)


def test_point_load_on_large_plate_on_springs_matches_hertz():
    """Infinite plate on a Winkler bed, point load: w0 = P / (8 k l^2)."""
    t, E, nu, k, P = 0.05, 30e9, 0.25, 50e6, 1000.0
    ell = st.radius_of_relative_stiffness(E, t, nu, k)
    side = 12 * ell
    patch = st.PaverPatch(1, 1, side, t, E, nu, k, joint="none", n=48)
    F = np.zeros(3 * patch.nn)
    centre = patch.node(0, 0, 24, 24)
    F[3 * centre] = P
    res = patch.solve(F, tensionless=False)
    assert res.w[centre] == pytest.approx(P / (8 * k * ell**2), rel=0.03)


def test_uniform_pressure_gives_uniform_settlement_and_no_bending():
    q, k = 136e3, 2167e3
    patch = st.PaverPatch(1, 1, 0.25, 0.05, 30e9, 0.25, k, joint="none")
    res = patch.solve(patch.pressure_load(lambda x, y: q))
    assert res.w == pytest.approx(st.settlement(q, k), rel=1e-4)
    assert res.sigma_max < 1e-3 * q


def test_vertical_equilibrium():
    patch = st.PaverPatch(4, 4, 0.25, 0.05, 30e9, 0.25, 2167e3, joint="two-way")
    res = patch.solve(patch.footpad(st.HEAVY, 0.4, 0.55))
    assert res.reaction.sum() == pytest.approx(res.total_load, rel=1e-8)


def test_two_block_load_sharing_matches_hand_formula():
    L, k, ks_line, q = 0.25, 2167e3, 5e6, 100e3
    patch = st.PaverPatch(2, 1, L, 0.05, 30e12, 0.25, k, joint="two-way", ks_line=ks_line, n=16)
    res = patch.solve(patch.pressure_load(lambda x, y: q if x < L else 0.0), tensionless=False)
    w1, w2, share = st.two_block_sharing(q * L * L, k * L * L, ks_line * L)
    at_joint = np.isclose(res.xy[:, 0], L)
    assert res.w[at_joint & (res.paver_of_node == 0)].mean() == pytest.approx(w1, rel=0.02)
    assert res.w[at_joint & (res.paver_of_node == 1)].mean() == pytest.approx(w2, rel=0.02)
    assert res.reaction_by_paver[1] / res.total_load == pytest.approx(share, rel=0.02)


def test_one_way_joint_only_transmits_downward_push():
    """Topological blocks: the 'even' block overhangs its x-neighbour, so loading
    the even block shares load; loading the odd block does not."""
    L, k = 0.25, 2167e3
    kw = dict(joint="one-way", ks_line=5e6)
    a = st.PaverPatch(2, 1, L, 0.05, 30e12, 0.25, k, **kw)
    res = a.solve(a.pressure_load(lambda x, y: 1e5 if x < L else 0.0))
    assert res.reaction_by_paver[1] > 0.05 * res.total_load
    res = a.solve(a.pressure_load(lambda x, y: 1e5 if x > L else 0.0))
    assert res.reaction_by_paver[0] < 1e-6 * res.total_load


def test_void_bridging_matches_beam_formula():
    """Paver supported on two opposite edges only: stress = 0.75 q L^2 / t^2."""
    L, t, q = 0.25, 0.05, 136e3
    patch = st.PaverPatch(1, 1, L, t, 30e9, 0.0, k=1.0, joint="none", n=16)
    x = patch.xy[:, 0]
    support = np.where(np.isclose(x, 0) | np.isclose(x, L), 1e16, 0.0)
    res = patch.solve(patch.pressure_load(lambda x, y: q), support=support, tensionless=False)
    assert res.sigma_max == pytest.approx(st.void_span_stress(q, L, t), rel=0.02)


def test_half_loaded_rigid_paver_lifts_off_and_matches_hand_moment():
    L, t, q, k = 0.25, 0.05, 136e3, 2167e3
    m_hand, p0, contact = st.rigid_half_loaded(q, L)
    assert contact == pytest.approx(0.75 * L)
    patch = st.PaverPatch(1, 1, L, t, 30e9, 0.0, k, joint="none", n=16)
    res = patch.solve(patch.pressure_load(lambda x, y: q if x < L / 2 else 0.0))
    assert (res.w <= 0).any()  # far edge has lifted
    assert res.sigma_max == pytest.approx(6 * m_hand / t**2, rel=0.10)
    assert res.reaction.sum() == pytest.approx(q * L * L / 2, rel=1e-6)


def test_min_thickness_inverts_the_stress_formula():
    q, L, fr = 136e3, 0.25, 15e6
    t = st.min_thickness_void(q, L, fr)
    assert st.void_span_stress(q, L, t) == pytest.approx(fr / st.SF_REQUIRED)


def test_load_cases_reproduce_source_numbers():
    assert st.LM.pressure == pytest.approx(12 * st.PSI)
    assert st.LM.diameter == pytest.approx(0.94, abs=0.001)
    assert st.HEAVY.force == pytest.approx(107e3, rel=0.01)   # 50.8 t x 1.62 x 1.3


def test_key_and_incline_checks():
    k = st.key_check(8500.0, 0.05 / 3, 0.0125)
    assert k["shear"] == pytest.approx(1.5 * 8500 / (0.05 / 3))
    inc = st.incline_check(1000.0, 0.05, 20.0)
    assert inc["thrust"] == pytest.approx(1000.0 / np.tan(np.radians(20.0)))


@pytest.mark.parametrize("n", [5, 6, 8, 10, 12, 16])
def test_clipped_tributaries_preserve_void_width_and_load(n):
    L, q = 0.25, 136e3
    patch = st.PaverPatch(3, 2, L, 0.025, 20e9, 0.25, st.K_COMPACTED, joint="none", n=n)
    support = patch.strip_support(4)
    assert np.all(support[patch.pav != 4] == 1.)
    assert np.all((support >= 0.) & (support <= 1.))
    assert support[patch.pav == 4] @ patch.trib == pytest.approx(0.2 * L**2, abs=1.e-14)
    assert patch.strip_load(q, 1.43 * L).sum() == pytest.approx(1.43 * q * 2 * L**2)


@pytest.mark.parametrize("joint", ["none", "two-way", "one-way"])
def test_field_and_support_balance_at_partial_load(joint):
    L, t, rho, q = 0.25, 0.025, 2320., st.HEAVY.pressure
    patch, r, _ = st.void_case(L, t, 30e9, 0.25, st.K_COMPACTED, q, joint, rho, n=6,
                               load_fraction=0.4)
    assert r.converged
    assert r.total_load == pytest.approx((0.4 * 9 * q + 18 * rho * t * st.G_MOON) * L**2)
    assert r.balance_error <= st.BALANCE_TOL
    assert r.residual_error <= st.RESIDUAL_TOL
    assert r.reaction.min() >= 0.
    assert r.sigma_element.shape == (18, 6, 6)
    assert r.sigma_element.max(axis=(1, 2)) == pytest.approx(r.sigma_by_paver)
    assert r.sigma_max == pytest.approx(r.sigma_element.max())
    assert (r.edge_transfer_max == 0.) == (joint == "none")
    assert r.edge_transfer_max <= L * r.joint_force_max + 1.e-10
    assert np.allclose(patch.xy, r.xy)


def test_residual_detects_unsolved_contact_and_capped_iteration_count():
    patch = st.PaverPatch(1, 1, 0.25, 0.05, 30e9, 0.25, st.K_COMPACTED, joint="none", n=8)
    F = patch.strip_load(136e3, 0.125)
    r = patch.solve(F, max_iter=1)
    assert not r.converged
    assert r.residual_error > st.RESIDUAL_TOL
    assert patch.solve(F).converged


def test_unilateral_free_travel_and_rotated_checkerboard():
    patch = st.PaverPatch(2, 1, 0.25, 0.025, 30e9, 0.25, st.K_COMPACTED,
                          joint="one-way", joint_gap=0.005)
    r = patch.solve(patch.strip_load(5e3, 0.25))
    assert r.converged and r.joint_force_max == 0.
    r = patch.solve(patch.strip_load(50e3, 0.25))
    assert r.converged and r.joint_force_max > 0.
    rotated = st.PaverPatch(2, 1, 0.25, 0.025, 30e9, 0.25, st.K_COMPACTED,
                            joint="one-way", reverse_pattern=True)
    r = rotated.solve(rotated.strip_load(50e3, 0.25))
    assert r.converged and r.joint_force_max == 0.


@pytest.mark.parametrize("t", [0.075, 0.13])
def test_stiff_one_way_void_reaches_equilibrium(t):
    from pavers.material import Material
    m = Material(.20)
    _, r, _ = st.void_case(.25, t, m.E_high, m.nu, st.K_COMPACTED, st.HEAVY.pressure,
                           "one-way", m.rho)
    assert r.converged
    assert r.reaction.sum() == pytest.approx(r.total_load, rel=st.BALANCE_TOL)
    assert r.joint_force_max < 3. * st.HEAVY.pressure * .25
