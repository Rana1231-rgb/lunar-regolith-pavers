"""Check orientation independently of the stored tables and figure captions."""
import pytest

from edge_forces import resolve
from gap_depth import recessed
from plate_control import compare


@pytest.mark.parametrize("reverse", [False, True])
def test_deep_recess_recovers_signed_edge_solution(reverse):
    open_case = resolve(0.025, "one-way", reverse=reverse)
    deep = recessed("one-way", 0.35, reverse=reverse)
    assert deep["gap_recontact_pct"] == 0
    assert deep["stress_MPa"] == pytest.approx(open_case["stress_MPa"], rel=1e-6)
    assert deep["transfer_pct"] == pytest.approx(open_case["transfer_pct"], rel=1e-6)
    assert deep["reverse"] == reverse


@pytest.mark.parametrize("t", [0.025, 0.050])
def test_contact_orientations_bracket_free_slip_on_reference_grid(t):
    east = compare("one-way", t, 8)
    north = compare("one-way", t, 8, reverse=True)
    free = compare("none", t, 8)
    for theory in ("kirchhoff", "mindlin"):
        stress = theory + "_gap_slab_MPa"
        assert east[stress] > free[stress] > north[stress]
        assert free[theory + "_net_edge_kN"] == 0
    assert free["change_pct_net_edge_kN"] is None



@pytest.mark.parametrize("t", [0.025, 0.050])
def test_floor_support_reverses_free_slip_comparison(t):
    free = recessed("none", 0.100, t=t)
    assert free["gap_recontact_pct"] == pytest.approx(100)
    for reverse in (True, False):
        inclined = recessed("one-way", 0.100, t=t, reverse=reverse)
        assert inclined["gap_recontact_pct"] == 0
        assert free["stress_MPa"] < inclined["stress_MPa"]
        open_case = resolve(t, "one-way", reverse=reverse)
        assert inclined["stress_MPa"] == pytest.approx(open_case["stress_MPa"], rel=1e-6)
