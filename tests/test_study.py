"""Stage 5 tests: the sizing rules behave as the formulas say."""
import numpy as np
import pytest

import run_stage3_5 as study
from pavers import structural as st

# Bending coefficients as found by the finite-element runs (outputs/results.json).
COEFF = {"none": {"c_slab": 0.72, "c_v": 0.0}, "two-way": {"c_slab": 0.41, "c_v": 0.53},
         "one-way": {"c_slab": 0.74, "c_v": 1.7}}


@pytest.mark.parametrize("family", list(study.FAMILY_JOINT))
def test_safety_factor_is_exactly_required_at_minimum_thickness(family):
    t = study.structural_min_thickness(0.2, family, st.HEAVY, COEFF)[0]
    assert study.structural_sf(0.2, t, family, st.HEAVY, COEFF) == pytest.approx(st.SF_REQUIRED)


@pytest.mark.parametrize("family", list(study.FAMILY_JOINT))
def test_more_porous_needs_thicker(family):
    ts = [study.structural_min_thickness(p, family, st.HEAVY, COEFF)[0] for p in (0.05, 0.2, 0.35)]
    assert ts[0] < ts[1] < ts[2]


def test_load_sharing_needs_less_thickness_and_heavier_lander_needs_more():
    tg = study.structural_min_thickness(0.2, "square_tg", st.HEAVY, COEFF)[0]
    dv = study.structural_min_thickness(0.2, "dovetail", st.HEAVY, COEFF)[0]
    lm = study.structural_min_thickness(0.2, "dovetail", st.LM, COEFF)[0]
    assert tg < dv and lm < dv


def test_hand_check_of_one_sizing_number():
    """Dovetail, 20 % porosity: t = L sqrt(c q SF / fr) worked by hand."""
    from pavers import material as mat
    fr = mat.Material(0.2).fr
    hand = 0.25 * np.sqrt(0.72 * st.HEAVY.pressure * 1.5 / fr)
    assert study.structural_min_thickness(0.2, "dovetail", st.HEAVY, COEFF)[0] == pytest.approx(hand)


def test_critical_porosity_brackets_the_failure():
    pc = study.critical_porosity(0.025, "dovetail", st.HEAVY, COEFF)
    assert study.structural_sf(pc - 0.01, 0.025, "dovetail", st.HEAVY, COEFF) > st.SF_REQUIRED
    assert study.structural_sf(pc + 0.01, 0.025, "dovetail", st.HEAVY, COEFF) < st.SF_REQUIRED
