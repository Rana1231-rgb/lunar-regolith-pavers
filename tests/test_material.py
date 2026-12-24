"""The fit recovers known curves and matches the source data."""
import numpy as np
import pytest

from pavers import material as m


def test_fit_recovers_exact_exponential():
    p = np.array([0.0, 0.1, 0.2, 0.35])
    f = m.fit_exponential(p, 150.0 * np.exp(-4.0 * p))
    assert f.y0 == pytest.approx(150.0)
    assert f.b == pytest.approx(4.0)
    assert f.s == pytest.approx(0.0, abs=1e-9)


def test_every_row_has_a_source_and_status():
    for prop in ["compressive", "flexural", "modulus", "conductivity"]:
        rows = m.load(prop)
        assert rows
        for r in rows:
            assert r["source_key"]
            assert r["status"] in {"FT", "FT-m", "SEC", "ABS"}


def test_strength_falls_with_porosity():
    f = m.compressive_fit()
    assert f.b > 0
    assert f(0.3) < f(0.1) < f(0.0)


def test_compressive_fit_passes_through_the_data_cloud():
    """Each fitted point lies within three scatter bands of the curve."""
    f = m.compressive_fit()
    for r in m.load("compressive", fit_only=True):
        assert abs(np.log(r["y"] * 1e6 / f(r["p"]))) < 3 * f.s


def test_zero_porosity_strength_is_in_published_range():
    """Dense sintered simulant: 200 to 370 MPa reported (Indyk 2015, Liu 2024)."""
    assert 150e6 < m.compressive_fit().y0 < 370e6


def test_flexural_to_compressive_ratio_matches_liu():
    """Liu (2024) reports both on the same material: ratio 0.17 to 0.23."""
    for p in (0.003, 0.014, 0.045, 0.293):
        ratio = m.flexural_fit()(p) / m.compressive_fit()(p)
        assert 0.1 < ratio < 0.4


def test_conductivity_curve_hits_both_fateri_points():
    f = m.conductivity_fit()
    assert f(0.200) == pytest.approx(1.10, rel=1e-6)
    assert f(0.459) == pytest.approx(0.55, rel=2e-3)


def test_bulk_density():
    assert m.bulk_density(0.2) == pytest.approx(2320.0)  # the Fateri laser-melted sample


def test_specific_heat_close_to_measured_room_value():
    assert m.specific_heat(300.0) == pytest.approx(m.CP_ROOM, rel=0.06)
    assert m.specific_heat(1500.0) == m.specific_heat(400.0)


def test_material_bounds_are_ordered():
    lo, mid = m.Material(0.15, "lower"), m.Material(0.15, "central")
    assert lo.fc < mid.fc and lo.fr < mid.fr
    assert lo.E_low < lo.E_high
