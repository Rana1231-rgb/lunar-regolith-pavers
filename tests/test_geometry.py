"""Geometry is checked against exact hand formulas."""
import os
import struct

import numpy as np
import pytest

from pavers import geometry as g


ALL = ["hex_tg", "square_tg", "topological", "dovetail"]


@pytest.mark.parametrize("family", ALL)
def test_mesh_is_watertight(family):
    _, tris = g.make(family).mesh()
    assert g.is_watertight(tris)


@pytest.mark.parametrize("family", ["square_tg", "dovetail"])
def test_volume_fills_pitch_when_no_gap(family):
    """With zero joint gap the pavers fill the pad, so V = pitch area x thickness."""
    p = g.make(family, gap=0.0)
    assert p.volume() == pytest.approx(p.pitch_area * p.thickness, rel=1e-9)


def test_hex_volume_hand_formula():
    """Where three hexagons meet, the three shifted joint lines leave a small
    triangular pocket in the key layer: an equilateral triangle of inradius w
    (area 3*sqrt(3)*w^2). Each paver owns two corners' worth (6 corners / 3)."""
    p = g.hex_tg(gap=0.0)
    w, h = p.key_depth, p.key_height
    pocket = 2 * 3 * np.sqrt(3) * w**2 * h
    assert p.volume() == pytest.approx(p.pitch_area * p.thickness - pocket, rel=1e-9)
    assert pocket / p.volume() < 0.015


def test_hexagon_area_formula():
    p = g.hex_tg(across_flats=0.3, gap=0.0)
    assert g.polygon_area(p.base) == pytest.approx(np.sqrt(3) / 2 * 0.3**2)
    assert p.edge_length == pytest.approx(0.3 / np.sqrt(3))


def test_topological_volume_hand_formula():
    """V = integral of (a + 2s)(a - 2s) dz, s = z tan(alpha), z from -t/2 to t/2
         = a^2 t - tan^2(alpha) t^3 / 3."""
    a, t, alpha = 0.25, 0.06, 25.0
    p = g.topological(side=a, thickness=t, alpha_deg=alpha, gap=0.0)
    tan2 = np.tan(np.radians(alpha)) ** 2
    # Mid-section is a x a, so the pitch is a^2 and the solid is slightly less.
    assert p.volume() == pytest.approx(a * a * t - tan2 * t**3 / 3.0, rel=1e-9)


def test_topological_pitch_note():
    """The test above shows V < a^2 t: small wedge voids remain at each corner.
    Check they are small (under 2 % for the default block)."""
    p = g.topological(gap=0.0)
    void = 1 - p.volume() / (p.pitch_area * p.thickness)
    assert 0 < void < 0.02


def test_gap_reduces_volume_by_expected_amount_square():
    a, t, gap = 0.25, 0.05, 0.004
    p = g.square_tg(side=a, thickness=t, gap=gap)
    assert p.volume() == pytest.approx((a - gap) ** 2 * t, rel=1e-9)


@pytest.mark.parametrize("family", ["hex_tg", "square_tg"])
def test_mating_edges_leave_exactly_the_gap(family):
    """Tongue offset + groove offset = -gap at every height."""
    gap = 0.003
    p = g.make(family, gap=gap)
    for i, j in p.mates:
        for z, side in p.levels():
            assert p.profiles[i].at(z, side) + p.profiles[j].at(z, side) == pytest.approx(-gap)


def test_topological_faces_mate_after_quarter_turn():
    gap = 0.002
    p = g.topological(gap=gap)
    # An x-face (edge 1, leans out) meets a neighbour's y-face (edge 0, leans in).
    for z in np.linspace(0, p.thickness, 7):
        assert p.profiles[1].at(z) + p.profiles[0].at(z) == pytest.approx(-gap)


def test_topological_rejects_crossing_faces():
    with pytest.raises(ValueError):
        g.topological(side=0.1, thickness=0.2, alpha_deg=45)


def test_mass_and_areal_mass():
    p = g.square_tg(side=0.2, thickness=0.05, gap=0.0)
    rho = 2000.0
    assert p.mass(rho) == pytest.approx(0.2 * 0.2 * 0.05 * rho)
    assert p.areal_mass(rho) == pytest.approx(0.05 * rho)
    assert p.pavers_per_m2() == pytest.approx(25.0)


def test_equal_area_sizes():
    for fam in ALL:
        s = g.equal_area_size(fam, 0.05)
        key = "across_flats" if fam == "hex_tg" else "side"
        assert g.make(fam, **{key: s}).pitch_area == pytest.approx(0.05)


def test_triangulate_nonconvex_area():
    p = g.dovetail(gap=0.0)
    tris = g.triangulate(p.base)
    area = sum(g.polygon_area(p.base[list(t)]) for t in tris)
    assert area == pytest.approx(0.25**2)
    assert len(tris) == len(p.base) - 2


def test_carry_table():
    p = g.square_tg(side=0.2, thickness=0.05, gap=0.0)  # 4 kg at 2000 kg/m3
    rows = g.carry_table(p, 2000.0, {"cart": 10.0})
    assert rows[0]["pavers"] == 2
    assert rows[0]["area_m2"] == pytest.approx(0.08)


def test_stl_roundtrip(tmp_path):
    p = g.hex_tg()
    path = os.path.join(tmp_path, "hex.stl")
    n = p.write_stl(path)
    with open(path, "rb") as f:
        f.seek(80)
        (count,) = struct.unpack("<I", f.read(4))
        data = f.read()
    assert count == n
    assert len(data) == 50 * n
    # Volume recomputed from the STL triangles (mm^3) matches the model.
    rec = np.frombuffer(data, dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    v = rec["v"].reshape(-1, 3, 3).astype(float)
    vol = np.sum(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2]))) / 6.0
    assert vol * 1e-9 == pytest.approx(p.volume(), rel=1e-5)
