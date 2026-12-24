"""Parametric interlocking paver generator.

One idea covers every family: a paver is a plan polygon whose edges move in or
out as you go up through the thickness. Each edge has an "offset profile"
d(z): positive pushes the edge outwards (a tongue), negative pulls it inwards
(a groove). A sloping profile gives an inclined face.

Families
--------
hex_tg        Hexagon, tongue on three alternate edges, groove on the other three.
square_tg     Square, tongue on two adjacent edges, groove on the other two.
topological   Square at mid-height with faces leaning alternately in and out
              (flattened truncated tetrahedron; Dyskin et al. 2001). Neighbours
              are turned 90 degrees. No tongues: blocks hold each other by shape.
dovetail      Square with dovetail keys in plan. Locks pavers together
              horizontally only; it carries no vertical load between pavers.

Outputs: watertight triangle mesh, exact volume, binary STL, plan drawings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import struct

import numpy as np


# --------------------------------------------------------------------------
# Edge offset profile
# --------------------------------------------------------------------------
@dataclass
class EdgeProfile:
    """Offset d of one edge as a function of height z (both in metres).

    Points are (z, d) pairs joined by straight lines. Repeating a z value makes
    a step (a horizontal ledge), which is how tongues and grooves are drawn.
    """

    z: np.ndarray
    d: np.ndarray

    def __post_init__(self):
        self.z = np.asarray(self.z, dtype=float)
        self.d = np.asarray(self.d, dtype=float)
        if np.any(np.diff(self.z) < 0):
            raise ValueError("profile z values must not decrease")

    def at(self, z: float, side: str = "-") -> float:
        """Offset at height z. At a step, side '-' is just below, '+' just above."""
        hits = np.flatnonzero(np.isclose(self.z, z, atol=1e-12))
        if hits.size:
            return float(self.d[hits[0] if side == "-" else hits[-1]])
        return float(np.interp(z, self.z, self.d))

    def steps(self) -> list[float]:
        zs = []
        for i in range(len(self.z) - 1):
            if np.isclose(self.z[i], self.z[i + 1], atol=1e-12):
                zs.append(float(self.z[i]))
        return zs

    def shifted(self, delta: float) -> "EdgeProfile":
        return EdgeProfile(self.z.copy(), self.d + delta)


def flat_profile(t: float, d: float = 0.0) -> EdgeProfile:
    return EdgeProfile([0.0, t], [d, d])


def key_profile(t: float, depth: float, key_height: float) -> EdgeProfile:
    """Tongue (depth > 0) or groove (depth < 0) centred on mid-height."""
    z0 = 0.5 * (t - key_height)
    z1 = 0.5 * (t + key_height)
    return EdgeProfile([0, z0, z0, z1, z1, t], [0, 0, depth, depth, 0, 0])


def slope_profile(t: float, tan_alpha: float) -> EdgeProfile:
    """Face leaning outwards going up (tan_alpha > 0) about the mid-height."""
    return EdgeProfile([0.0, t], [-0.5 * t * tan_alpha, 0.5 * t * tan_alpha])


# --------------------------------------------------------------------------
# Plane geometry helpers
# --------------------------------------------------------------------------
def polygon_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def offset_polygon(base: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Move edge i of a counter-clockwise polygon outwards by d[i].

    Edge i runs from vertex i to vertex i+1. New vertex i is where moved edge
    i-1 meets moved edge i.
    """
    n = len(base)
    e = np.roll(base, -1, axis=0) - base
    e = e / np.linalg.norm(e, axis=1)[:, None]
    normal = np.column_stack([e[:, 1], -e[:, 0]])  # outward for CCW
    pts = base + d[:, None] * normal  # a point on each moved edge
    out = np.empty_like(base)
    for i in range(n):
        j = (i - 1) % n
        a = np.column_stack([e[j], -e[i]])
        det = np.linalg.det(a)
        if abs(det) < 1e-12:
            raise ValueError("adjacent edges are parallel; remove collinear vertices")
        s = np.linalg.solve(a, pts[i] - pts[j])
        out[i] = pts[j] + s[0] * e[j]
    return out


def triangulate(poly: np.ndarray) -> list[tuple[int, int, int]]:
    """Ear clipping for a simple counter-clockwise polygon."""

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    idx = list(range(len(poly)))
    tris = []
    guard = 0
    while len(idx) > 3:
        guard += 1
        if guard > 10 * len(poly) ** 2:
            raise RuntimeError("triangulation failed (polygon not simple?)")
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = poly[i0], poly[i1], poly[i2]
            if cross(a, b, c) <= 1e-14:
                continue  # reflex or flat corner
            inside = False
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                p = poly[j]
                if cross(a, b, p) >= -1e-14 and cross(b, c, p) >= -1e-14 and cross(c, a, p) >= -1e-14:
                    inside = True
                    break
            if not inside:
                tris.append((i0, i1, i2))
                idx.pop(k)
                break
    tris.append(tuple(idx))
    return tris


# --------------------------------------------------------------------------
# Paver
# --------------------------------------------------------------------------
@dataclass
class Paver:
    family: str
    label: str
    base: np.ndarray  # (N, 2) counter-clockwise plan polygon at zero offset
    thickness: float
    profiles: list[EdgeProfile]
    pitch_area: float  # plan area one paver takes up in the pad, gaps included
    lattice: np.ndarray  # (2, 2) repeat vectors of the tiling
    motif: list[tuple[float, tuple[float, float]]]  # (rotation deg, offset) per cell
    mates: list[tuple[int, int]]  # edge pairs that face each other in the tiling
    params: dict = field(default_factory=dict)
    # Interlock description used by the structural stage.
    vertical_interlock: str = "none"  # 'key', 'incline' or 'none'
    key_height: float = 0.0  # tongue thickness (m) for 'key'
    key_depth: float = 0.0  # tongue projection (m) for 'key'
    edge_length: float = 0.0  # length of one mating edge (m)
    n_edges_sharing: int = 0  # number of edges that can pass vertical load

    # ---- cross-sections -------------------------------------------------
    def levels(self) -> list[tuple[float, str]]:
        zs = {0.0, self.thickness}
        stepz = set()
        for p in self.profiles:
            zs.update(float(v) for v in p.z)
            stepz.update(p.steps())
        out = []
        for z in sorted(zs):
            if z <= 0.0:
                out.append((z, "+"))
            elif z >= self.thickness:
                out.append((z, "-"))
            elif any(np.isclose(z, s) for s in stepz):
                out.extend([(z, "-"), (z, "+")])
            else:
                out.append((z, "-"))
        return out

    def section(self, z: float, side: str = "-") -> np.ndarray:
        d = np.array([p.at(z, side) for p in self.profiles])
        return offset_polygon(self.base, d)

    # ---- mesh -----------------------------------------------------------
    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        """Vertices (V, 3) and triangles (T, 3), outward facing, watertight."""
        levels = self.levels()
        n = len(self.base)
        verts = []
        for z, side in levels:
            sec = self.section(z, side)
            verts.append(np.column_stack([sec, np.full(n, z)]))
        verts = np.vstack(verts)
        tris = []
        for a, b, c in triangulate(self.section(*levels[0])):
            tris.append((a, c, b))  # bottom faces down
        top0 = (len(levels) - 1) * n
        for a, b, c in triangulate(self.section(*levels[-1])):
            tris.append((top0 + a, top0 + b, top0 + c))
        for k in range(len(levels) - 1):
            for i in range(n):
                a = k * n + i
                b = k * n + (i + 1) % n
                c = (k + 1) * n + (i + 1) % n
                d = (k + 1) * n + i
                tris.append((a, b, c))
                tris.append((a, c, d))
        return verts, np.array(tris, dtype=int)

    def volume(self) -> float:
        v, t = self.mesh()
        a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        return float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)

    def top_area(self) -> float:
        return polygon_area(self.section(self.thickness, "-"))

    def min_section_area(self) -> float:
        return min(polygon_area(self.section(z, s)) for z, s in self.levels())

    # ---- mass -----------------------------------------------------------
    def mass(self, bulk_density: float) -> float:
        return bulk_density * self.volume()

    def areal_mass(self, bulk_density: float) -> float:
        """kg per square metre of finished pad (joint gaps counted as area)."""
        return self.mass(bulk_density) / self.pitch_area

    def pavers_per_m2(self) -> float:
        return 1.0 / self.pitch_area

    # ---- tiling ---------------------------------------------------------
    def placements(self, nx: int, ny: int) -> list[tuple[float, np.ndarray]]:
        out = []
        for i in range(nx):
            for j in range(ny):
                origin = i * self.lattice[0] + j * self.lattice[1]
                for rot, off in self.motif:
                    out.append((rot, origin + np.asarray(off)))
        return out

    def placed_section(self, z, side, rot_deg, offset) -> np.ndarray:
        sec = self.section(z, side)
        c = self.centroid()
        th = np.radians(rot_deg)
        r = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        return (sec - c) @ r.T + c + offset

    def centroid(self) -> np.ndarray:
        return self.base.mean(axis=0)

    # ---- export ---------------------------------------------------------
    def write_stl(self, path: str) -> int:
        """Binary STL in millimetres. Returns the number of triangles written."""
        v, t = self.mesh()
        v = v * 1000.0
        a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        nrm = np.cross(b - a, c - a)
        length = np.linalg.norm(nrm, axis=1)
        keep = length > 1e-9  # drop zero-area triangles from flat steps
        a, b, c, nrm, length = a[keep], b[keep], c[keep], nrm[keep], length[keep]
        nrm = nrm / length[:, None]
        with open(path, "wb") as f:
            header = f"{self.family} paver, units mm, model geometry only".encode()
            f.write(header.ljust(80, b" "))
            f.write(struct.pack("<I", len(a)))
            for i in range(len(a)):
                f.write(struct.pack("<12fH", *nrm[i], *a[i], *b[i], *c[i], 0))
        return int(len(a))


def is_watertight(tris: np.ndarray) -> bool:
    """Every directed edge must be matched by its reverse exactly once."""
    edges = {}
    for t in tris:
        for i in range(3):
            e = (int(t[i]), int(t[(i + 1) % 3]))
            edges[e] = edges.get(e, 0) + 1
    return all(n == 1 and edges.get((b, a), 0) == 1 for (a, b), n in edges.items())


# --------------------------------------------------------------------------
# Family builders
# --------------------------------------------------------------------------
def _regular_polygon(n: int, across_flats: float) -> np.ndarray:
    r = across_flats / (2.0 * np.cos(np.pi / n))
    ang = np.arange(n) * 2 * np.pi / n
    return np.column_stack([r * np.cos(ang), r * np.sin(ang)])


def hex_tg(across_flats=0.25, thickness=0.05, key_depth=None, key_height=None, gap=0.002) -> Paver:
    """Hexagon with tongues on edges 0, 2, 4 and grooves on edges 1, 3, 5.

    Every paver is held down by three neighbours and holds three down.
    `gap` is the joint width left between pavers (sintering tolerance).
    """
    key_depth = thickness / 4 if key_depth is None else key_depth
    key_height = thickness / 3 if key_height is None else key_height
    base = _regular_polygon(6, across_flats)
    profiles = []
    for i in range(6):
        sign = 1.0 if i % 2 == 0 else -1.0
        profiles.append(key_profile(thickness, sign * key_depth, key_height).shifted(-gap / 2))
    f = across_flats
    lattice = np.array([[f * np.cos(np.pi / 6), f * np.sin(np.pi / 6)], [0.0, f]])
    side = across_flats / np.sqrt(3.0)
    return Paver(
        "hex_tg", "Hexagonal tongue-and-groove", base, thickness, profiles,
        pitch_area=np.sqrt(3.0) / 2.0 * f**2, lattice=lattice, motif=[(0.0, (0.0, 0.0))],
        mates=[(0, 3), (1, 4), (2, 5)],
        params=dict(across_flats=across_flats, thickness=thickness, key_depth=key_depth,
                    key_height=key_height, gap=gap),
        vertical_interlock="key", key_height=key_height, key_depth=key_depth,
        edge_length=side, n_edges_sharing=6,
    )


def square_tg(side=0.25, thickness=0.05, key_depth=None, key_height=None, gap=0.002) -> Paver:
    """Square with tongues on edges 0, 1 (bottom, right) and grooves on 2, 3."""
    key_depth = thickness / 4 if key_depth is None else key_depth
    key_height = thickness / 3 if key_height is None else key_height
    a = side
    base = np.array([[0, 0], [a, 0], [a, a], [0, a]], dtype=float)
    profiles = []
    for i in range(4):
        sign = 1.0 if i < 2 else -1.0
        profiles.append(key_profile(thickness, sign * key_depth, key_height).shifted(-gap / 2))
    return Paver(
        "square_tg", "Square tongue-and-groove", base, thickness, profiles,
        pitch_area=a * a, lattice=np.array([[a, 0.0], [0.0, a]]), motif=[(0.0, (0.0, 0.0))],
        mates=[(0, 2), (1, 3)],
        params=dict(side=side, thickness=thickness, key_depth=key_depth,
                    key_height=key_height, gap=gap),
        vertical_interlock="key", key_height=key_height, key_depth=key_depth,
        edge_length=a, n_edges_sharing=4,
    )


def topological(side=0.25, thickness=0.05, alpha_deg=20.0, gap=0.002) -> Paver:
    """Topologically interlocking block (flattened truncated tetrahedron).

    The mid-height section is a square of the given side. Two opposite faces
    lean outwards going up, the other two lean inwards. Neighbours are turned
    90 degrees, so each block sits on two neighbours and is sat on by two.
    The pad needs a fixed edge (kerb) to keep the blocks pushed together.
    """
    a = side
    tan_a = np.tan(np.radians(alpha_deg))
    if a - thickness * tan_a <= 0:
        raise ValueError("faces cross: reduce thickness or alpha")
    base = np.array([[0, 0], [a, 0], [a, a], [0, a]], dtype=float)
    profiles = []
    for i in range(4):
        sign = -1.0 if i % 2 == 0 else 1.0  # edges 0,2 (y faces) lean in; 1,3 lean out
        profiles.append(slope_profile(thickness, sign * tan_a).shifted(-gap / 2))
    return Paver(
        "topological", "Topological interlocking block", base, thickness, profiles,
        pitch_area=a * a, lattice=np.array([[2 * a, 0.0], [0.0, 2 * a]]),
        motif=[(0.0, (0.0, 0.0)), (90.0, (a, 0.0)), (90.0, (0.0, a)), (0.0, (a, a))],
        mates=[(0, 1), (2, 3), (0, 3), (1, 2)],  # after the 90 degree turn
        params=dict(side=side, thickness=thickness, alpha_deg=alpha_deg, gap=gap),
        vertical_interlock="incline", edge_length=a, n_edges_sharing=4,
    )


def dovetail(side=0.25, thickness=0.05, neck=None, head=None, key_depth=None, gap=0.002) -> Paver:
    """Square paver with dovetail keys in plan (straight vertical faces).

    Locks the pad together horizontally. It does NOT pass vertical load from
    one paver to the next, so structurally each paver acts alone.
    """
    a = side
    neck = a / 5 if neck is None else neck
    head = a / 3 if head is None else head
    c = a / 8 if key_depth is None else key_depth
    h, n2, h2 = a / 2, neck / 2, head / 2
    base = np.array([
        [0, 0], [h - n2, 0], [h - h2, c], [h + h2, c], [h + n2, 0],          # bottom socket
        [a, 0], [a, h - n2], [a + c, h - h2], [a + c, h + h2], [a, h + n2],  # right key
        [a, a], [h + n2, a], [h + h2, a + c], [h - h2, a + c], [h - n2, a],  # top key
        [0, a], [0, h + n2], [c, h + h2], [c, h - h2], [0, h - n2],          # left socket
    ], dtype=float)
    profiles = [flat_profile(thickness, -gap / 2) for _ in range(len(base))]
    return Paver(
        "dovetail", "Plan dovetail (horizontal lock only)", base, thickness, profiles,
        pitch_area=a * a, lattice=np.array([[a, 0.0], [0.0, a]]), motif=[(0.0, (0.0, 0.0))],
        mates=[],
        params=dict(side=side, thickness=thickness, neck=neck, head=head, key_depth=c, gap=gap),
        vertical_interlock="none", edge_length=a, n_edges_sharing=0,
    )


FAMILIES = {
    "hex_tg": hex_tg,
    "square_tg": square_tg,
    "topological": topological,
    "dovetail": dovetail,
}


def make(family: str, **kwargs) -> Paver:
    return FAMILIES[family](**kwargs)


def equal_area_size(family: str, plan_area: float) -> float:
    """Size parameter (across flats or side) that gives the wanted plan area."""
    if family == "hex_tg":
        return float(np.sqrt(2.0 * plan_area / np.sqrt(3.0)))
    return float(np.sqrt(plan_area))


# --------------------------------------------------------------------------
# Logistics
# --------------------------------------------------------------------------
def carry_table(paver: Paver, bulk_density: float, payloads: dict[str, float]) -> list[dict]:
    """How many pavers, and how much pad area, each carrier can take per trip."""
    m = paver.mass(bulk_density)
    rows = []
    for name, payload in payloads.items():
        n = int(payload // m)
        rows.append(dict(carrier=name, payload_kg=payload, pavers=n, area_m2=n * paver.pitch_area))
    return rows
