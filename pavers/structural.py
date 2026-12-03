"""Stage 3: structural check of a paver under a lander footpad.

Two levels, checked against each other:
  1. Hand-calculation formulas (beam and plate theory, rigid body on springs).
  2. A 2D finite-element plate model of a patch of pavers on a spring bed
     (Winkler foundation) that cannot pull downwards, with joints between pavers.

Sign convention: deflection w and loads are positive DOWNWARDS.
All of this is a model. Nothing has been load tested.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import G_MOON

# --------------------------------------------------------------------------
# Load cases and ground (sources in data/REFERENCES.md)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class FootpadLoad:
    name: str
    force: float      # N, on one footpad
    diameter: float   # m
    note: str = ""

    @property
    def pressure(self) -> float:
        return self.force / (np.pi * self.diameter**2 / 4.0)


PSI = 6894.76
# Apollo Lunar Module: footpad 37 in diameter, built to take 12 lb/in2 (Rogers 1972, NASA TN D-6850).
LM = FootpadLoad("Apollo LM class (footpad design pressure)", 12 * PSI * np.pi * (37 * 0.0254) ** 2 / 4,
                 37 * 0.0254, "12 psi on a 37 in footpad; Rogers (1972)")
# Mount et al. (2026): 50 ton (50,800 kg) lander, whole weight on one 1 m footpad, impact factor 1.3.
HEAVY = FootpadLoad("50 t lander, one-leg touchdown", 50800 * G_MOON * 1.3, 1.0,
                    "mass x lunar g x 1.3; Mount et al. (2026) Table 5")
LOADS = {"LM": LM, "HEAVY": HEAVY}

# Modulus of subgrade reaction k (Pa/m): pressure needed per metre of settlement.
K_UNDISTURBED = 800e3     # average from 776 astronaut bootprints (Lunar Sourcebook p. 519)
K_UNDISTURBED_95 = 200e3  # 95 % confidence value recommended by the Sourcebook
K_COMPACTED = 2167e3      # simulant at 80 % relative density (Mount et al. 2026, Table 4)
K_COMPACTED_RANGE = (1667e3, 2800e3)  # 70 % to 90 % relative density (same table)
Q_ULT_1M = 6000e3         # Pa, ultimate bearing capacity of a 1 m footing (Sourcebook p. 517)
SF_REQUIRED = 1.5         # allowable tension = 2/3 of strength, as in Mount et al. (2026)
PLUME_PRESSURE = (25.0e3, 42.9e3)  # Pa, vertical plume pressure, 10 t to 100 t landers (Mount Table 2)


# --------------------------------------------------------------------------
# Hand calculations
# --------------------------------------------------------------------------
def flexural_rigidity(E, t, nu):
    return E * t**3 / (12.0 * (1.0 - nu**2))


def radius_of_relative_stiffness(E, t, nu, k):
    """Westergaard's l. A paver much shorter than l behaves as a rigid block."""
    return (flexural_rigidity(E, t, nu) / k) ** 0.25


def settlement(pressure, k):
    return pressure / k


def void_span_stress(q, span, t):
    """Paver bridging a void as a simply supported one-way strip under pressure q.
    M = q L^2 / 8 per unit width, stress = 6 M / t^2. Conservative: support at the very edges."""
    return 0.75 * q * span**2 / t**2


def min_thickness_void(q, span, fr, sf=SF_REQUIRED):
    """Thickness at which the void-bridging stress equals fr / sf."""
    return span * np.sqrt(0.75 * q * sf / fr)


def navier_square_plate(q, a, t, E, nu, terms=79):
    """Simply supported square plate, uniform load (Timoshenko, Navier series).
    Returns centre deflection and centre bending moment per unit width."""
    D = flexural_rigidity(E, t, nu)
    w = m_x = 0.0
    for m in range(1, terms + 1, 2):
        for n in range(1, terms + 1, 2):
            amn = 16.0 * q / (np.pi**6 * m * n * D * ((m / a) ** 2 + (n / a) ** 2) ** 2)
            s = np.sin(m * np.pi / 2) * np.sin(n * np.pi / 2)
            w += amn * s
            m_x += D * amn * np.pi**2 * ((m / a) ** 2 + nu * (n / a) ** 2) * s
    return w, m_x


def rigid_half_loaded(q, L):
    """Rigid strip of length L on springs that cannot pull, loaded by pressure q
    over half its length (footpad edge at mid-paver). Per unit width.

    Load P = qL/2 acts at L/4 from the loaded end: outside the middle third,
    so the far end lifts off and the reaction is a triangle of length 3L/4.
    Returns (max bending moment, peak reaction pressure, contact length)."""
    P = q * L / 2.0
    c = 3.0 * (L / 4.0)                 # contact length
    p0 = 2.0 * P / c                    # peak reaction at the loaded end
    x = np.linspace(0.0, L, 4001)
    react = np.where(x <= c, p0 * (1 - x / c), 0.0)
    load = np.where(x <= L / 2, q, 0.0)
    net = react - load                  # upward positive
    shear = np.concatenate([[0.0], np.cumsum(0.5 * (net[1:] + net[:-1]) * np.diff(x))])
    moment = np.concatenate([[0.0], np.cumsum(0.5 * (shear[1:] + shear[:-1]) * np.diff(x))])
    return float(np.abs(moment).max()), float(p0), float(c)


def key_check(V_line, key_height, key_depth):
    """Tongue treated as a short cantilever carrying V_line (N per metre of edge)
    at mid-projection. Returns shear, root bending and bearing stresses (Pa)."""
    shear = 1.5 * V_line / key_height
    bending = 6.0 * V_line * (key_depth / 2.0) / key_height**2
    bearing = V_line / key_depth
    return dict(shear=shear, bending=bending, bearing=bearing)


def incline_check(V_line, thickness, alpha_deg, friction=0.0):
    """Topological block: vertical force V_line (N/m) carried on a face leaning
    alpha from vertical. Returns face contact stress and horizontal thrust (N/m)
    that the kerb must resist. Frictionless unless a friction coefficient is given."""
    a = np.radians(alpha_deg)
    normal = V_line / (np.sin(a) + friction * np.cos(a))
    thrust = normal * (np.cos(a) - friction * np.sin(a))
    face = thickness / np.cos(a)   # sloping face length per metre of edge
    return dict(contact=normal / face, thrust=thrust)


def two_block_sharing(P, k_area, ks):
    """Two rigid square blocks on springs (each k_area = k x plan area, N/m), joined
    along one edge by a shear spring ks (N/m). Uniform load P on block 1.

    The joint force V acts at the edge (eccentricity L/2), so each block also
    tilts: an edge force moves that edge by V (1 + 12 e^2 / L^2) / k_area = 4 V / k_area.
    Compatibility at the joint gives V = ks P / (k_area + 8 ks).
    Returns (edge settlement of block 1, of block 2, fraction of P passed across).
    Springs are allowed to pull here (no lift-off)."""
    V = ks * P / (k_area + 8.0 * ks)
    return (P - 4.0 * V) / k_area, 4.0 * V / k_area, V / P


# --------------------------------------------------------------------------
# Plate finite element (4-node, 12 degrees of freedom, Kirchhoff thin plate)
# --------------------------------------------------------------------------
def _basis(x, y):
    """12-term polynomial (Adini-Clough-Melosh) and its derivatives."""
    P = np.array([1, x, y, x*x, x*y, y*y, x**3, x*x*y, x*y*y, y**3, x**3*y, x*y**3], dtype=float)
    Px = np.array([0, 1, 0, 2*x, y, 0, 3*x*x, 2*x*y, y*y, 0, 3*x*x*y, y**3], dtype=float)
    Py = np.array([0, 0, 1, 0, x, 2*y, 0, x*x, 2*x*y, 3*y*y, x**3, 3*x*y*y], dtype=float)
    Pxx = np.array([0, 0, 0, 2, 0, 0, 6*x, 2*y, 0, 0, 6*x*y, 0], dtype=float)
    Pyy = np.array([0, 0, 0, 0, 0, 2, 0, 0, 2*x, 6*y, 0, 6*x*y], dtype=float)
    Pxy = np.array([0, 0, 0, 0, 1, 0, 0, 2*x, 2*y, 0, 3*x*x, 3*y*y], dtype=float)
    return P, Px, Py, Pxx, Pyy, Pxy


_GAUSS = np.polynomial.legendre.leggauss(4)


def element_matrices(a, b, D, nu):
    """Stiffness (12x12), load vector for unit pressure, and the matrix that
    gives curvatures at the element centre. Node order: (0,0),(a,0),(a,b),(0,b);
    freedoms per node: w, dw/dx, dw/dy."""
    nodes = [(0, 0), (a, 0), (a, b), (0, b)]
    C = np.zeros((12, 12))
    for i, (x, y) in enumerate(nodes):
        P, Px, Py, *_ = _basis(x, y)
        C[3 * i], C[3 * i + 1], C[3 * i + 2] = P, Px, Py
    Ci = np.linalg.inv(C)
    Dm = D * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    K = np.zeros((12, 12))
    f = np.zeros(12)
    gp, gw = _GAUSS
    for xi, wx in zip(gp, gw):
        for eta, wy in zip(gp, gw):
            x, y = 0.5 * a * (xi + 1), 0.5 * b * (eta + 1)
            P, _, _, Pxx, Pyy, Pxy = _basis(x, y)
            B = -np.vstack([Pxx, Pyy, 2 * Pxy]) @ Ci
            wt = wx * wy * a * b / 4.0
            K += B.T @ Dm @ B * wt
            f += (P @ Ci) * wt
    _, _, _, Pxx, Pyy, Pxy = _basis(a / 2, b / 2)
    Bc = -np.vstack([Pxx, Pyy, 2 * Pxy]) @ Ci
    return K, f, Bc, Dm, Ci


@dataclass
class PatchResult:
    w: np.ndarray               # nodal deflection (m), all pavers
    xy: np.ndarray              # nodal coordinates
    paver_of_node: np.ndarray
    sigma_max: float            # peak bending stress anywhere (Pa)
    sigma_by_paver: np.ndarray
    reaction: np.ndarray        # ground reaction force per node (N, upward)
    joint_force_max: float      # peak joint shear per metre of edge (N/m)
    total_load: float
    iterations: int
    load_by_paver: np.ndarray
    reaction_by_paver: np.ndarray


class PaverPatch:
    """npx x npy square pavers, each meshed n x n, on a no-tension spring bed.

    joint: 'two-way' (tongue-and-groove), 'one-way' (topological blocks: a block
           can only push DOWN on the neighbours its faces overhang), or 'none'.
    The hexagonal paver is analysed as a square of equal plan area.
    """

    def __init__(self, npx, npy, side, t, E, nu, k, joint="two-way", ks_line=None, n=4,
                 self_weight=0.0, edge="free"):
        self.npx, self.npy, self.L, self.t, self.E, self.nu = npx, npy, side, t, E, nu
        self.n, self.joint = n, joint
        self.h = side / n
        self.D = flexural_rigidity(E, t, nu)
        self.Ke, self.fe, self.Bc, self.Dm, self.Ci = element_matrices(self.h, self.h, self.D, nu)
        npn = (n + 1) ** 2
        self.npn = npn
        self.nn = npx * npy * npn
        xy = np.zeros((self.nn, 2))
        pav = np.zeros(self.nn, dtype=int)
        for py in range(npy):
            for px in range(npx):
                p = py * npx + px
                for j in range(n + 1):
                    for i in range(n + 1):
                        g = p * npn + j * (n + 1) + i
                        xy[g] = (px * side + i * self.h, py * side + j * self.h)
                        pav[g] = p
        self.xy, self.pav = xy, pav
        # tributary area and length factors for lumped springs
        wts = np.ones(n + 1)
        wts[0] = wts[-1] = 0.5
        self.trib = np.outer(wts, wts).ravel() * self.h**2
        self.kf = np.tile(self.trib, npx * npy) * k       # ground spring per node (N/m)
        self.self_weight = self_weight
        if ks_line is None:
            ks_line = E / (2 * (1 + nu)) * (4.0 / 3.0)       # G * key_height / key_depth = G * (t/3)/(t/4)
        self.ks_line = ks_line
        self._build_plate()
        self._build_joints(wts)

    def node(self, px, py, i, j):
        return (py * self.npx + px) * self.npn + j * (self.n + 1) + i

    def elements(self):
        n = self.n
        for p in range(self.npx * self.npy):
            for j in range(n):
                for i in range(n):
                    base = p * self.npn
                    yield p, [base + j * (n + 1) + i, base + j * (n + 1) + i + 1,
                              base + (j + 1) * (n + 1) + i + 1, base + (j + 1) * (n + 1) + i]

    def _build_plate(self):
        rows, cols, vals = [], [], []
        for _, nd in self.elements():
            dof = np.array([[3 * g, 3 * g + 1, 3 * g + 2] for g in nd]).ravel()
            rows.append(np.repeat(dof, 12))
            cols.append(np.tile(dof, 12))
            vals.append(self.Ke.ravel())
        self.Kp = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                shape=(3 * self.nn, 3 * self.nn))

    def _build_joints(self, wts):
        """List of (node_a, node_b, stiffness, mode). mode +1: transmits only when
        a is lower than b (a pushes down on b); -1 the reverse; 0 both ways."""
        J = []
        if self.joint == "none":
            self.joints = J
            return
        n = self.n
        for py in range(self.npy):
            for px in range(self.npx):
                even = (px + py) % 2 == 0
                if px + 1 < self.npx:
                    mode = 0 if self.joint == "two-way" else (1 if even else -1)
                    for j in range(n + 1):
                        J.append((self.node(px, py, n, j), self.node(px + 1, py, 0, j),
                                  self.ks_line * wts[j] * self.h, mode))
                if py + 1 < self.npy:
                    mode = 0 if self.joint == "two-way" else (-1 if even else 1)
                    for i in range(n + 1):
                        J.append((self.node(px, py, i, n), self.node(px, py + 1, i, 0),
                                  self.ks_line * wts[i] * self.h, mode))
        self.joints = J

    # ---- loads ----------------------------------------------------------
    def pressure_load(self, q_func, sub=6):
        """Nodal loads for a pressure field q_func(x, y) in Pa.

        Each node takes the average pressure over its own patch of plate (the
        same patch its ground spring stands for), sampled on a sub x sub grid.
        Using the same lumping for load and ground means uniform pressure gives
        exactly uniform settlement and no false bending."""
        F = np.zeros(3 * self.nn)
        n, h = self.n, self.h
        offs = (np.arange(sub) + 0.5) / sub - 0.5
        for g in range(self.nn):
            loc = g % self.npn
            i, j = loc % (n + 1), loc // (n + 1)
            x0, y0 = self.xy[g]
            xs = x0 + offs * h
            ys = y0 + offs * h
            if i == 0:
                xs = x0 + (offs + 0.5) * h / 2
            elif i == n:
                xs = x0 - (offs + 0.5) * h / 2
            if j == 0:
                ys = y0 + (offs + 0.5) * h / 2
            elif j == n:
                ys = y0 - (offs + 0.5) * h / 2
            qs = [q_func(x, y) for x in xs for y in ys]
            F[3 * g] = np.mean(qs) * self.trib[loc]
        return F

    def footpad(self, load: FootpadLoad, cx, cy):
        r2 = (load.diameter / 2) ** 2
        return self.pressure_load(lambda x, y: load.pressure if (x - cx) ** 2 + (y - cy) ** 2 <= r2 else 0.0)

    # ---- solve ----------------------------------------------------------
    def solve(self, F, support=None, max_iter=60, tensionless=True) -> PatchResult:
        """support: optional array (per node) multiplying the ground spring
        (0 = void under that node)."""
        kf = self.kf * (1.0 if support is None else support)
        F = F.copy()
        F[0::3] += np.tile(self.trib, self.npx * self.npy) * self.self_weight
        ground_on = np.ones(self.nn, dtype=bool)
        joint_on = np.ones(len(self.joints), dtype=bool)
        ja = np.array([j[0] for j in self.joints], dtype=int)
        jb = np.array([j[1] for j in self.joints], dtype=int)
        jk = np.array([j[2] for j in self.joints], dtype=float)
        jm = np.array([j[3] for j in self.joints], dtype=int)
        soft = 1e-9 * self.kf.max()   # tiny spring so a lifted-off block is not singular
        for it in range(1, max_iter + 1):
            diag = np.zeros(3 * self.nn)
            diag[0::3] = np.where(ground_on, kf, 0.0) + soft
            K = self.Kp + sp.diags(diag)
            if len(ja):
                kk = np.where(joint_on, jk, 0.0)
                a, b = 3 * ja, 3 * jb
                K = K + sp.csr_matrix((np.concatenate([kk, kk, -kk, -kk]),
                                       (np.concatenate([a, b, a, b]), np.concatenate([a, b, b, a]))),
                                      shape=K.shape)
            u = spla.spsolve(K.tocsc(), F)
            w = u[0::3]
            new_ground = (w > 0.0) if tensionless else ground_on
            if len(ja):
                rel = w[ja] - w[jb]
                new_joint = (jm == 0) | ((jm == 1) & (rel > 0)) | ((jm == -1) & (rel < 0))
            else:
                new_joint = joint_on
            if np.array_equal(new_ground, ground_on) and np.array_equal(new_joint, joint_on):
                break
            ground_on, joint_on = new_ground, new_joint
        reaction = np.where(ground_on, kf, 0.0) * w
        # bending stress at element centres
        npav = self.npx * self.npy
        sig = np.zeros(npav)
        for p, nd in self.elements():
            dof = np.array([[3 * g, 3 * g + 1, 3 * g + 2] for g in nd]).ravel()
            M = self.Dm @ (self.Bc @ u[dof])
            mavg, rad = 0.5 * (M[0] + M[1]), np.hypot(0.5 * (M[0] - M[1]), M[2])
            s = 6.0 * max(abs(mavg + rad), abs(mavg - rad)) / self.t**2
            sig[p] = max(sig[p], s)
        jf = 0.0
        if len(ja):
            force = np.where(joint_on, jk, 0.0) * np.abs(w[ja] - w[jb])
            line = force / (jk / self.ks_line)
            jf = float(line.max())
        Fw = F[0::3]
        return PatchResult(w, self.xy, self.pav, float(sig.max()), sig, reaction, jf, float(Fw.sum()), it,
                           np.bincount(self.pav, weights=Fw, minlength=npav),
                           np.bincount(self.pav, weights=reaction, minlength=npav))


JOINT_MODE = {"hex_tg": "two-way", "square_tg": "two-way", "topological": "one-way", "dovetail": "none"}


# --------------------------------------------------------------------------
# Standard scenarios used in the study
# --------------------------------------------------------------------------
def run_scenarios(side, t, E, nu, k, q, joint, rho=0.0, n=8):
    """Three load positions on a 6 x 3 patch, footpad edge taken as a straight
    line because the footpad (about 1 m) is much wider than a paver.

    edge_mid   footpad edge across the middle of a paver (tilting, bending)
    edge_joint footpad edge along a joint (step between pavers, joint shear)
    void       one fully loaded paver has lost the ground under its middle 80 %
    Returns a dict of results per scenario.
    """
    out = {}
    sw = rho * t * G_MOON
    L = side

    def patch():
        return PaverPatch(6, 3, L, t, E, nu, k, joint=joint, n=n, self_weight=sw)

    for name, x_edge in (("edge_mid", 2.5 * L), ("edge_joint", 3.0 * L)):
        P = patch()
        r = P.solve(P.pressure_load(lambda x, y: q if x < x_edge else 0.0))
        mid = np.isclose(P.xy[:, 1], 1.5 * L)                     # centre line of the middle row
        a = r.w[mid & np.isclose(P.xy[:, 0], 3 * L) & (r.paver_of_node % 6 == 2)].mean()
        b = r.w[mid & np.isclose(P.xy[:, 0], 3 * L) & (r.paver_of_node % 6 == 3)].mean()
        out[name] = dict(sigma=r.sigma_max, joint=r.joint_force_max, step=abs(a - b),
                         w_max=float(r.w.max()), uplift=float(-min(r.w.min(), 0.0)),
                         converged=r.iterations < 60)
    P = patch()
    centre = 6 * 1 + 1                                              # paver (1, 1), fully under the load
    x, y = P.xy[:, 0], P.xy[:, 1]
    hole = (P.pav == centre) & (np.abs(x - 1.5 * L) < 0.4 * L + 1e-9)
    support = np.where(hole, 0.0, 1.0)
    r = P.solve(P.pressure_load(lambda x, y: q if x < 3.0 * L else 0.0), support=support)
    out["void"] = dict(sigma=float(r.sigma_by_paver[centre]), joint=r.joint_force_max,
                       shed=float(1 - r.reaction_by_paver[centre] / r.load_by_paver[centre]),
                       w_max=float(r.w.max()), converged=r.iterations < 60)
    return out
