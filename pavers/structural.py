"""Structural check of a paver under a lander footpad.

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
# Load cases and ground (sources in data/references.txt)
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


PRODUCTION_N = 8             # elements along each paver edge
VOID_PAVER = 7               # zero-based (1,1) on the 6 x 3 patch
VOID_FRACTION = 0.80
BALANCE_TOL = 1e-7           # absolute patch imbalance relative to applied load
RESIDUAL_TOL = 1e-7          # peak nodal residual relative to applied load
PSI = 6894.76
# Apollo Lunar Module: footpad 37 in diameter, built to take 12 lb/in2 (Rogers 1972, NASA TN D-6850).
LM = FootpadLoad("Apollo LM class (footpad design pressure)", 12 * PSI * np.pi * (37 * 0.0254) ** 2 / 4,
                 37 * 0.0254, "12 psi on a 37 in footpad; Rogers (1972)")
# Mount et al. (2025): 50.8 t (50,800 kg) lander, whole weight on one 1 m footpad, impact factor 1.3.
HEAVY = FootpadLoad("50.8 t lander, single footpad", 50800 * G_MOON * 1.3, 1.0,
                    "mass x lunar g x 1.3; Mount et al. (2025) Table 5")
LOADS = {"LM": LM, "HEAVY": HEAVY}

# Modulus of subgrade reaction k (Pa/m): pressure needed per metre of settlement.
K_UNDISTURBED = 800e3     # average from 776 astronaut bootprints (Lunar Sourcebook p. 519)
K_UNDISTURBED_95 = 200e3  # 95 % confidence value recommended by the Sourcebook
K_COMPACTED = 2167e3      # simulant at 80 % relative density (Mount et al. 2025, Table 4)
K_COMPACTED_RANGE = (1667e3, 2800e3)  # 70 % to 90 % relative density (same table)
Q_ULT_1M = 6000e3         # Pa, ultimate bearing capacity of a 1 m footing (Sourcebook p. 517)
SF_REQUIRED = 1.5         # allowable tension = 2/3 of strength, as in Mount et al. (2025)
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
    M = q L^2 / 8 per unit width, stress = 6 M / t^2. Support at the two edges."""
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
    sigma_element: np.ndarray   # [paver, iy, ix], absolute principal surface peak (Pa)
    converged: bool
    balance_error: float        # |sum R - sum F| / sum |F|
    residual_error: float       # largest nodal residual / total absolute load
    edge_transfer_max: float    # highest absolute net transfer across one full edge (N)


class PaverPatch:
    """npx x npy square pavers, each meshed n x n, on a no-tension spring bed.

    joint: 'two-way' (tongue-and-groove), 'one-way' (topological blocks: a block
           can only push DOWN on the neighbours its faces overhang), or 'none'.
    The hexagonal paver is analysed as a square of equal plan area.
    """

    def __init__(self, npx, npy, side, t, E, nu, k, joint="two-way", ks_line=None, n=4,
                 self_weight=0.0, edge="free", joint_gap=0.0, reverse_pattern=False):
        self.npx, self.npy, self.L, self.t, self.E, self.nu = npx, npy, side, t, E, nu
        if joint not in ("none", "one-way", "two-way"):
            raise ValueError("Unknown joint mode")
        if min(npx, npy, side, t, E, k, n) <= 0 or not -1 < nu < 0.5:
            raise ValueError("Invalid patch dimensions or elastic parameters")
        if edge != "free":
            raise ValueError("Only free edges are implemented")
        if joint_gap < 0 or (joint != "one-way" and (joint_gap or reverse_pattern)):
            raise ValueError("Only one-way joints can have free travel or reversed orientation")
        if ks_line is not None and ks_line < 0:
            raise ValueError("Joint stiffness cannot be negative")
        self.joint_gap = joint_gap  # vertical free travel (m)
        self.reverse_pattern = reverse_pattern
        self.n, self.joint = n, joint
        self.h = side / n
        self.D = flexural_rigidity(E, t, nu)
        self.Ke, self.fe, self.Bc, self.Dm, self.Ci = element_matrices(self.h, self.h, self.D, nu)
        npn = (n + 1) ** 2
        self.npn = npn
        self.nn = npx * npy * npn
        self.pav, local = np.divmod(np.arange(self.nn), npn)
        iy, ix = np.divmod(local, n + 1)
        py, px = np.divmod(self.pav, npx)
        self.xy = np.column_stack((px * side + ix * self.h, py * side + iy * self.h))
        self._x_lo = self.xy[:, 0] - np.where(ix > 0, self.h / 2, 0.)
        self._x_hi = self.xy[:, 0] + np.where(ix < n, self.h / 2, 0.)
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
        nodes = np.arange(self.nn).reshape(-1, self.n + 1, self.n + 1)
        base = nodes[:, :-1, :-1].reshape(-1, 1)
        corners = base + np.array([0, 1, self.n + 2, self.n + 1])
        dof = (3 * corners[:, :, None] + np.arange(3)).reshape(-1, 12)
        self._dof = dof
        self.Kp = sp.csr_matrix((np.tile(self.Ke.ravel(), len(dof)),
                                 (dof.repeat(12, axis=1).ravel(), np.tile(dof, (1, 12)).ravel())),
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
                even = (px + py) % 2 == int(self.reverse_pattern)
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
    def _strip_fraction(self, left, right):
        """Exact overlap with each clipped nodal area for a full-height strip."""
        overlap = np.minimum(self._x_hi, right) - np.maximum(self._x_lo, left)
        return np.maximum(overlap, 0.) / (self._x_hi - self._x_lo)

    def strip_load(self, q, x_edge):
        """Uniform pressure over x < x_edge, lumped on tributary areas."""
        F = np.zeros(3 * self.nn)
        F[::3] = q * self.trib[np.arange(self.nn) % self.npn] * self._strip_fraction(0., x_edge)
        return F

    def strip_support(self, paver, fraction=VOID_FRACTION):
        """Retained area fraction for a centred, full-height loss of support."""
        if not 0 <= fraction < 1 or not 0 <= paver < self.npx * self.npy:
            raise ValueError("Invalid void width or paver index")
        centre = (paver % self.npx + 0.5) * self.L
        dx = fraction * self.L / 2
        return np.where(self.pav == paver, 1. - self._strip_fraction(centre - dx, centre + dx), 1.)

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
        if max_iter < 1:
            raise ValueError("max_iter must be positive")
        kf = self.kf * (1.0 if support is None else support)
        if not np.all(np.isfinite(kf)) or (kf < 0).any():
            raise ValueError("Spring multipliers must be finite and nonnegative")
        F = F.copy()
        F[0::3] += np.tile(self.trib, self.npx * self.npy) * self.self_weight
        ground_on = np.ones(self.nn, dtype=bool)
        joint_on = np.ones(len(self.joints), dtype=bool)
        ja = np.array([j[0] for j in self.joints], dtype=int)
        jb = np.array([j[1] for j in self.joints], dtype=int)
        jk = np.array([j[2] for j in self.joints], dtype=float)
        jm = np.array([j[3] for j in self.joints], dtype=int)
        # Regularise the step about the previous displacement, never about
        # fixed ground. This vanishes at equilibrium, including after lift-off.
        soft = 1e-5 * self.kf.max()
        converged = False
        u = np.zeros_like(F)
        # Work with h*rotation so all solver unknowns are lengths. A change of
        # contact set can leave a paver almost unconstrained. Minimise the
        # piecewise quadratic energy along that Newton step before proceeding.
        scaling = np.tile([1., 1. / self.h, 1. / self.h], self.nn)
        S = sp.diags(scaling)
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
            rhs = F.copy()
            rhs[::3] += soft * u[::3]
            if self.joint_gap:
                offset = kk * jm * self.joint_gap
                np.add.at(rhs, a, offset)
                np.add.at(rhs, b, -offset)
            candidate = scaling * spla.spsolve((S @ K @ S).tocsc(), scaling * rhs)
            direction = candidate - u
            dw = direction[::3]
            dr = dw[ja] - dw[jb]
            w0 = u[::3]
            r0 = w0[ja] - w0[jb] - jm * self.joint_gap
            curvature = direction @ (K @ direction)

            def slope(alpha):
                # K assumes the old active set. Correct its directional
                # derivative wherever springs engage or release.
                wa, ra = w0 + alpha * dw, r0 + alpha * dr
                change = (alpha - 1.) * curvature
                if tensionless:
                    change += (kf * dw) @ (np.maximum(wa, 0.) - wa * ground_on)
                active = (jm == 0) | (jm * ra > 0.)
                return change + (jk * dr) @ (ra * active - ra * joint_on)

            if slope(1.) > 0.:
                lo, hi = 0., 1.
                for _ in range(50):
                    mid = (lo + hi) / 2.
                    if slope(mid) > 0.:
                        hi = mid
                    else:
                        lo = mid
                u += hi * direction
            else:
                u = candidate
            w = u[0::3]
            if not np.isfinite(u).all():
                raise ArithmeticError("Nonfinite displacement in contact solve")
            # Test the actual unilateral laws, including joints which should
            # have opened. Infinitesimal sign flips need not change the forces.
            rel = w[ja] - w[jb] - jm * self.joint_gap
            new_ground = (w > 0.) if tensionless else ground_on
            new_joint = (jm == 0) | (jm * rel > 0.)
            reaction = kf * np.where(new_ground, w, 0.)
            force = jk * np.where(new_joint, rel, 0.)
            residual = self.Kp @ u - F
            residual[::3] += reaction
            np.add.at(residual, 3 * ja, force)
            np.add.at(residual, 3 * jb, -force)
            # Slopes are dimensionless. Divide conjugate moments by h to
            # express their residuals in newtons too.
            residual.reshape(-1, 3)[:, 1:] /= self.h
            Fw = F[::3]
            scale = max(np.abs(Fw).sum(), 1.e-12)
            balance = float(abs(reaction.sum() - Fw.sum()) / scale)
            error = float(np.abs(residual).max() / scale)
            if error <= RESIDUAL_TOL and balance <= BALANCE_TOL:
                converged = True
                break
            ground_on, joint_on = new_ground, new_joint

        # Absolute extreme principal moment over both faces at each centre.
        npav = self.npx * self.npy
        mx, my, mxy = (self.Dm @ self.Bc) @ u[self._dof].T
        magnitude = np.abs((mx + my) / 2.) + np.hypot((mx - my) / 2., mxy)
        field = (6. * magnitude / self.t**2).reshape(npav, self.n, self.n)
        sig = field.max(axis=(1, 2))
        jf = float(self.ks_line * np.max(np.abs(np.where(new_joint, rel, 0.)), initial=0.))
        transfers = force.reshape(-1, self.n + 1).sum(axis=1)
        edge_max = float(np.abs(transfers).max(initial=0.))
        return PatchResult(w, self.xy, self.pav, float(sig.max()), sig, reaction, jf, float(Fw.sum()), it,
                           np.bincount(self.pav, weights=Fw, minlength=npav),
                           np.bincount(self.pav, weights=reaction, minlength=npav),
                           field, converged, balance, error, edge_max)


JOINT_MODE = {"hex_tg": "two-way", "square_tg": "two-way", "topological": "one-way", "dovetail": "none"}


# --------------------------------------------------------------------------
# Standard scenarios used in the study
# --------------------------------------------------------------------------
def void_case(side, t, E, nu, k, q, joint, rho=0.0, n=PRODUCTION_N, load_fraction=1.0,
              *, ks_line=None, void_fraction=VOID_FRACTION, joint_gap=0., reverse_pattern=False):
    """Return the patch, raw FE result and retained support for the gap case.

    Only the pressure changes along a quasi-static load path. The self-weight
    acts across the entire patch, including on the paver above the void.
    """
    if not 0 <= load_fraction <= 1:
        raise ValueError("load_fraction must be in [0, 1]")
    P = PaverPatch(6, 3, side, t, E, nu, k, joint, ks_line, n, rho * t * G_MOON,
                   joint_gap=joint_gap, reverse_pattern=reverse_pattern)
    support = P.strip_support(VOID_PAVER, void_fraction)
    r = P.solve(P.strip_load(load_fraction * q, 3.0 * side), support)
    return P, r, support


def run_scenarios(side, t, E, nu, k, q, joint, rho=0.0, n=PRODUCTION_N):
    """Three straight-edge load cases on a 6 x 3 patch.

    edge_mid   footpad edge across the middle of a paver (tilting, bending)
    edge_joint footpad edge along a joint (step between pavers, joint shear)
    void       a loaded paver loses support under its central 80% by width
    """
    P, gap, _ = void_case(side, t, E, nu, k, q, joint, rho, n)
    out = {}

    def summary(r):
        return dict(sigma=r.sigma_max, joint=r.joint_force_max, w_max=float(r.w.max()),
                    converged=r.converged, iterations=r.iterations, balance_error=r.balance_error,
                    residual_error=r.residual_error, edge_transfer_max=r.edge_transfer_max)

    for name, x_edge in (("edge_mid", 2.5 * side), ("edge_joint", 3.0 * side)):
        r = P.solve(P.strip_load(q, x_edge))
        # Average the nearest pair if the centre line falls between rows.
        j = np.array([n // 2, (n + 1) // 2])
        a, b = (r.w[P.node(px, 1, i, j)].mean() for px, i in ((2, n), (3, 0)))
        out[name] = dict(summary(r), step=abs(a - b), uplift=float(-min(r.w.min(), 0.0)))
    load = gap.load_by_paver[VOID_PAVER]
    out["void"] = dict(summary(gap), sigma=float(gap.sigma_by_paver[VOID_PAVER]),
                       sigma_patch=gap.sigma_max,
                       shed=float(1 - gap.reaction_by_paver[VOID_PAVER] / load) if load else None)
    return out
