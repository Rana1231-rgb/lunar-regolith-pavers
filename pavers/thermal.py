"""Heating of a paver by the engine plume, in vacuum.

Heat only moves by conduction inside the paver and the ground. At the top face
the plume heats by convection, q = h (T_gas - T_surface), and the surface always
radiates to space, q = emissivity * sigma * (T_surface^4 - T_sky^4).

1D model: through the thickness (paver, then regolith below).
2D model: the corner of a paver next to an open joint, heated from the top and
          (partly) from the side face.

Thermal stress uses the free-plate formula: a paver with gaps all round can
expand and bow freely, so only the part of the temperature profile that is
neither uniform nor linear through the thickness causes stress.

The model combines separate published launch cases into assumed square
pulses. The timing and radial heat transfer have no flight calibration.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import lil_matrix
from scipy.special import erfc, erfcx

from . import material as mat

SIGMA_SB = 5.670374e-8   # W/m2/K4
T_SKY = 3.0              # K, deep space (no heat coming back from the lander is counted)
T_INITIAL = 250.0        # K, about the mean lunar subsurface temperature (252-256 K, Hayne et al. 2017)

# Regolith under the paver (Hayne et al. 2017, Table A1, "deep" values)
REG_K = 3.4e-3           # W/m/K
REG_RHO = 1800.0         # kg/m3


@dataclass(frozen=True)
class Plume:
    """Plume heating at one place on the pad.

    q_cold is the heat flux onto a cold surface. The film coefficient follows as
    h = q_cold / (T_gas - T_INITIAL), so heating falls away as the surface warms up.
    """

    name: str
    T_gas: float      # K
    q_cold: float     # W/m2
    duration: float   # s

    @property
    def h(self) -> float:
        return self.q_cold / (self.T_gas - T_INITIAL)


C2K = 273.15
# Mount et al., Table 2: peak fluxes for 10 / 45 / 100 t. Here interpreted
# as fluxes on an initially cold face. Their Fig. 7(a) uses radial launch
# temperature histories based on Mishra et al. We take the four maxima as
# gas temperatures for separate pulses with a common film coefficient.
Q_COLD_RANGE = (12.555e6, 21.523e6)
Q_COLD_45T = 19.8788e6
ZONES_C = {0.7: 3400.0, 1.0: 2100.0, 1.3: 1200.0, 1.7: 800.0}   # radius (m): gas temperature (C)
DURATION_RANGE = (2.0, 60.0)   # s. 2 s: Masten hot-fire tests (Mueller 2021). 60 s: Mount's first heating phase.
DURATION_BASE = 10.0           # s. Assumed exposure for sensitivity analysis.


def zone(radius: float, duration: float = DURATION_BASE, q_cold: float = Q_COLD_45T) -> Plume:
    """Assume a common film coefficient derived from the core peak flux.

    Each radius is a separate constant-temperature exposure. The radial
    variation of the coefficient is unknown in this model.
    """
    h_core = q_cold / (ZONES_C[0.7] + C2K - T_INITIAL)
    T_gas = ZONES_C[radius] + C2K
    return Plume(f"r = {radius} m, gas {ZONES_C[radius]:.0f} C, {duration:g} s", T_gas,
                 h_core * (T_gas - T_INITIAL), duration)


# --------------------------------------------------------------------------
# Grid
# --------------------------------------------------------------------------
def graded_edges(length, first=2e-5, growth=1.10):
    """Cell edges from 0 to length, thin at 0 and growing geometrically."""
    if first <= 0 or length <= 0 or growth < 1:
        raise ValueError("Positive mesh size and length, growth >= 1 required")
    if length <= 1.5 * first:
        return np.array([0.0, length / 2, length])
    e = [0.0]
    d = first
    while e[-1] + d < length:
        e.append(e[-1] + d)
        d *= growth
    if length - e[-1] < 0.5 * (e[-1] - e[-2]):
        e[-1] = length
    else:
        e.append(length)
    return np.array(e)


# --------------------------------------------------------------------------
# 1D model
# --------------------------------------------------------------------------
@dataclass
class Result1D:
    t: np.ndarray        # times (s)
    z: np.ndarray        # cell centres (m), 0 at the top face
    dz: np.ndarray
    T: np.ndarray        # (time, cell) temperatures (K)
    n_paver: int         # number of cells inside the paver
    thickness: float
    first_crossings: dict[float, float]  # threshold (K) -> solver event (s)

    @property
    def surface(self):
        """Surface temperature, extrapolated from the first two cells."""
        return _surface(self.T, self.z)


def _surface(T, z):
    """Linear face reconstruction shared by the event finder and plots."""
    return T[..., 0] + (T[..., 0] - T[..., 1]) * z[0] / (z[1] - z[0])


def _hot_cp(T, hot_factor):
    """Illustrative change in heat capacity above 400 K, held from 1000 K."""
    cp = mat.specific_heat(T)
    if hot_factor != 1:
        cp *= 1 + (hot_factor - 1) * np.clip((T - 400.0) / 600.0, 0, 1)
    return cp


def solve_1d(m: mat.Material, thickness: float, plume: Plume | None, t_end: float,
             n_out: int = 120, ground: bool = True, radiate: bool = True, cp_const: float | None = None,
             q_const: float | None = None, T0: float = T_INITIAL, first=1e-5,
             hot_factor: float = 1.0, growth: float = 1.05,
             *, rtol=1e-6, atol=1e-4, max_step=np.inf) -> Result1D:
    """Transient conduction through paver and ground (finite volumes, implicit BDF).

    q_const: fixed flux on the top face in place of the plume (used for checking).
    cp_const: fixed specific heat in place of cp(T) (used for checking).
    hot_factor: multiplier on paver cp at and above 1000 K, linear from
                unity at 400 K. A sensitivity parameter, not a measured law.
    """
    if t_end <= 0 or n_out < 2 or (plume and plume.duration <= 0):
        raise ValueError("Positive times and at least two outputs required")
    if hot_factor <= 0 or (cp_const is not None and hot_factor != 1):
        raise ValueError("A positive hot_factor applies only to variable cp")
    edges = graded_edges(thickness, first=first, growth=growth)
    n_p = len(edges) - 1
    if ground:
        sub = thickness + graded_edges(0.05, first=edges[-1] - edges[-2])[1:]
        edges = np.concatenate([edges, sub])
    dz = np.diff(edges)
    z = 0.5 * (edges[1:] + edges[:-1])
    n = len(z)
    k = np.where(np.arange(n) < n_p, m.k, REG_K)
    rho = np.where(np.arange(n) < n_p, m.rho, REG_RHO)
    # conductance between neighbouring cells (two half cells in series)
    G = 1.0 / (0.5 * dz[:-1] / k[:-1] + 0.5 * dz[1:] / k[1:])
    r_surf = 0.5 * dz[0] / m.k    # half-cell resistance between surface and first node

    def surface_state(T0c):
        """Solve the surface energy balance for the surface temperature (Newton)."""
        if q_const is not None:
            return q_const
        h = plume.h if on else 0.0
        Tg = plume.T_gas if on else 0.0
        Ts = T0c
        for _ in range(30):
            rad = m.emissivity * SIGMA_SB * (Ts**4 - T_SKY**4) if radiate else 0.0
            f = h * (Tg - Ts) - rad - (Ts - T0c) / r_surf
            df = -h - (4 * m.emissivity * SIGMA_SB * Ts**3 if radiate else 0.0) - 1.0 / r_surf
            step = f / df
            Ts -= step
            if abs(step) < 1e-7:
                break
        return (Ts - T0c) / r_surf       # heat flux into the first cell

    def rhs(time, T):
        if cp_const is None:
            cp = mat.specific_heat(T)
            if hot_factor != 1:
                cp[:n_p] = _hot_cp(T[:n_p], hot_factor)
        else:
            cp = cp_const
        flow = G * (T[:-1] - T[1:])           # downward heat flow between cells
        dT = np.zeros(n)
        dT[:-1] -= flow
        dT[1:] += flow
        dT[0] += surface_state(T[0])
        return dT / (rho * cp * dz)

    lb = lil_matrix((n, n))
    for i in range(n):
        for j in (i - 1, i, i + 1):
            if 0 <= j < n:
                lb[i, j] = 1
    t_eval = np.unique(np.concatenate([np.linspace(0, t_end, n_out),
                                       np.geomspace(1e-4, t_end, n_out)]))
    breaks = [0.0, t_end] if plume is None or plume.duration >= t_end else [0.0, plume.duration, t_end]
    Ts, ts = [], []
    y = np.full(n, T0)
    thresholds = (mat.T_SINTER, mat.T_SOFTEN)
    crossings = {level: 0.0 for level in thresholds if T0 >= level}
    events = [lambda time, T, level=level: _surface(T, z) - level for level in thresholds]
    for event in events:
        event.direction = 1
    for a, b in zip(breaks[:-1], breaks[1:]):
        # Reset the boundary law on each interval. Always carry the state
        # at b into the next solve, independent of the output schedule.
        on = plume is not None and a < plume.duration
        te = np.r_[a, t_eval[(t_eval > a) & (t_eval < b)], b]
        sol = solve_ivp(rhs, (a, b), y, method="BDF", t_eval=te, jac_sparsity=lb, rtol=rtol, atol=atol, max_step=max_step,
                        first_step=min(1e-6, (b - a) / 10), events=events)
        if not sol.success:
            raise RuntimeError(sol.message)
        for level, times in zip(thresholds, sol.t_events):
            if times.size:
                crossings.setdefault(level, float(times[0]))
        y = sol.y[:, -1]
        keep = slice(None) if not ts else slice(1, None)
        ts.append(sol.t[keep])
        Ts.append(sol.y.T[keep])
    return Result1D(np.concatenate(ts), z, dz, np.vstack(Ts), n_p, thickness, crossings)


# --------------------------------------------------------------------------
# Analytical checks (semi-infinite solid, constant properties)
# --------------------------------------------------------------------------
def analytic_constant_flux(q, k, rho, cp, t):
    """Surface temperature rise: 2 q sqrt(t / pi) / sqrt(k rho cp)."""
    return 2.0 * q * np.sqrt(t / np.pi) / np.sqrt(k * rho * cp)


def analytic_convection(h, k, rho, cp, t):
    """Surface (T - T0) / (T_gas - T0) = 1 - exp(H^2 a t) erfc(H sqrt(a t))."""
    a = k / (rho * cp)
    return 1.0 - erfcx(h / k * np.sqrt(a * t))


def time_to_reach(dT, q, k, rho, cp):
    """Time for a constant flux q to raise the surface by dT."""
    return np.pi / 4.0 * k * rho * cp * (dT / q) ** 2


# --------------------------------------------------------------------------
# Thermal stress
# --------------------------------------------------------------------------
def free_plate_stress(z, dz, dT, thickness, E, alpha, nu):
    """Biaxial stress in a plate free to expand and bow (Pa, tension positive).

    Subtract the weighted linear fit from dT. Use the midpoint quadrature
    for both the thermal moment and the section inertia so the discrete
    stress gives zero force and moment even on the graded thermal grid.
    """
    if not np.isclose(np.sum(dz), thickness):
        raise ValueError("Include only cells spanning the paver thickness")
    zc = z - np.average(z, weights=dz)
    mean = np.average(dT, weights=dz, axis=-1, keepdims=True)
    slope = np.sum((dT - mean) * zc * dz, axis=-1, keepdims=True) / np.sum(zc**2 * dz)
    return E * alpha / (1.0 - nu) * (mean - dT + slope * zc)


def restrained_stress(dT, E, alpha, nu):
    """Fully restrained in plane (an unjointed slab): sigma = -E alpha dT / (1 - nu)."""
    return -E * alpha * dT / (1.0 - nu)


@dataclass
class ThermalCheck:
    """Thermal reference crossings and elastic stress estimates.

    The temperature flags compare against means from hot-stage microscopy.
    No phase change, material loss or damage law is included.
    """
    T_surface_max: float      # K
    reaches_sinter: bool      # EAC-1A SST comparison
    time_to_sinter: float     # s (nan if never)
    sinter_depth: float       # m, maximum depth above SST over sampled times
    reaches_softening: bool   # EAC-1A DT comparison
    time_to_soften: float     # s (nan if never)
    softening_depth: float    # m, maximum depth above DT over sampled times
    heated_depth: float       # m, depth where the temperature rise fell to 10 % of the surface rise
    tension_max: float        # Pa, largest tension anywhere in the paver at any time
    compression_max: float    # Pa, largest compression (positive number)
    sf_tension: float
    sf_compression: float


def _depth(z, values, level, thickness):
    """Deepest point at or above level, linear between sampled depths."""
    above = np.flatnonzero(values >= level)
    if not above.size:
        return 0.0
    k = above[-1]
    if k == len(z) - 1:
        return thickness
    return float(z[k] + (z[k+1] - z[k]) * (values[k] - level) / (values[k] - values[k+1]))


def check(m: mat.Material, thickness: float, plume: Plume, t_after: float = 60.0, res: Result1D | None = None,
          E: float | None = None) -> ThermalCheck:
    res = res or solve_1d(m, thickness, plume, plume.duration + t_after)
    E = m.E if E is None else E
    n = res.n_paver
    z, dz = res.z[:n], res.dz[:n]
    s = free_plate_stress(z, dz, res.T[:, :n] - res.T[0, :n], thickness, E, m.alpha, m.nu)
    tension, compression = float(s.max()), float(-s.min())
    surf = res.surface
    depths = np.r_[0, z]
    envelope = np.r_[surf.max(), res.T[:, :n].max(axis=0)]
    i_end = np.searchsorted(res.t, plume.duration)
    if i_end == len(res.t) or res.t[i_end] != plume.duration:
        raise ValueError("Results must include the end of the specified pulse")
    rise = np.r_[surf[i_end] - surf[0], res.T[i_end, :n] - res.T[0, :n]]
    return ThermalCheck(
        float(surf.max()),
        mat.T_SINTER in res.first_crossings, res.first_crossings.get(mat.T_SINTER, np.nan),
        _depth(depths, envelope, mat.T_SINTER, thickness),
        mat.T_SOFTEN in res.first_crossings, res.first_crossings.get(mat.T_SOFTEN, np.nan),
        _depth(depths, envelope, mat.T_SOFTEN, thickness),
        _depth(depths, rise, 0.1 * rise[0], thickness) if rise[0] > 0 else 0.0,
        float(tension), float(compression),
        m.fr / tension if tension > 0 else np.inf, m.fc / compression if compression > 0 else np.inf)


def min_thickness_tension(m: mat.Material, plume: Plume, sf=1.5, E=None, lo=0.01, hi=1.0) -> float:
    """Smallest thickness at which peak thermal tension <= fr / sf. Returns
    nan if even `hi` is not enough. Bisection on thickness."""
    def ok(t):
        return check(m, t, plume, E=E).sf_tension >= sf
    if ok(lo):
        return lo
    if not ok(hi):
        return float("nan")
    for _ in range(12):
        mid = np.sqrt(lo * hi)
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi


# --------------------------------------------------------------------------
# 2D model: paver corner beside an open joint
# --------------------------------------------------------------------------
@dataclass
class Result2D:
    t: np.ndarray
    x: np.ndarray      # distance from the joint face (m)
    z: np.ndarray      # depth below the top face (m)
    T: np.ndarray      # (time, x, z)

    def temperature(self, x: float, z: float, index: int = -1) -> float:
        """Temperature (K) at physical coordinates (m), interpolated bilinearly."""
        return float(RegularGridInterpolator((self.x, self.z), self.T[index])([[x, z]])[0])


def solve_2d(m: mat.Material, plume: Plume, t_end: float, side_factor: float = 1.0, width=0.03, depth=0.03,
             n_out=40, radiate=True, cp_const=None, first=2.5e-5, growth=1.09,
             dirichlet: float | None = None) -> Result2D:
    """Corner region of a paver: x from the joint face inwards, z from the top down.

    side_factor: exposure fraction scales side convection and radiation
                 together (0 = insulated, 1 = fully exposed).
    dirichlet:   fix both faces at this temperature instead (used for checking).
    The far x and deep z boundaries are insulated.
    """
    if t_end <= 0 or plume.duration <= 0 or n_out < 2:
        raise ValueError("Positive times and at least two outputs required")
    if not 0 <= side_factor <= 1:
        raise ValueError("Side exposure must lie in [0, 1]")
    ex, ez = graded_edges(width, first, growth), graded_edges(depth, first, growth)
    dx, dzz = np.diff(ex), np.diff(ez)
    x, z = 0.5 * (ex[1:] + ex[:-1]), 0.5 * (ez[1:] + ez[:-1])
    nx, nz = len(x), len(z)
    Gx = m.k / (0.5 * (dx[:-1] + dx[1:]))      # per unit area between x-neighbours
    Gz = m.k / (0.5 * (dzz[:-1] + dzz[1:]))
    eps = m.emissivity

    def face_flux(Tc, half, factor):
        """Heat flux into the first cell through an exposed face (vectorised Newton)."""
        if dirichlet is not None:
            return (dirichlet - Tc) / (half / m.k)
        h = plume.h * factor if on else 0.0
        Tg = plume.T_gas
        r = half / m.k
        Ts = Tc.copy()
        for _ in range(25):
            rad = eps * SIGMA_SB * (Ts**4 - T_SKY**4) * (factor if radiate else 0.0)
            f = h * (Tg - Ts) - rad - (Ts - Tc) / r
            df = -h - 4 * eps * SIGMA_SB * Ts**3 * (factor if radiate else 0.0) - 1.0 / r
            step = f / df
            Ts -= step
            if np.max(np.abs(step)) < 1e-7:
                break
        return (Ts - Tc) / r

    def rhs(time, y):
        T = y.reshape(nx, nz)
        cp = cp_const if cp_const is not None else mat.specific_heat(T)
        dE = np.zeros_like(T)
        fx = Gx[:, None] * (T[:-1, :] - T[1:, :])          # W/m2 across x faces
        dE[:-1, :] -= fx / dx[:-1, None]
        dE[1:, :] += fx / dx[1:, None]
        fz = Gz[None, :] * (T[:, :-1] - T[:, 1:])
        dE[:, :-1] -= fz / dzz[None, :-1]
        dE[:, 1:] += fz / dzz[None, 1:]
        dE[:, 0] += face_flux(T[:, 0], 0.5 * dzz[0], 1.0) / dzz[0]
        if side_factor > 0 or dirichlet is not None:
            dE[0, :] += face_flux(T[0, :], 0.5 * dx[0], side_factor if dirichlet is None else 1.0) / dx[0]
        return (dE / (m.rho * cp)).ravel()

    S = lil_matrix((nx * nz, nx * nz))
    for i in range(nx):
        for j in range(nz):
            a = i * nz + j
            S[a, a] = 1
            for ii, jj in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= ii < nx and 0 <= jj < nz:
                    S[a, ii * nz + jj] = 1
    breaks = [0.0, t_end] if plume.duration >= t_end else [0.0, plume.duration, t_end]
    y = np.full(nx * nz, T_INITIAL)
    ts, Ts = [], []
    for a, b in zip(breaks[:-1], breaks[1:]):
        on = a < plume.duration
        sol = solve_ivp(rhs, (a, b), y, method="BDF", t_eval=np.linspace(a, b, n_out), jac_sparsity=S,
                        rtol=1e-5, atol=1e-3, first_step=min(1e-6, (b - a) / 10))
        if not sol.success:
            raise RuntimeError(sol.message)
        y = sol.y[:, -1]
        keep = slice(None) if not ts else slice(1, None)
        ts.append(sol.t[keep])
        Ts.append(sol.y.T[keep].reshape(-1, nx, nz))
    return Result2D(np.concatenate(ts), x, z, np.concatenate(Ts))


def analytic_corner(x, z, t, diffusivity):
    """Quarter-space with both faces suddenly held at T1: (T - T0)/(T1 - T0) =
    1 - erf(x / 2 sqrt(a t)) * erf(z / 2 sqrt(a t))  (product solution)."""
    s = 2.0 * np.sqrt(diffusivity * t)
    return 1.0 - (1.0 - erfc(x / s)) * (1.0 - erfc(z / s))
