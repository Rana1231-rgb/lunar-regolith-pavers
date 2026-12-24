"""Material model for sintered / laser-melted lunar regolith simulant.

Source values and modelling assumptions are identified below and in data/references.txt.
The data are for SIMULANTS made on Earth by several different processes, so
the scatter is large. Nothing here was measured for this project.

Porosity p is a fraction (0.10 = 10 %).

Strength and stiffness follow the Ryshkewitch-Duckworth form
    y(p) = y0 * exp(-b * p)
fitted by least squares on ln(y). The scatter s is the standard deviation of
the residuals in ln(y); the "lower" curve is y * exp(-s), about the 16th
percentile if the scatter is log-normal.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass

import numpy as np

DATA = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "property_data.csv")

# ---- constants with sources (see data/references.txt) -----------------------
TRUE_DENSITY = 2900.0      # kg/m3. JSC-2A helium pycnometer 2.90 g/cm3 (Fateri 2019); EAC-1 2.9
POISSON = 0.25             # Not measured for sintered simulant. Indyk (2015) computes 0.25-0.27;
                           # textbook basalt 0.257. Stated range 0.20-0.30.
E_DENSE_BASALT = 91.75e9   # Pa. Textbook dense terrestrial basalt, quoted in Indyk (2015) Table 4-11.
                           # Higher-stiffness scenario using a terrestrial proxy.
CTE = 11.0e-6              # 1/K. CUG-1A melted and SPS: 10.9-12.2e-6 (Liu 2024, dilatometer).
CTE_RANGE = (10.9e-6, 12.2e-6)  # Liu (2024), CUG-1A samples below 900 K only.
EMISSIVITY = 0.90          # Proxy: simulant POWDERS 0.88-0.91 (Gaier et al.); Moon 0.95 (Hayne 2017).
                           # No value found for sintered material.
# Hot-stage microscopy, as-received EAC-1A in argon, Gines-Palomares (2023b),
# Table 2. Transfer to a brief pulse on a finished paver is unverified.
T_SINTER = 1094.0 + 273.15  # K, start of sintering (SST), standard deviation 4 C.
T_SOFTEN = 1131.0 + 273.15  # K, softening (DT), standard deviation 15 C.
T_GLASS = 920.0            # K. Glass transition of CUG-1A melt (Liu 2024). Reported, not used as a limit.
CP_ROOM = 740.0            # J/kg/K at room temperature, sintered JSC-2A, all processes (Fateri 2019)


def load(prop: str, fit_only: bool = False) -> list[dict]:
    rows = []
    with open(DATA, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["property"] != prop:
                continue
            if fit_only and r["in_fit"] != "1":
                continue
            r["p"] = float(r["porosity_pct"]) / 100.0
            r["y"] = float(r["value"])
            rows.append(r)
    return rows


@dataclass
class ExpFit:
    y0: float      # value at zero porosity
    b: float       # decay constant
    s: float       # scatter in ln(y)
    n: int         # number of points
    r2: float      # coefficient of determination in ln(y)

    def __call__(self, p, n_sigma: float = 0.0):
        return self.y0 * np.exp(-self.b * np.asarray(p, dtype=float) - n_sigma * self.s)


def fit_exponential(p, y) -> ExpFit:
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    if (p.ndim != 1 or p.size < 2 or p.shape != y.shape or np.ptp(p) == 0
            or np.any(~np.isfinite(p)) or np.any(~np.isfinite(y)) or np.any(y <= 0)):
        raise ValueError("Need paired finite values, positive property and distinct porosities")
    ln = np.log(y)
    slope, intercept = np.polyfit(p, ln, 1)
    res = ln - (slope * p + intercept)
    dof = max(len(p) - 2, 1)
    s = float(np.sqrt(np.sum(res**2) / dof))
    ss_tot = float(np.sum((ln - ln.mean()) ** 2))
    r2 = 1.0 - float(np.sum(res**2)) / ss_tot if ss_tot > 0 else 1.0
    return ExpFit(float(np.exp(intercept)), float(-slope), s, len(p), r2)


def _fit(prop: str, scale: float, statuses=None) -> ExpFit:
    rows = load(prop, fit_only=True)
    if statuses:
        rows = [r for r in rows if r["status"] in statuses]
    f = fit_exponential([r["p"] for r in rows], [r["y"] * scale for r in rows])
    return f


def compressive_fit(statuses=None) -> ExpFit:
    return _fit("compressive", 1e6, statuses)


def flexural_fit() -> ExpFit:
    """Four points from one study (Liu 2024). Treat as indicative."""
    return _fit("flexural", 1e6)


def modulus_fit() -> ExpFit:
    """Crosshead compression moduli (Indyk 2015; Gualtieri 2015). Machine compliance can lower apparent stiffness."""
    return _fit("modulus", 1e9)


def conductivity_fit() -> ExpFit:
    """Two room-temperature points from one study (Fateri 2019): an exact
    two-point curve, not a statistical fit."""
    return _fit("conductivity", 1.0)


def bulk_density(p):
    return TRUE_DENSITY * (1.0 - np.asarray(p, dtype=float))


def specific_heat(T):
    """J/kg/K. Lunar soil proxy from Hayne et al. (2017), Table A1.

    Clip to 90–400 K. Above 400 K this plateau is an assumption. Liu (2024),
    Fig. 6b, reports temperature dependence for processed CUG-1A. The thermal
    solver varies the hot branch separately to test this assumption.
    """
    T = np.clip(np.asarray(T, dtype=float), 90.0, 400.0)
    c = (-3.6125, 2.7431, 2.3616e-3, -1.2340e-5, 8.9093e-9)
    return c[0] + c[1] * T + c[2] * T**2 + c[3] * T**3 + c[4] * T**4


@dataclass
class Material:
    """All properties at one porosity.

    strength: 'central' uses the fitted curve; 'lower' uses curve * exp(-s).
    stiffness: 'low' uses the crosshead-modulus fit; 'high' scales dense basalt
               (91.75 GPa) by the same porosity factor. Neither scenario is a bound.
    """

    porosity: float
    strength: str = "lower"
    stiffness: str = "high"

    def __post_init__(self):
        if not 0 <= self.porosity < 1:
            raise ValueError("Porosity is a fraction in [0, 1)")
        if self.strength not in ("lower", "central") or self.stiffness not in ("low", "high"):
            raise ValueError("Unknown material scenario")
        n = 1.0 if self.strength == "lower" else 0.0
        p = self.porosity
        self.rho = float(bulk_density(p))
        self.fc = float(compressive_fit()(p, n))
        self.fr = float(flexural_fit()(p, n))      # modulus of rupture (bending tension)
        mf = modulus_fit()
        self.E_low = float(mf(p))
        self.E_high = float(E_DENSE_BASALT * np.exp(-mf.b * p))
        self.E = self.E_high if self.stiffness == "high" else self.E_low
        self.nu = POISSON
        self.k = float(conductivity_fit()(p))
        self.alpha = CTE
        self.emissivity = EMISSIVITY

    def cp(self, T):
        return specific_heat(T)

    def diffusivity(self, T=300.0):
        return self.k / (self.rho * float(specific_heat(T)))
