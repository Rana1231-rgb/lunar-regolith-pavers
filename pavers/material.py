"""Stage 1: material model for sintered / laser-melted lunar regolith simulant.

Every number here comes from a published source listed in data/REFERENCES.md.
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

# ---- constants with sources (see data/REFERENCES.md) -----------------------
TRUE_DENSITY = 2900.0      # kg/m3. JSC-2A helium pycnometer 2.90 g/cm3 (Fateri 2019); EAC-1 2.9
POISSON = 0.25             # Not measured for sintered simulant. Indyk (2015) computes 0.25-0.27;
                           # textbook basalt 0.257. Stated range 0.20-0.30.
E_DENSE_BASALT = 91.75e9   # Pa. Textbook dense terrestrial basalt, quoted in Indyk (2015) Table 4-11.
                           # Used ONLY as an upper bound on stiffness (proxy, not simulant data).
CTE = 11.0e-6              # 1/K. CUG-1A melted and SPS: 10.9-12.2e-6 (Liu 2024, dilatometer).
CTE_RANGE = (3.6e-6, 12.2e-6)  # low end: ICON laser-processed highland simulant (secondary source);
                               # ~5e-6 for microwave-sintered KLS-1 (Kim 2021, abstract)
EMISSIVITY = 0.90          # Proxy: simulant POWDERS 0.88-0.91 (Gaier et al.); Moon 0.95 (Hayne 2017).
                           # No value found for sintered material.
T_SOFTEN = 1367.0          # K (1094 C). Start of sintering of EAC-1A in argon (Gines-Palomares 2023b).
                           # Used as the temperature at which the surface is taken to have failed.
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
    ln = np.log(np.asarray(y, dtype=float))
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
    """Crosshead compression moduli (Indyk 2015; Gualtieri 2015). These are low
    because the test machine's own flex is included. Lower bound on stiffness."""
    return _fit("modulus", 1e9)


def conductivity_fit() -> ExpFit:
    """Two room-temperature points from one study (Fateri 2019): an exact
    two-point curve, not a statistical fit."""
    return _fit("conductivity", 1.0)


def bulk_density(p):
    return TRUE_DENSITY * (1.0 - np.asarray(p, dtype=float))


def specific_heat(T):
    """J/kg/K. Lunar regolith polynomial of Hayne et al. (2017), Table A1,
    valid to about 400 K, held constant above 400 K (about 910 J/kg/K).
    It gives 771 J/kg/K at 300 K against 740 measured on sintered JSC-2A.
    No measured high-temperature curve was found, so holding it constant is an
    assumption; it under-estimates heat capacity when hot, which is conservative
    (it predicts a hotter surface)."""
    T = np.clip(np.asarray(T, dtype=float), 90.0, 400.0)
    c = (-3.6125, 2.7431, 2.3616e-3, -1.2340e-5, 8.9093e-9)
    return c[0] + c[1] * T + c[2] * T**2 + c[3] * T**3 + c[4] * T**4


@dataclass
class Material:
    """All properties at one porosity.

    strength: 'central' uses the fitted curve; 'lower' uses curve * exp(-s).
    stiffness: 'low' uses the crosshead-modulus fit; 'high' scales dense basalt
               (91.75 GPa) by the same porosity factor. The truth is between.
    """

    porosity: float
    strength: str = "lower"
    stiffness: str = "high"

    def __post_init__(self):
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
