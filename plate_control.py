"""Check sensitivity to plate kinematics and discretisation.

Compare an assumed-shear Reissner-Mindlin rectangle with the main Kirchhoff
element for the same patch, loads, ground and joint solver. The calculations
share assembly, contact iteration and stress recovery. They test how much the
choice of plate element matters, without isolating a pure shear correction.

For the mixed interpolation approach see K.-J. Bathe and E. N. Dvorkin
(1985), https://doi.org/10.1002/nme.1620210213. Here all elements are flat,
axis-aligned rectangles with linear elasticity and a shear factor of 5/6.
"""
import csv
from pathlib import Path

import numpy as np

from pavers import G_MOON, material as mat, structural as st

KAPPA = 5.0 / 6.0
OUTPUT = Path(__file__).resolve().parent / "outputs" / "structural" / "plate_control.csv"


def strains(a, b, x, y):
    """Curvature and assumed shear matrices at normalised coordinates x,y in [0,1].

    The four corners run counterclockwise from the lower left. Each has w and
    two independent rotations (beta_x, beta_y) whose thin limit is grad(w).
    """
    dx = np.array([y - 1, 1 - y, y, -y]) / a
    dy = np.array([x - 1, -x, x, 1 - x]) / b
    bend = np.zeros((3, 12))
    bend[0, 1::3], bend[1, 2::3] = -dx, -dy
    bend[2, 1::3], bend[2, 2::3] = -dy, -dx

    # gamma_x at the bottom and top edge midpoints, interpolated in y.
    # gamma_y at the left and right midpoints, interpolated in x.
    # On rectangles each slope of bilinear w already has this interpolation.
    shear = np.zeros((2, 12))
    shear[0, ::3], shear[1, ::3] = dx, dy
    shear[0, 1::3] = -0.5 * np.array([1 - y, 1 - y, y, y])
    shear[1, 2::3] = -0.5 * np.array([1 - x, x, x, 1 - x])
    return bend, shear


def element(a, b, t, E, nu, kappa=KAPPA):
    """2 x 2 Gauss integration of bending and assumed shear strain energy."""
    if min(a, b, t, E, kappa) <= 0 or not -1. < nu < .5:
        raise ValueError("Element dimensions and moduli must be positive, -1 < nu < 0.5")
    Db = (E * t**3 / (12 * (1 - nu**2))) * np.array(
        [[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    Ds = kappa * t * E / (2 * (1 + nu))
    points = .5 + np.array([-1., 1.]) / (2 * np.sqrt(3.))
    K = np.zeros((12, 12))
    for x in points:
        for y in points:
            B, H = strains(a, b, x, y)
            K += (B.T @ Db @ B + Ds * (H.T @ H)) * (a * b / 4.)
    return K, strains(a, b, .5, .5)[0], Db


class MindlinPatch(st.PaverPatch):
    """Retain the nodal loading, foundation and contact of the original model."""

    def _build_plate(self):
        self.Ke, self.Bc, self.Dm = element(self.h, self.h, self.t, self.E, self.nu)
        # Discard the parent element's polynomial and load-vector metadata.
        self.Ci = None
        self.fe = np.zeros(12)
        self.fe[::3] = self.h**2 / 4.
        super()._build_plate()


def compare(joint, t, n, *, reverse=False):
    """Compare centre-sampled surface bending peaks, not total failure stress."""
    m = mat.Material(.20)
    L = .25
    p = st.VOID_PAVER
    row = dict(joint=joint, reverse=reverse, thickness_mm=1000*t, n=n, porosity_pct=20,
               pressure_kPa=st.HEAVY.pressure / 1000, E_GPa=m.E / 1e9, kappa=KAPPA)
    for name, patch_type in (("kirchhoff", st.PaverPatch), ("mindlin", MindlinPatch)):
        P = patch_type(6, 3, L, t, m.E, m.nu, st.K_COMPACTED, joint=joint, n=n,
                       self_weight=m.rho * t * G_MOON, reverse_pattern=reverse)
        r = P.solve(P.strip_load(st.HEAVY.pressure, 3 * L), P.strip_support(p))
        if not r.converged:
            raise ArithmeticError(f"Contact failed for {name}, t={t}, n={n}, joint={joint}")
        data = dict(gap_slab_MPa=r.sigma_by_paver[p] / 1e6,
                    gap_slab_sf=m.fr / r.sigma_by_paver[p],
                    gap_mean_mm=1000 * (P.trib @ r.w[P.pav == p]) / L**2,
                    net_edge_kN=r.edge_transfer_max / 1e3,
                    peak_kN_m=r.joint_force_max / 1e3,
                    converged=r.converged, iterations=r.iterations,
                    balance_error=r.balance_error, residual_error=r.residual_error)
        row.update({f"{name}_{key}": value for key, value in data.items()})
    for key in ("gap_slab_MPa", "gap_mean_mm", "net_edge_kN", "peak_kN_m"):
        reference = row[f"kirchhoff_{key}"]
        # Free slip transmits zero shear under both formulations.
        row[f"change_pct_{key}"] = (100 * (row[f"mindlin_{key}"] / reference - 1)
                                    if reference else None)
    return row


def main():
    rows = []
    for n in (8, 12, 16):
        for t in (.025, .050):
            for joint, reverse in (("two-way", False), ("one-way", False),
                                   ("one-way", True), ("none", False)):
                row = compare(joint, t, n, reverse=reverse)
                rows.append(row)
                print(f"{joint:7s} reverse={reverse!s:5s} {1000*t:.0f} mm, n={n:2d}   "
                      f"slab SF {row['kirchhoff_gap_slab_sf']:.5f} to {row['mindlin_gap_slab_sf']:.5f}, "
                      f"stress change {row['change_pct_gap_slab_MPa']:+.3f}%", flush=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

