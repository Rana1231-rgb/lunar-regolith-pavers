"""Mesh, joint and loading sensitivity for one reference problem.

Run with python structural_diagnostics.py. Outputs are separate from the
sizing coefficients so these comparisons cannot silently alter the envelope.
"""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pavers import G_MOON, structural as st, material as mat

OUT = Path(__file__).resolve().parent / "outputs" / "structural"
L, T, P = 0.25, 0.025, 0.20
LOAD = st.HEAVY
Q = LOAD.pressure
JOINTS = {"none": "Plan dovetail", "one-way": "Inclined faces", "two-way": "Tongue and groove"}


def record(label, patch, r, support, target):
    """Bending at the gap, whole-patch transfer and equilibrium."""
    sigma = r.sigma_by_paver[target]
    unsupported = ((1. - support[patch.pav == target]) @ patch.trib) / L**2
    m = mat.Material(P)
    return dict(
        case=label, joint=patch.joint, n=patch.n, footprint_tiles=patch.npx * patch.npy,
        gap_paver=target, width_fraction=unsupported, k_MN_m3=patch.kf.max() / patch.h**2 / 1e6,
        joint_stiffness_GPa=patch.ks_line / 1e9 if patch.joint != "none" else 0.,
        vertical_clearance_mm=1000 * patch.joint_gap, rotated=patch.reverse_pattern,
        applied_kN_including_gravity=r.total_load / 1000, gap_stress_MPa=sigma / 1e6,
        patch_peak_MPa=r.sigma_max / 1e6, gap_slab_sf=m.fr / sigma,
        gap_load_shed_pct=100 * (1 - r.reaction_by_paver[target] / r.load_by_paver[target]),
        gap_w_mean_mm=1000 * (patch.trib @ r.w[patch.pav == target]) / L**2,
        gap_w_max_mm=1000 * np.max(r.w[patch.pav == target]), w_max_mm=1000 * r.w.max(),
        peak_kN_m=r.joint_force_max / 1000, max_net_edge_kN=r.edge_transfer_max / 1000,
        peak_key_bending_MPa=(st.key_check(r.joint_force_max, T/3, T/4)["bending"] / 1e6
                              if patch.joint == "two-way" else None),
        frictionless_edge_thrust_kN=(st.incline_check(r.edge_transfer_max / L, T, 20.)["thrust"] * L / 1000
                                      if patch.joint == "one-way" else None),
        c_slab=sigma * T**2 / (Q * L**2), c_v=r.joint_force_max / (Q * L),
        converged=r.converged, iterations=r.iterations, balance_error=r.balance_error,
        residual_error=r.residual_error)


def case(label, joint, n=st.PRODUCTION_N, k=st.K_COMPACTED, **options):
    m = mat.Material(P)
    patch, r, support = st.void_case(L, T, m.E, m.nu, k, Q, joint, m.rho, n, **options)
    return record(label, patch, r, support, st.VOID_PAVER)


def larger_patch(joint, circular):
    """Keep the gap centre 375 mm inboard of the right-hand pressure edge.

    A second straight-edge calculation on the same 7 x 7 mesh separates the
    changed boundary distances from the effect of switching to a circular pad.
    """
    m = mat.Material(P)
    patch = st.PaverPatch(7, 7, L, T, m.E, m.nu, st.K_COMPACTED, joint, n=st.PRODUCTION_N,
                          self_weight=m.rho * T * G_MOON)
    target = 3 * 7 + 3
    support = patch.strip_support(target)
    if circular:
        F = patch.footpad(LOAD, 3.0 * L, 3.5 * L)
        # Correct the small area error from 6 x 6 subcell midpoint sampling.
        F *= LOAD.force / F.sum()
    else:
        F = patch.strip_load(Q, 5.0 * L)
    r = patch.solve(F, support)
    return record("circle_7x7" if circular else "straight_7x7", patch, r, support, target)


def save_table(filename, rows):
    with (OUT / filename).open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if any(not r["converged"] for r in rows):
        raise ArithmeticError(f"Unresolved contact in {filename}")


def plot_mesh(rows):
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.65))
    colours = {"none": "#778797", "one-way": "#172430", "two-way": "#174AC6"}
    for joint, name in JOINTS.items():
        vals = [r for r in rows if r["joint"] == joint]
        for ax, key in zip(axes, ("gap_slab_sf", "peak_kN_m", "max_net_edge_kN")):
            if joint == "none" and ax is not axes[0]:
                continue
            ax.plot([r["n"] for r in vals], [r[key] for r in vals], label=name, color=colours[joint],
                    lw=1.8, marker={"none": "s", "one-way": "o", "two-way": "D"}[joint], ms=4)
    axes[0].axhline(st.SF_REQUIRED, color="#758291", lw=0.8, ls="--")
    axes[0].text(6, 1.25, "Target 1.5", fontsize=9, color="#47596C")
    axes[0].set_ylim(1.12, 3.25)
    for ax, title in zip(axes, ("Slab safety factor over the gap", "Peak joint force (kN/m)",
                                 "Largest net force per edge (kN)")):
        ax.set_title(title, fontsize=10, loc="left", color="#172430", pad=12)
        ax.set_xlabel("Elements along one side", fontsize=9)
        ax.set_xticks([6, 8, 10, 12, 16])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9)
        if ax is not axes[0]:
            ax.set_ylim(bottom=0.)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.10, 1, 1), w_pad=2.)
    fig.savefig(OUT / "fig_mesh.png", dpi=180)
    fig.savefig(OUT / "fig_mesh.pdf")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mesh = [case("mesh", j, n) for n in (6, 8, 10, 12, 16) for j in JOINTS]
    save_table("mesh_sensitivity.csv", mesh)
    plot_mesh(mesh)
    variations = []
    m = mat.Material(P)
    nominal = 4. / 3. * m.E / (2 * (1 + m.nu))
    for joint in JOINTS:
        variations.append(case("reference", joint))
        for width in (.60, .90):
            variations.append(case(f"unsupported_{int(width*100)}pct", joint, void_fraction=width))
        for k in (st.K_UNDISTURBED, *st.K_COMPACTED_RANGE):
            variations.append(case(f"k_{k/1e3:g}_kN_m3", joint, k=k))
        if joint != "none":
            for factor in (.01, .10):
                variations.append(case(f"spring_{factor:g}", joint, ks_line=factor * nominal))
        if joint == "one-way":
            # Slope 20 degrees from vertical. No lateral relaxation.
            travel = 0.002 / np.tan(np.deg2rad(20.))
            variations.append(case("clearance_2mm", joint, joint_gap=travel))
            variations.append(case("rotated_90deg", joint, reverse_pattern=True))
        for circular in (False, True):
            variations.append(larger_patch(joint, circular))
    save_table("parameter_sensitivity.csv", variations)
    print(f"{len(mesh)} mesh cases and {len(variations)} sensitivity cases written to {OUT}")


if __name__ == "__main__":
    main()

