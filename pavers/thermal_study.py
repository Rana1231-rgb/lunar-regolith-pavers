"""Thermal sensitivities and numerical checks written by run_checks.py."""
from __future__ import annotations

from . import material as mat, thermal as th


def references(c):
    """Blank crossing times denote a surface that stayed below that mean."""
    return dict(
        peak_surface_C=round(c.T_surface_max - th.C2K, 3),
        reaches_sinter_mean=c.reaches_sinter,
        time_to_sinter_s=round(c.time_to_sinter, 6) if c.reaches_sinter else None,
        max_depth_at_sinter_mean_mm=round(1000 * c.sinter_depth, 4),
        reaches_softening_mean=c.reaches_softening,
        time_to_softening_s=round(c.time_to_soften, 6) if c.reaches_softening else None,
        max_depth_at_softening_mean_mm=round(1000 * c.softening_depth, 4),
        heated_depth_mm=round(1000 * c.heated_depth, 3))


def porosity_radius(t):
    """Cross each radius with porosity and two illustrative hot cp laws."""
    rows = []
    k_data = [r["p"] for r in mat.load("conductivity", fit_only=True)]
    for p in (0.014, 0.05, 0.10, 0.20, 0.30, 0.40):
        m = mat.Material(p)
        for r in th.ZONES_C:
            pl = th.zone(r)
            for f in (1.0, 1.2):
                res = th.solve_1d(m, t, pl, pl.duration + 60, n_out=300, hot_factor=f)
                c = th.check(m, t, pl, res=res)
                rows.append(dict(
                    porosity_pct=round(100 * p, 1), radius_m=r, duration_s=pl.duration,
                    thickness_mm=t * 1000, k_W_mK=round(m.k, 4),
                    k_porosity_extrapolated=not min(k_data) <= p <= max(k_data),
                    cp_multiplier_at_1000K=f, **references(c)))
    return rows


def core_flux(m, t):
    """Compare the pulsed model with a constant-flux half-space estimate."""
    rows = []
    for q in (th.Q_COLD_RANGE[0], th.Q_COLD_45T, th.Q_COLD_RANGE[1]):
        pl = th.zone(0.7, q_cold=q)
        res = th.solve_1d(m, t, pl, pl.duration + 60, n_out=300)
        c = th.check(m, t, pl, res=res)
        row = dict(cold_flux_MW_m2=q / 1e6, **references(c))
        for label, level in (("sinter", mat.T_SINTER), ("softening", mat.T_SOFTEN)):
            hand = th.time_to_reach(level - th.T_INITIAL, q, m.k, m.rho,
                                    float(mat.specific_heat(400.0)))
            row[f"constant_flux_time_to_{label}_s"] = round(float(hand), 6)
        rows.append(row)
    return rows


def mesh_check(m, t):
    """Refine the paver grid in 1D, and the corner grid independently in 2D."""
    rows = []
    for j, scale in enumerate((2, 1, 0.5)):
        first = 1e-5 * scale
        growth = 1 + 0.05 * scale
        row = dict(grid=("coarse", "base", "fine")[j], first_1d_um=round(first * 1e6, 2),
                   growth_1d=growth)
        for r in (0.7, 1.3, 1.7):
            pl = th.zone(r)
            v = th.solve_1d(m, t, pl, pl.duration + 60, n_out=300, first=first, growth=growth)
            c = th.check(m, t, pl, res=v, E=m.E_high)
            row[f"peak_C_r{r}"] = round(c.T_surface_max - th.C2K, 4)
            if r == 0.7:
                row.update(paver_cells=v.n_paver, time_SST_r07_ms=round(c.time_to_sinter * 1e3, 4))
            elif r == 1.3:
                row["time_SST_r13_s"] = round(c.time_to_sinter, 5)
            else:
                row.update(tension_r17_MPa=round(c.tension_max / 1e6, 4),
                           compression_r17_MPa=round(c.compression_max / 1e6, 4))
        first, growth = 2.5e-5 * scale, 1 + 0.09 * scale
        row.update(first_2d_um=round(first * 1e6, 2), growth_2d=round(growth, 4))
        for name, f in (("exposed", 1.0), ("shielded", 0.0)):
            pl = th.zone(1.7)
            v = th.solve_2d(m, pl, pl.duration, side_factor=f, first=first, growth=growth, n_out=2)
            row["cells_per_axis"] = len(v.x)
            row[f"{name}_r17_3mm_C"] = round(v.temperature(0.003, 0.003) - th.C2K, 4)
        rows.append(row)
    return rows


def expansion_sensitivity(m, res, plume):
    """Scale elastic stresses at fixed temperature field over Liu's CTE range."""
    rows = []
    for name, E in (("low", m.E_low), ("high", m.E_high)):
        c = th.check(m, res.thickness, plume, res=res, E=E)
        for alpha in sorted((*mat.CTE_RANGE, m.alpha)):
            ratio = m.alpha / alpha
            rows.append(dict(stiffness=name, alpha_microstrain_per_K=round(1e6 * alpha, 2),
                             sf_tension=round(float(c.sf_tension * ratio), 3),
                             sf_compression=round(float(c.sf_compression * ratio), 3)))
    return rows

