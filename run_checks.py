"""Run stages 3 to 5: structural check, thermal check, porosity study.

    python run_checks.py

Writes figures and tables to outputs/structural, outputs/thermal, outputs/study
and a summary of key numbers to outputs/results.json. Model results only.
"""
import csv
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pavers import geometry as g, material as mat, structural as st, thermal as th

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = {k: os.path.join(HERE, "outputs", k) for k in ("structural", "thermal", "study")}
for d in OUT.values():
    os.makedirs(d, exist_ok=True)

INK, ACCENT, BLUE, GREEN, GREY = "#1f2933", "#b4532a", "#2f6f8f", "#5b7f3a", "#8a8f94"
JOINT_LABEL = {"none": "No vertical interlock (plan dovetail)", "two-way": "Tongue-and-groove (hex, square)",
               "one-way": "Topological block"}
JOINT_COLOUR = {"none": "#758291", "two-way": "#174AC6", "one-way": "#172430"}
FOOT = "Model results, not tests. Sources: data/references.txt"
SIDE = 0.25
P_REF = 0.20
RESULTS = {}


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def note(fig):
    fig.text(0.995, 0.004, FOOT, ha="right", fontsize=6.5, color="#555")


def structural_checks():
    M = mat.Material(P_REF)            # fitted strength shifted down one log SD, high stiffness
    q = st.HEAVY.pressure
    k = st.K_COMPACTED

    # ---- (a) hand calculation against finite elements ----------------------
    checks = []
    a, t, E, nu, qq = 1.0, 0.05, 30e9, 0.25, 10e3
    P = st.PaverPatch(1, 1, a, t, E, nu, 1.0, joint="none", n=16)
    x, y = P.xy[:, 0], P.xy[:, 1]
    edge = np.isclose(x, 0) | np.isclose(x, a) | np.isclose(y, 0) | np.isclose(y, a)
    r = P.solve(P.pressure_load(lambda x, y: qq), support=np.where(edge, 1e16, 0.0), tensionless=False)
    w_ref, m_ref = st.navier_square_plate(qq, a, t, E, nu)
    checks.append(("Simply supported plate,\ncentre deflection", r.w.max() / w_ref))
    checks.append(("Simply supported plate,\ncentre stress", r.sigma_max / (6 * m_ref / t**2)))
    kk = 50e6
    ell = st.radius_of_relative_stiffness(E, t, nu, kk)
    P = st.PaverPatch(1, 1, 12 * ell, t, E, nu, kk, joint="none", n=48)
    F = np.zeros(3 * P.nn)
    c = P.node(0, 0, 24, 24)
    F[3 * c] = 1000.0
    r = P.solve(F, tensionless=False)
    checks.append(("Point load on plate\non springs (Hertz)", r.w[c] / (1000.0 / (8 * kk * ell**2))))
    P = st.PaverPatch(1, 1, SIDE, 0.05, M.E, 0.0, k, joint="none", n=16)
    r = P.solve(P.pressure_load(lambda x, y: q if x < SIDE / 2 else 0.0))
    checks.append(("Half-loaded paver,\nlift-off bending", r.sigma_max / (6 * st.rigid_half_loaded(q, SIDE)[0] / 0.05**2)))
    P = st.PaverPatch(1, 1, SIDE, 0.05, M.E, 0.0, 1.0, joint="none", n=16)
    x = P.xy[:, 0]
    r = P.solve(P.pressure_load(lambda x, y: q), support=np.where(np.isclose(x, 0) | np.isclose(x, SIDE), 1e16, 0.0),
                tensionless=False)
    checks.append(("Paver bridging a void,\nbeam formula", r.sigma_max / st.void_span_stress(q, SIDE, 0.05)))
    ksl = 5e6
    P = st.PaverPatch(2, 1, SIDE, 0.05, 30e12, 0.25, k, joint="two-way", ks_line=ksl, n=16)
    r = P.solve(P.pressure_load(lambda x, y: 1e5 if x < SIDE else 0.0), tensionless=False)
    share = st.two_block_sharing(1e5 * SIDE**2, k * SIDE**2, ksl * SIDE)[2]
    checks.append(("Two blocks, load passed\nacross the joint", r.reaction_by_paver[1] / r.total_load / share))
    RESULTS["fe_over_hand"] = {n.replace("\n", " "): round(float(v), 4) for n, v in checks}

    # ---- (b) scenarios at reference porosity --------------------------------
    rows, contact = [], []
    for load_key, load in st.LOADS.items():
        for joint in ("none", "two-way", "one-way"):
            for t in (0.025, 0.05, 0.075):
                o = st.run_scenarios(SIDE, t, M.E, M.nu, k, load.pressure, joint, M.rho)
                for name, data in o.items():
                    contact.append(dict(load=load_key, joint=joint, thickness_mm=1000*t,
                                        scenario=name, n=st.PRODUCTION_N,
                                        iterations=data["iterations"], converged=data["converged"],
                                        balance_error=data["balance_error"], residual_error=data["residual_error"],
                                        max_joint_kN_m=data["joint"] / 1000,
                                        max_net_edge_kN=data["edge_transfer_max"] / 1000,
                                        patch_sigma_MPa=data.get("sigma_patch", data["sigma"]) / 1e6,
                                        w_max_mm=1000 * data["w_max"]))
                rows.append(dict(
                    load=load_key, joint=joint, thickness_mm=1000 * t,
                    footpad_pressure_kPa=round(load.pressure / 1e3, 1),
                    settlement_mm=round(1000 * st.settlement(load.pressure, k), 1),
                    edge_bending_MPa=round(o["edge_mid"]["sigma"] / 1e6, 3),
                    step_at_joint_mm=round(1000 * o["edge_joint"]["step"], 1),
                    void_bending_MPa=round(o["void"]["sigma"] / 1e6, 2),
                    void_patch_MPa=round(o["void"]["sigma_patch"] / 1e6, 3),
                    void_slab_sf=round(M.fr / o["void"]["sigma"], 4),
                    void_load_shed_pct=round(100 * o["void"]["shed"], 1),
                    peak_joint_shear_kN_m=round(max(v["joint"] for v in o.values()) / 1e3, 1),
                    allowable_bending_MPa=round(M.fr / st.SF_REQUIRED / 1e6, 1),
                    all_converged=all(v["converged"] for v in o.values())))
    write_csv(os.path.join(OUT["structural"], "scenario_table.csv"), rows)

    write_csv(os.path.join(OUT["structural"], "contact.csv"), contact)
    if not all(r["converged"] for r in contact):
        raise ArithmeticError("Reference case did not equilibrate. See outputs/structural/contact.csv")

    # ---- (c) stress coefficients: sigma = c q L^2 / t^2, V = cv q L ---------
    coeff, grid = {}, []
    tgrid = np.array([0.015, 0.025, 0.04, 0.06, 0.09, 0.13])
    for joint in ("none", "two-way", "one-way"):
        cs, cv = [], []
        for label, E in (("low", M.E_low), ("high", M.E_high)):
            for t in tgrid:
                _, r, _ = st.void_case(SIDE, t, E, M.nu, k, q, joint, M.rho)
                cs.append(r.sigma_by_paver[st.VOID_PAVER] * t**2 / (q * SIDE**2))
                cv.append(r.joint_force_max / (q * SIDE))
                grid.append(dict(joint=joint, stiffness=label, E_GPa=E / 1e9, thickness_mm=t*1000,
                                 n=st.PRODUCTION_N, converged=r.converged, iterations=r.iterations,
                                 balance_error=r.balance_error, residual_error=r.residual_error,
                                 c_slab=cs[-1], c_v=cv[-1],
                                 patch_max_MPa=r.sigma_max / 1e6,
                                 max_net_edge_kN=r.edge_transfer_max / 1000))
        coeff[joint] = dict(c_slab=float(np.max(cs)), c_slab_min=float(np.min(cs)),
                            c_v=float(np.max(cv)), c_v_min=float(np.min(cv)))
    write_csv(os.path.join(OUT["structural"], "coefficient_grid.csv"), grid)
    if not all(r["converged"] for r in grid):
        raise ArithmeticError("Incomplete coefficient envelope. See outputs/structural/coefficient_grid.csv")
    RESULTS["structural_solution"] = dict(
        n=st.PRODUCTION_N, unsupported_width_fraction=st.VOID_FRACTION, scenarios=len(contact),
        coefficient_cases=len(grid), max_balance_error=max(r["balance_error"] for r in contact + grid),
        max_residual_error=max(r["residual_error"] for r in contact + grid),
        max_iterations=max(r["iterations"] for r in contact + grid))
    hex_ratio = g.equal_area_size("hex_tg", SIDE**2) / SIDE
    t_hex = structural_min_thickness(P_REF, "hex_tg", st.HEAVY, coeff)[0]
    # Alternative only rescales the formulas. It is not a six-sided FE analysis.
    RESULTS["hex_span_sensitivity"] = dict(
        area_m2=SIDE**2, proxy_mm=SIDE * 1000, across_flats_mm=SIDE * hex_ratio * 1000,
        increase_pct=100 * (hex_ratio - 1), heavy_p20_proxy_t_mm=t_hex * 1000,
        heavy_p20_alternate_t_mm=t_hex * hex_ratio * 1000)
    RESULTS["void_coefficients"] = coeff
    RESULTS["scenarios_not_converged"] = [f"{r_['load']}/{r_['joint']}/{r_['thickness_mm']:.0f}mm" for r_ in rows if not r_["all_converged"]]
    RESULTS["hand_void_coefficient"] = 0.75

    # ---- figure 3 -------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.9))
    names = [c[0] for c in checks]
    vals = [c[1] for c in checks]
    for aplot in ax:
        aplot.spines[["top", "right", "left"]].set_visible(False)
        aplot.tick_params(length=0, pad=5, labelsize=8)
    ax[0].axvline(1.0, color="#A2B2C4", lw=0.8, ls="--")
    ax[0].scatter(vals, range(len(vals)), color=JOINT_COLOUR["two-way"], s=28, zorder=3)
    ax[0].set_yticks(range(len(vals)))
    ax[0].set_yticklabels(names, fontsize=7)
    ax[0].invert_yaxis()
    ax[0].set_xlim(0.958, 1.027)
    ax[0].set_xticks([0.96, 0.98, 1., 1.02])
    for i, v in enumerate(vals):
        ax[0].text(1.025, i, f"{v:.4f}", ha="right", va="center", color="#172430", fontsize=8)
    ax[0].set_xlabel("Finite-element result / hand calculation")
    ax[0].set_title("(a) Plate model checked against hand formulas", fontsize=9)

    for joint in ("none", "two-way", "one-way"):
        P = st.PaverPatch(6, 3, SIDE, 0.05, M.E, M.nu, k, joint=joint, n=st.PRODUCTION_N, self_weight=M.rho * 0.05 * st.G_MOON)
        r = P.solve(P.strip_load(q, 2.5 * SIDE))
        mid = np.isclose(P.xy[:, 1], 1.5 * SIDE)
        for p in range(6, 12):
            sel = mid & (r.paver_of_node == p)
            ax[1].plot(1000 * P.xy[sel, 0], 1000 * r.w[sel], color=JOINT_COLOUR[joint],
                       lw=2.6 if joint == "two-way" else 1.3, ls="-", zorder=2 if joint == "two-way" else 3,
                       label=JOINT_LABEL[joint] if p == 6 else None)
    ax[1].axvspan(0, 2.5 * SIDE * 1000, color="#000", alpha=0.06, lw=0)
    ax[1].text(20, 2, "under the footpad", fontsize=7, va="top")
    ax[1].invert_yaxis()
    ax[1].set_xlabel("Distance along a row of six pavers (mm)")
    ax[1].set_ylabel("Settlement (mm, down)")
    ax[1].legend(fontsize=6.5, frameon=False, loc="lower right")
    ax[1].set_title("(b) Footpad edge at mid-paver, 50.8 t case, 50 mm pavers", fontsize=9)

    tt = np.linspace(0.015, 0.10, 100)
    ax[2].plot(1000 * tt, st.void_span_stress(q, SIDE, tt) / 1e6, color=INK, ls="--", lw=1.2,
               label="hand: 0.75 q L² / t²")
    for joint in ("none", "two-way", "one-way"):
        ax[2].plot(1000 * tt, coeff[joint]["c_slab"] * q * SIDE**2 / tt**2 / 1e6, color=JOINT_COLOUR[joint], lw=1.6,
                   label=f"FE, {JOINT_LABEL[joint].split(' (')[0].lower()}: c = {coeff[joint]['c_slab']:.2f}")
    for p, ls in ((0.10, ":"), (0.20, "-."), (0.40, "-")):
        extrapolation = " (extrapolated)" if p > .293 else ""
        ax[2].axhline(mat.Material(p).fr / st.SF_REQUIRED / 1e6, color="#647485", ls=ls, lw=1)
        ax[2].text(99, mat.Material(p).fr / st.SF_REQUIRED / 1e6 * 1.06, f"strength / 1.5 at {100*p:.0f}%{extrapolation}",
                   fontsize=6.5, ha="right", color="#47596C")
    ax[2].set_yscale("log")
    ax[2].set_xlabel("Paver thickness (mm)")
    ax[2].set_ylabel("Bending stress (MPa)")
    ax[2].legend(fontsize=6.5, frameon=False, loc="lower left")
    ax[2].set_title("(c) Bending over the gap, 50.8 t case", fontsize=9)
    note(fig)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(os.path.join(OUT["structural"], "fig3_structural.png"), dpi=200)
    plt.close(fig)

    RESULTS["loads"] = {k_: dict(force_kN=round(v.force / 1e3, 1), diameter_m=round(v.diameter, 3),
                                 pressure_kPa=round(v.pressure / 1e3, 1),
                                 settlement_compacted_mm=round(1000 * st.settlement(v.pressure, k), 1),
                                 settlement_undisturbed_mm=round(1000 * st.settlement(v.pressure, st.K_UNDISTURBED), 1),
                                 bearing_sf=round(st.Q_ULT_1M / v.pressure, 1)) for k_, v in st.LOADS.items()}
    RESULTS["stiffness_ratio_L_over_l"] = round(SIDE / st.radius_of_relative_stiffness(M.E, 0.05, M.nu, k), 3)
    RESULTS["scenario_rows_50mm_heavy"] = [r_ for r_ in rows if r_["load"] == "HEAVY" and r_["thickness_mm"] == 50.0]
    return coeff


def thermal_checks():
    from pavers import thermal_study as study

    M, t = mat.Material(P_REF), 0.05
    hot, cool = "#c25117", "#1848c5"
    cols = {0.7: hot, 1.0: "#e98b43", 1.3: cool, 1.7: "#516275"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8))
    a, b, c, d = axes.flat
    zone_rows = []
    profiles = {}
    for r in th.ZONES_C:
        pl = th.zone(r)
        res = th.solve_1d(M, t, pl, pl.duration + 60.0, n_out=300)
        profiles[r] = res
        a.plot(res.t[1:], res.surface[1:] - th.C2K, color=cols[r], lw=1.7, label=f"{r} m")
        for case, E in (("E_low", M.E_low), ("E_high", M.E_high)):
            check = th.check(M, t, pl, res=res, E=E)
            zone_rows.append(dict(
                radius_m=r, gas_C=th.ZONES_C[r], cold_flux_MW_m2=round(pl.q_cold / 1e6, 4),
                duration_s=pl.duration, stiffness=case, **study.references(check),
                peak_tension_MPa=round(check.tension_max / 1e6, 3),
                peak_compression_MPa=round(check.compression_max / 1e6, 3),
                sf_tension=round(check.sf_tension, 3), sf_compression=round(check.sf_compression, 3)))
    write_csv(os.path.join(OUT["thermal"], "zone_table.csv"), zone_rows)
    RESULTS["thermal_zones_p20_50mm_10s"] = zone_rows
    a.axhspan(mat.T_SINTER - th.C2K, mat.T_SOFTEN - th.C2K, color=INK, alpha=0.14)
    a.text(1.1e-4, 1200, "1,094 to 1,131 °C", fontsize=8, color=INK)
    a.set(xscale="log", xlim=(1e-4, 70), ylim=(-100, 3080),
          xlabel="Time (s), heat applied for 10 s", ylabel="Surface temperature (°C)")
    a.legend(fontsize=9, ncol=4, frameon=False, loc="upper left", handlelength=1.4)

    pl = th.zone(1.7)
    res = profiles[1.7]
    i_hot = np.searchsorted(res.t, pl.duration)
    n = res.n_paver
    b.plot(np.r_[0, res.z[:n] * 1000], np.r_[res.surface[i_hot], res.T[i_hot, :n]] - th.C2K,
           color=hot, lw=2, label="At switch-off")
    b.plot(np.r_[0, res.z[:n] * 1000], np.r_[res.surface[-1], res.T[-1, :n]] - th.C2K,
           color=cool, lw=2, label="60 s later")
    b.set(xlim=(0, 25), xlabel="Depth below top face (mm)", ylabel="Temperature (°C)")
    b.legend(fontsize=9, frameon=False)

    for label, i, col in (("10 s", i_hot, hot), ("70 s", -1, cool)):
        for E, ls, name in ((M.E_high, "-", "high E"), (M.E_low, "--", "low E")):
            s = th.free_plate_stress(res.z[:n], res.dz[:n], res.T[i, :n] - th.T_INITIAL, t, E, M.alpha, M.nu)
            c.plot(s / 1e6, res.z[:n] * 1000, color=col, ls=ls, lw=1.6, label=f"{label}, {name}")
    c.axvspan(-M.fc / 1e6, M.fr / 1e6, color=INK, alpha=0.06, label="Strength proxies")
    c.set(xlim=(-330, 80), ylim=(50, 0), xlabel="Elastic stress (MPa), tension positive", ylabel="Depth (mm)")
    c.legend(fontsize=8.5, frameon=False, loc="lower left")

    opened = th.solve_2d(M, pl, pl.duration, side_factor=1.0, n_out=2)
    closed = th.solve_2d(M, pl, pl.duration, side_factor=0.0, n_out=2)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("heat", ["#183f95", "#8ab9ea",
                                                        "#f8f7f2", "#ec872f", "#a3370b"])
    field = d.pcolormesh(opened.x * 1000, opened.z * 1000, opened.T[-1].T - th.C2K,
                         vmin=-25, vmax=800, shading="gouraud", cmap=cmap, rasterized=True)
    d.set(xlim=(0, 12), ylim=(12, 0), xlabel="Distance from joint face (mm)", ylabel="Depth (mm)",
          aspect="equal")
    fig.colorbar(field, ax=d, label="°C", pad=0.035, fraction=0.08)
    T_open = opened.temperature(0.003, 0.003) - th.C2K
    T_closed = closed.temperature(0.003, 0.003) - th.C2K
    d.scatter([3], [3], color=INK, edgecolor="white", s=42)
    d.text(3.8, 3.2, f"{T_open:.0f} °C", color=INK, weight="bold", fontsize=9)
    RESULTS["corner_2d"] = dict(
        point_mm=(3, 3), T_open_joint_C=round(T_open, 2), T_closed_joint_C=round(T_closed, 2),
        note="Bilinear sample 3 mm from each face after 10 s, radius 1.7 m, 20% porosity. "
             "Exposed side receives the full film coefficient. Shielded side is insulated.")
    for ax, title in zip(axes.flat, ["a   Surface histories at four radii", "b   Cooling at 1.7 m",
                                     "c   Free plate stress at 1.7 m", "d   Exposed corner at 1.7 m"]):
        ax.set_title(title, loc="left", weight="bold", fontsize=11, pad=12, color=INK)
        ax.tick_params(labelsize=8.5, length=3, color=GREY)
        for key, spine in ax.spines.items():
            spine.set_visible(key in ("left", "bottom") and ax is not d)
            spine.set_color(GREY)
    note(fig)
    fig.tight_layout(rect=(0, 0.025, 1, 1), h_pad=2.0, w_pad=2.5)
    fig.savefig(os.path.join(OUT["thermal"], "fig4_thermal.png"), dpi=200)
    plt.close(fig)

    core = study.core_flux(M, t)
    write_csv(os.path.join(OUT["thermal"], "core_flux.csv"), core)
    RESULTS["core_reference_crossings_p20"] = core
    write_csv(os.path.join(OUT["thermal"], "porosity_radius.csv"), study.porosity_radius(t))
    write_csv(os.path.join(OUT["thermal"], "mesh_check.csv"), study.mesh_check(M, t))
    RESULTS["expansion_sensitivity_r1.7_p20_50mm"] = study.expansion_sensitivity(M, res, pl)
    dT = float(res.surface.max() - th.T_INITIAL)
    RESULTS["restrained_slab_surface_MPa_high_E"] = round(-th.restrained_stress(dT, M.E_high, M.alpha, M.nu) / 1e6)
    durations = []
    for duration in (2.0, 10.0, 60.0):
        plume = th.zone(1.7, duration=duration)
        v = th.solve_1d(M, t, plume, duration + 60.0, n_out=300)
        low, high = (th.check(M, t, plume, res=v, E=E) for E in (M.E_low, M.E_high))
        durations.append(dict(duration_s=duration, heated_depth_mm=round(1000 * low.heated_depth, 3),
                              peak_surface_C=round(low.T_surface_max - th.C2K, 3),
                              sf_tension_low_E=round(low.sf_tension, 3), sf_tension_high_E=round(high.sf_tension, 3),
                              sf_compression_low_E=round(low.sf_compression, 3),
                              sf_compression_high_E=round(high.sf_compression, 3)))
    RESULTS["duration_sensitivity_r1.7_p20_50mm"] = durations


FAMILY_JOINT = st.JOINT_MODE


def structural_min_thickness(p, family, load, coeff, strength="lower"):
    """Smallest thickness with safety factor 1.5 on (i) slab bending over a void
    and (ii) for keyed joints, bending at the root of the tongue."""
    M = mat.Material(p, strength)
    joint = FAMILY_JOINT[family]
    span = SIDE  # square proxy of equal pitch area for both keyed families
    q = load.pressure
    allow = M.fr / st.SF_REQUIRED
    t_slab = span * np.sqrt(coeff[joint]["c_slab"] * q / allow)
    t_key = 0.0
    if joint == "two-way":
        V = coeff[joint]["c_v"] * q * span
        t_key = 6.75 * V / allow          # 6 V (t/8) / (t/3)^2 = 6.75 V / t  <= allow
    return max(t_slab, t_key), t_slab, t_key


def structural_sf(p, t, family, load, coeff, strength="lower"):
    M = mat.Material(p, strength)
    joint = FAMILY_JOINT[family]
    span = SIDE  # square proxy of equal pitch area for both keyed families
    q = load.pressure
    s = coeff[joint]["c_slab"] * q * span**2 / t**2
    if joint == "two-way":
        s = max(s, 6.75 * coeff[joint]["c_v"] * q * span / t)
    return M.fr / s


def critical_porosity(t, family, load, coeff, strength="lower"):
    """Continuous crossing of SF=1.5 over 0 to 40% in the fitted model.

    Return zero for initial failure, NaN for no failure within the sweep.
    The part outside the flexural data (0.3 to 29.3%) is extrapolation.
    """
    initial = structural_sf(0., t, family, load, coeff, strength)
    pc = np.log(initial / st.SF_REQUIRED) / mat.flexural_fit().b
    return float(max(0., pc)) if pc <= 0.40 else float("nan")


def porosity_study(coeff):
    ps = np.linspace(0.0, 0.40, 17)
    fam_style = {"hex_tg": (ACCENT, "-"), "square_tg": ("#164BB9", "-"), "topological": (BLUE, "-"), "dovetail": (GREY, "-")}
    fam_label = {"hex_tg": "Hexagonal tongue-and-groove", "square_tg": "Square and hexagon (same plate)",
                 "topological": "Topological block", "dovetail": "Plan dovetail (no vertical interlock)"}
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.4))
    rows = []
    for fam in FAMILY_JOINT:
        col, ls = fam_style[fam]
        tm = np.array([structural_min_thickness(p, fam, st.HEAVY, coeff)[0] for p in ps])
        tl = np.array([structural_min_thickness(p, fam, st.LM, coeff)[0] for p in ps])
        tc = np.array([structural_min_thickness(p, fam, st.HEAVY, coeff, "central")[0] for p in ps])
        sf = np.array([structural_sf(p, 0.05, fam, st.HEAVY, coeff) for p in ps])
        if fam != "hex_tg":
            ax[0].plot(100*ps, 1000*tm, color=col, lw=2, label=fam_label[fam])
            ax[0].plot(100*ps, 1000*tl, color=col, lw=1.2, ls="--")
            ax[1].plot(100*ps, sf, color=col, lw=2, label=fam_label[fam])
        for p, a_, b_, c_, s_ in zip(ps, tm, tl, tc, sf):
            rows.append(dict(family=fam, porosity_pct=round(100 * p, 1),
                             min_thickness_mm_50t_lower_strength=round(1000 * a_, 1),
                             min_thickness_mm_50t_central_strength=round(1000 * c_, 1),
                             min_thickness_mm_LM_lower_strength=round(1000 * b_, 1),
                             structural_sf_at_50mm_50t=round(s_, 2)))
    write_csv(os.path.join(OUT["study"], "porosity_study_structural.csv"), rows)
    for a in ax:
        a.set(xlim=(0,40), xlabel="Porosity (%)", yscale="log")
        a.spines[["right","top"]].set_visible(False)
        for lo,hi in [(0,.3),(29.3,40)]:
            a.axvspan(lo, hi, color="#E7ECF2", lw=0, zorder=-2)
    ax[0].set_ylim(7,120)
    ax[0].set_yticks([8,10,15,20,25,30,40,50,75,100])
    ax[0].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax[0].set_ylabel("Thickness at factor 1.5 (mm)")
    ax[0].legend(fontsize=7,frameon=False)
    ax[0].set_title("a   Heavy load (solid) and LM class (dashed)", fontsize=10, loc="left")
    ax[1].axhline(st.SF_REQUIRED,color=INK,ls=":",lw=1)
    ax[1].set_ylabel("Structural factor at 50 mm")
    ax[1].set_title("b   Heavy load, lower strength",fontsize=10,loc="left")
    ax[1].text(1,1.28,"Target 1.5",fontsize=8)
    ax[1].set_ylim(.75,100)

    # thermal bands in the 1.7 m zone, 10 s, 50 mm
    pl = th.zone(1.7)
    th_rows = []
    sft = {"low": [], "high": []}
    sfc = {"low": [], "high": []}
    for p in ps:
        M = mat.Material(p)
        res = th.solve_1d(M, 0.05, pl, pl.duration + 60.0)
        for case, E in (("low", M.E_low), ("high", M.E_high)):
            c = th.check(M, 0.05, pl, res=res, E=E)
            sft[case].append(c.sf_tension)
            sfc[case].append(c.sf_compression)
        th_rows.append(dict(porosity_pct=round(100 * p, 1), sf_tension_low_E=round(sft["low"][-1], 2),
                            sf_tension_high_E=round(sft["high"][-1], 2),
                            sf_compression_low_E=round(sfc["low"][-1], 2),
                            sf_compression_high_E=round(sfc["high"][-1], 2)))
    write_csv(os.path.join(OUT["study"], "porosity_study_thermal.csv"), th_rows)
    ax[2].fill_between(100 * ps, sft["high"], sft["low"], color=BLUE, alpha=0.25, lw=0, label="tension below the hot skin / on cooling")
    ax[2].fill_between(100 * ps, sfc["high"], sfc["low"], color=ACCENT, alpha=0.25, lw=0, label="compression at the hot face")
    for d, colr in ((sft, BLUE), (sfc, ACCENT)):
        ax[2].plot(100 * ps, d["low"], color=colr, lw=1.2)
        ax[2].plot(100 * ps, d["high"], color=colr, lw=1.2, ls="--")
    ax[2].axhline(st.SF_REQUIRED, color=INK, ls="--", lw=1)
    ax[2].set_ylim(0.04, 20)
    ax[2].set_ylabel("Thermal strength / stress at 50 mm")
    ax[2].legend(fontsize=7, frameon=False, loc="upper right")
    ax[2].set_title("c   1.7 m, low E (solid) and high E (dashed)", fontsize=10,loc="left")
    fig.text(.02,.004,"Shading marks extrapolation of flexural strength. Modulus data span 0.41–11.78% and conductivity 20–45.9%.",fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(os.path.join(OUT["study"], "fig5_porosity_study.png"), dpi=200)
    plt.close(fig)

    crit = []
    for fam in FAMILY_JOINT:
        for load_key, load in st.LOADS.items():
            row = dict(family=fam, load=load_key)
            for t in (0.025, 0.05, 0.076):
                for s in ("lower", "central"):
                    pc = critical_porosity(t, fam, load, coeff, s)
                    row[f"target_crossing_pct_t{int(round(1000*t))}mm_{s}"] = None if np.isnan(pc) else round(100 * pc, 3)
            crit.append(row)
    write_csv(os.path.join(OUT["study"], "critical_porosity.csv"), crit)
    RESULTS["critical_porosity"] = crit
    RESULTS["thermal_porosity_rows"] = [r for r in th_rows if r["porosity_pct"] in (0.0, 10.0, 20.0, 30.0, 40.0)]
    RESULTS["min_thickness_50t_lower_mm"] = {
        fam: {f"{round(100*p)}%": round(1000 * structural_min_thickness(p, fam, st.HEAVY, coeff)[0], 1)
              for p in (0.05, 0.10, 0.20, 0.30, 0.40)} for fam in FAMILY_JOINT}
    RESULTS["min_thickness_governed_by"] = {
        fam: {f"{round(100*p)}%": ("key" if structural_min_thickness(p, fam, st.HEAVY, coeff)[2] >
                                 structural_min_thickness(p, fam, st.HEAVY, coeff)[1] else "slab")
              for p in (0.05, 0.20, 0.40)} for fam in FAMILY_JOINT}
    # stiffness needed for the thermal check to pass (SF scales as 1/E)
    M = mat.Material(P_REF)
    c = th.check(M, 0.05, pl, E=M.E_high)
    worst = min(c.sf_tension, c.sf_compression)
    RESULTS["thermal_E0_limit_GPa"] = round(mat.E_DENSE_BASALT * worst / st.SF_REQUIRED / 1e9, 1)
    RESULTS["thermal_alpha_limit_at_high_E_per_K"] = float(f"{M.alpha * worst / st.SF_REQUIRED:.2e}")


if __name__ == "__main__":
    import matplotlib.ticker  # noqa: F401
    coeff = structural_checks()
    thermal_checks()
    porosity_study(coeff)
    with open(os.path.join(HERE, "outputs", "results.json"), "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, indent=1, default=str)
    print(json.dumps(RESULTS, indent=1, default=str))
