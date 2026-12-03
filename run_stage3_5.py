"""Run stages 3 to 5: structural check, thermal check, porosity study.

    python run_stage3_5.py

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
JOINT_COLOUR = {"none": GREY, "two-way": ACCENT, "one-way": BLUE}
FOOT = "Model results, not tests. Sources: data/REFERENCES.md"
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


# ==========================================================================
# Stage 3
# ==========================================================================
def stage3():
    M = mat.Material(P_REF)            # lower-bound strength, high stiffness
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
    rows, scen = [], {}
    for load_key, load in st.LOADS.items():
        for joint in ("none", "two-way", "one-way"):
            for t in (0.025, 0.05, 0.075):
                o = st.run_scenarios(SIDE, t, M.E, M.nu, k, load.pressure, joint, M.rho)
                scen[(load_key, joint, t)] = o
                rows.append(dict(
                    load=load_key, joint=joint, thickness_mm=1000 * t,
                    footpad_pressure_kPa=round(load.pressure / 1e3, 1),
                    settlement_mm=round(1000 * st.settlement(load.pressure, k), 1),
                    edge_bending_MPa=round(o["edge_mid"]["sigma"] / 1e6, 3),
                    step_at_joint_mm=round(1000 * o["edge_joint"]["step"], 1),
                    void_bending_MPa=round(o["void"]["sigma"] / 1e6, 2),
                    void_load_shed_pct=round(100 * o["void"]["shed"], 1),
                    peak_joint_shear_kN_m=round(max(o["void"]["joint"], o["edge_joint"]["joint"]) / 1e3, 1),
                    allowable_bending_MPa=round(M.fr / st.SF_REQUIRED / 1e6, 1),
                    all_converged=all(v["converged"] for v in o.values())))
    write_csv(os.path.join(OUT["structural"], "scenario_table.csv"), rows)

    # ---- (c) stress coefficients: sigma = c q L^2 / t^2, V = cv q L ---------
    coeff = {}
    tgrid = np.array([0.015, 0.025, 0.04, 0.06, 0.09, 0.13])
    for joint in ("none", "two-way", "one-way"):
        cs, cv = [], []
        for E in (mat.Material(P_REF).E_low, mat.Material(P_REF).E_high):
            for t in tgrid:
                o = st.run_scenarios(SIDE, t, E, M.nu, k, q, joint, M.rho, n=6)["void"]
                if not o["converged"]:
                    continue        # contact iteration did not settle: leave this point out
                cs.append(o["sigma"] * t**2 / (q * SIDE**2))
                cv.append(o["joint"] / (q * SIDE))
        coeff[joint] = dict(c_slab=float(np.max(cs)), c_slab_min=float(np.min(cs)),
                            c_v=float(np.max(cv)), c_v_min=float(np.min(cv)))
    RESULTS["void_coefficients"] = coeff
    RESULTS["scenarios_not_converged"] = [f"{r_['load']}/{r_['joint']}/{r_['thickness_mm']:.0f}mm" for r_ in rows if not r_["all_converged"]]
    RESULTS["hand_void_coefficient"] = 0.75

    # ---- figure 3 -------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.9))
    names = [c[0] for c in checks]
    vals = [c[1] for c in checks]
    ax[0].barh(range(len(vals)), vals, color=BLUE, height=0.55)
    ax[0].axvline(1.0, color=INK, lw=1)
    ax[0].set_yticks(range(len(vals)))
    ax[0].set_yticklabels(names, fontsize=7)
    ax[0].invert_yaxis()
    ax[0].set_xlim(0.8, 1.1)
    for i, v in enumerate(vals):
        ax[0].text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=7)
    ax[0].set_xlabel("Finite-element result / hand calculation")
    ax[0].set_title("(a) Plate model checked against hand formulas", fontsize=9)

    for joint in ("none", "two-way", "one-way"):
        P = st.PaverPatch(6, 3, SIDE, 0.05, M.E, M.nu, k, joint=joint, n=8, self_weight=M.rho * 0.05 * 1.62)
        r = P.solve(P.pressure_load(lambda x, y: q if x < 2.5 * SIDE else 0.0))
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
    ax[1].set_title("(b) Footpad edge at mid-paver, 50 t case, 50 mm pavers", fontsize=9)

    tt = np.linspace(0.015, 0.10, 100)
    ax[2].plot(1000 * tt, st.void_span_stress(q, SIDE, tt) / 1e6, color=INK, ls="--", lw=1.2,
               label="hand: 0.75 q L² / t²")
    for joint in ("none", "two-way", "one-way"):
        ax[2].plot(1000 * tt, coeff[joint]["c_slab"] * q * SIDE**2 / tt**2 / 1e6, color=JOINT_COLOUR[joint], lw=1.6,
                   label=f"FE, {JOINT_LABEL[joint].split(' (')[0].lower()}: c = {coeff[joint]['c_slab']:.2f}")
    for p, ls in ((0.10, ":"), (0.20, "-."), (0.40, "-")):
        ax[2].axhline(mat.Material(p).fr / st.SF_REQUIRED / 1e6, color=GREEN, ls=ls, lw=1)
        ax[2].text(99, mat.Material(p).fr / st.SF_REQUIRED / 1e6 * 1.06, f"allowable, {100*p:.0f} % porosity",
                   fontsize=6.5, ha="right", color=GREEN)
    ax[2].set_yscale("log")
    ax[2].set_xlabel("Paver thickness (mm)")
    ax[2].set_ylabel("Bending stress (MPa)")
    ax[2].legend(fontsize=6.5, frameon=False, loc="lower left")
    ax[2].set_title("(c) Paver over a void, 50 t case", fontsize=9)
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


# ==========================================================================
# Stage 4
# ==========================================================================
def stage4():
    M = mat.Material(P_REF)
    t = 0.05
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.9))
    cols = {0.7: ACCENT, 1.0: "#d08a3c", 1.3: BLUE, 1.7: GREEN}
    zone_rows = []
    for r in (0.7, 1.0, 1.3, 1.7):
        pl = th.zone(r)
        res = th.solve_1d(M, t, pl, pl.duration + 60.0, n_out=300)
        ax[0].plot(res.t[1:], res.surface[1:] - 273.15, color=cols[r], lw=1.6,
                   label=f"{r} m from axis (gas {th.ZONES_C[r]:.0f} °C)")
        for case, E in (("E_low", M.E_low), ("E_high", M.E_high)):
            c = th.check(M, t, pl, res=res, E=E)
            zone_rows.append(dict(radius_m=r, gas_C=th.ZONES_C[r], cold_flux_MW_m2=round(pl.q_cold / 1e6, 2),
                                  duration_s=pl.duration, stiffness=case,
                                  peak_surface_C=round(c.T_surface_max - 273.15),
                                  softens=c.softens,
                                  time_to_soften_s=None if np.isnan(c.time_to_soften) else round(c.time_to_soften, 4),
                                  softened_depth_mm=round(1000 * c.softened_depth, 2),
                                  heated_depth_mm=round(1000 * c.heated_depth, 1),
                                  peak_tension_MPa=round(c.tension_max / 1e6, 1),
                                  peak_compression_MPa=round(c.compression_max / 1e6, 1),
                                  sf_tension=round(c.sf_tension, 2), sf_compression=round(c.sf_compression, 2)))
    write_csv(os.path.join(OUT["thermal"], "zone_table.csv"), zone_rows)
    RESULTS["thermal_zones_p20_50mm_10s"] = zone_rows
    ax[0].axhline(mat.T_SOFTEN - 273.15, color=INK, ls="--", lw=1)
    ax[0].text(1.2e-4, mat.T_SOFTEN - 273.15 + 60, "softening starts (1,094 °C)", fontsize=7)
    ax[0].axvline(th.DURATION_BASE, color=GREY, ls=":", lw=1)
    ax[0].set_xscale("log")
    ax[0].set_xlim(1e-4, 70)
    ax[0].set_xlabel("Time (s); plume off at 10 s")
    ax[0].set_ylabel("Surface temperature (°C)")
    ax[0].legend(fontsize=6.5, frameon=False, loc="upper left")
    ax[0].set_title("(a) Surface temperature by distance from plume axis", fontsize=9)

    pl = th.zone(1.7)
    for p, ls in ((0.05, "-"), (0.20, "--"), (0.40, ":")):
        Mp = mat.Material(p)
        res = th.solve_1d(Mp, t, pl, pl.duration + 60.0)
        i = np.searchsorted(res.t, pl.duration)
        n = res.n_paver
        ax[1].plot(1000 * res.z[:n], res.T[i, :n] - 273.15, color=INK, ls=ls, lw=1.5,
                   label=f"{100*p:.0f} % porosity (k = {Mp.k:.2f} W/m/K)")
    ax[1].set_xlim(0, 15)
    ax[1].set_xlabel("Depth below top face (mm)")
    ax[1].set_ylabel("Temperature at end of 10 s pulse (°C)")
    ax[1].legend(fontsize=6.5, frameon=False)
    ax[1].set_title("(b) Heat only gets a few mm in (1.7 m zone)", fontsize=9)

    res = th.solve_1d(M, t, pl, pl.duration + 60.0, n_out=300)
    n = res.n_paver
    i_hot = np.searchsorted(res.t, pl.duration)
    for label, i, colr in (("end of heating (10 s)", i_hot, ACCENT), ("60 s after plume stops", len(res.t) - 1, BLUE)):
        for E, ls, nm in ((M.E_high, "-", "high stiffness"), (M.E_low, "--", "low stiffness")):
            s = th.free_plate_stress(res.z[:n], res.dz[:n], res.T[i, :n] - th.T_INITIAL, t, E, M.alpha, M.nu)
            ax[2].plot(s / 1e6, 1000 * res.z[:n], color=colr, ls=ls, lw=1.4, label=f"{label}, {nm}")
    ax[2].axvline(M.fr / 1e6, color=GREEN, lw=1)
    ax[2].axvline(-M.fc / 1e6, color=GREEN, lw=1)
    ax[2].text(M.fr / 1e6 + 4, 47, "bending\nstrength", fontsize=6.5, color=GREEN, va="bottom")
    ax[2].text(-M.fc / 1e6 - 4, 47, "crushing\nstrength", fontsize=6.5, color=GREEN, ha="right", va="bottom")
    ax[2].invert_yaxis()
    ax[2].set_xlim(-330, 80)
    ax[2].set_xlabel("Stress (MPa, tension positive)")
    ax[2].set_ylabel("Depth (mm)")
    ax[2].legend(fontsize=6, frameon=False, loc="center left")
    ax[2].set_title("(c) Thermal stress through a 50 mm paver (1.7 m zone)", fontsize=9)

    r2 = th.solve_2d(M, pl, pl.duration, side_factor=1.0, n_out=10)
    r2c = th.solve_2d(M, pl, pl.duration, side_factor=0.0, n_out=10)
    X, Z = np.meshgrid(1000 * r2.x, 1000 * r2.z, indexing="ij")
    cs = ax[3].contourf(X, Z, r2.T[-1] - 273.15, levels=np.linspace(-25, 800, 12), cmap="inferno")
    ax[3].set_xlim(0, 15)
    ax[3].set_ylim(15, 0)
    ax[3].set_xlabel("Distance from joint face (mm)")
    ax[3].set_ylabel("Depth (mm)")
    fig.colorbar(cs, ax=ax[3], label="°C")
    ax[3].set_title("(d) 2D: paver corner beside an open joint", fontsize=9)
    j = np.argmin(abs(r2.x - 0.003))
    kz = np.argmin(abs(r2.z - 0.003))
    RESULTS["corner_2d"] = dict(
        point_mm=(3, 3), T_open_joint_C=round(float(r2.T[-1, j, kz] - 273.15)),
        T_closed_joint_C=round(float(r2c.T[-1, j, kz] - 273.15)),
        note="temperature 3 mm in from both faces after 10 s, 1.7 m zone, 20 % porosity")
    note(fig)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(os.path.join(OUT["thermal"], "fig4_thermal.png"), dpi=200)
    plt.close(fig)

    # core: time to soften across the published flux range (hand formula and model)
    core = []
    for qc in th.Q_COLD_RANGE:
        pl = th.Plume("core", th.ZONES_C[0.7] + 273.15, qc, 10.0)
        c = th.check(M, t, pl)
        hand = th.time_to_reach(mat.T_SOFTEN - th.T_INITIAL, qc, M.k, M.rho, float(mat.specific_heat(400.0)))
        core.append(dict(cold_flux_MW_m2=round(qc / 1e6, 2), time_to_soften_model_ms=round(1000 * c.time_to_soften, 2),
                         time_to_soften_hand_constant_flux_ms=round(1000 * hand, 2),
                         softened_depth_after_10s_mm=round(1000 * c.softened_depth, 2)))
    RESULTS["core_softening_p20"] = core
    # duration sensitivity in the 1.7 m zone
    dur = []
    for d in (2.0, 10.0, 60.0):
        pl = th.zone(1.7, duration=d)
        res = th.solve_1d(M, t, pl, d + 60.0)
        cl, ch = th.check(M, t, pl, res=res, E=M.E_low), th.check(M, t, pl, res=res, E=M.E_high)
        dur.append(dict(duration_s=d, heated_depth_mm=round(1000 * cl.heated_depth, 1),
                        sf_tension_low_E=round(cl.sf_tension, 2), sf_tension_high_E=round(ch.sf_tension, 2),
                        sf_compression_low_E=round(cl.sf_compression, 2),
                        sf_compression_high_E=round(ch.sf_compression, 2)))
    RESULTS["duration_sensitivity_r1.7_p20_50mm"] = dur
    # jointed paver against an unjointed slab
    pl = th.zone(1.7)
    dT = th.check(M, t, pl).T_surface_max - th.T_INITIAL
    RESULTS["restrained_slab_surface_MPa_high_E"] = round(-th.restrained_stress(dT, M.E_high, M.alpha, M.nu) / 1e6)


# ==========================================================================
# Stage 5
# ==========================================================================
FAMILY_JOINT = {"hex_tg": "two-way", "square_tg": "two-way", "topological": "one-way", "dovetail": "none"}


def structural_min_thickness(p, family, load, coeff, strength="lower"):
    """Smallest thickness with safety factor 1.5 on (i) slab bending over a void
    and (ii) for keyed joints, bending at the root of the tongue."""
    M = mat.Material(p, strength)
    joint = FAMILY_JOINT[family]
    span = g.equal_area_size(family, SIDE**2) if family == "hex_tg" else SIDE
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
    span = g.equal_area_size(family, SIDE**2) if family == "hex_tg" else SIDE
    q = load.pressure
    s = coeff[joint]["c_slab"] * q * span**2 / t**2
    if joint == "two-way":
        s = max(s, 6.75 * coeff[joint]["c_v"] * q * span / t)
    return M.fr / s


def critical_porosity(t, family, load, coeff, strength="lower"):
    ps = np.linspace(0.0, 0.40, 401)   # the strength fit is not valid above 40 %
    sf = np.array([structural_sf(p, t, family, load, coeff, strength) for p in ps])
    bad = np.flatnonzero(sf < st.SF_REQUIRED)
    return float(ps[bad[0]]) if bad.size else float("nan")


def stage5(coeff):
    ps = np.linspace(0.0, 0.45, 19)
    fam_style = {"hex_tg": (ACCENT, "-"), "square_tg": (ACCENT, "--"), "topological": (BLUE, "-"), "dovetail": (GREY, "-")}
    fam_label = {"hex_tg": "Hexagonal tongue-and-groove", "square_tg": "Square tongue-and-groove",
                 "topological": "Topological block", "dovetail": "Plan dovetail (no vertical interlock)"}
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.4))
    rows = []
    for fam in FAMILY_JOINT:
        col, ls = fam_style[fam]
        tm = np.array([structural_min_thickness(p, fam, st.HEAVY, coeff)[0] for p in ps])
        tl = np.array([structural_min_thickness(p, fam, st.LM, coeff)[0] for p in ps])
        tc = np.array([structural_min_thickness(p, fam, st.HEAVY, coeff, "central")[0] for p in ps])
        ax[0].plot(100 * ps, 1000 * tm, color=col, ls=ls, lw=1.8, label=fam_label[fam])
        ax[0].plot(100 * ps, 1000 * tl, color=col, ls=ls, lw=0.9, alpha=0.6)
        sf = np.array([structural_sf(p, 0.05, fam, st.HEAVY, coeff) for p in ps])
        ax[1].plot(100 * ps, sf, color=col, ls=ls, lw=1.8, label=fam_label[fam])
        for p, a_, b_, c_, s_ in zip(ps, tm, tl, tc, sf):
            rows.append(dict(family=fam, porosity_pct=round(100 * p, 1),
                             min_thickness_mm_50t_lower_strength=round(1000 * a_, 1),
                             min_thickness_mm_50t_central_strength=round(1000 * c_, 1),
                             min_thickness_mm_LM_lower_strength=round(1000 * b_, 1),
                             structural_sf_at_50mm_50t=round(s_, 2)))
    write_csv(os.path.join(OUT["study"], "porosity_study_structural.csv"), rows)
    for tline, lab in ((25, "one laser-melted layer, about 25 mm (Ginés-Palomares 2023)"),
                       (76, "76 mm inner-pad pavers (Metzger and Autry 2022)")):
        ax[0].axhline(tline, color=GREEN, lw=1, ls="-.")
        ax[0].text(0.5, tline / 1.05, lab, fontsize=6.5, color=GREEN, va="top")
    for a_ in ax:
        a_.axvspan(40, 45, color="#000", alpha=0.07, lw=0)
        a_.set_xlim(0, 45)
        a_.set_xlabel("Porosity (%)")
    ax[0].text(42.5, 9, "fit not\nvalid", fontsize=6.5, ha="center")
    ax[0].set_yscale("log")
    ax[0].set_ylim(7, 400)
    ax[0].set_yticks([10, 20, 30, 50, 75, 100, 200])
    ax[0].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax[0].set_ylabel("Minimum thickness for safety factor 1.5 (mm)")
    ax[0].legend(fontsize=6.5, frameon=False, loc="upper left")
    ax[0].set_title("(a) Structural: thick lines 50 t lander on one leg,\nthin lines Apollo LM class", fontsize=9)

    ax[1].axhline(st.SF_REQUIRED, color=INK, ls="--", lw=1)
    ax[1].text(1, st.SF_REQUIRED * 1.08, "required 1.5", fontsize=7)
    ax[1].set_yscale("log")
    ax[1].set_ylabel("Structural safety factor, 50 mm paver, 50 t case")
    ax[1].legend(fontsize=6.5, frameon=False, loc="upper right")
    ax[1].set_title("(b) Structural margin falls with porosity", fontsize=9)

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
    ax[2].text(2, 4.6, "solid: low stiffness (published crosshead values)", fontsize=6.5)
    ax[2].text(2, 0.115, "dashed: high stiffness (dense basalt scaled for porosity)", fontsize=6.5)
    ax[2].set_yscale("log")
    ax[2].set_ylim(0.1, 12)
    ax[2].set_ylabel("Thermal safety factor, 50 mm paver")
    ax[2].legend(fontsize=6.5, frameon=False, loc="upper right")
    ax[2].set_title("(c) Thermal: 1.7 m from plume axis (gas 800 °C), 10 s.\nThe answer depends on stiffness, not porosity", fontsize=9)
    note(fig)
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
                    row[f"fails_above_pct_t{int(round(1000*t))}mm_{s}"] = None if np.isnan(pc) else round(100 * pc, 1)
            crit.append(row)
    write_csv(os.path.join(OUT["study"], "critical_porosity.csv"), crit)
    RESULTS["critical_porosity"] = crit
    RESULTS["thermal_porosity_rows"] = [r for r in th_rows if r["porosity_pct"] in (0.0, 10.0, 20.0, 30.0, 40.0)]
    RESULTS["min_thickness_50t_lower_mm"] = {
        fam: {f"{int(100*p)}%": round(1000 * structural_min_thickness(p, fam, st.HEAVY, coeff)[0], 1)
              for p in (0.05, 0.10, 0.20, 0.30, 0.40)} for fam in FAMILY_JOINT}
    RESULTS["min_thickness_governed_by"] = {
        fam: {f"{int(100*p)}%": ("key" if structural_min_thickness(p, fam, st.HEAVY, coeff)[2] >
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
    coeff = stage3()
    stage4()
    stage5(coeff)
    with open(os.path.join(HERE, "outputs", "results.json"), "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, indent=1, default=str)
    print(json.dumps(RESULTS, indent=1, default=str))
