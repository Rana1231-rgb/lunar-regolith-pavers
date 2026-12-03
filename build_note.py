"""Stage 6: build the technical note PDF from outputs/results.json and the figures.

    python build_note.py

Numbers in the text are read from results.json so they cannot drift from the code.
"""
import json
import os

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from pavers import material as mat, structural as st, thermal as th

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "outputs", "results.json"), encoding="utf-8"))
OUT = os.path.join(HERE, "Technical_Note_Regolith_Pavers.pdf")

INK = colors.HexColor("#1f2933")
ACC = colors.HexColor("#b4532a")
body = ParagraphStyle("body", fontName="Helvetica", fontSize=9.2, leading=12.2, textColor=INK, alignment=TA_LEFT,
                      spaceAfter=4)
small = ParagraphStyle("small", parent=body, fontSize=7.6, leading=9.6, spaceAfter=2)
h1 = ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=11.5, leading=14, spaceBefore=7,
                    spaceAfter=3, textColor=ACC)
title = ParagraphStyle("title", parent=body, fontName="Helvetica-Bold", fontSize=16, leading=19, spaceAfter=2)
cap = ParagraphStyle("cap", parent=small, fontName="Helvetica-Oblique", spaceAfter=6)
W = A4[0] - 36 * mm


def fig(rel, caption, width=W):
    path = os.path.join(HERE, "outputs", rel)
    from PIL import Image as PI
    w, h = PI.open(path).size
    return [Image(path, width=width, height=width * h / w), Paragraph(caption, cap)]


def table(rows, widths, font=7.6):
    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Helvetica", font), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", font),
        ("TEXTCOLOR", (0, 0), (-1, -1), INK), ("LINEBELOW", (0, 0), (-1, 0), 0.6, INK),
        ("LINEBELOW", (0, 1), (-1, -1), 0.2, colors.HexColor("#c8c8c8")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
    return t


def P(text, style=body):
    return Paragraph(text, style)


fc, fr, Ef, kf = mat.compressive_fit(), mat.flexural_fit(), mat.modulus_fit(), mat.conductivity_fit()
L, H = R["loads"]["LM"], R["loads"]["HEAVY"]
vc = R["void_coefficients"]
mt = R["min_thickness_50t_lower_mm"]
crit = {(c["family"], c["load"]): c for c in R["critical_porosity"]}
zones = {(z["radius_m"], z["stiffness"]): z for z in R["thermal_zones_p20_50mm_10s"]}
core = R["core_softening_p20"]
dur = R["duration_sensitivity_r1.7_p20_50mm"]
tp = {r["porosity_pct"]: r for r in R["thermal_porosity_rows"]}
ratios = list(R["fe_over_hand"].values())


def cp(fam, load, key):
    v = crit[(fam, load)][key]
    return "over 40" if v is None else f"{v:.0f}"


story = []
story += [P("Interlocking sintered-regolith pavers for a lunar landing pad", title),
          P(f"A design model: geometry, footpad load, engine-plume heating and tolerable porosity. "
            "Sarah Irfan, UCL MEng Engineering and Architectural Design.", body),
          P("<b>Status of this work.</b> Everything here is a calculation. No paver has been made or tested. "
            "Material data are published values for regolith <i>simulants</i>; results are checked against hand "
            "calculations and published values only. The method, "
            "assumptions and limits are set out so each step can be checked by hand.", body)]

story += [P("Summary", h1),
          P(f"<b>Question.</b> How should interlocking pavers of laser-sintered regolith be shaped and sized so that a "
            f"landing pad survives a lander touchdown and the engine plume, and how porous can the material be before "
            f"it fails?"),
          P(f"<b>Structure.</b> A 250 mm paver is short compared with its radius of relative stiffness "
            f"(L / l = {R['stiffness_ratio_L_over_l']:.2f}), so on sound ground it acts as a rigid block and bending is "
            f"small. The governing case is a paver that has lost the ground beneath it. For a 50 t lander landing on one "
            f"leg ({H['pressure_kPa']:.0f} kPa under the footpad) and lower-bound strength, the minimum thickness for a "
            f"safety factor of 1.5 at 20 % porosity is {mt['square_tg']['20%']:.0f} mm for square tongue-and-groove, "
            f"{mt['hex_tg']['20%']:.0f} mm for hexagonal tongue-and-groove, and about "
            f"{mt['topological']['20%']:.0f} mm for pavers that span one way or do not share load. A single laser-melted "
            f"layer of about 25 mm fails above about {cp('dovetail','HEAVY','fails_above_pct_t25mm_lower')} % porosity "
            f"without vertical interlock and above about {cp('square_tg','HEAVY','fails_above_pct_t25mm_lower')} % with "
            f"tongue-and-groove. At 50 mm no family fails up to 40 %, the limit of the data."),
          P(f"<b>Plume.</b> Using published plume values (12.6 to 21.5 MW/m², gas up to 3,400 °C), the surface within "
            f"about 1.3 m of the plume axis reaches its softening temperature whatever the porosity: in "
            f"{core[1]['time_to_soften_model_ms']:.0f} to {core[0]['time_to_soften_model_ms']:.0f} ms at the centre. "
            f"Further out (gas 800 °C) the surface stays solid, and whether it cracks depends almost entirely on the "
            f"stiffness and thermal expansion of the material, which are not reliably known. With the published "
            f"(crosshead) stiffness the thermal safety factors are {zones[(1.7,'E_low')]['sf_compression']:.1f} to "
            f"{zones[(1.7,'E_low')]['sf_tension']:.1f}; with dense-basalt stiffness they fall to "
            f"{zones[(1.7,'E_high')]['sf_compression']:.2f} to {zones[(1.7,'E_high')]['sf_tension']:.2f}."),
          P("<b>Porosity.</b> Porosity sets the structural limit. It barely changes the thermal-stress margin, because "
            "strength and stiffness fall together. The most useful next measurements are therefore true Young's modulus "
            "and thermal expansion of sintered regolith against porosity.")]

story += [P("1. Scope and starting point", h1),
          P("The project starts from joint design, foundation analysis and heat transfer: interlocking joints designed "
            "for a small-satellite structure in an unconventional structural material, a geotechnical foundation study, "
            "and building physics. It touches laser processing at one point only: the porosity of the sintered material "
            "is an input. It does not model the laser, the melt pool or how pores form."),
          P("2. Material model", h1),
          P(f"Published properties of sintered, spark-plasma-sintered and laser-melted simulant were collected with "
            f"citations (data/property_data.csv; each value carries a label for how far it was checked). Strength and "
            f"stiffness were fitted as y = y0 exp(-b p), with p the porosity fraction (Ryshkewitch-Duckworth form), by "
            f"least squares on ln y. Compressive strength: {fc.y0/1e6:.0f} exp(-{fc.b:.2f} p) MPa, {fc.n} points from "
            f"seven sources, scatter factor exp(s) = {2.718281828**fc.s:.2f}. Flexural strength: {fr.y0/1e6:.1f} "
            f"exp(-{fr.b:.2f} p) MPa, {fr.n} points from one study. The design ('lower-bound') strength is the fitted "
            f"curve divided by exp(s), about the 16th percentile. Thermal conductivity: {kf.y0:.2f} exp(-{kf.b:.2f} p) "
            f"W/m/K through two room-temperature points from one study. Solid density 2,900 kg/m³; thermal expansion "
            f"11 x 10^-6 /K (published range 3.6 to 12.2); softening taken at 1,094 °C."),
          P(f"<b>Stiffness is the weak point of the data.</b> Published moduli (5 to 11 GPa) are crosshead compression "
            f"slopes, which include the flex of the test machine and are too low. Dense basalt is about 92 GPa. The "
            f"model carries both: a low case ({Ef.y0/1e9:.1f} exp(-{Ef.b:.2f} p) GPa, fitted) and a high case (92 GPa "
            f"with the same decay). The fit is valid to about 40 % porosity; laser powder-bed samples at 44 to 49 % "
            f"porosity are far weaker than the curve.")]
story += fig("material/fig1_material_fits.png",
             "Figure 1. Published strength and stiffness of sintered and laser-melted simulant against porosity, with "
             "fits. Filled markers were fitted; hollow markers are shown only. Not measured in this project.")

story += [P("3. Interlock geometry", h1),
          P("A parametric generator describes each paver as a plan polygon whose edges move in or out with height: a "
            "step makes a tongue or groove, a slope makes an inclined face. Four families were generated at the same "
            "plan area (0.0625 m², 16 pavers per m², 2 mm joints): hexagonal and square tongue-and-groove, a "
            "topological interlocking block (faces leaning alternately at 20°, neighbours turned 90°), and a plan "
            "dovetail that locks horizontally only. The generator writes watertight STL files and drawings, and its "
            "volumes are checked against exact formulas. At 20 % porosity a 50 mm paver has a mass of about 7.1 kg "
            "(114 kg per m² of pad); an 800 kg rover cargo load would carry 112 pavers, or 7 m² of pad.")]
story += fig("geometry/fig2_families.png",
             "Figure 2. The four interlock families: assembled plan (dashed line is the mid-height outline) and a "
             "section through a joint. Model geometry only.")

story += [P("4. Structural check", h1),
          P(f"<b>Loads.</b> (i) Apollo Lunar Module class: the footpad design pressure of 12 lb/in² on a 0.94 m "
            f"footpad, {L['force_kN']:.0f} kN ({L['pressure_kPa']:.0f} kPa). (ii) A 50 t lander landing on one 1.0 m "
            f"footpad with an impact factor of 1.3 (Mount et al. 2026): {H['force_kN']:.0f} kN "
            f"({H['pressure_kPa']:.0f} kPa). Lunar gravity 1.62 m/s². <b>Ground.</b> A bed of independent springs "
            f"(Winkler foundation) that cannot pull down, with modulus of subgrade reaction 2,167 kPa/m for regolith "
            f"compacted to 80 % relative density (range 1,667 to 2,800); 800 kPa/m for undisturbed regolith."),
          P(f"<b>Hand calculations.</b> Settlement = pressure / k: {H['settlement_compacted_mm']:.0f} mm for the 50 t "
            f"case on compacted ground and {H['settlement_undisturbed_mm']:.0f} mm on undisturbed ground, so the ground "
            f"must be compacted. Bearing failure is not a risk (safety factor {H['bearing_sf']:.0f} on a published "
            f"6,000 kPa capacity). A paver bridging a void as a simple span has stress 0.75 q L² / t². A paver half "
            f"under the footpad edge tilts, lifts off over a quarter of its length and bends only slightly. A tongue is "
            f"checked as a short cantilever: root bending 6.75 V / t for a tongue one third of the thickness."),
          P(f"<b>Finite-element model.</b> A thin-plate (Kirchhoff) element with 12 degrees of freedom was written "
            f"from scratch and assembled into patches of pavers joined by shear springs: two-way for tongue-and-groove, "
            f"one-way for topological blocks (a block can only push down on the neighbours it overhangs), none for the "
            f"dovetail. The hexagon is analysed as a square of equal area. Against six hand or textbook solutions the "
            f"model gives ratios of {min(ratios):.3f} to {max(ratios):.3f} (Figure 3a). <b>Results.</b> Without "
            f"vertical interlock the pad surface steps by {R['scenario_rows_50mm_heavy'][0]['step_at_joint_mm']:.0f} mm "
            f"at the footpad edge; with interlock the step closes. Over a void, interlocked neighbours take "
            f"{R['scenario_rows_50mm_heavy'][1]['void_load_shed_pct']:.0f} % of the paver's load. Tongue-and-groove "
            f"supports the paver on four edges and cuts the bending coefficient from {vc['none']['c_slab']:.2f} to "
            f"{vc['two-way']['c_slab']:.2f}; the topological block is held on two edges only "
            f"({vc['one-way']['c_slab']:.2f}) and its sloping faces push sideways, so the pad needs a fixed kerb.")]
story += fig("structural/fig3_structural.png",
             "Figure 3. (a) Finite-element results divided by hand calculations. (b) Settlement along a row of pavers "
             "with the footpad edge at mid-paver; the tongue-and-groove and topological lines coincide. (c) Bending "
             "stress in a paver over a void against thickness, with allowable stress (strength / 1.5) at three porosities.")

story += [P("5. Thermal check", h1),
          P(f"<b>Plume input.</b> No measured heat flux at a pad surface was found. The values used are from a "
            f"published design study (Mount et al. 2026, Table 2): maximum plume heat flux 12,555 to 21,523 kW/m² for "
            f"10 t to 100 t landers and a maximum surface temperature of 3,400 °C, with gas temperatures of 3,400, "
            f"2,100, 1,200 and 800 °C at 0.7, 1.0, 1.3 and 1.7 m from the plume axis (after Mishra et al. 2021). NASA "
            f"separately predicts gas near 2,966 °C at the surface within milliseconds for a large methane engine (Mueller "
            f"et al. 2021). Heating is modelled as convection, q = h (T_gas - T_surface), with h set from the 45 t "
            f"flux (19.9 MW/m²) and used at every radius, which over-states heating away from the axis. Exposure is "
            f"<b>assumed</b> to be 10 s (range tested 2 to 60 s). The surface radiates to space with emissivity 0.9."),
          P(f"<b>Method.</b> Transient conduction by finite volumes with an implicit stiff solver: 1D through the paver "
            f"and the regolith below, then 2D at a paver corner beside an open joint. The solvers reproduce exact "
            f"solutions (constant flux, convection, and a corner with two heated faces) to within 1 to 2 %. Thermal "
            f"stress uses the free-plate formula: a paver with joints all round can expand and bow, so only the "
            f"non-linear part of the temperature profile causes stress."),
          P(f"<b>Results (20 % porosity, 50 mm).</b> Heat penetrates only about "
            f"{zones[(1.7,'E_low')]['heated_depth_mm']:.0f} mm in 10 s. At the plume centre the surface reaches the "
            f"softening temperature in {core[1]['time_to_soften_model_ms']:.0f} to "
            f"{core[0]['time_to_soften_model_ms']:.0f} ms and about {core[1]['softened_depth_after_10s_mm']:.1f} mm "
            f"softens in 10 s (the model does not remove melted material). At 1.3 m it only just softens after "
            f"{zones[(1.3,'E_low')]['time_to_soften_s']:.1f} s. At 1.7 m it peaks at "
            f"{zones[(1.7,'E_low')]['peak_surface_C']:.0f} °C and stays solid. There the hot skin is in compression "
            f"and the layer beneath, and the surface on cooling, are in tension. Safety factors: tension "
            f"{zones[(1.7,'E_low')]['sf_tension']:.1f} and compression {zones[(1.7,'E_low')]['sf_compression']:.1f} with "
            f"low stiffness; {zones[(1.7,'E_high')]['sf_tension']:.2f} and "
            f"{zones[(1.7,'E_high')]['sf_compression']:.2f} with high stiffness. Because stress scales with stiffness, "
            f"the check passes only if the zero-porosity modulus is below about {R['thermal_E0_limit_GPa']:.0f} GPa, or "
            f"the expansion coefficient is below about 1.3 x 10^-6 /K at high stiffness. A longer pulse is worse "
            f"(tension factor {dur[0]['sf_tension_low_E']:.1f} at 2 s, {dur[2]['sf_tension_low_E']:.1f} at 60 s, low "
            f"stiffness). At a corner beside an open joint the material 3 mm in from both faces reaches "
            f"{R['corner_2d']['T_open_joint_C']} °C against {R['corner_2d']['T_closed_joint_C']} °C with a closed joint, "
            f"so joints should be tight or filled.")]
story += fig("thermal/fig4_thermal.png",
             "Figure 4. (a) Surface temperature at four distances from the plume axis. (b) Temperature through the "
             "depth after 10 s. (c) Thermal stress through a 50 mm paver for both stiffness cases. (d) 2D temperature "
             "at a paver corner with a fully exposed joint face. 20 % porosity unless stated.")

story += [P("6. Porosity study", h1),
          P("The structural and thermal checks were rerun across porosity. Structural sizing uses the finite-element bending "
            "coefficients, which were confirmed to be nearly independent of thickness and stiffness, with the "
            "lower-bound strength and a safety factor of 1.5 on slab bending and on tongue-root bending.")]
rows = [["Family", "Min. thickness (mm), 50 t case, at porosity", "", "", "", "A 25 mm paver fails above", ""],
        ["", "5 %", "10 %", "20 %", "30 %", "50 t, one leg", "Apollo LM class"]]
names = {"square_tg": "Square tongue-and-groove", "hex_tg": "Hexagonal tongue-and-groove",
         "topological": "Topological block", "dovetail": "Plan dovetail (no vertical interlock)"}
for fam in ("square_tg", "hex_tg", "topological", "dovetail"):
    rows.append([names[fam]] + [f"{mt[fam][k]:.0f}" for k in ("5%", "10%", "20%", "30%")] +
                [cp(fam, "HEAVY", "fails_above_pct_t25mm_lower") + " %", cp(fam, "LM", "fails_above_pct_t25mm_lower") + " %"])
story += [table(rows, [58 * mm, 14 * mm, 14 * mm, 14 * mm, 14 * mm, 28 * mm, 30 * mm]),
          P("Table 1. Structural result with lower-bound strength and safety factor 1.5. 'Over 40 %' means no failure "
            "inside the range of the data. At 50 mm and 76 mm no family fails below 40 %.", cap)]
story += fig("study/fig5_porosity_study.png",
             "Figure 5. Main result. (a) Minimum thickness against porosity. (b) Structural safety factor of a 50 mm "
             "paver. (c) Thermal safety factors at 1.7 m from the plume axis: the band is the gap between the low and "
             "high stiffness cases. The shaded strip is beyond the fitted data.")
story += [P(f"Thermal margins rise only slightly with porosity (tension factor {tp[0.0]['sf_tension_low_E']:.1f} at 0 % "
            f"to {tp[40.0]['sf_tension_low_E']:.1f} at 40 %, low stiffness), because stiffness falls a little faster "
            f"than strength. The thermal verdict is therefore set by which stiffness case is true, not by porosity. "
            f"<b>Answer to the question:</b> for touchdown loads, porosity up to roughly 20 to 30 % is tolerable in a "
            f"single 25 mm layer and up to at least 40 % at 50 mm, with tongue-and-groove allowing about 10 percentage "
            f"points more porosity than pavers that do not share load. For the plume, no porosity saves the surface "
            f"near the axis, and away from it the limit cannot be set until stiffness and expansion are measured.")]

story += [P("7. Limits", h1),
          P("(1) Model only: no specimen, no test. (2) Simulant data from several processes and laboratories, with a "
            "scatter factor of about 1.5; some values were taken from secondary sources and need checking against the "
            "originals. (3) Flexural strength rests on one study; no tensile strength, fracture toughness, measured "
            "Poisson's ratio, high-temperature specific heat or sintered-surface emissivity was found. (4) Linear "
            "elastic and static: no impact dynamics beyond a 1.3 factor, no fatigue, no thermal cycling, no creep or "
            "stress relaxation in the hot skin, no melting or erosion. (5) The ground model is a spring bed from small "
            "plate data; the predicted settlements are large and the linear model exaggerates rocking of unloaded "
            "pavers at the footpad edge, where lunar self-weight is only about 0.2 kPa. Two contact cases for 75 mm "
            "topological blocks did not converge and are flagged in the tables. (6) Joints are assumed to be in "
            "contact; real clearance delays load sharing. Tongue forces are peak finite-element values and depend on "
            "joint stiffness. (7) The plume input comes from one design study; exposure time is assumed; plume shear "
            "and dust erosion are not modelled. (8) The hexagon is analysed as an equal-area square."),
          P("8. What should be measured next", h1),
          P("True Young's modulus (strain-gauged or ultrasonic) and thermal expansion of sintered or laser-melted "
            "regolith as functions of porosity; flexural or tensile strength against porosity for laser-melted "
            "material with its real pore shapes; thermal-shock tests on small tiles. These are the inputs that decide "
            "the thermal result, and they depend directly on how pores form during laser processing.")]

story += [P("References", h1)]
refs = [
    "Carrier W.D., Olhoeft G.R., Mendell W. (1991). Physical properties of the lunar surface. In Lunar Sourcebook, Cambridge University Press, ch. 9.",
    "Fateri M. et al. (2019). Thermal properties of processed lunar regolith simulant. Int. J. Appl. Ceram. Technol. 16(6), 2419-2428.",
    "Gines-Palomares J.-C. et al. (2023). Laser melting manufacturing of large elements of lunar regolith simulant for paving on the Moon. Sci. Rep. 13, 15593.",
    "Gines-Palomares J.-C. et al. (2023). Material aspects of sintering of EAC-1A lunar regolith simulant. Sci. Rep. 13, 23053.",
    "Goulas A. et al. (2019). Mechanical behaviour of additively manufactured lunar regolith simulant components. Proc. IMechE Part L 233(8), 1629-1644.",
    "Gualtieri T., Bandyopadhyay A. (2015). Compressive deformation of porous lunar regolith. Mater. Lett. 143, 276-278 (values via Indyk 2015).",
    "Hayne P.O. et al. (2017). Global regolith thermophysical properties of the Moon from the Diviner Lunar Radiometer Experiment. JGR Planets 122, 2371-2400.",
    "Iantaffi C., Leung C.L.A. et al. (2025). Laser additive manufacturing of lunar regolith simulant: new insights from in situ synchrotron X-ray imaging. Addit. Manuf. 101, 104711 (context for the origin of porosity; no data taken).",
    "Indyk S.J. (2015). Structural members produced from unrefined lunar regolith, a structural assessment. MS thesis, Rutgers University.",
    "Liu Y. et al. (2024). Boosting the mechanical and thermal properties of CUG-1A lunar regolith simulant by spark plasma sintering. Crystals 14(12), 1022.",
    "Metzger P.T., Autry G.W. (2022). The cost of lunar landing pads with a trade study of construction methods. arXiv:2205.00378.",
    "Mishra S.K. et al. (2021). Effect of lunar landing on its surface, surrounding environment and hardware: a numerical perspective. Planet. Space Sci. 211, 105398 (via Mount et al.).",
    "Mount E., Hollister M., McNichol C., Dyke S.J., Ramirez J.A., Sharma A., Bobet A. (2026). Lunar landing and launching pad design considerations using ISRU materials. Acta Astronautica; NASA NTRS 20250011152.",
    "Mueller R.P. et al. (2021). Large vehicle lunar landing surface interaction and in-situ resource based risk mitigation. AIAA ASCEND; NASA NTRS 20210022503.",
    "Rogers W.F. (1972). Apollo experience report: lunar module landing gear subsystem. NASA TN D-6850.",
    "Timoshenko S., Woinowsky-Krieger S. (1959). Theory of Plates and Shells, 2nd ed., McGraw-Hill. Carslaw H.S., Jaeger J.C. (1959). Conduction of Heat in Solids, 2nd ed., Oxford.",
    "Full list with check levels, and sources for single data points (Caprio 2020, Gupta 2024, Wang 2023, Azami 2024): data/REFERENCES.md.",
]
for r in refs:
    story.append(P(r, small))


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(18 * mm, 9 * mm, "Interlocking sintered-regolith landing-pad pavers. Model results, not tests.")
    canvas.drawRightString(A4[0] - 18 * mm, 9 * mm, f"Page {doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=15 * mm,
                        bottomMargin=15 * mm, title="Interlocking sintered-regolith pavers for a lunar landing pad",
                        author="Sarah Irfan")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT, "pages:", doc.page)
