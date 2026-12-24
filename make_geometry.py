"""Run stages 1 and 2: material fits, paver drawings, STL files, mass tables.

    python make_geometry.py

Writes to outputs/material and outputs/geometry. Model results only.
"""
import csv
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pavers import G_EARTH, G_MOON, drawings, geometry as g, material as m

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_M = os.path.join(HERE, "outputs", "material")
OUT_G = os.path.join(HERE, "outputs", "geometry")
os.makedirs(OUT_M, exist_ok=True)
os.makedirs(OUT_G, exist_ok=True)

MARK = {"FT": "o", "FT-m": "s", "SEC": "^", "ABS": "D"}
LABEL = {"FT": "read in full text", "FT-m": "full text, to re-check", "SEC": "quoted by a second source"}
INK, ACCENT = "#1f2933", "#164BB9"


def material_figure():
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    p = np.linspace(0, 0.5, 200)
    panels = [
        ("compressive", m.compressive_fit(), 1e6, "Compressive strength (MPa)"),
        ("flexural", m.flexural_fit(), 1e6, "Flexural strength (MPa)"),
        ("modulus", m.modulus_fit(), 1e9, "Young's modulus (GPa)"),
    ]
    for ax, (prop, fit, scale, ylabel) in zip(axes, panels):
        x = [100*r["p"] for r in m.load(prop, True)]
        for lo,hi in ((0,min(x)),(max(x),50)):
            ax.axvspan(lo,hi,color="#E7ECF2",zorder=-2,lw=0)
        seen = set()
        for r in m.load(prop):
            fitted = r["in_fit"] == "1"
            lab = LABEL[r["status"]] if (r["status"] not in seen and fitted) else None
            seen.add(r["status"]) if fitted else None
            ax.scatter(100 * r["p"], r["y"], marker=MARK[r["status"]], s=38,
                       fc=INK if fitted else "none", ec=INK, lw=1.0, label=lab, zorder=3)
        ax.plot(100 * p, fit(p) / scale, color=ACCENT, lw=1.8,
                label=f"fit: {fit.y0/scale:.3g} exp(-{fit.b:.2f} p), n={fit.n}")
        ax.fill_between(100 * p, fit(p, 1) / scale, fit(p, -1) / scale, color=ACCENT, alpha=0.15, lw=0,
                        label="fit x/÷ exp(s)")
        if prop == "modulus":
            ax.plot(100 * p, m.E_DENSE_BASALT * np.exp(-fit.b * p) / scale, color=INK, ls="--", lw=1.2,
                    label="dense basalt proxy, same decay")
        ax.set_yscale("log")
        ax.set_xlabel("Porosity (%)")
        ax.set_ylabel(ylabel)
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(fontsize=6.5, frameon=False, loc="upper right" if prop == "flexural" else "lower left")
    axes[0].set_title("Hollow markers: plotted, not fitted", fontsize=8)
    axes[2].set_title("Crosshead stiffness may include machine compliance", fontsize=8)
    fig.suptitle("Grey areas extend beyond the porosity range used in each regression",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(OUT_M, "fig1_material_fits.png"), dpi=200)
    plt.close(fig)


def diagnostics():
    fits, omissions = [], []
    for name in ("compressive", "flexural", "modulus", "conductivity"):
        rows = m.load(name, fit_only=True)
        x = np.array([r["p"] for r in rows])
        y = np.array([r["y"] for r in rows])
        fit = m.fit_exponential(x, y)
        fits.append(dict(property=name, unit=rows[0]["unit"], n=len(x),
                         source_keys=len({r["source_key"] for r in rows}),
                         min_pct=round(100*min(x),3), max_pct=round(100*max(x),3),
                         y0=fit.y0, b=fit.b, log_sd=fit.s if fit.n > 2 else None,
                         log_r2=fit.r2 if fit.n > 2 else None))
        if name == "flexural":
            for i, p in enumerate(x):
                f = m.fit_exponential(np.delete(x,i),np.delete(y,i))
                omissions.append(dict(omitted_pct=round(100*p,3), observed_MPa=y[i],
                                      predicted_MPa=f(p), central_at_20pct_MPa=f(.2),
                                      lower_at_20pct_MPa=f(.2,1), b=f.b))
    _write_csv(os.path.join(OUT_M, "fits.csv"), fits)
    _write_csv(os.path.join(OUT_M, "flexural_omit_one.csv"), omissions)


def material_table():
    rows = []
    for p in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        c, lo = m.Material(p, "central"), m.Material(p, "lower")
        rows.append(dict(porosity_pct=round(100 * p), bulk_density_kg_m3=round(c.rho),
                         fc_central_MPa=round(c.fc / 1e6, 1), fc_lower_MPa=round(lo.fc / 1e6, 1),
                         fr_central_MPa=round(c.fr / 1e6, 1), fr_lower_MPa=round(lo.fr / 1e6, 1),
                         E_low_GPa=round(c.E_low / 1e9, 2), E_high_GPa=round(c.E_high / 1e9, 1),
                         k_W_mK=round(c.k, 2)))
    _write_csv(os.path.join(OUT_M, "material_table.csv"), rows)
    return rows


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# Carriers with a published cargo figure (see data/references.txt).
CARRIERS = {
    "Blue Ghost lander payload (240 kg)": 240.0,
    "Apollo LRV payload (490 kg)": 490.0,
    "Lunar Terrain Vehicle, uncrewed cargo (800 kg)": 800.0,
}


def geometry_outputs(plan_area=0.0625, thicknesses=(0.025, 0.05, 0.075), porosity=0.20):
    rho = float(m.bulk_density(porosity))
    rows, carry = [], []
    pavers = []
    for fam in g.FAMILIES:
        size = g.equal_area_size(fam, plan_area)
        key = "across_flats" if fam == "hex_tg" else "side"
        for t in thicknesses:
            pv = g.make(fam, **{key: size, "thickness": t})
            mass = pv.mass(rho)
            rows.append(dict(
                family=fam, size_mm=round(1000 * size, 1), thickness_mm=round(1000 * t, 1),
                volume_litres=round(1000 * pv.volume(), 3), mass_kg=round(mass, 2),
                lunar_weight_N=round(mass * G_MOON, 1), earth_weight_N=round(mass * G_EARTH, 1),
                areal_mass_kg_m2=round(pv.areal_mass(rho), 1), pavers_per_m2=round(pv.pavers_per_m2(), 1),
                top_face_fraction=round(pv.top_area() / pv.pitch_area, 3),
                vertical_interlock=pv.vertical_interlock))
            if np.isclose(t, 0.05):
                pavers.append(pv)
                pv.write_stl(os.path.join(OUT_G, f"{fam}_50mm.stl"))
                drawings.paver_sheet(pv, os.path.join(OUT_G, f"sheet_{fam}.png"),
                                     subtitle=f"{1000*size:.0f} mm, 50 mm thick, 2 mm joints")
                for r in g.carry_table(pv, rho, CARRIERS):
                    carry.append(dict(family=fam, **{k: (round(v, 2) if isinstance(v, float) else v)
                                                     for k, v in r.items()}))
    drawings.family_overview(pavers, os.path.join(OUT_G, "fig2_families.png"))
    _write_csv(os.path.join(OUT_G, "mass_table.csv"), rows)
    _write_csv(os.path.join(OUT_G, "carry_table.csv"), carry)
    return rows, carry


if __name__ == "__main__":
    material_figure()
    diagnostics()
    for r in material_table():
        print(r)
    rows, carry = geometry_outputs()
    print()
    for r in rows:
        print(r)
    print()
    for r in carry:
        print(r)
