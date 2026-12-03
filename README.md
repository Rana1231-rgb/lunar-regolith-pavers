# Interlocking sintered-regolith landing-pad pavers

A Python design model that asks: **how should interlocking pavers of laser-sintered lunar regolith be shaped and sized so a landing pad survives a lander touchdown and the engine plume, and how porous can the material be before it fails?**

![Porosity study](outputs/study/fig5_porosity_study.png)

> **These are model results, not tests.** No paver has been made or measured. Material data are published values for regolith simulants. The model is checked against hand calculations and published values only.

## Read these first

| File | What it is |
|---|---|
| `Technical_Note_Regolith_Pavers.pdf` | 5-page technical note: method, figures, results, limits, references |
| `data/REFERENCES.md` | Every source, and how far each value was checked |

## Main results (all from `outputs/results.json`)

- **Structure.** On sound ground a 250 mm paver acts as a rigid block and hardly bends. The governing case is a paver over a void. For a 50 t lander on one leg (136 kPa), lower-bound strength and a safety factor of 1.5, the minimum thickness at 20 % porosity is 19 mm (square tongue-and-groove), 20 mm (hexagonal tongue-and-groove) and 25 mm (topological block, plan dovetail).
- **Porosity limit.** A single 25 mm laser-melted layer fails above about 20 % porosity without load sharing and about 30 % with tongue-and-groove. At 50 mm nothing fails up to 40 %, the limit of the data.
- **Interlock.** Tongue-and-groove supports a paver on four edges and cuts void-bridging stress by about 40 %. Any vertical interlock removes the 63 mm step that otherwise forms at the footpad edge. The topological block shares load but spans one way and needs a kerb.
- **Plume.** Within about 1.3 m of the plume axis the surface reaches its softening temperature whatever the porosity (in 10 to 29 ms at the centre). Further out it stays solid, and whether it cracks depends on stiffness and thermal expansion, which are poorly known: thermal safety factors are 1.6 to 3.0 with the published stiffness and 0.18 to 0.32 with dense-basalt stiffness.
- **What to measure next.** True Young's modulus and thermal expansion of sintered regolith against porosity.

## Method

1. **Material model** (`pavers/material.py`). Compressive strength, flexural strength and stiffness against porosity, fitted by least-squares regression to published simulant data in the Ryshkewitch–Duckworth form y = y0·exp(−b·p). The scatter of the data gives a lower-bound curve used for design.
2. **Geometry** (`pavers/geometry.py`, `pavers/drawings.py`). 4 parametric paver families (square and hexagonal tongue-and-groove, dovetail, topological interlocking block), with meshes, volumes, STL files and drawings.
3. **Structure** (`pavers/structural.py`). Hand formulas plus a thin-plate finite element model on a no-tension spring bed, for footpad loads, voids and load sharing between pavers.
4. **Heat** (`pavers/thermal.py`). 1D and 2D transient conduction under engine-plume heating with radiation, and the thermal stress that follows.
5. **Porosity study** (`run_stage3_5.py`). Minimum thickness and critical porosity for each paver family.

## How to run

Needs Python 3 and the packages in `requirements.txt`.

```
pip install -r requirements.txt
python -m pytest tests          # 65 tests, a few seconds
python run_stage1_2.py          # material fits, drawings, STL, mass tables
python run_stage3_5.py          # structural, thermal, porosity study (about 1.5 minutes)
python build_note.py            # rebuilds the PDF from outputs/results.json
```

## What is where

| Path | Contents |
|---|---|
| `data/property_data.csv` | Published property values with source and check level |
| `pavers/` | Material, geometry, drawings, structural and thermal models |
| `run_stage1_2.py`, `run_stage3_5.py` | Scripts that produce every figure and table |
| `tests/` | Checks against exact formulas and textbook solutions |
| `outputs/` | Figures (PNG), tables (CSV), STL files and `results.json` |

## How the model is checked

- Geometry: volumes against exact formulas; meshes watertight; STL volume matches.
- Plate model: simply supported plate (Navier series), point load on a plate on springs (Hertz), paver bridging a void (beam formula), half-loaded rigid paver with lift-off, two blocks sharing load. Finite element / hand ratios are 0.968 to 1.006.
- Heat solvers: constant-flux and convection solutions for a semi-infinite solid, energy conservation, and the product solution for a heated corner, to within 1 to 2 %.
- Sizing: one minimum-thickness number worked by hand in `tests/test_study.py`.

## Limits

Model only. Simulant data with large scatter. Flexural strength from one study. Stiffness known only between a low and a high bound. Linear elastic, static. Spring-bed ground. Plume input from one published design study, exposure time assumed. No melting, erosion, fatigue or thermal cycling. Hexagon analysed as an equal-area square. Sources marked FT-m or SEC in `data/REFERENCES.md` should be checked against the original before their numbers are quoted.

## Author

Sarah Irfan, MEng Engineering and Architectural Design, UCL.

## Licence

MIT (see `LICENSE`). The published data in `data/` remain the work of the cited authors.
