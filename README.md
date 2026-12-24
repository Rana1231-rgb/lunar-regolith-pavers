<a name="model"></a>

[![Lunar regolith pavers. Click to interact with two plates bending under the same changing pressure.](docs/bending.gif)](https://rana1231-rgb.github.io/lunar-regolith-pavers/#deformation)

**[Open the interactive model](https://rana1231-rgb.github.io/lunar-regolith-pavers/#deformation)** to rotate both plates and compare stress at the same point. No download needed.

# Lunar regolith pavers

**Sarah Irfan** · Lunar regolith landing-pad pavers · Sep 2026 – Nov 2026

Two pavers bridge the same 200 mm gap. Each transfers about 72% of its load to its neighbours. The plate supported along two opposite edges develops nearly twice the bending stress of the plate supported along all four.

[Read the paper (PDF)](Technical_Note_Regolith_Pavers.pdf) · [Still image](docs/comparison.png) · [LaTeX source](paper/Technical_Note_Regolith_Pavers.tex)

*The shapes magnify bending 4,500 times after removing settlement and tilt. Colour gives the larger absolute principal stress at each element centre. The animation moves through static pressure steps. It cannot predict landing dynamics.*

## Try the model

- **Interlocking joints** lets you turn and assemble four shapes, change porosity and compare two footpad pressures.
- **Deformation** compares two 50 mm pavers at 20% porosity. Drag either plate to rotate both. Hover over an element to compare it on both plates, or click or tap to pin it. The same element stays selected through replay and in the stress map. **Turn 90°** changes which edges carry load in the one-way model.
- **Plume heating** follows the first 10 mm below the surface. Compare 1.4% and 20% porosity at 1.3 m from the exhaust axis. The two curves finish on opposite sides of the mean sintering reference.

Try **D1**, near the middle of the south edge. At full pressure the one-way plate carries 2.467 MPa there. Turn the contact pattern and watch the high stresses move towards the west and east edges. Dragging the camera leaves the stresses unchanged.

The 8 × 8 mesh runs from A to H west to east and from 1 to 8 south to north. Coordinates are measured from the south-west corner. The local stress is the larger absolute principal bending stress at the element centre. Mean bend is the average of the four corner displacements after removing rigid settlement and tilt, positive downwards. The replay interpolates between 11 static solutions. With a plate in focus, press Enter to select D4, the arrow keys to move, Shift and arrows to rotate, Esc to clear or Home to restore the camera.

## Direction of load transfer

A 200 mm gap leaves two 25 mm strips of ground beneath a 250 mm paver. The local model applies 136.2 kPa across half of an 18-plate patch. Each paver also carries its own weight. The net transfer is the fraction of the gap paver’s load that its neighbours carry.

| Contact at the gap paver | Net transfer | Peak slab stress | Mean settlement |
|---|---:|---:|---:|
| Tongue and groove | 72.5% | 1.26 MPa | 86.5 mm |
| Topological block | 72.1% | 2.47 MPa | 87.9 mm |
| Inclined contact pattern rotated 90° | 71.6% | 1.79 MPa | 89.5 mm |
| Plan dovetail, no vertical transfer | 0.0% | 2.02 MPa | 314.7 mm |

The keyed plate draws support from four edges. The inclined block bears on two. Reversing the alternating pattern across the array shifts the supporting pair from east and west to north and south, reducing peak stress by 27% in the open-gap case. The inclined interfaces assume lateral restraint. Their unequal edge forces would also require an in-plane reaction on the central unit. The model only solves vertical equilibrium. The [individual edge forces](outputs/structural/edge_forces.csv) explain why the sum alone misses the difference.

These are numerical comparisons using published terrestrial simulant data. No specimens were built or tested for this project. **The large settlements make the idealised spring bed a major limitation.** The model cannot establish a buildable thickness, a safe landing radius or a service life.

## Sensitivity to support, material data and heating

1. **Ground contact changes the ranking.** With an open gap the free-slip stress lies between the two inclined orientations for both plate theories, both thicknesses and all three comparison meshes. In a [100 mm depression](outputs/structural/recontact.csv), the 25 mm free-slip plate reaches the floor. It develops 2.57 MPa, below the 7.19 and 9.90 MPa for the two inclined orientations. Repeating the comparison at 50 mm gives 0.64 MPa for free slip against 1.79 and 2.47 MPa. All 168 depth runs use the 8 by 8 mesh.
2. **Mesh refinement.** With the unsupported width held fixed, the 25 mm one-way strength-to-stress ratio falls from 1.52 to 1.47 as the plate mesh goes from 8 to 16 elements per side. A [shear-deformable plate](outputs/structural/plate_control.csv) also crosses the 1.5 target. Local key stresses depend on mesh size. The hexagon and square share an equal-area square plate model. Six-edge hexagonal contact remains unresolved.
3. **Four means control flexural strength.** Omitting the only mean above 4.5% porosity moves the 20% central estimate from 20.85 MPa to 2.15 MPa. This severe extrapolation shows where additional testing would help. See the [fit diagnostics](outputs/material/fits.csv) and [omission study](outputs/material/flexural_omit_one.csv).
4. **Exposure time.** At 1.3 m and 20% porosity, the model reaches 1,092°C after 5 s, 1,113°C after 10 s and 1,142°C after 60 s. The [laboratory references](https://doi.org/10.1038/s41598-023-50391-y) are 1,094 ± 4°C for sintering onset and 1,131 ± 15°C for softening of as-received EAC-1A in argon. Neither defines failure under a plume. The calculation omits melting, material loss and damage.

## Reproduce the results

For offline use, open `docs/index.html` from a local copy of the project.

Use Python 3.12 in an isolated environment. The direct dependencies in [requirements.txt](requirements.txt) match the tested Windows installation. Run from the project root. The numerical scripts regenerate the tables and figures in `outputs/`, and the viewer build updates its embedded data.

```sh
python -m pip install -r requirements.txt
python make_geometry.py
python run_checks.py
python structural_diagnostics.py
python edge_forces.py
python gap_depth.py
python plate_control.py
python thermal_diagnostics.py
python build_viewer.py
python paper/figures.py
python -m pytest -q
```

The tests cover plate and beam solutions, energy conservation, exact pulse cut-offs, signed reactions, gap closure, fitted values and the numbers shown in the viewer. The main solver stops if a reference or sizing case fails its equilibrium checks. Every [reference contact solve](outputs/structural/contact.csv) records convergence, iterations, force imbalance and residual. The [continuous crossings](outputs/study/critical_porosity.csv) refer to a model ratio of 1.5. An empty cell means no crossing through 40% porosity. A zero indicates the target is already missed at the lower endpoint.

The [input rows](data/property_data.csv) retain their source and inclusion flags. [References](data/references.txt) distinguish secondary and provisional values. The [STL and dimension sheets](outputs/geometry) describe geometry. They do not specify tolerances for fabrication. Each thermal case is independent of the mechanical solution.

To typeset the paper with Tectonic, use the included figure PDFs or regenerate them as above. On the first build Tectonic may fetch standard LaTeX packages.

```sh
cd paper
tectonic --outdir .. Technical_Note_Regolith_Pavers.tex
```

The optional `python paper/preview.py` command, run from the project root, records the README animation using Playwright, Chrome and Pillow. The interactive model itself requires only a browser.

[MIT licence](LICENSE) · Space Grotesk and JetBrains Mono retain their embedded font licences.

