"""Refresh the offline viewer after make_geometry.py and run_checks.py."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
from pavers import geometry, material, structural, thermal
import run_checks as study

OUTPUTS = ROOT / "outputs"
FAMILIES = ("square_tg", "hex_tg", "topological", "dovetail")
THICKNESSES = (0.025, 0.05)
LOADS = ((structural.HEAVY, "50t"), (structural.LM, "LM"))


def table(relative_path, column):
    """Read a CSV indexed by family and the numeric comparison variable."""
    result = {}
    with (OUTPUTS / relative_path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["family"], float(row[column])
            if key in result:
                raise ValueError(f"Duplicate {key} in {relative_path}")
            result[key] = row
    return result


def compare(value, row, field, decimals):
    if round(value, decimals) != float(row[field]):
        raise ValueError(f"{row['family']} {field}: expected {row[field]}, got {value}")


def models():
    masses = table("geometry/mass_table.csv", "thickness_mm")
    assembly = []
    for name in FAMILIES:
        size = geometry.equal_area_size(name, study.SIDE**2)
        dimension = "across_flats" if name == "hex_tg" else "side"
        shapes = []
        for thickness in THICKNESSES:
            block = geometry.make(name, thickness=thickness, **{dimension: size})
            layers = []
            for height, side in block.levels():
                outline = block.section(height, side) - block.centroid()
                layers.append(dict(z=round(height * 1000, 5),
                                   xy=(outline * 1000).round(5).tolist()))
            reference = masses[name, thickness * 1000]
            compare(block.mass(material.bulk_density(0.2)), reference, "mass_kg", 2)
            shapes.append(dict(layers=layers, kg0=block.mass(material.TRUE_DENSITY)))
        assembly.append(dict(id=name, size=size * 1000, shape=shapes))
    return assembly


def sizing():
    results = json.loads((OUTPUTS / "results.json").read_text(encoding="utf-8"))
    coeff = results["void_coefficients"]
    sizes = table("study/porosity_study_structural.csv", "porosity_pct")
    grid = []
    for step in range(1, 17):
        percent = step * 2.5
        p = percent / 100
        loads = []
        for load, column in LOADS:
            values = []
            for name in FAMILIES:
                minimum, slab, key = study.structural_min_thickness(p, name, load, coeff)
                row = sizes[name, percent]
                field = f"min_thickness_mm_{column}_lower_strength"
                compare(minimum * 1000, row, field, 1)
                factors = [study.structural_sf(p, t, name, load, coeff) for t in THICKNESSES]
                if column == "50t":
                    compare(factors[1], row, "structural_sf_at_50mm_50t", 2)
                values.append(dict(min=round(1000 * minimum, 5),
                                   sf=[round(v, 5) for v in factors],
                                   mode="Tongue root" if key > slab else "Slab bending"))
            loads.append(values)
        grid.append(loads)
    return grid


def add_temperature_profiles(data):
    # End at the heating cut-off. No cooling restart enters this view.
    for porosity in (0.014, 0.20):
        zones = []
        for radius, gas in thermal.ZONES_C.items():
            plume = thermal.zone(radius)
            result = thermal.solve_1d(material.Material(porosity), 0.05, plume, 10., n_out=181)
            if result.t[-1] != 10:
                raise ValueError("Missing 10 s sample")
            above = np.flatnonzero(result.surface >= material.T_SINTER)
            if radius == 1.3 and bool(above.size) != (porosity == 0.2):
                raise ValueError("The comparison at 1.3 m has changed. Review the captions.")
            print(f"{porosity:.1%} at {radius:.1f} m: {result.surface[-1] - 273.15:.2f} C")
            times = result.t.round(8).tolist()
            depths = [0] + (1000 * result.z[:result.n_paver]).round(6).tolist()
            if "depth" not in data:
                data.update(time=times, depth=depths)
            if data["time"] != times or data["depth"] != depths:
                raise ValueError("The profiles must share the same time and depth samples")
            series = np.column_stack((result.surface, result.T[:, :result.n_paver])) - 273.15
            zones.append(dict(r=radius, gas=gas, rows=np.rint(series * 10).astype(int).tolist(),
                              first=int(above[0]) if above.size else None))
        data["heat"].append(zones)


def deformation():
    """Keep gravity present, solve each pressure step, subtract only a rigid plane."""
    m = material.Material(.20)
    target = structural.VOID_PAVER
    frames = []
    for joint, rotated in (("two-way",False), ("one-way",False), ("one-way",True)):
        path = []
        for pressure in np.linspace(0, 1, 11):
            patch, r, _ = structural.void_case(
                study.SIDE, .05, m.E_high, m.nu, structural.K_COMPACTED,
                structural.HEAVY.pressure, joint, rho=m.rho, load_fraction=pressure, reverse_pattern=rotated)
            if not r.converged:
                raise ArithmeticError(f"Contact not resolved at {pressure}, {joint}")
            mask = patch.pav == target
            xy = patch.xy[mask]
            base = np.column_stack([np.ones(len(xy)), xy-xy.mean(axis=0)])
            w = r.w[mask]
            plane = base @ np.linalg.lstsq(base, w, rcond=None)[0]
            bend = (w-plane)*1e6
            sigma = r.sigma_element[target].ravel()/1e6
            np.testing.assert_allclose(sigma.max(), r.sigma_by_paver[target]/1e6)
            path.append(dict(w=bend.round(5).tolist(), stress=sigma.round(6).tolist(),
                             mean=round(w.mean()*1000, 5),
                             transfer=round((1-r.reaction_by_paver[target]/r.load_by_paver[target])*100,4),
                             q=round(pressure*structural.HEAVY.pressure/1e3,4)))
        frames.append(path)
    with (OUTPUTS/"structural/edge_forces.csv").open(encoding="utf8",newline="") as stream:
        rows=[r for r in csv.DictReader(stream) if float(r["thickness_mm"])==50 and
              r["clearance"]=="False" and float(r["spring_factor"])==1 and r["joint"]!="none"]
    for case, (name, reversed_) in zip(frames, (("two-way",False),("one-way",False),("one-way",True))):
        r, = [r for r in rows if r["joint"]==name and r["reverse"]==str(reversed_)]
        np.testing.assert_allclose(max(case[-1]["stress"]),float(r["stress_MPa"]),atol=1e-6)
        np.testing.assert_allclose(case[-1]["transfer"],float(r["transfer_pct"]),atol=.0001)
    return dict(n=structural.PRODUCTION_N, cases=frames)


def main():
    viewer = ROOT / "docs" / "index.html"
    tag = '<script id="data" type="application/json">'
    before, payload = viewer.read_text(encoding="utf-8-sig").split(tag)
    _, after = payload.split("</script>", 1)
    data = dict(family=models(), grid=sizing(), heat=[], fe=deformation())
    add_temperature_profiles(data)
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False)
    viewer.write_text(before + tag + encoded + "</script>" + after, encoding="utf8", newline="\n")
    print("Matched 128 thicknesses, 64 heavy-case factors and 8 masses. Solved 33 FE states.")


if __name__ == "__main__":
    main()

