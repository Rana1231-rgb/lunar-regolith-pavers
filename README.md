# Lunar regolith landing-pad pavers

Python plate-on-elastic-foundation model for sizing interlocking sintered-regolith pavers for a lunar landing pad. It checks a paver under a lander footpad, over a void in the ground and in the engine plume, and finds how thick it needs to be and how porous the material can get before it fails.

These are calculations only. No pavers have been made or tested, and the material data are published values for regolith simulants (see `data/references.txt`).

![Porosity study](outputs/study/fig5_porosity_study.png)

The full write-up is in `Technical_Note_Regolith_Pavers.pdf`.

## Running it

Needs Python 3.

```
pip install -r requirements.txt
python make_geometry.py   # material fits, paver geometry, drawings, STL files
python run_checks.py      # structural and thermal checks, porosity study (about 1.5 min)
python -m pytest tests    # run from the repo root
```

Figures and tables are saved in `outputs/`.

The tests compare the finite element plate model with Navier (simply supported plate), Hertz (point load on springs) and beam-over-void solutions, and the heat solver with Carslaw and Jaeger solutions.

Main limits: Winkler springs for the ground, linear elastic material, simulant data from several processes with large scatter, and plume inputs taken from published analyses.

Sarah Irfan, MEng Engineering and Architectural Design, UCL (Sep 2026 – Nov 2026)
