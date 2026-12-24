"""Regression tests tied to the numerical claims and the shipped data."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

import run_checks
from edge_forces import resolve
from gap_depth import recessed
from pavers import material as mat, structural as st, thermal as th

ROOT=Path(__file__).resolve().parents[1]


def rows(path):
    with (ROOT/"outputs"/path).open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))


def test_all_data_keys_have_references():
    refs=(ROOT/"data/references.txt").read_text(encoding="utf-8-sig")
    with (ROOT/"data/property_data.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            assert "["+row["source_key"]+"]" in refs


@pytest.mark.parametrize("p,y", [([1,1],[1,2]),([0,1],[0,2]),([0,.1],[1,np.inf])])
def test_invalid_regression_inputs(p,y):
    with pytest.raises(ValueError):
        mat.fit_exponential(p,y)


def test_omit_high_porosity_group():
    f=mat.fit_exponential([.045,.014,.003],[35.3,48.1,81.4])
    assert f(.2)==pytest.approx(2.14971455)
    assert mat.Material(.2).fr/1e6==pytest.approx(15.06316)


@pytest.mark.parametrize("joint,expected",[("two-way",18.5266),("one-way",24.821),("none",22.45)])
def test_regenerate_envelope_from_plate_solutions(joint,expected):
    m=mat.Material(.2)
    q=st.HEAVY.pressure
    values=[]
    for E in (m.E_low,m.E_high):
        for t in (.015,.025,.04,.06,.09,.13):
            _,r,_=st.void_case(.25,t,E,m.nu,st.K_COMPACTED,q,joint,m.rho)
            assert r.converged
            values.append([r.sigma_by_paver[7]*t**2/(q*.25**2),r.joint_force_max/(q*.25)])
    a,b=np.max(values,axis=0)
    ref=[r for r in rows("structural/coefficient_grid.csv") if r["joint"]==joint]
    assert len(ref)==12
    for k,v in (("c_slab",a),("c_v",b)):
        assert v==pytest.approx(max(float(r[k]) for r in ref),rel=5e-5)
    family=next(k for k,v in st.JOINT_MODE.items() if v==joint)
    size=1000*run_checks.structural_min_thickness(.2,family,st.HEAVY,
                    {joint:dict(c_slab=a,c_v=b)})[0]
    assert size==pytest.approx(expected,abs=.06)


@pytest.mark.parametrize("joint,reverse,peak,share",[("two-way",False,1.259,72.527),
    ("one-way",False,2.467,72.088),("one-way",True,1.794,71.560)])
def test_edge_balance_and_fields(joint,reverse,peak,share):
    r=resolve(.05,joint,reverse=reverse)
    assert abs(r["imbalance_N"])<.1
    assert r["transfer_pct"]==pytest.approx(share,abs=.002)
    assert r["stress_MPa"]==pytest.approx(peak,abs=.001)
    if joint=="one-way":
        assert r["west_kN" if reverse else "south_kN"]==pytest.approx(0,abs=1e-6)


def test_recontact_limits():
    a=recessed('none',0)
    assert a["stress_MPa"] < .001
    assert a["gap_recontact_pct"]==pytest.approx(100)
    b=recessed('one-way',.35)
    assert b["gap_recontact_pct"]==0
    assert b["stress_MPa"]==pytest.approx(9.899,abs=.002)


def test_viewer_and_paper_share_the_same_scale():
    src=(ROOT/'docs/index.html').read_text(encoding='utf8')
    fe=json.loads(src.split('<script id="data" type="application/json">')[1].split('</script>')[0])['fe']
    assert fe['n']==st.PRODUCTION_N
    for frames,peak in zip(fe["cases"],(1.259,2.467,1.794),strict=True):
        assert len(frames)==11
        assert max(frames[-1]["stress"])==pytest.approx(peak,abs=.001)
        assert np.mean(frames[-1]["w"])==pytest.approx(0.,abs=.00001)
        for frame in frames:
            assert len(frame["w"])==(fe['n']+1)**2
            assert len(frame["stress"])==fe["n"]**2


def test_boundary_choice_changes_onset():
    m=mat.Material(.2)
    for t,expected in [(5.,(False,False)),(10.,(True,False)),(60.,(True,True))]:
        pl=th.zone(1.3,t)
        x=th.solve_1d(m,.05,pl,t)
        check=th.check(m,.05,pl,res=x)
        assert (check.reaches_sinter,check.reaches_softening)==expected

