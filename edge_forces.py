"""Free body of the paver above the gap. Positive vertical edge forces act upwards."""
from itertools import product
from pathlib import Path
import numpy as np
from pavers import structural as st, material
from run_checks import write_csv


def resolve(t, joint, *, reverse=False, clearance=False, stiffness=1., n=8):
    m = material.Material(.2)
    K = 4./3 * m.E/(2*(1+m.nu))
    travel = .002/np.tan(np.deg2rad(20)) if clearance else 0.
    p, r, _ = st.void_case(.25, t, m.E, m.nu, st.K_COMPACTED, st.HEAVY.pressure,
                           joint, m.rho, n, ks_line=stiffness*K, joint_gap=travel,
                           reverse_pattern=reverse)
    g = st.VOID_PAVER
    if not r.converged:
        raise ArithmeticError("Incomplete solve")
    sums = dict(west=0., east=0., south=0., north=0.)
    edges = {-1:"west", 1:"east", -6:"south", 6:"north"}
    steps = [0.]
    for a,b,k,mode in p.joints:
        if g not in (p.pav[a], p.pav[b]):
            continue
        delta = r.w[a] - r.w[b]
        steps.append(abs(delta))
        closure = delta-mode*travel
        force = k*closure if mode==0 or mode*closure>0 else 0.
        sign = 1 if p.pav[a]==g else -1
        other = p.pav[b] if sign==1 else p.pav[a]
        sums[edges[other-g]] += sign*force/1000
    net = sum(sums.values())
    P,R = r.load_by_paver[g]/1000, r.reaction_by_paver[g]/1000
    if abs(P-R-net)>1.e-4:
        raise ArithmeticError("Gap paver not in equilibrium")
    mask = p.pav==g
    xy = p.xy[mask]
    base = np.column_stack([np.ones(len(xy)),xy-xy.mean(axis=0)])
    coeff = np.linalg.lstsq(base,r.w[mask],rcond=None)[0]
    residual = r.w[mask]-base@coeff
    j,i = np.unravel_index(r.sigma_element[g].argmax(),(n,n))
    return dict(thickness_mm=t*1000,joint=joint,reverse=reverse,clearance=clearance,
                spring_factor=stiffness,n=n,load_kN=P,soil_kN=R,
                **{key+"_kN":v for key,v in sums.items()},net_kN=net,
                transfer_pct=net/P*100,imbalance_N=1000*(P-R-net),
                stress_MPa=r.sigma_by_paver[g]/1e6,peak_x_mm=(i+.5)*p.h*1000,
                peak_y_mm=(j+.5)*p.h*1000,range_um=np.ptp(residual)*1e6,
                mean_mm=1000*(p.trib@r.w[mask])/p.L**2,
                max_edge_step_mm=1000*max(steps),tilt_mrad=1000*np.linalg.norm(coeff[1:]))


if __name__=="__main__":
    cases=[]
    for t in (.025,.05):
        cases += [resolve(t,"two-way"),resolve(t,"none")]
        for rev,gap,stiffness in product((False,True),(False,True),(1.,.01)):
            cases.append(resolve(t,"one-way",reverse=rev,clearance=gap,stiffness=stiffness))
    write_csv(Path(__file__).resolve().parent/"outputs/structural/edge_forces.csv",cases)

