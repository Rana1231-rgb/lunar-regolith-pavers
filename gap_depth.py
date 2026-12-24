"""Illustrative compression-only recontact on a recessed strip of foundation."""
from pathlib import Path

import numpy as np
from pavers import G_MOON, material, structural as st
from run_checks import write_csv


def recessed(joint, depth, *, t=.025, n=8, reverse=False):
    """An additional tributary spring starts carrying load after w exceeds depth.

    Resolve its active set separately. Active springs have tangent k*A and an
    offset load k*A*depth. Remove that offset when reporting reaction and load.
    """
    if depth < 0:
        raise ValueError("Depth must be nonnegative")
    m = material.Material(.20)
    p = st.PaverPatch(6,3,.25,t,m.E,m.nu,st.K_COMPACTED,joint,n=n,
                      self_weight=m.rho*t*G_MOON, reverse_pattern=reverse)
    g = st.VOID_PAVER
    mask = p.pav==g
    base = p.strip_support(g)
    lost = 1-base
    active = np.zeros(p.nn,dtype=bool)
    force = p.strip_load(st.HEAVY.pressure,.75)
    for i in range(12):
        shifted = force.copy()
        shifted[::3] += p.kf*depth*lost*active
        r = p.solve(shifted,base+lost*active)
        if not r.converged:
            raise ArithmeticError("Plate contact did not converge")
        updated = (r.w>depth)&(lost>0)
        if np.array_equal(updated,active):
            break
        active=updated
    else:
        raise ArithmeticError("Recontact set did not stabilise")
    extra = p.kf*lost*np.maximum(r.w-depth,0.)
    soil = p.kf*base*np.maximum(r.w,0.)+extra
    applied = force[::3] + np.tile(p.trib,18)*p.self_weight
    balance = abs(soil.sum()-applied.sum())/applied.sum()
    if balance>2e-7:
        raise ArithmeticError("Recessed foundation out of balance")
    return dict(joint=joint,reverse=reverse,thickness_mm=t*1000,depth_mm=depth*1000,
                gap_recontact_pct=100*((lost*active)[mask]@p.trib)/(lost[mask]@p.trib),
                mean_settlement_mm=1000*p.trib@r.w[mask]/.25**2,
                transfer_pct=100*(1-soil[mask].sum()/applied[mask].sum()),
                stress_MPa=r.sigma_by_paver[g]/1e6,iterations=i+1,balance=balance)


if __name__=="__main__":
    # Resolve loss of floor contact for the connected and freely slipping plates.
    depths_mm = (0, 10, 25, 50, 75, 80, 85, 90, 95, 100,
                 150, 200, 250, 275, 280, 285, 300, 310, 315, 325, 350)
    rows=[recessed(j,d/1000,t=t,reverse=reverse)
          for t in (.025,.050)
          for j,reverse in (("two-way",False),("one-way",False),("one-way",True),("none",False))
          for d in depths_mm]
    write_csv(Path(__file__).resolve().parent/"outputs/structural/recontact.csv",rows)

