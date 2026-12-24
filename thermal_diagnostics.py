"""Perturb thermal boundary conditions, integration settings and material assumptions."""
from itertools import product
from pathlib import Path

import numpy as np
from scipy.integrate import quad

from pavers import material as mat, thermal as th
from run_checks import write_csv

OUT = Path(__file__).resolve().parent / "outputs" / "thermal"


def sensitivity():
    rows = []
    def simulate(series, seconds=10., core=th.Q_COLD_45T, scale=1., heat=1., cond=1., eps=.9):
        m = mat.Material(.2)
        m.k *= cond
        m.emissivity = eps
        p = th.zone(1.3, seconds, core)
        # Adjust the local film coefficient alone, preserving the gas temperature.
        pl = th.Plume(p.name, p.T_gas, p.q_cold * scale, seconds)
        s = th.solve_1d(m, .05, pl, seconds, hot_factor=heat)
        c = th.check(m, .05, pl, res=s)
        rows.append(dict(series=series, duration_s=seconds, core_MW_m2=core/1e6,
                         local_h_factor=scale, h_W_m2K=pl.h, hot_cp_factor=heat,
                         k_W_mK=m.k, emissivity=eps, peak_C=c.T_surface_max-273.15,
                         onset_s=c.time_to_sinter if c.reaches_sinter else None,
                         softening_s=c.time_to_soften if c.reaches_softening else None))
    for duration in (2., 5., 10., 60.):
        simulate("duration", seconds=duration)
    for q in th.Q_COLD_RANGE:
        simulate("core flux", core=q)
    for f in (.5,.75,1.25,1.5):
        simulate("radial film", scale=f)
    for k,cp,eps in product((.8,1,1.2),(1.,1.2),(.8,.9,1.)):
        simulate("material", cond=k, heat=cp, eps=eps)
    write_csv(OUT/"boundary_sensitivity.csv",rows)


def refinement():
    m = mat.Material(.20)
    rows, peaks = [], []
    for name, opts in (("coarse",dict(first=2.e-5,growth=1.10)), ("base",{}),
                       ("fine",dict(first=5.e-6,growth=1.025)),
                       ("time_1",dict(rtol=1e-7,atol=1e-5,max_step=.2)),
                       ("time_2",dict(rtol=1e-8,atol=1e-6,max_step=.05))):
        for radius in (.7,1.3,1.7):
            pl = th.zone(radius)
            s = th.solve_1d(m, .05, pl, 70., n_out=600, **opts)
            c = th.check(m, .05, pl, res=s)
            rows.append(dict(case=name,radius_m=radius,n_cells=s.n_paver,
                             surface_peak_C=c.T_surface_max-273.15,
                             onset_s=c.time_to_sinter if c.reaches_sinter else None,
                             onset_depth_um=c.sinter_depth*1e6,
                             peak_compression_MPa=m.fc/c.sf_compression/1e6))
            if name == "base" and radius==1.7:
                n=s.n_paver
                for label,E in (("low",m.E_low),("high",m.E_high)):
                    stress=th.free_plate_stress(s.z[:n],s.dz[:n],s.T[:,:n]-s.T[0,:n],.05,E,m.alpha,m.nu)
                    for mode,k in (("compression",stress.argmin()),("tension",stress.argmax())):
                        i,j=np.unravel_index(k,stress.shape)
                        peaks.append(dict(stiffness=label,mode=mode,time_s=s.t[i],depth_mm=s.z[j]*1e3,
                                          temperature_C=s.T[i,j]-273.15,stress_MPa=stress[i,j]/1e6))
    write_csv(OUT/"refinement.csv",rows)
    write_csv(OUT/"stress_peaks.csv",peaks)


def energy_balance():
    m = mat.Material(.2)
    q,t = 5e5,10.
    v = th.solve_1d(m,.05,None,t,ground=False,radiate=False,q_const=q,hot_factor=1.2)
    energy = m.rho * sum(quad(lambda u: th._hot_cp(u,1.2),th.T_INITIAL,T,
                              points=[400,1000])[0]*dz for T,dz in zip(v.T[-1],v.dz))
    write_csv(OUT/"energy.csv",[dict(input_J_m2=q*t,stored_J_m2=energy,
                                     relative_error=abs(energy/(q*t)-1))])


if __name__ == "__main__":
    sensitivity()
    refinement()
    energy_balance()

