"""Vector illustrations for the paper. Run after build_viewer.py."""
import csv
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon, Rectangle
import numpy as np

OUT = Path(__file__).resolve().parent / "figures"
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from pavers import material as m, thermal as th

OUT.mkdir(exist_ok=True)
data = json.loads((ROOT/'docs/index.html').read_text(encoding='utf8').split(
    '<script id="data" type="application/json">')[1].split('</script>')[0])
blue, ink, grey, orange, pale = "#234F77","#151515","#595F64","#A04D23","#E9EFF2"
mpl.rcParams.update({"font.size":9.7,"font.family":"STIXGeneral","mathtext.fontset":"stix","pdf.fonttype":42,
    "axes.edgecolor":"#303030","axes.labelcolor":ink,"text.color":ink,
    "ytick.color":ink,"xtick.color":ink,"axes.spines.top":False,
    "axes.spines.right":False,"axes.titleweight":"normal","axes.titlepad":9,
    "axes.titlesize":10.4,"axes.linewidth":.6,"lines.linewidth":1.3,
    "legend.frameon":False,"legend.fontsize":8.6,"xtick.major.size":2.4,"ytick.major.size":2.4})
cmap=LinearSegmentedColormap.from_list("stress",["#c1e5f6","#69b5e8","#2173ce","#164bb9","#102757"])


def read(path):
    with (ROOT/"outputs"/path).open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def save(name):
    plt.savefig(OUT/(name+".pdf"),bbox_inches="tight",pad_inches=.045,
                metadata={"CreationDate":None,"Creator":"Lunar regolith pavers"})
    plt.close()


def contact_fields():
    """Compare the four contact cases on the same scale and plan axes."""
    from pavers import structural as st

    mat = m.Material(.20)
    n = st.PRODUCTION_N
    rows = read("structural/edge_forces.csv")
    fig, axes = plt.subplots(1, 4, figsize=(7.35, 2.93))
    fig.subplots_adjust(left=.015, right=.985, top=.87, bottom=.30, wspace=.125)
    labels = ["(a) Bilateral", "(b) E–W", "(c) N–S", "(d) Free slip"]
    laws = [("two-way", False), ("one-way", False), ("one-way", True), ("none", False)]
    for ax, name, (law, reverse) in zip(axes, labels, laws):
        row, = [r for r in rows if r["joint"] == law and r["reverse"] == str(reverse)
                and float(r["thickness_mm"]) == 50 and r["clearance"] == "False"
                and float(r["spring_factor"]) == 1.]
        _, result, _ = st.void_case(.25, .05, mat.E, mat.nu, st.K_COMPACTED,
                                    st.HEAVY.pressure, law, mat.rho, n,
                                    reverse_pattern=reverse)
        if not result.converged:
            raise ArithmeticError("Contact iteration did not converge")
        stress = result.sigma_element[st.VOID_PAVER].reshape(n, n)/1e6
        np.testing.assert_allclose(stress.max(), float(row["stress_MPa"]), atol=1e-6)
        field = ax.pcolormesh(np.linspace(0, 250, n+1), np.linspace(0, 250, n+1),
                              stress, cmap=cmap, vmin=0, vmax=2.5,
                              edgecolors="face", linewidth=.1)
        # Shade only the exterior end marks of the two ground strips.
        for x in (0, 225):
            for y in (-10, 254):
                ax.add_patch(Rectangle((x, y), 25, 6, fc=grey, ec="none"))
        for edge, x, y in [("west", -10, 125), ("east", 260, 125),
                           ("north", 125, 260), ("south", 125, -10)]:
            if float(row[edge + "_kN"]) > .001:
                ax.scatter(x, y, color=ink, s=17, zorder=4)
        ax.scatter(float(row["peak_x_mm"]), float(row["peak_y_mm"]),
                   s=29, ec="white", lw=1.35, fc="none")
        ax.set(xlim=(-19,269), ylim=(-19,269), aspect="equal")
        ax.set_axis_off()
        ax.set_title(name, pad=2)
        ax.text(.5, -.07, f"{stress.max():.2f} MPa", transform=ax.transAxes,
                ha="center", fontsize=10.2)
        ax.text(.5, -.185, f"{float(row['transfer_pct']):.1f}% transferred",
                transform=ax.transAxes, ha="center", fontsize=9.2)
    fig.colorbar(field, cax=fig.add_axes([.268,.095,.464,.025]), orientation="horizontal",
                 ticks=np.arange(0, 2.6, .5))
    save("contact_fields")



def surfaces():
    fig,axes=plt.subplots(1,2,figsize=(7.3,2.7),layout="constrained")
    for k,ax in enumerate(axes):
        v=data["fe"]["cases"][k][-1]
        n=data["fe"]["n"]
        u=np.linspace(-.5,.5,n+1)
        x,y=np.meshgrid(u,u)
        z=np.array(v["w"]).reshape(n+1,n+1)*.018
        s=np.array(v["stress"]).reshape(n,n)
        X=.81*x-.586*y
        Y=-(.586*x+.81*y)*.505-.863*z
        for i in range(n):
            for px,py,c in [(X[-1,i:i+2],Y[-1,i:i+2],"#526E99"),
                             (X[i:i+2,-1],Y[i:i+2,-1],"#294575")]:
                ax.fill(np.r_[px,px[::-1]],np.r_[py,py[::-1]-.065],c,lw=.25,ec=c)
        h=ax.pcolormesh(X,Y,s,cmap=cmap,vmin=0,vmax=2.5,edgecolors="face",linewidth=.2)
        ax.set(aspect='equal',xlim=(-.75,.75),ylim=(-.48,.54))
        ax.set_axis_off()
        ax.text(0,.69,["(a) Bilateral contact","(b) Unilateral contact, E–W"][k],ha='center',fontsize=11)
        ax.text(0,.59,f"{v['transfer']:.1f}% transferred     {s.max():.2f} MPa peak",ha='center',color=blue,fontsize=9)
    fig.colorbar(h,ax=axes,orientation='horizontal',shrink=.6,aspect=43,pad=.015,
                 label="Absolute principal bending stress (MPa)")
    save("surfaces")


def shapes():
    fig,axes=plt.subplots(1,4,figsize=(7.2,1.95),layout='constrained')
    for i,(f,ax) in enumerate(zip(data['family'],axes)):
        a=f["shape"][1]["layers"]
        ax.set(aspect='equal',xlim=(-170,170),ylim=(-170,170))
        ax.set_axis_off()
        for lay,c,fc,lw,ls in [(a[-1],blue,pale,1.3,"-"),(a[0] if len(a)==2 else a[2],ink,'none',.8,(0,(4,3)))]:
            ax.add_patch(Polygon(lay['xy'],fc=fc,ec=c,lw=lw,ls=ls))
            if i==3:
                break
        ax.set_title(["(a) Square key","(b) Hexagonal key","(c) Inclined faces","(d) Plan dovetail"][i],pad=6)
        ax.text(0,-189,f"{f['shape'][1]['kg0']*.8:.2f} kg",ha='center',color=grey)
    save("geometry")


def regress():
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.65),layout="constrained")
    rows=m.load('flexural',True)
    p=np.array([r["p"] for r in rows])
    y=np.array([r["y"] for r in rows])
    x=np.linspace(0,.40,220)
    fit=m.flexural_fit()
    for i,ax in enumerate(axes):
        ax.axvspan(29.3,40,color=pale)
        ax.set(xlim=(0,40),ylim=(0,105),xlabel="Porosity by volume (%)")
        ax.plot(x*100,fit(x)/1e6,color=blue,label="All four means")
        ax.set_title(["(a) Flexural strength (MPa)","(b) Leave-one-out fit (MPa)"][i],loc="left")
        if not i:
            ax.fill_between(x*100,fit(x,1)/1e6,fit(x,-1)/1e6,color=blue,alpha=.13,lw=0)
            ax.plot(x*100,fit(x,1)/1e6,color=blue,lw=1,ls="--",label="Lower curve")
            ax.errorbar(100*p,y,yerr=[float(r["sd"]) for r in rows],fmt="o",ms=4,color=ink,capsize=2,lw=.9)
            ax.text(31,64,"Beyond\ndata",color=grey)
        else:
            for j in range(4):
                f=m.fit_exponential(np.delete(p,j),np.delete(y,j))
                ax.plot(x*100,f(x),color=ink if j==1 else grey,lw=1.45 if j==1 else .85,
                        ls='--' if j==1 else ':',label='Omit 29.3%' if j==1 else ('Other omissions' if j==0 else None))
            ax.scatter([20,20],[fit(.2)/1e6,2.1497],color=[blue,ink],s=17,zorder=3)
        ax.legend(loc="upper right")
    save("regression")


def plots():
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.5),layout="constrained")
    for key,col,style in [("two-way",blue,'o-'),("one-way",ink,'s-'),("none",grey,'^--')]:
        vals=[r for r in read("structural/mesh_sensitivity.csv") if r['joint']==key]
        n=[int(r['n']) for r in vals]
        for j,k in enumerate(("gap_slab_sf","c_v")):
            axes[j].plot(n,[float(r[k]) for r in vals],style,lw=1.5,ms=4,label={"two-way":"Bilateral","one-way":"Unilateral","none":"Free slip"}.get(key,key.capitalize()),color=col)
            axes[j].set_xticks(n)
            axes[j].set_xlabel("Elements per side")
    axes[0].set_title("(a) Strength / slab stress",loc='left')
    axes[0].axhline(1.5,color=grey,ls=":",lw=1.3)
    axes[0].text(6,1.29,"1.5",color=grey)
    axes[0].set_ylim(1.18,3.22)
    axes[1].set_title("(b) Peak joint force per length / (qL)",loc="left")
    axes[1].legend()
    save("mesh")
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.6),layout="constrained")
    for i,ax in enumerate(axes):
        ax.axvspan(29.3,40,color=pale)
        for fam,label,col,ls in [('square_tg','Bilateral',blue,'-'),('topological','Unilateral E–W',ink,'-.'),('dovetail','Free slip',grey,'--')]:
            r=[x for x in read('study/porosity_study_structural.csv') if x['family']==fam]
            ax.plot([float(x['porosity_pct']) for x in r],
                    [float(x['min_thickness_mm_'+['50t','LM'][i]+'_lower_strength']) for x in r],
                    color=col,ls=ls,label=label)
        ax.axhline(25,color=grey,ls=':',lw=1)
        ax.set_title(["(a) Thickness at 136.2 kPa (mm)","(b) Thickness at 82.7 kPa (mm)"][i],loc='left')
        ax.set(xlim=(0,40),ylim=(0,50),xlabel='Porosity by volume (%)')
        ax.legend()
    save("sizing")


def heat():
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.85),layout='constrained')
    for r,col,ls in zip((.7,1.,1.3,1.7),('#79351E',orange,blue,ink),('-', '--', '-.', ':')):
        plume=th.zone(r)
        sol=th.solve_1d(m.Material(.2),.05,plume,70.)
        axes[0].plot(sol.t,sol.surface-273.15,ls=ls,label=f"{r:.1f} m",color=col)
        j=np.flatnonzero(sol.t==10.)[0]
        axes[1].plot(np.r_[sol.surface[j],sol.T[j,:sol.n_paver]]-273.15,
                     np.r_[0,sol.z[:sol.n_paver]*1000],color=col,ls=ls)
    axes[0].set(xlim=(0,70),xlabel='Time (s)',ylim=(-100,2850))
    axes[0].axvline(10,ls=':',color=grey,lw=1)
    axes[0].text(12,2410,'Pulse ends',color=grey)
    axes[0].set_title("(a) Surface temperature (°C)",loc='left')
    axes[0].legend()
    axes[1].set(xlim=(-50,2770),ylim=(10,0),xlabel="Temperature (°C)")
    axes[1].set_title("(b) Depth at 10 s (mm)",loc='left')
    save('profiles')
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.6),layout="constrained")
    for mult,col,label in [(1,blue,'Plateau'),(1.2,ink,'Higher heat capacity')]:
        rr=[r for r in read('thermal/porosity_radius.csv') if float(r['radius_m'])==1.3 and float(r['cp_multiplier_at_1000K'])==mult]
        axes[0].plot([float(x['porosity_pct']) for x in rr],[float(x['peak_surface_C']) for x in rr],'o-',ms=3.5,color=col,label=label)
    for h,label in [(1094,'Shrinkage'),(1131,'Softening')]:
        axes[0].axhline(h,color=orange,ls=":",lw=1.3)
        axes[0].text(26 if h==1094 else 1,h+1.7,label,color='#a54718',fontsize=7)
    axes[0].axvspan(0,20,color=pale)
    axes[0].set(xlim=(0,40),ylim=(1072,1141),xlabel="Porosity by volume (%)")
    axes[0].set_title("(a) Peak surface at 1.3 m (°C)",loc="left")
    axes[0].legend(loc="lower right")
    rows=read('study/porosity_study_thermal.csv')
    for name,c,ls in [('low',blue,'-'),('high',ink,'--')]:
        axes[1].plot([float(x['porosity_pct']) for x in rows],[float(x['sf_compression_'+name+'_E']) for x in rows],
                     color=c,ls=ls,label=name.capitalize()+' stiffness')
    axes[1].axhline(1.5,color=grey,ls=':',lw=1.1)
    axes[1].text(1,1.59,'1.5',color=grey,fontsize=7)
    axes[1].set(xlim=(0,40),ylim=(0,2.1),xlabel='Porosity by volume (%)')
    axes[1].set_title("(b) Compression ratio at 1.7 m",loc='left')
    axes[1].legend(loc='center right')
    save("limits")


def edge_maps():
    fig,axes=plt.subplots(1,3,figsize=(7.2,2.65),layout="constrained")
    rows=[r for r in read("structural/edge_forces.csv") if float(r['thickness_mm'])==50
          and r['clearance']=='False' and float(r['spring_factor'])==1 and r['joint']!='none']
    for ax,row,name in zip(axes,rows,["(a) Bilateral","(b) Unilateral, E–W","(c) Unilateral, N–S"]):
        ax.set(xlim=(-1.02,1.02),ylim=(-1.02,1.02),aspect='equal')
        ax.set_axis_off()
        ax.add_patch(Rectangle((-.5,-.5),1,1,fc="#a9bdd3",ec="none"))
        ax.add_patch(Rectangle((-.4,-.5),.8,1,fc=pale,ec="none"))
        for direction,x,y in (("west",-1,0),("east",1,0),("north",0,1),("south",0,-1)):
            value=float(row[direction+"_kN"])
            if value>.001:
                ax.plot([.5*x-.45*y,.5*x+.45*y],[.5*y-.45*x,.5*y+.45*x],color=blue,lw=3)
                ax.annotate('',xy=(x*.51,y*.51),xytext=(x*.735,y*.735),
                            arrowprops=dict(arrowstyle='-|>',color=blue,lw=1.1,shrinkB=1,shrinkA=0))
            ax.text(x*.895,y*.835,f"{value:.2f}" if value>.001 else '0',ha='center',va='center',
                    color=blue if value>.001 else grey,fontsize=9.7)
        ax.text(0,0,f"Soil\n{float(row['soil_kN']):.2f}",ha='center',va='center',fontsize=9)
        ax.set_title(name,pad=1)
        ax.text(0,-1.09,f"{float(row['stress_MPa']):.2f} MPa peak",ha='center',fontsize=9,color=ink)
    save('reactions')


def controls():
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.6),layout='constrained')
    cases = [("two-way", False, "Bilateral", blue, "o-"),
             ("one-way", False, "Unilateral E–W", ink, "s-."),
             ("one-way", True, "Unilateral N–S", "#467E95", "D:"),
             ("none", False, "Free slip", grey, "^--")]
    depths = read("structural/recontact.csv")
    for key, reverse, label, colour, style in cases:
        rows = [r for r in depths if r["joint"] == key and r["reverse"] == str(reverse)
                and float(r["thickness_mm"]) == 25]
        for ax, field in zip(axes, ["stress_MPa", "mean_settlement_mm"]):
            ax.plot([float(r["depth_mm"]) for r in rows], [float(r[field]) for r in rows],
                    style, color=colour, label=label, ms=3.5)
            ax.set_xlabel('Depth of depression (mm)')
            ax.set_xticks([0,50,100,200,300,350])
    axes[0].set_title('(a) Maximum bending stress (MPa)',loc='left')
    axes[1].legend(loc="upper left", fontsize=8.2)
    axes[1].set_title('(b) Mean settlement (mm)',loc='left')
    save('recontact')
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.55),layout="constrained")
    a,b=axes
    for ax in axes:
        ax.axhspan(1094,1131,color=pale)
        ax.axhline(1094,color=orange,ls=':',lw=1)
        ax.axhline(1131,color=orange,ls=':',lw=1)
    rows=read('thermal/boundary_sensitivity.csv')
    d=[r for r in rows if r['series']=='duration']
    a.plot([float(r['duration_s']) for r in d],[float(r['peak_C']) for r in d],"o-",color=blue)
    a.set(xscale='log',ylim=(1045,1150),xlabel="Exposure (s, log scale)")
    a.set_xticks([2,5,10,60],labels=['2','5','10','60'])
    a.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    a.set_title("(a) Peak surface temperature (°C)",loc="left")
    for cp,c,marker in [(1,blue,'o'),(1.2,ink,'s')]:
        for eps,ls in [(.8,'--'),(.9,'-'),(1,':')]:
            d=[r for r in rows if r['series']=='material' and float(r['hot_cp_factor'])==cp and float(r['emissivity'])==eps]
            b.plot([float(r['k_W_mK']) for r in d],[float(r['peak_C']) for r in d],ls=ls,lw=1,
                   color=c,marker=marker,ms=3,label=('Plateau' if cp==1 else 'Higher heat capacity') if eps==.9 else None)
    b.set_title("(b) Material sensitivity at 10 s (°C)",loc="left")
    b.set_xticks([.88,1.1,1.32])
    b.set(xlabel="Conductivity (W m$^{-1}$ K$^{-1}$)",ylim=(1085,1140))
    b.legend(loc='lower left',ncol=2,fontsize=8.7)
    save('heat_controls')


def corner():
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.25),layout='constrained',sharey=True)
    palette=LinearSegmentedColormap.from_list("heat",["#172E50","#2669aa","#81acd1","#f1bf70","#e9622d","#86162a"])
    for ax,exposed in zip(axes,[0.,1.]):
        cur=th.solve_2d(m.Material(.20),th.zone(1.7),10.,side_factor=exposed,n_out=2)
        field=cur.T[-1].T-273.15
        x,z=cur.x*1000,cur.z*1000
        h=ax.pcolormesh(x,z,field,cmap=palette,shading="nearest",vmin=-25,vmax=800,rasterized=True)
        ax.set(xlim=(0,12),ylim=(7,0),aspect='equal',xlabel="From the joint (mm)")
        ax.set_title("(b) Exposed side" if exposed else "(a) Insulated side",loc='left')
        ax.scatter(3,3,s=24,fc=ink,ec='white',lw=1.3)
        ax.text(4,3.5,f"{cur.temperature(.003,.003)-273.15:.0f} °C",color=ink,
                bbox={"boxstyle":"round,pad=0.2","fc":"white","ec":"none"},fontsize=8)
    axes[0].set_ylabel("Depth (mm)")
    fig.colorbar(h,ax=axes,label="Temperature (°C)",pad=.02,shrink=.84)
    fig.savefig(OUT/"corner.pdf",dpi=300,bbox_inches='tight',pad_inches=.045,
                metadata={"CreationDate":None,"Creator":"Lunar regolith pavers"})
    plt.close()


if __name__ == "__main__":
    corner()
    edge_maps()
    contact_fields()
    controls()
    surfaces()
    shapes()
    regress()
    plots()
    heat()

