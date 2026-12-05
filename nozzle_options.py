"""Plug nozzle option screening for DET-198 (Resonance V2 operating point)."""
import numpy as np
from scipy.optimize import brentq
g=1.206; Pc=18.7e5; Pa=0.99e5; cstar=1843*0.95; mdot=0.874
re=42.5e-3; r_t_in=re-3.26e-3; At=np.pi*(re**2-r_t_in**2)
def eps(M): return (1/M)*((2/(g+1))*(1+(g-1)/2*M*M))**((g+1)/(2*(g-1)))
def nu(M): a=np.sqrt((g+1)/(g-1)); return a*np.arctan(np.sqrt((M*M-1)/a**2))-np.arctan(np.sqrt(M*M-1))
def p_ratio(M): return (1+(g-1)/2*M*M)**(-g/(g-1))
def CF_ideal(pe_pc,eps_e,pa_pc):
    t=2*g*g/(g-1)*(2/(g+1))**((g+1)/(g-1))*(1-pe_pc**((g-1)/g))
    return np.sqrt(t)+(pe_pc-pa_pc)*eps_e
print(f"At {At*1e6:.0f} mm2, Pc*At {Pc*At:.0f} N, mdot*c* {mdot*cstar:.0f} N")
# sonic exit (no plug credit)
pt=p_ratio(1.0); print("CF sonic throat, no plug:", round(CF_ideal(pt,1,Pa/Pc),3))
# optimum expansion to ambient
Mo=brentq(lambda M:p_ratio(M)-Pa/Pc,1.01,5); print("ideal eps for pe=pa", round(eps(Mo),2),"CF",round(CF_ideal(Pa/Pc,eps(Mo),Pa/Pc),3))
# Angelino plug, lip at re, full plug eps_e = pi re^2/At
eps_e=np.pi*re**2/At; Me=brentq(lambda M:eps(M)-eps_e,1.01,6); nue=nu(Me)
print("full-plug eps_e",round(eps_e,2),"Me",round(Me,2),"pe/pc",round(p_ratio(Me),4))
Ms=np.linspace(1.0001,Me,400); x=[];r=[]
for M in Ms:
    mu=np.arcsin(1/M); ang=nue-nu(M)+mu
    rr=re*np.sqrt(max(0.0,1-eps(M)*M*np.sin(ang)/eps_e)); r.append(rr); x.append((re-rr)/np.tan(ang))
x=np.array(x); r=np.array(r); Lfull=x[-1]
print(f"full Angelino plug length {Lfull*1e3:.1f} mm")
# Bartz-scaled flux along plug: q = q_t*(At/A_local)^0.9, A_local = pi(re^2-r^2)/sin? use local flow area eps(M)*At
q_t=18.75e6
def plug_metrics(frac):
    n=np.searchsorted(x,frac*Lfull); xs,rs,M=x[:n+1],r[:n+1],Ms[:n+1]
    ds=np.hypot(np.diff(xs),np.diff(rs)); rm=0.5*(rs[1:]+rs[:-1]); Am=0.5*(eps(M[1:])+eps(M[:-1]))
    dA=2*np.pi*rm*ds; q=q_t*(1/Am)**0.9; Q=(q*dA).sum()
    return xs[-1]*1e3, rs[-1]*1e3, dA.sum()*1e6, Q/1e3
for f in (0.1,0.2,0.3,1.0):
    L,rb,A,Q=plug_metrics(f); print(f"Angelino {int(f*100)}%: L {L:.1f} mm, base r {rb:.1f} mm, area {A:.0f} mm2, Q {Q:.1f} kW, water at 13K {Q*1e3/(4180*13):.2f} kg/s")
# 30 deg cone from throat (current CAD form), sweep length
for L in (10,15,20,30):
    L*=1e-3; rb=r_t_in-L*np.tan(np.radians(30)); s=L/np.cos(np.radians(30)); A=np.pi*(r_t_in+rb)*s
    # flux: conical 30deg turn; use area ratio at mid-length crude: assume local eps from turning ~1-2 => q ~ q_t*(1/1.5)^0.9
    Q=A*q_t*(1/1.5)**0.9
    print(f"30deg cone L {L*1e3:.0f} mm: base r {rb*1e3:.1f} mm, area {A*1e6:.0f} mm2, Q {Q/1e3:.1f} kW, water {Q/(4180*13):.2f} kg/s")
# thrust ranges
for name,CF in (("sonic/no credit",CF_ideal(pt,1,Pa/Pc)),("ideal pe=pa",CF_ideal(Pa/Pc,eps(Mo),Pa/Pc))):
    for eff in (0.85,0.95):
        Pc_e=Pc*eff/0.95
        print(name,eff, round(Pc_e*At*CF/1e3,2),"kN")
