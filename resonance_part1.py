"""
===============================================================================
 Resonance RDRE, water-cooled chamber wall: PART 1 OUTLET-CONDITION SOLVER
 Built on the ME 321 Part 1 key (rde_part1.py, Josh H.) with Resonance values
===============================================================================

 Same chain as the ME 321 key, section labels kept (S1, S2, ...):

   S1  parameters            -> Resonance values (V2 PDR / SSoB), both bodies
   S2  water properties      -> CoolProp at the outlet pressure (handout table
                                kept for the anchor check)
   S3  geometry              -> works for the outer body (gas inside, channels
                                outward) and the centerbody (gas outside,
                                channels inward)
   S4  cold-side closure     -> DB or GN bare h_c; half-rib fin with
                                L_corr = w1 + t_rib/2, h_c,eff on p_floor
   S5  1D series network     -> gas BC is either a prescribed heat flux (our
                                SSoB basis) or convective (Bartz h_g, T_gas)
   S7  M1, M2 closed forms; M3 2D (r,z) network + coolant march
   S11 pressure drop         -> (f L/D_h + K_minor) rho V^2 / 2, rough f
   S12 checks 1-4 and the handout anchor (reproduces Josh's key)

 What changed from the key, and why:
   * gas side: the key drives the wall with h_hot (T_hot - T). Our basis is a
     measured heat flux (9.8 avg / 16.7 peak MW/m^2), so GAS_BC = "flux" is the
     default. GAS_BC = "conv" with Bartz h_g is the bounding check.
   * wall material: k(T) for GRCop-42 or CuCrZr instead of constant C110
   * conduction: cylindrical form (the key's plane wall is 0.05 % off; ours is
     exact for either side)
   * friction: Haaland rough f for dP only; h_c keeps the smooth Petukhov f

 Run:  python resonance_part1.py      (numpy, scipy, CoolProp)
 Units SI unless the name says otherwise.
===============================================================================
"""
import math
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

try:
    from CoolProp.CoolProp import PropsSI
except ImportError:                                   # handout table fallback
    PropsSI = None

PSI = 6894.757
LINE, SUB = "=" * 79, "-" * 79

# =============================================================================
# S1.  PARAMETERS  (sources in the comments; edit here, never in a function)
# =============================================================================
OP = dict(
    L=51e-3,             # [m] face-to-throat cooled length (CAD, V2 slide 18)
    q_avg=9.8e6,         # [W/m^2] SSoB basis, published RDRE data (UAH)
    q_peak=16.7e6,       # [W/m^2] SSoB basis; team CFD 15-19 (V2 slide 39)
    q_nearface=23.6e6,   # [W/m^2] highest near-face flux on published RDREs
    T_gas=3319.0,        # [K] NASA CEA, 271 psia, O/F 3 (team RocketCEA)
    h_bartz=13224.0,     # [W/m^2K] Bartz at throat, D_h 6.52 mm (team run)
    T_in=293.15,         # [K] skid water 20 C
    P_out=400 * PSI,     # [Pa] channel outlet, restriction after each body
    K_minor=1.5,         # [-] entrance + exit loss (ME 321 handout)
    rough=10e-6,         # [m] as-printed Ra, LPBF CuCrZr 8-12 um (Caravella 2022)
    x_uncooled=3e-3,     # [m] solid band at the injector end (Gen 1 CAD)
)

# channel: w1 height (radial), w2 width (circumferential), w3 hot wall, back wall
BODIES = {
    "Outer body": dict(side=+1, r_hot=42.5e-3, N=104, mdot=2.55,
                       w1=1.3e-3, w2=1.0e-3, w3=1.0e-3, t_back=1.0e-3),
    "Centerbody": dict(side=-1, r_hot=37.5e-3, N=96, mdot=2.17,
                       w1=1.3e-3, w2=1.0e-3, w3=1.0e-3, t_back=1.0e-3),
}


def k_grcop42(T):
    """350 W/mK near RT to 320 W/mK at 1073 K (NASA AIAA-2019-4228)."""
    return np.interp(T, [293.0, 1073.0], [350.0, 320.0])


def k_cucrzr(T):
    """320 W/mK, Aurubis C18150; ITER-grade data within a few % to 500 C
    (Pintsuk 2010). EOS LPBF >=80 % IACS gives >=330 by Wiedemann-Franz."""
    return 320.0 + 0.0 * np.asarray(T, dtype=float)


MATERIALS = {
    "GRCop-42": dict(k=k_grcop42, T_sus=800.0, T_max=900.0),   # SSoB limits
    "CuCrZr":   dict(k=k_cucrzr, T_sus=700.0, T_max=773.0),    # 430 C age / 500 C
}

# ME 321 handout case (params.json, V1 release) for the anchor check
HANDOUT = dict(L=50.8e-3, r_in=25.4e-3, N=24, w1=3e-3, w2=6e-3, w3=2e-3,
               T_hot=1700.0, h_hot=7500.0, k=385.0, mdot=1.0, T_in=293.15,
               K_minor=1.5,
               table=dict(T=np.array([20, 40, 60, 80, 100]) + 273.15,
                          rho=[998.2, 992.2, 983.2, 971.8, 958.4],
                          cp=[4182, 4179, 4185, 4197, 4217],
                          mu=[1.002e-3, 6.53e-4, 4.67e-4, 3.55e-4, 2.82e-4],
                          k=[0.598, 0.631, 0.654, 0.670, 0.679],
                          Pr=[7.01, 4.32, 2.99, 2.22, 1.75]))


# =============================================================================
# S2.  WATER PROPERTIES
# =============================================================================
def water_props(T, P=OP["P_out"], table=None):
    """CoolProp at pressure P, or linear interpolation in a handout table
    (held at the ends, as np.interp does in the key)."""
    T = np.asarray(T, dtype=float)
    if table is not None or PropsSI is None:
        t = table or HANDOUT["table"]
        return {key: np.interp(T, t["T"], t[key]) for key in ("rho", "cp", "mu", "k", "Pr")}
    f = np.vectorize(lambda key, Tq: PropsSI(key, "T", Tq, "P", P, "Water"))
    return {"rho": f("D", T), "cp": f("C", T), "mu": f("V", T), "k": f("L", T),
            "Pr": f("Prandtl", T)}


def T_sat(P=OP["P_out"]):
    return PropsSI("T", "P", P, "Q", 0, "Water") if PropsSI else 502.0


# =============================================================================
# S3.  GEOMETRY  (side = +1: gas inside, channels outward; -1: the reverse)
# =============================================================================
def geometry(b):
    s, r_hot, N = b["side"], b["r_hot"], b["N"]
    r_floor = r_hot + s * b["w3"]
    r_roof = r_floor + s * b["w1"]
    r_mid = r_floor + s * 0.5 * b["w1"]
    dth = 2.0 * np.pi / N
    A_c = b["w1"] * b["w2"]
    P_w = 2.0 * (b["w1"] + b["w2"])
    return dict(r_hot=r_hot, r_floor=r_floor, r_roof=r_roof, r_mid=r_mid,
                t_rib=dth * r_mid - b["w2"], p_hot=dth * r_hot,
                p_floor=dth * r_floor, dtheta=dth, A_c=A_c, P_w=P_w,
                D_h=4.0 * A_c / P_w, mdot_ch=b["mdot"] / N,
                r_back=r_roof + s * b["t_back"])


# =============================================================================
# S4.  COLD-SIDE CLOSURE
# =============================================================================
def friction_petukhov(Re):
    return (0.790 * np.log(Re) - 1.64) ** -2


def friction_haaland(Re, D_h, eps):
    if eps <= 0:
        return friction_petukhov(Re)
    return (-1.8 * np.log10((eps / D_h / 3.7) ** 1.11 + 6.9 / Re)) ** -2


def h_coolant(T_bulk, b, G, corr="GN", table=None):
    """Bare coefficient at the local bulk temperature (key S4a)."""
    pr = water_props(T_bulk, table=table)
    Re = G["mdot_ch"] * G["D_h"] / (G["A_c"] * pr["mu"])
    if corr == "DB":
        Nu = 0.023 * Re ** 0.8 * pr["Pr"] ** 0.4
    else:
        f8 = friction_petukhov(Re) / 8.0
        Nu = f8 * (Re - 1000.0) * pr["Pr"] / (1.0 + 12.7 * np.sqrt(f8) * (pr["Pr"] ** (2 / 3) - 1.0))
    return Nu * pr["k"] / G["D_h"], Re, Nu


def h_cold_effective(T_bulk, b, G, k_wall, corr="GN", use_rib=True, table=None):
    """Half rib = straight fin, thickness t_rib/2, one wetted face (key S4b).
    Returns (h_c_eff on p_floor, eta_f, UA' [W/m-K], bare h_c)."""
    h_c, _, _ = h_coolant(T_bulk, b, G, corr, table)
    if not use_rib:
        return h_c, 1.0, h_c * G["p_floor"], h_c
    m = np.sqrt(2.0 * h_c / (k_wall * G["t_rib"]))
    L_corr = b["w1"] + 0.5 * G["t_rib"]
    eta = np.tanh(m * L_corr) / (m * L_corr)
    A_wet = b["w2"] + 2.0 * eta * L_corr
    h_eff = h_c * A_wet / G["p_floor"]
    return h_eff, eta, h_eff * G["p_floor"], h_c


# =============================================================================
# S5.  1D SERIES NETWORK per channel per unit length
#      gas --(flux or R'_h)-- r_hot --R'_k-- r_floor --R'_c-- coolant bulk
# =============================================================================
def R_cond(G, k):
    return abs(math.log(G["r_floor"] / G["r_hot"])) / (G["dtheta"] * k)


def network_1d(T_bulk, b, G, mat, gas, corr="GN", use_rib=True, table=None, k_const=None):
    """gas = ("flux", q_hot) or ("conv", h_g, T_g). k(T) iterated at the mean
    wall temperature unless k_const is given."""
    T_wh = T_wc = float(T_bulk) + 100.0
    for _ in range(50):
        k = k_const if k_const else float(mat["k"](0.5 * (T_wh + T_wc)))
        h_eff, eta, UA, h_c = h_cold_effective(T_bulk, b, G, k, corr, use_rib, table)
        Rk, Rc = R_cond(G, k), 1.0 / UA
        if gas[0] == "flux":
            qp, Rh = gas[1] * G["p_hot"], 0.0
        else:
            Rh = 1.0 / (gas[1] * G["p_hot"])
            qp = (gas[2] - T_bulk) / (Rh + Rk + Rc)
        new_wc = T_bulk + qp * Rc
        new_wh = new_wc + qp * Rk
        done = abs(new_wh - T_wh) < 1e-9 and abs(new_wc - T_wc) < 1e-9
        T_wh, T_wc = new_wh, new_wc
        if done:
            break
    return dict(q_prime=qp, q_hot=qp / G["p_hot"], q_cold=qp / G["p_floor"], T_wh=T_wh,
                T_wc=T_wc, R_hot=Rh, R_cond=Rk, R_cold=Rc, h_c=float(h_c),
                h_c_eff=float(h_eff), eta_f=float(eta), k=k)


# =============================================================================
# S7.  METHODS 1 AND 2 (closed forms, anchored on the inlet network)
# =============================================================================
def _march(q_prime_fn, b, G, nz, P, table):
    z = np.linspace(0.0, b.get("L", OP["L"]), nz)
    Tc = np.empty(nz); Tc[0] = b.get("T_in", OP["T_in"])
    for i in range(1, nz):
        cp = float(water_props(Tc[i - 1], P, table)["cp"])
        qa = q_prime_fn(z[i - 1], Tc[i - 1])
        Tc[i] = Tc[i - 1] + qa * (z[i] - z[i - 1]) / (G["mdot_ch"] * cp)
        qb = q_prime_fn(z[i], Tc[i])                     # Heun corrector
        Tc[i] = Tc[i - 1] + 0.5 * (qa + qb) * (z[i] - z[i - 1]) / (G["mdot_ch"] * cp)
    return z, Tc


def method1(b, G, mat, T_wc0, nz=101, corr="GN", k=None, table=None, P=OP["P_out"]):
    """Cold-wall temperature fixed at the inlet-anchor value along z."""
    def qp(z, Tc):
        return (T_wc0 - Tc) * h_cold_effective(Tc, b, G, k or float(mat["k"](T_wc0)), corr, table=table)[2]
    z, Tc = _march(qp, b, G, nz, P, table)
    return dict(key="M1", z=z, T_c=Tc, T_c_out=Tc[-1], T_wc=np.full(nz, T_wc0))


def method2(b, G, mat, q_cold0, nz=101, corr="GN", k=None, table=None, P=OP["P_out"]):
    """Cold-wall heat flux fixed at the inlet-anchor value along z."""
    qp0 = q_cold0 * G["p_floor"]
    z, Tc = _march(lambda z, Tc: qp0, b, G, nz, P, table)
    UA = np.array([h_cold_effective(t, b, G, k or float(mat["k"](t + 150)), corr, table=table)[2] for t in Tc])
    return dict(key="M2", z=z, T_c=Tc, T_c_out=Tc[-1], T_wc=Tc + qp0 / UA)


# =============================================================================
# S7.  METHOD 3: 2D (r,z) network of the hot wall + coolant march (Picard)
# =============================================================================
def method3(b, G, mat, gas, nr=25, nz=101, corr="GN", axial=True, frozen_T=None,
            use_rib=True, k_const=None, table=None, P=OP["P_out"], tol=1e-8, maxit=200):
    """Hot wall w3 discretised radially (nr nodes incl. both faces) and axially
    (nz nodes incl. both ends, half cells at the ends, ends adiabatic).
    Hot face: prescribed flux or convection. Cold face: UA' = h_c,eff p_floor
    to the local bulk temperature. frozen_T holds the coolant at one value
    (Check 1)."""
    L = b.get("L", OP["L"])
    z = np.linspace(0.0, L, nz); dz = np.full(nz, L / (nz - 1)); dz[[0, -1]] *= 0.5
    s = np.linspace(0.0, b["w3"], nr); ds = np.full(nr, b["w3"] / (nr - 1)); ds[[0, -1]] *= 0.5
    r = np.abs(G["r_hot"] + b["side"] * s)
    r_face = np.abs(G["r_hot"] + b["side"] * 0.5 * (s[:-1] + s[1:]))
    dth = G["dtheta"]; n = nr * nz
    idx = np.arange(n).reshape(nr, nz)
    Tc = np.full(nz, frozen_T if frozen_T else b.get("T_in", OP["T_in"]))
    T = np.full((nr, nz), Tc[0] + 200.0)
    for it in range(maxit):
        kf = (np.full_like(T, k_const) if k_const else mat["k"](T))
        rows, cols, vals = [], [], []
        def add(a, c, g):
            rows.extend([a, c, a, c]); cols.extend([c, a, a, c]); vals.extend([-g, -g, g, g])
        # radial conductances
        kr = 0.5 * (kf[:-1] + kf[1:])
        Gr = kr * dth * r_face[:, None] * dz[None, :] / (b["w3"] / (nr - 1))
        add(idx[:-1].ravel(), idx[1:].ravel(), Gr.ravel())
        if axial:
            kz = 0.5 * (kf[:, :-1] + kf[:, 1:])
            Gz = kz * dth * (r * ds)[:, None] / (L / (nz - 1))
            add(idx[:, :-1].ravel(), idx[:, 1:].ravel(), Gz.ravel())
        A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        rhs = np.zeros(n); diag = np.zeros(n)
        p_hot = dth * G["r_hot"]
        if gas[0] == "flux":
            rhs[idx[0]] += gas[1] * p_hot * dz
        else:
            diag[idx[0]] += gas[1] * p_hot * dz
            rhs[idx[0]] += gas[1] * p_hot * dz * gas[2]
        k_cold = float(np.mean(kf[-1])) if not k_const else k_const
        UA = np.array([h_cold_effective(t, b, G, k_cold, corr, use_rib, table)[2] for t in Tc])
        diag[idx[-1]] += UA * dz
        rhs[idx[-1]] += UA * dz * Tc
        Tn = spla.spsolve((A + sp.diags(diag)).tocsc(), rhs).reshape(nr, nz)
        qp_cold = UA * (Tn[-1] - Tc)                       # W/m per channel
        if frozen_T:
            Tc_new = Tc
        else:
            Tc_new = np.empty(nz); Tc_new[0] = Tc[0]
            for j in range(1, nz):
                cp = float(water_props(0.5 * (Tc[j] + Tc[j - 1]), P, table)["cp"])
                Tc_new[j] = Tc_new[j - 1] + 0.5 * (qp_cold[j] + qp_cold[j - 1]) * (z[j] - z[j - 1]) / (G["mdot_ch"] * cp)
        err = max(np.max(np.abs(Tn - T)), np.max(np.abs(Tc_new - Tc)))
        T, Tc = Tn, Tc_new
        if err < tol:
            break
    Q_hot = float(np.sum(gas[1] * p_hot * dz) if gas[0] == "flux"
                  else np.sum(gas[1] * p_hot * dz * (gas[2] - T[0]))) * b["N"]
    Q_cool = float(np.sum(qp_cold * dz)) * b["N"]
    hs = [h_cold_effective(t, b, G, k_cold, corr, use_rib, table) for t in Tc]
    return dict(key="M3", z=z, T=T, T_c=Tc, T_c_out=float(Tc[-1]), T_wh=T[0], T_wc=T[-1],
                T_max=float(T.max()), q_cold=qp_cold / G["p_floor"], Q_hot=Q_hot,
                Q_cool=Q_cool, outer=it + 1, nr=nr, nz=nz,
                h_c=np.array([x[3] for x in hs]), h_c_eff=np.array([x[0] for x in hs]))


def water_heat(b, Tc_out, P=OP["P_out"]):
    if PropsSI is None:
        return b["mdot"] * 4180.0 * (Tc_out - OP["T_in"])
    return b["mdot"] * (PropsSI("H", "T", Tc_out, "P", P, "Water") - PropsSI("H", "T", OP["T_in"], "P", P, "Water"))


# =============================================================================
# S11.  PRESSURE DROP
# =============================================================================
def pressure_drop(b, G, T_ref, eps=OP["rough"], K=OP["K_minor"], table=None):
    pr = water_props(T_ref, table=table)
    V = G["mdot_ch"] / (pr["rho"] * G["A_c"])
    Re = float(pr["rho"] * V * G["D_h"] / pr["mu"])
    f = friction_haaland(Re, G["D_h"], eps)
    return dict(dP=float((f * b.get("L", OP["L"]) / G["D_h"] + K) * pr["rho"] * V ** 2 / 2),
                V=float(V), Re=Re, f=float(f))


# =============================================================================
# DESIGN CASE: one body, one material, the SSoB basis
#   1. M3 at q_avg (energy consistent) -> heat load, water rise, bulk T(z)
#   2. peak envelope: 1D network at every station with q_peak and the bulk
#      temperature from step 1 -> hot wall and channel floor (conservative,
#      worst at the outlet where the water is hottest)
# =============================================================================
def design_case(body, matname, q_avg=OP["q_avg"], q_peak=OP["q_peak"], corr="GN",
                eps=OP["rough"], nr=13, nz=51):
    b, mat = BODIES[body], MATERIALS[matname]; G = geometry(b)
    m3 = method3(b, G, mat, ("flux", q_avg), nr=nr, nz=nz, corr=corr)
    env = [network_1d(t, b, G, mat, ("flux", q_peak), corr) for t in m3["T_c"]]
    i = int(np.argmax([e["T_wh"] for e in env]))
    pk = env[i]
    dp = pressure_drop(b, G, 0.5 * (OP["T_in"] + m3["T_c_out"]), eps)
    Ts = T_sat()
    return dict(body=body, mat=matname, Q=m3["Q_hot"], Q_water=water_heat(b, m3["T_c_out"]),
                Q_cool=m3["Q_cool"], dT=m3["T_c_out"] - OP["T_in"], T_c_out=m3["T_c_out"],
                T_wh=pk["T_wh"], T_wc=pk["T_wc"], T_sat=Ts, boil_margin=Ts - pk["T_wc"],
                wall_margin=mat["T_sus"] - pk["T_wh"], h_c=pk["h_c"], h_c_eff=pk["h_c_eff"],
                eta_f=pk["eta_f"], dP=dp["dP"], V=dp["V"], Re=dp["Re"], G=G, m3=m3,
                q_cold_peak=pk["q_cold"], L_Dh=OP["L"] / G["D_h"])


# =============================================================================
# S12.  CHECKS
# =============================================================================
def anchor_check():
    """Run this code on the ME 321 handout case and compare with Josh's key
    (results_python.txt, DB): anchor and Method 3 outlet table."""
    H = HANDOUT
    b = dict(side=+1, r_hot=H["r_in"], N=H["N"], mdot=H["mdot"], w1=H["w1"], w2=H["w2"],
             w3=H["w3"], t_back=0.0, L=H["L"], T_in=H["T_in"])
    G = geometry(b); mat = dict(k=lambda T: 385.0 + 0 * np.asarray(T, float))
    a = network_1d(H["T_in"], b, G, mat, ("conv", H["h_hot"], H["T_hot"]), "DB",
                   table=H["table"], k_const=385.0)
    m3 = method3(b, G, mat, ("conv", H["h_hot"], H["T_hot"]), nr=25, nz=101, corr="DB",
                 table=H["table"], k_const=385.0)
    ref = {"h_c bare": (a["h_c"], 11148.7), "eta_f": (a["eta_f"], 0.8543),
           "h_c,eff": (a["h_c_eff"], 19371.3), "q' W/m": (a["q_prime"], 50246.2),
           "T_w,c anchor": (a["T_wc"], 654.75), "T_w,h anchor": (a["T_wh"], 692.51),
           "M3 Tc,out": (m3["T_c_out"], 307.96), "M3 T_max": (m3["T_max"], 690.22),
           "M3 Q kW": (m3["Q_hot"] / 1e3, 61.931)}
    return ref


def checks(body="Outer body", matname="GRCop-42", corr="GN"):
    b, mat = BODIES[body], MATERIALS[matname]; G = geometry(b)
    out = {}
    # Check 1: rib off, coolant frozen at 300 K, constant k -> exact 1D network
    n = method3(b, G, mat, ("flux", OP["q_peak"]), nr=21, nz=21, corr=corr, frozen_T=300.0,
                use_rib=False, k_const=340.0)
    e = network_1d(300.0, b, G, mat, ("flux", OP["q_peak"]), corr, use_rib=False, k_const=340.0)
    out["check1"] = (float(n["T_wh"].max()), e["T_wh"], float(n["T_wc"].max()), e["T_wc"])
    # Check 2: gas = wall = water
    m3 = method3(b, G, mat, ("flux", OP["q_avg"]), nr=13, nz=51, corr=corr)
    out["check2"] = (m3["Q_hot"], m3["Q_cool"], water_heat(b, m3["T_c_out"]))
    # Check 3: grid independence
    out["check3"] = [(nr_, nz_, method3(b, G, mat, ("flux", OP["q_avg"]), nr=nr_, nz=nz_,
                                        corr=corr)["T_max"]) for nr_, nz_ in
                     ((5, 26), (9, 51), (13, 101), (25, 201))]
    # Check 4: axial conduction on/off
    off = method3(b, G, mat, ("flux", OP["q_avg"]), nr=13, nz=51, corr=corr, axial=False)
    out["check4"] = (m3["T_max"], off["T_max"], float(np.max(np.abs(m3["T"] - off["T"]))))
    return out


# =============================================================================
# MAIN
# =============================================================================
def main():
    print(LINE); print(" RESONANCE PART 1  |  GRCop-42 vs CuCrZr  |  key: ME 321 rde_part1.py"); print(LINE)
    for name, b in BODIES.items():
        G = geometry(b)
        print(f" S3  {name}: r_hot {G['r_hot']*1e3:.2f} mm, r_floor {G['r_floor']*1e3:.2f} mm, "
              f"t_rib {G['t_rib']*1e3:.3f} mm, p_hot {G['p_hot']*1e3:.3f} mm, D_h {G['D_h']*1e3:.3f} mm, "
              f"mdot_ch {G['mdot_ch']*1e3:.2f} g/s")
    print(SUB)
    print(f" {'body':11s}{'material':10s}{'Q kW':>7s}{'dTc K':>7s}{'T_wh K':>8s}{'limit':>6s}"
          f"{'T_wc K':>8s}{'boil mgn':>9s}{'dP bar':>7s}{'h_c':>8s}{'eta_f':>6s}")
    rows = []
    for body in BODIES:
        for matname in MATERIALS:
            r = design_case(body, matname); rows.append(r)
            print(f" {body:11s}{matname:10s}{r['Q']/1e3:7.1f}{r['dT']:7.2f}{r['T_wh']:8.1f}"
                  f"{MATERIALS[matname]['T_sus']:6.0f}{r['T_wc']:8.1f}{r['boil_margin']:9.1f}"
                  f"{r['dP']/1e5:7.2f}{r['h_c']:8.0f}{r['eta_f']:6.3f}")
    print(LINE); print(" S12  HANDOUT ANCHOR (this code vs Josh's key, DB)"); print(LINE)
    for kk, (got, ref) in anchor_check().items():
        print(f"   {kk:14s} {got:12.4f}  key {ref:12.4f}  ({(got-ref)/ref*100:+.3f} %)")
    c = checks()
    print(LINE); print(" S12  CHECKS 1-4 (outer body, GRCop-42, GN)"); print(LINE)
    print("   Check 1  T_wh 2D %.6f  exact %.6f ;  T_wc 2D %.6f  exact %.6f" % c["check1"])
    q = c["check2"]
    print(f"   Check 2  gas {q[0]/1e3:.4f} kW, wall {q[1]/1e3:.4f} kW, water {q[2]/1e3:.4f} kW")
    print("   Check 3  " + "  ".join(f"{a}x{b_}: {t:.3f} K" for a, b_, t in c["check3"]))
    print("   Check 4  T_max axial on %.3f, off %.3f, max |dT| %.3f K" % c["check4"])
    return rows


if __name__ == "__main__":
    main()
