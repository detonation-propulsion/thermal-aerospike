"""
===============================================================================
 Resonance RDRE: KEY DRIVER (GRCop-42 vs CuCrZr)
 Built on the ME 321 Part 2 driver (run_part2_key.py, Josh H.)
===============================================================================
 Produces every thermal number on V2 PDR slides 82-84. Run from this folder:

     python run_resonance_key.py

 Writes results_resonance.txt (console copy), results_resonance.json,
 abaqus_cases_resonance.csv + params_outer_body.json (Josh's ABAQUS batch
 script format, outer body), and figures/wall_vs_flux.png.

   K1  FE solver vs the exact no-channel shell
   K2  FE mesh convergence
   K3  design table: Part 1 M3 + peak envelope, both bodies x both alloys,
       checked against the 2D FE sector at the hottest plane
   K4  allowable peak heat flux (wall limit or floor boiling)
   K5  Bartz bounding case (Teasley) with Hall-Mudawar CHF
   K6  roughness and correlation sensitivity
   K7  near-face band (2D strip), Gen 1 3 mm and channel-start options
   K8  FEA / ABAQUS boundary conditions
===============================================================================
"""
import csv
import json
import os
import numpy as np
import resonance_part1 as p1
import resonance_part2_ref as R

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
LINE, SUB = "=" * 79, "-" * 79
_LOG, J = [], {}
OP, BODIES, MATS = p1.OP, p1.BODIES, p1.MATERIALS
KW_FINE = dict(nr_hot=8, nr_ch=10, nr_back=6, nt_ch=10, nt_rib=8)


def say(s=""):
    print(s); _LOG.append(s)


def hdr(t):
    say(""); say(LINE); say(t); say(LINE)


def chf_hall_mudawar(G_mass, D_h, P, h_bulk):
    from CoolProp.CoolProp import PropsSI
    rf = PropsSI("D", "P", P, "Q", 0, "Water"); rg = PropsSI("D", "P", P, "Q", 1, "Water")
    hf = PropsSI("H", "P", P, "Q", 0, "Water"); hfg = PropsSI("H", "P", P, "Q", 1, "Water") - hf
    sig = PropsSI("I", "P", P, "Q", 0, "Water")
    x = (h_bulk - hf) / hfg; We = G_mass ** 2 * D_h / (rf * sig); rr = rf / rg
    return 0.0722 * We ** -0.312 * rr ** -0.644 * (1 - 0.900 * rr ** 0.724 * x) * G_mass * hfg


# ----------------------------------------------------------------------------- K1
def k1():
    hdr(" K1.  FE VERIFICATION: outer body with no channel = exact cylindrical shell")
    b = dict(BODIES["Outer body"]); G = p1.geometry(b)
    h_c, T_c, q, k = 9.0e4, 300.0, OP["q_peak"], 340.0
    r_i, r_o = b["r_hot"], b["r_hot"] + b["w3"] + b["w1"] + b["t_back"]
    qp = q * r_i * np.pi / b["N"]                      # half-sector, per unit length
    T_o = T_c + qp / (h_c * r_o * np.pi / b["N"])
    T_i = T_o + qp * np.log(r_o / r_i) / (k * np.pi / b["N"])
    # full shell, channel removed: 40 radial x 8 circumferential elements
    sl = np.linspace(0, r_o - r_i, 41); tl = np.linspace(0, np.pi / b["N"], 9)
    SS, TT = np.meshgrid(sl, tl, indexing="ij"); RR = r_i + SS
    m = R.Mesh(); m.x, m.y, m.s = (RR * np.cos(TT)).ravel(), (RR * np.sin(TT)).ravel(), SS.ravel()
    gid = np.arange(SS.size).reshape(SS.shape)
    ii, jj = np.meshgrid(np.arange(40), np.arange(8), indexing="ij"); ii, jj = ii.ravel(), jj.ravel()
    m.conn = np.stack([gid[ii, jj], gid[ii + 1, jj], gid[ii + 1, jj + 1], gid[ii, jj + 1]], 1)
    m.nnode, m.nelem = SS.size, m.conn.shape[0]
    m.edges_hot = np.stack([gid[0, :-1], gid[0, 1:]], 1); m.edges_cold = np.stack([gid[-1, :-1], gid[-1, 1:]], 1)
    m.nodes_hot, m.nodes_cold = np.unique(m.edges_hot), np.unique(m.edges_cold)
    s = R.solve_plane(m, None, ("flux", q), T_c, h_c, k_const=k)
    say(f"   hot face  FE {s['T_max_hot']:.4f} K   exact {T_i:.4f} K")
    say(f"   cold face FE {s['T_max_cold']:.4f} K   exact {T_o:.4f} K   energy imbalance {s['imbalance']:.1e}")
    J["K1"] = dict(fe=[s["T_max_hot"], s["T_max_cold"]], exact=[T_i, T_o])


# ----------------------------------------------------------------------------- K2
def k2():
    hdr(" K2.  FE MESH CONVERGENCE: outer body, GRCop-42, 16.7 MW/m^2, inlet water")
    b = BODIES["Outer body"]; G = p1.geometry(b)
    h_c = float(p1.h_coolant(OP["T_in"], b, G)[0])
    rows = []
    for mult in (0.5, 1, 2, 3):
        kw = {k: max(2, int(round(v * mult))) for k, v in KW_FINE.items()}
        m = R.build_mesh(b, **kw)
        s = R.solve_plane(m, MATS["GRCop-42"], ("flux", OP["q_peak"]), OP["T_in"], h_c)
        rows.append((mult, m.nnode, s["T_max"], s["T_max_cold"]))
        say(f"   mult {mult:3.1f}  nodes {m.nnode:6d}  T_max {s['T_max']:9.4f} K  T_cold {s['T_max_cold']:9.4f} K")
    J["K2"] = rows


# ----------------------------------------------------------------------------- K3
def k3():
    hdr(" K3.  DESIGN TABLE (basis 9.8 avg / 16.7 peak MW/m^2, GN, Ra 10 um)")
    say("   Part 1: M3 at q_avg for heat load and water rise; peak envelope = 1D")
    say("   network with q_peak at every station. 2D FE sector at the hottest plane.")
    say(SUB)
    say(f"   {'body':11s}{'alloy':9s}{'Q kW':>7s}{'dTc':>6s}{'T_wh':>7s}{'FE T_max':>9s}{'limit':>6s}"
        f"{'T_wc':>7s}{'boil mgn':>9s}{'dP bar':>7s}{'h_c bare':>9s}{'plane':>7s}")
    rows = []
    for body in BODIES:
        for mat in MATS:
            r = p1.design_case(body, mat)
            b = BODIES[body]; G = r["G"]
            env = [p1.network_1d(t, b, G, MATS[mat], ("flux", OP["q_peak"])) for t in r["m3"]["T_c"]]
            i = int(np.argmax([e["T_wh"] for e in env]))
            Tc_i = r["m3"]["T_c"][i]; h_i = float(p1.h_coolant(Tc_i, b, G)[0])
            fe = R.solve_plane(R.build_mesh(b, **KW_FINE), MATS[mat], ("flux", OP["q_peak"]), Tc_i, h_i)
            plane = "inlet" if i == 0 else ("exit" if i == len(env) - 1 else f"z{i}")
            r.update(i_peak=i, plane=plane, Tc_peak=Tc_i, h_peak=h_i, fe_T_max=fe["T_max"],
                     fe_T_cold=fe["T_max_cold"])
            rows.append(r)
            say(f"   {body:11s}{mat:9s}{r['Q']/1e3:7.1f}{r['dT']:6.2f}{r['T_wh']:7.1f}{fe['T_max']:9.1f}"
                f"{MATS[mat]['T_sus']:6.0f}{r['T_wc']:7.1f}{r['boil_margin']:9.1f}{r['dP']/1e5:7.2f}"
                f"{h_i:9.0f}{plane:>7s}")
    say(SUB)
    say("   The hottest plane is the INLET: h_c rises faster along z than T_c")
    say("   (the key's Result 4), so the inlet sets the wall limit.")
    budget = {"Outer body": 543 - 400, "Centerbody": 524 - 400}
    for r in rows[::2]:
        say(f"   {r['body']}: dP {r['dP']/p1.PSI:.0f} psi of {budget[r['body']]} psi available (V2 slide 68)")
    J["K3"] = [{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()
                if k not in ("G", "m3")} for r in rows]
    return rows


# ----------------------------------------------------------------------------- K4
def allowable(r, limit):
    b, mat = BODIES[r["body"]], MATS[r["mat"]]; G = r["G"]; Ts = p1.T_sat()
    lo, hi = 1e6, 80e6
    for _ in range(40):
        q = 0.5 * (lo + hi)
        env = [p1.network_1d(t, b, G, mat, ("flux", q)) for t in r["m3"]["T_c"][::10]]
        ok = max(e["T_wh"] for e in env) <= mat[limit] and max(e["T_wc"] for e in env) < Ts
        lo, hi = (q, hi) if ok else (lo, q)
    env = [p1.network_1d(t, b, G, mat, ("flux", lo)) for t in r["m3"]["T_c"][::10]]
    who = "boiling" if Ts - max(e["T_wc"] for e in env) < mat[limit] - max(e["T_wh"] for e in env) else "wall"
    return lo / 1e6, who


def k4(rows):
    hdr(" K4.  ALLOWABLE PEAK HEAT FLUX (MW/m^2) and what limits it")
    for r in rows:
        a, w = allowable(r, "T_sus"); r["q_allow"], r["q_allow_by"] = a, w
        say(f"   {r['body']:11s}{r['mat']:9s} sustained {a:5.1f} ({w})")


# ----------------------------------------------------------------------------- K5
def k5():
    hdr(" K5.  BARTZ BOUNDING CASE: q = h_g (T_gas - T_wh), h_g 13,224, T_gas 3,319 K")
    out = []
    for body in BODIES:
        for mat in MATS:
            b = BODIES[body]; G = p1.geometry(b)
            m3 = p1.method3(b, G, MATS[mat], ("conv", OP["h_bartz"], OP["T_gas"]), nr=13, nz=51)
            q = OP["h_bartz"] * (OP["T_gas"] - m3["T_wh"])
            i = int(np.argmax(m3["T_wc"]))
            from CoolProp.CoolProp import PropsSI
            hb = PropsSI("H", "T", m3["T_c"][i], "P", OP["P_out"], "Water")
            chf = chf_hall_mudawar(G["mdot_ch"] / G["A_c"], G["D_h"], OP["P_out"], hb)
            ratio = float(m3["q_cold"][i] / chf)
            mgn = p1.T_sat() - float(m3["T_wc"].max())
            say(f"   {body:11s}{mat:9s} q {q.max()/1e6:5.1f} MW/m^2  T_wh {m3['T_max']:6.1f} K  "
                f"floor mgn {mgn:6.1f} K  q_floor/CHF {ratio:.2f}  water out {m3['T_c_out']:.1f} K")
            out.append(dict(body=body, mat=mat, q=float(q.max()), T_max=m3["T_max"], margin=mgn, chf_ratio=ratio))
    say("   Negative margin = local subcooled boiling at the channel floor; CHF ratio < 1 = no burnout.")
    J["K5"] = out


# ----------------------------------------------------------------------------- K6
def k6():
    hdr(" K6.  SENSITIVITY (outer body)")
    for mat in MATS:
        line = []
        for ra in (0, 5, 10, 15, 25):
            r = p1.design_case("Outer body", mat, eps=ra * 1e-6, nz=21, nr=7)
            line.append(f"Ra {ra:2d}: {r['dP']/1e5:4.2f} bar")
        say(f"   {mat:9s} " + "  ".join(line) + "   (T_wh unchanged: no roughness credit)")
    for body in BODIES:
        for mat in MATS:
            r = p1.design_case(body, mat, corr="DB", nz=21, nr=7)
            say(f"   Dittus-Boelter instead of Gnielinski: {body:11s}{mat:9s} T_wh {r['T_wh']:.1f} K, "
                f"boil margin {r['boil_margin']:.1f} K")


# ----------------------------------------------------------------------------- K7
def k7():
    hdr(" K7.  NEAR-FACE BAND (2D strip, worse of inlet and exit water)")
    out = {}
    for body in BODIES:
        b = BODIES[body]; G = p1.geometry(b)
        ends = [(OP["T_in"], float(p1.h_coolant(OP["T_in"], b, G)[0])),
                (OP["T_in"] + 13.0, float(p1.h_coolant(OP["T_in"] + 13.0, b, G)[0]))]
        for mat in MATS:
            for q, xs in ((OP["q_peak"], 3e-3), (OP["q_nearface"], 3e-3),
                          (OP["q_nearface"], 1.0e-3), (OP["q_nearface"], 1.25e-3), (OP["q_nearface"], 1.5e-3)):
                res = [R.near_face(body, mat, q, Tc, hc, x_start=xs) for Tc, hc in ends]
                tip = max(s["tip"] for s in res); gas = max(s["gasket"] for s in res)
                out[f"{body}|{mat}|{q/1e6:.1f}|{xs*1e3:.2f}"] = (tip, gas)
                say(f"   {body:11s}{mat:9s} q {q/1e6:4.1f}  channels start {xs*1e3:4.2f} mm: "
                    f"tip {tip:6.1f} K (limits {MATS[mat]['T_sus']:.0f}/{MATS[mat]['T_max']:.0f})  gasket seat {gas:6.1f} K")
    g = [R.near_face("Outer body", "GRCop-42", OP["q_nearface"], OP["T_in"],
                     float(p1.h_coolant(OP["T_in"], BODIES["Outer body"], p1.geometry(BODIES["Outer body"]))[0]),
                     d=d)["tip"] for d in (0.2e-3, 0.1e-3, 0.05e-3)]
    say(f"   grid 0.2 / 0.1 / 0.05 mm: tip {g[0]:.1f} / {g[1]:.1f} / {g[2]:.1f} K")
    J["K7"] = out


# ----------------------------------------------------------------------------- K8
def k8(rows):
    hdr(" K8.  FEA / ABAQUS BOUNDARY CONDITIONS (bare h_c; the mesh resolves the rib)")
    with open(os.path.join(HERE, "abaqus_cases_resonance.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["name", "w1_mm", "w2_mm", "w3_mm", "Tc_K", "hc_W_m2K", "N"])
        for r in rows:
            if r["body"] != "Outer body":
                continue
            b, G = BODIES[r["body"]], r["G"]
            for lab, j in (("inlet", 0), ("exit", -1)):
                Tc = float(r["m3"]["T_c"][j]); hc = float(p1.h_coolant(Tc, b, G)[0])
                w.writerow([f"{r['mat']}_{lab}", b["w1"] * 1e3, b["w2"] * 1e3, b["w3"] * 1e3,
                            round(Tc, 3), round(hc, 1), b["N"]])
                say(f"   {r['body']:11s}{r['mat']:9s} {lab:5s}  T_c {Tc:7.2f} K  h_c {hc:8.0f} W/m^2K")
    b = BODIES["Outer body"]
    params = {"_comment": "Resonance outer body in the ME 321 params.json keys. The key's ABAQUS "
                          "script drives the gas side with h_hot/T_hot; for the 16.7 MW/m^2 basis use "
                          "h_hot = q/(T_hot - T_wh) or switch the hot edge to a surface flux.",
              "L_comb_m": OP["L"], "r_in_m": b["r_hot"], "r_out_m": b["r_hot"] + b["w3"] + b["w1"] + b["t_back"],
              "N_ch": b["N"], "w1_m": b["w1"], "w2_m": b["w2"], "w3_m": b["w3"],
              "T_hot_K": OP["T_gas"], "h_hot_W_m2K": OP["h_bartz"], "k_cu_W_mK": 340.0,
              "mdot_tot_kg_s": b["mdot"], "T_in_K": OP["T_in"], "T_sat_K": p1.T_sat(),
              "C1_T_max_K": 800.0, "C4_min_feature_m": 1e-3, "K_minor": OP["K_minor"],
              "gas_heat_flux_peak_W_m2": OP["q_peak"]}
    with open(os.path.join(HERE, "params_outer_body.json"), "w") as fh:
        json.dump(params, fh, indent=1)
    say("   Gas side for FEA: q'' 16.7 MW/m^2 peak (9.8 avg), or h_g 13,224 W/m^2K at T_gas 3,319 K (Bartz).")
    say("   The centerbody has its hot face at the OUTER radius; the key's ABAQUS script assumes the")
    say("   hot face at r_in, so the centerbody needs the sketch mirrored.")
    say("   wrote abaqus_cases_resonance.csv, params_outer_body.json")


# ----------------------------------------------------------------------------- figure
def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(OUT, exist_ok=True)
    qs = np.linspace(5, 45, 41); colors = {"GRCop-42": "#8AA9FF", "CuCrZr": "#F2B544"}
    fig, ax = plt.subplots(figsize=(6.4, 3.9), dpi=200)
    Ts = p1.T_sat()
    for r in rows:
        if r["body"] != "Centerbody":
            continue
        b, G, mat = BODIES[r["body"]], r["G"], MATS[r["mat"]]
        Tc = r["m3"]["T_c"][::10]
        Tw = [max(p1.network_1d(t, b, G, mat, ("flux", q * 1e6))["T_wh"] for t in Tc) for q in qs]
        ax.plot(qs, Tw, color=colors[r["mat"]], lw=2.2, label=f"{r['mat']} hot wall")
        ax.axhline(mat["T_sus"], color=colors[r["mat"]], ls="--", lw=1.2)
        ax.text(45.3, mat["T_sus"], f"{r['mat']}\nlimit {mat['T_sus']:.0f} K", color=colors[r["mat"]],
                va="center", fontsize=7.5)
        if r["mat"] == "CuCrZr":
            Tf = [max(p1.network_1d(t, b, G, mat, ("flux", q * 1e6))["T_wc"] for t in Tc) for q in qs]
            ax.plot(qs, Tf, color="#9AA3B2", lw=1.4, label="channel floor (CuCrZr)")
            qb = float(np.interp(Ts, Tf, qs))
            ax.plot([qb], [Ts], "o", color="#9AA3B2", ms=4)
            ax.text(qb + 0.5, Ts - 28, f"floor boiling onset {qb:.0f}", color="#9AA3B2", fontsize=7)
    ax.axhline(Ts, color="#9AA3B2", ls=":", lw=1.2)
    ax.text(5.3, Ts + 8, f"T_sat at 400 psia, {Ts:.0f} K", color="#9AA3B2", fontsize=7.5)
    ax.axvspan(15, 19, color="#EDF1F8", alpha=0.08); ax.text(15.2, 315, "team CFD 15-19", color="#EDF1F8", fontsize=7)
    for x, lab, ls in ((16.7, "basis 16.7", "-"), (23.6, "UAH near-face 23.6", "-."), (35.3, "1x Bartz 35", ":")):
        ax.axvline(x, color="#EDF1F8", lw=0.8, ls=ls); ax.text(x + 0.2, 965, lab, color="#EDF1F8", fontsize=7.5)
    ax.set_xlim(5, 45); ax.set_ylim(300, 1000)
    ax.set_xlabel("Peak heat flux, MW/m²  (centerbody, hottest plane)", color="#EDF1F8")
    ax.set_ylabel("Temperature, K", color="#EDF1F8")
    for s in ax.spines.values():
        s.set_color("#25334A")
    ax.tick_params(colors="#EDF1F8", labelsize=8); ax.set_facecolor("#0C131F"); fig.patch.set_facecolor("#0C131F")
    ax.grid(color="#25334A", lw=0.5)
    leg = ax.legend(loc="lower right", fontsize=7.5, frameon=False)
    for t in leg.get_texts():
        t.set_color("#EDF1F8")
    fig.subplots_adjust(right=0.82, bottom=0.14, left=0.11, top=0.97)
    fig.savefig(os.path.join(OUT, "wall_vs_flux.png"), facecolor=fig.get_facecolor())
    say("   wrote figures/wall_vs_flux.png")


def main():
    say(LINE); say(" RESONANCE THERMAL KEY  |  GRCop-42 vs CuCrZr  |  after ME 321 run_part2_key.py"); say(LINE)
    k1(); k2(); rows = k3(); k4(rows); k5(); k6(); k7(); k8(rows)
    hdr(" FIGURE"); figure(rows)
    hdr(" PART 1 HANDOUT ANCHOR (this code vs Josh's key)")
    for kk, (got, ref) in p1.anchor_check().items():
        say(f"   {kk:14s} {got:12.4f}  key {ref:12.4f}  ({(got-ref)/ref*100:+.3f} %)")
    with open(os.path.join(HERE, "results_resonance.txt"), "w") as fh:
        fh.write("\n".join(_LOG) + "\n")
    with open(os.path.join(HERE, "results_resonance.json"), "w") as fh:
        json.dump(J, fh, indent=1, default=float)
    say(""); say(" DONE")


if __name__ == "__main__":
    main()
