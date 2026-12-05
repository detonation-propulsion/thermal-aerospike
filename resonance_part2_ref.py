"""
===============================================================================
 Resonance RDRE: PART 2 REFERENCE SOLVERS
 Built on the ME 321 Part 2 key (rde_part2_ref.py, Josh H.)
===============================================================================
 1. solve_plane: 2D steady FE of the half-pitch (r, theta) sector, bilinear
    quads (DC2D4), as in the key. Changes: either side (outer body or
    centerbody), k(T) by Picard on element temperature, hot face as a
    prescribed flux or convection, sparse direct solve instead of PCG.
    The rib is meshed as metal, so the cold side gets the BARE h_c on the
    floor, flanks and roof (the key's rule: h_c,eff would count the rib twice).
 2. coupled: planes along z, coolant marched with the 2D flux (key K3b).
 3. near_face: 2D (z, depth) finite-difference strip of the first 15 mm of
    wall, for the uncooled band at the injector end (team repo wall_strip).

 Imports resonance_part1 so both parts share one geometry, one water model,
 one pair of correlations and one material table.
===============================================================================
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import resonance_part1 as p1


def _stretch(n, mode, beta=2.0):
    u = np.linspace(0.0, 1.0, n + 1)
    if mode == "hi":
        return 1.0 - np.tanh(beta * (1.0 - u)) / np.tanh(beta)
    if mode == "lo":
        return np.tanh(beta * u) / np.tanh(beta)
    return 0.5 * (1.0 + np.tanh(beta * (2.0 * u - 1.0)) / np.tanh(beta))


def _seg(a, b, n, mode, beta=2.0):
    return a + (b - a) * _stretch(n, mode, beta)


class Mesh(object):
    pass


def build_mesh(b, nr_hot=8, nr_ch=10, nr_back=6, nt_ch=10, nt_rib=8, beta=1.8):
    """Half-pitch sector. s = depth from the hot face; r = r_hot + side*s.
    theta = 0 is the channel centreline, theta = pi/N the rib centreline."""
    G = p1.geometry(b)
    th_p = np.pi / b["N"]
    th_c = 0.5 * b["w2"] / abs(G["r_mid"])
    if th_c >= th_p:
        raise ValueError("channel wider than the pitch")
    s_f, s_roof, s_back = b["w3"], b["w3"] + b["w1"], b["w3"] + b["w1"] + b["t_back"]
    sl = np.concatenate([_seg(0.0, s_f, nr_hot, "hi", beta)[:-1],
                         _seg(s_f, s_roof, nr_ch, "both", beta)[:-1],
                         _seg(s_roof, s_back, nr_back, "lo", beta)])
    tl = np.concatenate([_seg(0.0, th_c, nt_ch, "hi", beta)[:-1],
                         _seg(th_c, th_p, nt_rib, "lo", beta)])
    nr, nt = sl.size, tl.size
    ir_f, ir_roof, it_c = nr_hot, nr_hot + nr_ch, nt_ch
    SS, TT = np.meshgrid(sl, tl, indexing="ij")
    RR = b["r_hot"] + b["side"] * SS
    X, Y = RR * np.cos(TT), RR * np.sin(TT)
    gid = np.arange(nr * nt).reshape(nr, nt)
    active = np.ones((nr - 1, nt - 1), dtype=bool)
    active[ir_f:ir_roof, 0:it_c] = False                 # the channel
    ii, jj = np.nonzero(active)
    conn = np.stack([gid[ii, jj], gid[ii + 1, jj], gid[ii + 1, jj + 1], gid[ii, jj + 1]], axis=1)
    used = np.zeros(nr * nt, dtype=bool); used[conn.ravel()] = True
    remap = -np.ones(nr * nt, dtype=np.int64); remap[used] = np.arange(used.sum())
    conn = remap[conn]

    def pairs(i):
        return np.stack([i[:-1], i[1:]], axis=1)
    m = Mesh()
    m.x, m.y, m.s = X.ravel()[used], Y.ravel()[used], SS.ravel()[used]
    m.conn, m.nnode, m.nelem = conn, int(used.sum()), conn.shape[0]
    m.edges_hot = pairs(remap[gid[0, :]])
    m.edges_cold = np.vstack([pairs(remap[gid[ir_f, 0:it_c + 1]]),
                              pairs(remap[gid[ir_f:ir_roof + 1, it_c]]),
                              pairs(remap[gid[ir_roof, 0:it_c + 1]])])
    m.nodes_cold = np.unique(m.edges_cold); m.nodes_hot = np.unique(m.edges_hot)
    m.t_rib, m.th_p = G["t_rib"], th_p
    return m


_G1 = 1.0 / np.sqrt(3.0)
_GP = ((-_G1, -_G1), (_G1, -_G1), (_G1, _G1), (-_G1, _G1))


def _q4_stiffness(xe, ye, k):
    Ke = np.zeros((xe.shape[0], 4, 4))
    for xi, eta in _GP:
        dN = 0.25 * np.array([[-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)],
                              [-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]])
        J = np.empty((xe.shape[0], 2, 2))
        J[:, 0, 0] = xe @ dN[0]; J[:, 0, 1] = ye @ dN[0]
        J[:, 1, 0] = xe @ dN[1]; J[:, 1, 1] = ye @ dN[1]
        det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
        inv = np.empty_like(J)
        inv[:, 0, 0] = J[:, 1, 1] / det; inv[:, 1, 1] = J[:, 0, 0] / det
        inv[:, 0, 1] = -J[:, 0, 1] / det; inv[:, 1, 0] = -J[:, 1, 0] / det
        B = np.einsum("nij,ja->nia", inv, dN)
        Ke += np.einsum("nia,nib,n->nab", B, B, np.abs(det) * k)
    return Ke


def solve_plane(m, mat, gas, T_c, h_c, k_const=None, picard=8):
    """gas = ("flux", q) or ("conv", h_g, T_g). Cold edges: bare h_c to T_c."""
    n = m.nnode; xe, ye = m.x[m.conn], m.y[m.conn]
    T = np.full(n, T_c + 150.0)
    rows = np.repeat(m.conn, 4, axis=1).ravel(); cols = np.tile(m.conn, (1, 4)).ravel()

    def edge_mats(edges, h):
        a, c = edges[:, 0], edges[:, 1]
        Le = np.hypot(m.x[c] - m.x[a], m.y[c] - m.y[a])
        return a, c, Le
    for _ in range(picard):
        ke = np.full(m.nelem, k_const) if k_const else mat["k"](T[m.conn].mean(axis=1))
        Ke = _q4_stiffness(xe, ye, ke)
        er, ec, ev = [rows], [cols], [Ke.reshape(-1)]
        F = np.zeros(n)
        a, c, Le = edge_mats(m.edges_cold, h_c)
        cc = h_c * Le / 6.0
        er.append(np.concatenate([a, a, c, c])); ec.append(np.concatenate([a, c, a, c]))
        ev.append(np.concatenate([2 * cc, cc, cc, 2 * cc]))
        np.add.at(F, a, h_c * T_c * Le / 2); np.add.at(F, c, h_c * T_c * Le / 2)
        a, c, Le = edge_mats(m.edges_hot, 0)
        if gas[0] == "flux":
            np.add.at(F, a, gas[1] * Le / 2); np.add.at(F, c, gas[1] * Le / 2)
        else:
            cc = gas[1] * Le / 6.0
            er.append(np.concatenate([a, a, c, c])); ec.append(np.concatenate([a, c, a, c]))
            ev.append(np.concatenate([2 * cc, cc, cc, 2 * cc]))
            np.add.at(F, a, gas[1] * gas[2] * Le / 2); np.add.at(F, c, gas[1] * gas[2] * Le / 2)
        A = sp.csr_matrix((np.concatenate(ev), (np.concatenate(er), np.concatenate(ec))), shape=(n, n))
        Tn = spla.spsolve(A.tocsc(), F)
        if np.max(np.abs(Tn - T)) < 1e-6:
            T = Tn; break
        T = Tn

    def eflux(edges, h, Tinf):
        a, c = edges[:, 0], edges[:, 1]
        Le = np.hypot(m.x[c] - m.x[a], m.y[c] - m.y[a])
        return float(np.sum(h * Le * (Tinf - 0.5 * (T[a] + T[c]))))
    qc = -eflux(m.edges_cold, h_c, T_c)
    if gas[0] == "flux":
        a, c = m.edges_hot[:, 0], m.edges_hot[:, 1]
        qh = float(np.sum(gas[1] * np.hypot(m.x[c] - m.x[a], m.y[c] - m.y[a])))
    else:
        qh = eflux(m.edges_hot, gas[1], gas[2])
    return dict(T=T, T_max=float(T.max()), T_max_hot=float(T[m.nodes_hot].max()),
                T_max_cold=float(T[m.nodes_cold].max()), q_prime=2 * qc, q_prime_hot=2 * qh,
                imbalance=abs(qh - qc) / max(abs(qh), 1e-30))


def coupled(body, matname, gas, nz=5, mesh_kw=None, corr="GN", tol=1e-6, maxit=40):
    """Planes along z; the coolant is marched with the 2D flux (key K3b)."""
    b, mat = p1.BODIES[body], p1.MATERIALS[matname]; G = p1.geometry(b)
    m = build_mesh(b, **(mesh_kw or {}))
    z = np.linspace(0, p1.OP["L"], nz); T_c = np.full(nz, p1.OP["T_in"])
    for it in range(maxit):
        h_c = [float(p1.h_coolant(t, b, G, corr)[0]) for t in T_c]
        out = [solve_plane(m, mat, gas, T_c[i], h_c[i]) for i in range(nz)]
        qp = np.array([o["q_prime"] for o in out])
        cp = p1.water_props(T_c)["cp"]
        dT = 0.5 * (qp[:-1] + qp[1:]) * np.diff(z) / (G["mdot_ch"] * 0.5 * (cp[:-1] + cp[1:]))
        T_new = np.concatenate(([p1.OP["T_in"]], p1.OP["T_in"] + np.cumsum(dT)))
        err = float(np.max(np.abs(T_new - T_c))); T_c = T_new
        if err < tol:
            break
    return dict(mesh=m, z=z, T_c=T_c, h_c=np.array(h_c), planes=out,
                T_max=max(o["T_max"] for o in out), T_max_cold=max(o["T_max_cold"] for o in out),
                i_max=int(np.argmax([o["T_max"] for o in out])), iters=it + 1)


def near_face(body, matname, q, T_c, h_c, x_start=p1.OP["x_uncooled"], d=0.1e-3, X_len=15e-3):
    """Steady 2D field of the first X_len of wall (z along the wall, y into
    it). Hot face y=0 gets q. Channel layer is a smeared sink h_c*wetted
    perimeter/(pitch*w1) for z >= x_start. Injector-end face adiabatic."""
    b, mat = p1.BODIES[body], p1.MATERIALS[matname]; G = p1.geometry(b)
    Y = b["w3"] + b["w1"] + b["t_back"]
    x = np.arange(d / 2, X_len, d); y = np.arange(d / 2, Y, d)
    X, Yg = np.meshgrid(x, y, indexing="ij")
    in_ch = (X >= x_start) & (Yg > b["w3"]) & (Yg < b["w3"] + b["w1"])
    frac = np.where(in_ch, G["t_rib"] / G["p_floor"], 1.0)
    Gw = np.where(in_ch, h_c * (b["w2"] + 2 * b["w1"]) / (G["p_floor"] * b["w1"]) * d * d, 0.0)
    Qin = np.zeros_like(X); Qin[:, 0] = q * d
    T = np.full_like(X, 500.0); n = X.size; idx = np.arange(n).reshape(X.shape)
    for _ in range(10):
        k = mat["k"](T) * frac
        kx = 2 * k[:-1] * k[1:] / (k[:-1] + k[1:]); ky = 2 * k[:, :-1] * k[:, 1:] / (k[:, :-1] + k[:, 1:])
        r_, c_, v_ = [], [], []
        for K, a, bb in ((kx, idx[:-1], idx[1:]), (ky, idx[:, :-1], idx[:, 1:])):
            a, bb, K = a.ravel(), bb.ravel(), K.ravel()
            r_ += [a, bb, a, bb]; c_ += [bb, a, a, bb]; v_ += [-K, -K, K, K]
        A = sp.csr_matrix((np.concatenate(v_), (np.concatenate(r_), np.concatenate(c_))), shape=(n, n))
        T = spla.spsolve((A + sp.diags(Gw.ravel())).tocsc(), (Qin + Gw * T_c).ravel()).reshape(X.shape)
    return dict(tip=float(T[X < x_start].max()) if x_start > 0 else float(T[:, 0].max()),
                gasket=float(T[0, Yg[0] > b["w3"] + b["w1"]].mean()), T=T, X=X, Y=Yg,
                balance=abs(float((Gw * (T - T_c)).sum()) - float(Qin.sum())) / float(Qin.sum()))
