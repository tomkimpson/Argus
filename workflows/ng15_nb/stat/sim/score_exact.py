#!/usr/bin/env python
"""Check (i) diagnostic: the filter's score against an exact 40-digit likelihood, one pulsar.

    # 1. simulate and take the filter's gradient (Argus env)
    python workflows/ng15_nb/stat/sim/score_exact.py sim J1802-2124 0 0 40 out.npz
    # 2. exact lnL and its central difference in one coordinate (any env with mpmath;
    #    the Argus env has none, the NPE_LV env does)
    python workflows/ng15_nb/stat/sim/score_exact.py exact out.npz 3 40 result.json

Task 3.2's check (i) failed on log10 γp coordinates with γp·T ≪ 1 (spec §11, 2026-12-14).
On one pulsar at one probe draw (its σp, γp and the common process with Γ = 1) this
simulates data sets with `simulate.py`, then compares, data set by data set, the sparse
filter's float64 gradient with a central difference (h = 1e-4 dex) of the exact marginal
likelihood, evaluated in 40-digit arithmetic from the dense covariance of the scalars
(the filter's own F, Q and P₀, built per observation) and the same timing rows and (A₀, b₀,
c₀). A steady filter − exact offset with the exact mean near zero locates the bias in the
filter's arithmetic; an offset in the exact mean would locate it in the simulator.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def simulate_and_grad(name, c, d, nsim, out):
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent))
    import jax
    import jax.numpy as jnp

    import orf_gradient as og  # puts single_psr/ (common) on sys.path

    import common
    import simulate as sm
    import union

    names = common.pulsars()
    n, N = names.index(name), len(names)
    P, extras = og.load_draws()
    p = P[c, d]
    p1 = np.array([p[0], p[1], p[2 + n], p[2 + N + n]])
    ec = set(sm.epoch_cells())
    kf = og.build_filter(names=[name], epoch_cells=ec)
    des = sm.design(kf, sm.n_remainder([name], ec, kf.n_obs))
    f = sm.make_sim_fns(kf, des)

    def lnl(q, y, b0, c0):
        return union.array_loglike_sparse(q, sm.sim_inputs(kf.inp, y, b0, c0))

    pg, lf = jax.jit(jax.grad(lnl)), jax.jit(lnl)
    obs = {k: np.asarray(v) for k, v in kf.inp["obs"].items()}
    dt = obs["dt"].copy()
    dt[0] = 0.0
    Y, B0, C0, G, LF = [], [], [], [], []
    for k in jax.random.split(jax.random.PRNGKey(1), nsim):
        y, b0, c0 = f["sim"](jnp.asarray(p1), np.eye(1), k)
        Y.append(np.asarray(y))
        B0.append(np.asarray(b0))
        C0.append(float(c0))
        G.append(np.asarray(pg(jnp.asarray(p1), y, b0, c0)))
        LF.append(float(lf(jnp.asarray(p1), y, b0, c0)))
    np.savez(
        out,
        name=name,
        draw=np.array([c, d]),
        p1=p1,
        dt=dt,
        h=obs["h"],
        err=obs["err"],
        m=obs["m"],
        A0=np.asarray(kf.inp["accum0"][0]),
        Y=np.array(Y),
        B0=np.array(B0),
        C0=np.array(C0),
        G=np.array(G),
        LF=np.array(LF),
    )


def exact(path, which, nmax, out):
    import mpmath as mp

    mp.mp.dps = 40
    z = np.load(path)
    obs = {"h": z["h"], "err": z["err"], "m": z["m"]}
    A0, dt, p1 = z["A0"], z["dt"], z["p1"]

    def blockQ(g, t):
        g = mp.mpf(g)
        t = mp.mpf(t)
        e1 = -mp.expm1(-g * t)
        e2 = -mp.expm1(-2 * g * t)
        q11 = (t - 2 * e1 / g + e2 / (2 * g)) / g**2
        q12 = (e1 - e2 / 2) / g**2
        q22 = e2 / (2 * g)
        return mp.matrix([[q11, q12], [q12, q22]])

    def blockF(g, t):
        g = mp.mpf(g)
        t = mp.mpf(t)
        return mp.matrix([[1, -mp.expm1(-g * t) / g], [0, mp.exp(-g * t)]])

    def exact_lnl(q, y, b0, c0):
        lha, lga, lsp, lgp = [mp.mpf(float(v)) for v in q]
        ha, ga, sp2, gp = 10**lha, 10**lga, 10 ** (2 * lsp), 10**lgp
        sa2 = ha**2 / 12 * ga
        gam = [ga, gp]
        scl = [sa2, sp2]
        nobs = len(y)
        # per-block marginal P_k and transitions
        Pm = []
        Fs = []
        Pb = [
            mp.matrix([[mp.mpf("1e-40"), 0], [0, scl[b] / (2 * gam[b])]])
            for b in range(2)
        ]
        for k in range(nobs):
            if dt[k] > 0:
                Fk = [blockF(gam[b], dt[k]) for b in range(2)]
                Pb = [
                    Fk[b] * Pb[b] * Fk[b].T + scl[b] * blockQ(gam[b], dt[k])
                    for b in range(2)
                ]
            else:
                Fk = [mp.eye(2), mp.eye(2)]
            Fs.append(Fk)
            Pm.append([Pb[0].copy(), Pb[1].copy()])
        H = [
            [
                mp.matrix([obs["h"][k][0], obs["h"][k][1]]),
                mp.matrix([obs["h"][k][2], obs["h"][k][3]]),
            ]
            for k in range(nobs)
        ]
        S = mp.matrix(nobs, nobs)
        for j in range(nobs):
            v = [Pm[j][b] * H[j][b] for b in range(2)]  # Cov(x_j, y_j) per block
            for k in range(j, nobs):
                if k > j:
                    v = [Fs[k][b] * v[b] for b in range(2)]
                S[k, j] = sum((H[k][b].T * v[b])[0] for b in range(2))
                S[j, k] = S[k, j]
            S[j, j] += mp.mpf(float(obs["err"][j])) ** 2
        L = mp.cholesky(S)
        Y = mp.matrix([mp.mpf(float(v)) for v in y])
        X = mp.matrix(obs["m"].tolist())

        # forward substitution
        def fsub(Lm, B):
            B = B.copy()
            r, cn = B.rows, B.cols
            for col in range(cn):
                for i in range(r):
                    s = B[i, col] - sum(Lm[i, t] * B[t, col] for t in range(i))
                    B[i, col] = s / Lm[i, i]
            return B

        zt = fsub(L, Y)
        Xt = fsub(L, X)
        K = X.cols
        A = Xt.T * Xt + mp.matrix(A0.tolist())
        b = Xt.T * zt + mp.matrix([mp.mpf(float(v)) for v in np.asarray(b0).ravel()])
        cc = (zt.T * zt)[0] + mp.mpf(float(c0))
        LA = mp.cholesky(A)
        u = fsub(LA, b)
        logdetS = 2 * sum(mp.log(L[i, i]) for i in range(nobs))
        logdetA = 2 * sum(mp.log(LA[i, i]) for i in range(K))
        return -(cc - (u.T * u)[0] + nobs * mp.log(2 * mp.pi) + logdetS + logdetA) / 2

    h = 1e-4
    rows = []
    for i in range(min(nmax, len(z["Y"]))):
        y, b0, c0 = z["Y"][i], z["B0"][i], z["C0"][i]
        qp, qm = p1.copy(), p1.copy()
        qp[which] += h
        qm[which] -= h
        ge = float((exact_lnl(qp, y, b0, c0) - exact_lnl(qm, y, b0, c0)) / (2 * h))
        le = float(exact_lnl(p1, y, b0, c0))
        rows.append((float(z["G"][i][which]), ge, float(z["LF"][i] - le)))
        print(rows[-1], flush=True)
    r = np.array(rows)
    k = len(r)

    def stats(x):
        return {
            "mean": float(x.mean()),
            "sd": float(x.std(ddof=1)),
            "t": float(x.mean() / x.std(ddof=1) * np.sqrt(k)),
        }

    res = {
        "pulsar": str(z["name"]),
        "draw": z["draw"].tolist(),
        "p": p1.tolist(),
        "coordinate": ["log10_ha", "log10_gamma_a", "log10_sigma_p", "log10_gamma_p"][
            which
        ],
        "n_sim": k,
        "fd_h_dex": h,
        "mp_dps": 40,
        "filter_grad": stats(r[:, 0]),
        "exact_grad": stats(r[:, 1]),
        "filter_minus_exact_grad": stats(r[:, 0] - r[:, 1]),
        "filter_minus_exact_lnL": stats(r[:, 2]),
    }
    Path(out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "sim":
        a = sys.argv[2:]
        simulate_and_grad(a[0], int(a[1]), int(a[2]), int(a[3]), a[4])
    else:
        a = sys.argv[2:]
        exact(a[0], int(a[1]), int(a[2]), a[3])
