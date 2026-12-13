"""Simulated data sets in the compressed layout at a given θ (detection-statistic task 3.2).

Option A of `results/stat/null/remainder_design_2026-12-14.md` (user decision 2026-12-14,
spec §9): the data are drawn from exactly the density the sparse filter computes,

1. x₀ ~ N(0, P₀), P₀ from the library's `_initialize_dynamic_kalman_filter` at
   σa² = (h²/12) γa Γ_sim (Γ_sim = I for CURN, Γ_HD for HD);
2. at each observation, in the filter's order, x ← F(dt) x + w, w ~ N(0, Q(dt)), with the
   filter's per-block F = [[1, f], [0, e]] and Q = σa² ⊗ `get_Q_block`(γa, dt) on the GW
   block and σp,n² `get_Q_block`(γp,n, dt) per spin block; dt = 0 holds the state;
3. y = h·x[the pulsar's 4 states] + err·ξ, with the timing coefficients β = 0 (the
   diffuse prior makes lnL invariant to β; `remainder_check.invariance_check`);
4. the remainder accumulators from the design alone: A₀ = V diag(w) Vᵀ, ξ_K ~ N(0, I),
   b₀ = V √w ξ_K, c₀ = |ξ_K|² + χ²_{n_rem − K}. c₀ only shifts lnL by a constant.

`design(kf, n_rem)` copies the design arrays the simulation needs (obs dt, psr, h, err, A₀)
and nothing else, so the simulated path cannot read y, b₀ or c₀ (spec task 3.2 (iii); the
test poisons them with NaN). `sim_inputs` puts a simulated (y, b₀, c₀) into a copy of the
filter's inputs; the jitted functions below take them as arguments, so one compilation
serves every simulation.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import orf_gradient as og  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402

from argus import jax_kalman_filter as jk  # noqa: E402
from argus.model import get_Q_block  # noqa: E402

DESIGN_KEYS = ("dt", "psr", "h", "err")


def n_remainder(names, epoch_cells, n_obs, ingest_dir=og.DEFAULT_INGEST):
    """Σ n_TOA − DMX columns projected per window − scalars (= n_obs): design only."""
    n = 0
    for name in names:
        with np.load(Path(ingest_dir) / f"{name}.npz") as z:
            n += z["toas"].size
            if name not in epoch_cells:
                n -= int(z["is_dmx"].sum())
    return n - n_obs


def design(kf, n_rem):
    """The design arrays a simulation reads: obs dt/psr/h/err, A₀ and its eigen-split."""
    obs = kf.inp["obs"]
    A0 = np.asarray(kf.inp["accum0"][0])
    w, V = np.linalg.eigh(0.5 * (A0 + A0.T))
    return {
        **{k: jnp.asarray(obs[k]) for k in DESIGN_KEYS},
        "A0": jnp.asarray(A0),
        "A0_sqrt": jnp.asarray(V * np.sqrt(np.clip(w, 0.0, None))),
        "n_rem": int(n_rem),
        "Npsr": int(kf.Npsr),
    }


def _chol2(Q):
    """Lower Cholesky of a batch of 2×2 PSD matrices (…, 2, 2), clipped at 0."""
    l11 = jnp.sqrt(jnp.clip(Q[..., 0, 0], 0.0, None))
    l21 = jnp.where(l11 > 0, Q[..., 1, 0] / jnp.where(l11 > 0, l11, 1.0), 0.0)
    l22 = jnp.sqrt(jnp.clip(Q[..., 1, 1] - l21**2, 0.0, None))
    zero = jnp.zeros_like(l11)
    return jnp.stack([jnp.stack([l11, zero], -1), jnp.stack([l21, l22], -1)], -2)


def simulate(des, p, orf_sim, key):
    """One data set (y, b₀, c₀) at p = [log10 h_a, log10 γa, log10 σp (N), log10 γp (N)]."""
    N = des["Npsr"]
    ha, γa = 10.0 ** p[0], 10.0 ** p[1]
    σp2, γp = 10.0 ** (2 * p[2 : 2 + N]), 10.0 ** p[2 + N : 2 + 2 * N]
    σa2 = jk._compute_sigma_matrix(ha**2, γa, jnp.asarray(orf_sim))
    La = jnp.linalg.cholesky(σa2)
    _, P0 = jk._initialize_dynamic_kalman_filter(N, σa2, γa, σp2, γp)

    k0, k1, k2, k3, k4, k5 = jax.random.split(key, 6)
    n_obs = des["dt"].shape[0]
    # x₀ ~ N(0, P₀): P₀ is block-diagonal (GW r, GW a ∝ σa², spin φ, spin f), exact here
    z0 = jax.random.normal(k0, (4, N))
    r0 = jnp.sqrt(P0[0, 0]) * z0[0]
    a0 = (La / jnp.sqrt(2.0 * γa)) @ z0[1]
    φ0 = jnp.sqrt(P0[2 * N, 2 * N]) * z0[2]
    f0 = jnp.sqrt(σp2 / (2.0 * γp)) * z0[3]
    gw0 = jnp.stack([r0, a0], axis=1)  # (N, 2)
    sp0 = jnp.stack([φ0, f0], axis=1)

    zg = jax.random.normal(k1, (n_obs, N, 2))
    zs = jax.random.normal(k2, (n_obs, N, 2))
    ξ = jax.random.normal(k3, (n_obs,))
    dts = des["dt"].at[0].set(0.0)

    def F(x, γ, dt):
        f = -jnp.expm1(-γ * dt) / γ
        e = jnp.exp(-γ * dt)
        return jnp.stack([x[:, 0] + f * x[:, 1], e * x[:, 1]], axis=1)

    def step(carry, inp):
        gw, sp = carry
        dt, n, h, err, zgk, zsk, ξk = inp
        Lq_a = _chol2(get_Q_block(γa, dt))  # (2, 2)
        Lq_p = _chol2(jax.vmap(lambda g: get_Q_block(g, dt))(γp))  # (N, 2, 2)
        gw_new = F(gw, γa, dt) + La @ zgk @ Lq_a.T
        sp_new = F(sp, γp, dt) + jnp.sqrt(σp2)[:, None] * jnp.einsum(
            "nij,nj->ni", Lq_p, zsk
        )
        gw = jnp.where(dt > 0, gw_new, gw)
        sp = jnp.where(dt > 0, sp_new, sp)
        x4 = jnp.concatenate([gw[n], sp[n]])
        return (gw, sp), h @ x4 + err * ξk

    _, y = lax.scan(
        step, (gw0, sp0), (dts, des["psr"], des["h"], des["err"], zg, zs, ξ)
    )

    K = des["A0"].shape[0]
    ξK = jax.random.normal(k4, (K,))
    b0 = (des["A0_sqrt"] @ ξK)[:, None]
    c0 = ξK @ ξK + 2.0 * jax.random.gamma(k5, 0.5 * (des["n_rem"] - K))
    return y, b0, c0


def sim_inputs(base_inp, y, b0, c0):
    """A copy of the filter's inputs with the simulated (y, b₀, c₀) in place."""
    return dict(
        base_inp,
        obs=dict(base_inp["obs"], y=y),
        accum0=(base_inp["accum0"][0], b0, c0),
    )


def make_sim_fns(kf, des, batch_axis="draws"):
    """Jitted functions of the simulated data (y, b₀, c₀) as arguments.

    sim(p, orf_sim, key)             -> (y, b₀, c₀)
    G(P, y, b0, c0)                  -> ∂lnL/∂C at C = I for every row of P (vmapped)
    pgrad(p, Y, B0, C0)              -> ∂lnL/∂p at one p for a batch of data sets
    innov_c(p, orf, y)               -> Σ normalised innovations² (filter with m = 0,
                                        A₀ = I, b₀ = 0, c₀ = 0: c = −2 (lnL(y) − lnL(0)))
    """
    import union

    base = kf.inp
    N = kf.Npsr
    eye = jnp.eye(N, dtype=jnp.float64)

    def lnl(C, p, y, b0, c0):
        return union.array_loglike_sparse(p, dict(sim_inputs(base, y, b0, c0), orf=C))

    g_one = jax.grad(lnl)
    G = jax.jit(
        jax.vmap(lambda p, y, b0, c0: g_one(eye, p, y, b0, c0), (0, None, None, None))
    )
    pg_one = jax.grad(lnl, argnums=1)
    pgrad = jax.jit(
        jax.vmap(lambda p, y, b0, c0: pg_one(eye, p, y, b0, c0), (None, 0, 0, 0))
    )

    M_sum = base["obs"]["m"].shape[1]
    bare = dict(
        base,
        obs=dict(base["obs"], m=jnp.zeros_like(base["obs"]["m"])),
        accum0=(jnp.eye(M_sum), jnp.zeros((M_sum, 1)), jnp.float64(0.0)),
    )

    def innov_c(p, orf, y):
        def f(yy):
            inp = dict(bare, obs=dict(bare["obs"], y=yy), orf=orf)
            return union.array_loglike_sparse(p, inp)

        return -2.0 * (f(y) - f(jnp.zeros_like(y)))

    sim = jax.jit(lambda p, orf, key: simulate(des, p, orf, key))
    return {"sim": sim, "G": G, "pgrad": pgrad, "innov_c": jax.jit(innov_c)}


def epoch_cells():
    import common

    return json.loads(common.EPOCH_RULE.read_text())["needs_epoch_cells"]
