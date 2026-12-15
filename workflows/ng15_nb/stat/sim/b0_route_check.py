#!/usr/bin/env python
"""Check (i) diagnostic: how the remainder b₀ is drawn moves the flat-γp score's mean.

    JAX_PLATFORMS=cpu python workflows/ng15_nb/stat/sim/b0_route_check.py J1802-2124 0 0 400

One pulsar at one probe draw, `nsim` data sets from `simulate.py`. The filter's gradient is
taken twice on the same scalars y: once with the simulator's b₀, c₀ (A₀'s eigen-split,
b₀ = V√w ξ), once with b₀, c₀ from `compress.compress_pulsar` (unchanged) applied to fresh
white-noise TOAs (the compression's N), which is the arithmetic path real data take. Both
are N(0, A₀) in exact arithmetic. A₀'s eigenvalues reach far below float64 resolution of
its largest (J1802−2124: 5e-18 against 0.77), so the two routes differ only in directions
float64 cannot resolve. If the γp score's mean moves between them by more than its Monte
Carlo error, that coordinate's check (i) result is set by float64 rounding, not by the
model. Writes `results/stat/null/b0_route_<pulsar>.json`. CPU.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import orf_gradient as og  # noqa: E402  (puts compression/ and single_psr/ on sys.path)
import simulate as sm  # noqa: E402

import common  # noqa: E402
import compress  # noqa: E402
import ingest  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402


def main(name, c, d, nsim):
    import union

    names = common.pulsars()
    n, N = names.index(name), len(names)
    P, _ = og.load_draws()
    p = P[c, d]
    p1 = jnp.asarray([p[0], p[1], p[2 + n], p[2 + N + n]])
    ec = set(sm.epoch_cells())
    kf = og.build_filter(names=[name], epoch_cells=ec)
    des = sm.design(kf, sm.n_remainder([name], ec, kf.n_obs))
    f = sm.make_sim_fns(kf, des)
    A0 = np.asarray(kf.inp["accum0"][0])
    cache = ingest.load(og.DEFAULT_INGEST / f"{name}.npz")
    pe = name in ec
    ref = compress.compress_pulsar(cache, per_epoch=pe)
    assert np.array_equal(ref["accum0"][0], A0)
    cells = [np.nonzero(ref["cell"] == k)[0] for k in np.unique(ref["cell"])]
    Ls = [
        compress._noise_cholesky(
            cache["white_var"][i], cache["ecorr_epoch"][i], cache["ecorr_var"]
        )
        for i in cells
    ]
    rng = np.random.default_rng(3)

    def lnl(q, y, b0, c0):
        return union.array_loglike_sparse(q, sm.sim_inputs(kf.inp, y, b0, c0))

    pg = jax.jit(jax.grad(lnl))
    ga, gb = [], []
    for k in jax.random.split(jax.random.PRNGKey(11), nsim):
        y, b0, c0 = f["sim"](p1, np.eye(1), k)
        ga.append(np.asarray(pg(p1, y, b0, c0)))
        z = np.zeros(cache["toas"].size)
        for i, L in zip(cells, Ls):
            z[i] = L @ rng.standard_normal(i.size)
        comp = compress.compress_pulsar(dict(cache, residuals=z), per_epoch=pe)
        gb.append(
            np.asarray(pg(p1, y, jnp.asarray(comp["accum0"][1]), comp["accum0"][2]))
        )

    def stats(g):
        g = np.array(g)
        return {
            "mean": g.mean(0).tolist(),
            "sd": g.std(0, ddof=1).tolist(),
            "t": (g.mean(0) / g.std(0, ddof=1) * np.sqrt(nsim)).tolist(),
        }

    out = {
        "pulsar": name,
        "draw": [c, d],
        "p": np.asarray(p1).tolist(),
        "coordinates": ["log10_ha", "log10_gamma_a", "log10_sigma_p", "log10_gamma_p"],
        "n_sim": nsim,
        "A0_eigenvalues": np.linalg.eigvalsh(A0).tolist(),
        "b0_eigen_split": stats(ga),
        "b0_recompressed_white_noise": stats(gb),
    }
    path = og.WF / f"results/stat/null/b0_route_{name}.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], int(a[1]), int(a[2]), int(a[3]))
