"""Task 3.2's simulator on a 3-pulsar subset of the real design (CPU, minutes).

Needs the gitignored ingest caches (set NG15_INGEST_DIR); skipped where they are absent.

- (iii) the simulated path reads no real-data array: with y, b₀ and c₀ poisoned with NaN
  in the filter's inputs, the simulations are bit-identical and finite;
- the simulated data's normalised innovations under the filter (timing model removed,
  β = 0 in the simulation) have variance 1, for CURN and for HD;
- the remainder draw has the design's A₀ as its covariance (b₀ moments).
"""

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import orf_gradient as og  # noqa: E402

NAMES = ["B1855+09", "J1012+5307", "J1909-3744"]
EPOCH = {"J1012+5307"}

pytestmark = pytest.mark.skipif(
    not all((og.DEFAULT_INGEST / f"{n}.npz").exists() for n in NAMES),
    reason="NG15 narrowband ingest caches not present",
)


@pytest.fixture(scope="module")
def setup():
    import jax.numpy as jnp

    import simulate as sm

    kf = og.build_filter(names=NAMES, epoch_cells=EPOCH)
    n_rem = sm.n_remainder(NAMES, EPOCH, kf.n_obs)
    des = sm.design(kf, n_rem)
    p = jnp.asarray(
        np.concatenate([[-14.0, -8.5], [-14.0, -13.5, -14.5], [-9.0, -8.0, -9.5]])
    )
    return sm, kf, des, sm.make_sim_fns(kf, des), p


def test_no_real_data_read(setup):
    import jax
    import jax.numpy as jnp

    sm, kf, des, fns, p = setup
    bad = copy.copy(kf)
    obs = dict(kf.inp["obs"], y=jnp.full_like(kf.inp["obs"]["y"], jnp.nan))
    A0, b0, _ = kf.inp["accum0"]
    bad.inp = dict(
        kf.inp, obs=obs, accum0=(A0, jnp.full_like(b0, jnp.nan), jnp.float64(jnp.nan))
    )
    des_bad = sm.design(bad, des["n_rem"])
    assert set(des_bad) == set(des)
    key = jax.random.PRNGKey(7)
    orf = np.asarray(kf.inp["orf"])
    a = sm.simulate(des, p, orf, key)
    b = sm.simulate(des_bad, p, orf, key)
    for u, v in zip(a, b):
        assert np.all(np.isfinite(np.asarray(u)))
        assert np.array_equal(np.asarray(u), np.asarray(v))


@pytest.mark.parametrize("which", ["curn", "hd"])
def test_innovations_unit_variance(setup, which):
    import jax

    sm, kf, des, fns, p = setup
    orf = np.eye(kf.Npsr) if which == "curn" else np.asarray(kf.inp["orf"])
    n_sim = 20
    c = []
    for k in range(n_sim):
        y, _, _ = fns["sim"](p, orf, jax.random.PRNGKey(100 + k))
        c.append(float(fns["innov_c"](p, orf, y)))
    var = np.mean(c) / kf.n_obs
    se = np.sqrt(2.0 / (n_sim * kf.n_obs))
    assert abs(var - 1.0) <= 4 * se, (var, se)


def test_remainder_covariance(setup):
    import jax

    sm, kf, des, fns, p = setup
    keys = jax.random.split(jax.random.PRNGKey(3), 400)
    b0 = np.array(
        [np.asarray(fns["sim"](p, np.eye(kf.Npsr), k)[1])[:, 0] for k in keys]
    )
    A0 = np.asarray(des["A0"])
    w, V = np.linalg.eigh(A0)
    keep = w > 1e-3
    u = (b0 @ V[:, keep]) / np.sqrt(w[keep])
    var = u.var(axis=0, ddof=1)
    assert keep.sum() >= 5
    assert np.all(np.abs(var - 1.0) <= 5 * np.sqrt(2.0 / len(keys))), var
