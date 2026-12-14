"""Unit checks for Phase 4's conversions (tasks 4.3, 4.4); CPU only, no data files needed.

PYTHONPATH=$PWD/python python -m pytest workflows/ng15_nb/stat -q
"""

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import amplitude as amp  # noqa: E402
import discovery_lnl as dl  # noqa: E402

RNG = np.random.default_rng(20261214)
N = 4


def random_sites(n_draw=5):
    return {
        "gw_log10_pivot_psd": RNG.uniform(-13, -3, n_draw),
        "gw_log10_gamma_a": RNG.uniform(-11, -7, n_draw),
        "log10_sigma_p": RNG.uniform(-22, -10, (n_draw, N)),
        "log10_gamma_p": RNG.uniform(-12, -4, (n_draw, N)),
    }


def test_pivot_ha_inverse():
    s = random_sites(50)
    pv, ga = s["gw_log10_pivot_psd"], s["gw_log10_gamma_a"]
    back = amp.log10_pivot_from_ha(amp.ou_psd.log10_ha_from_pivot(pv, ga), ga)
    assert np.max(np.abs(back - pv)) < 1e-12


def test_onesided_at_pivot_is_pivot_plus_log10_2():
    s = random_sites(50)
    pv, ga = s["gw_log10_pivot_psd"], s["gw_log10_gamma_a"]
    one = np.log10(amp.ou_psd.gw_psd_onesided(amp.PIVOT_F_HZ, pv, ga))
    assert np.max(np.abs(one - (pv + amp.LOG10_2))) < 1e-12


def test_powerlaw_matches_textbook_hc():
    # S(f) = h_c(f)^2 / (12 π² f³) with h_c = A (f / f_yr)^((3 − γ)/2).
    f, log10_a, g = 3e-9, math.log10(2.4e-15), 13.0 / 3.0
    hc = 2.4e-15 * (f / amp.FYR) ** ((3.0 - g) / 2.0)
    ref = hc**2 / (12.0 * math.pi**2 * f**3)
    assert abs(amp.pl_psd_onesided(f, log10_a, g) / ref - 1.0) < 1e-12


def test_mapping_round_trip_and_sigma_r():
    s = random_sites()
    lf0 = np.log10(RNG.uniform(30.0, 700.0, N))
    rt = dl.round_trip(s, lf0)
    assert max(rt.values()) <= dl.ROUND_TRIP_TOL
    dp = dl.sites_to_discovery_params(s, lf0)
    p = dl.discovery_params_to_argus(dp, lf0)
    assert p.shape == (5, 2 + 2 * N)
    np.testing.assert_array_equal(p[:, 2 : 2 + N], s["log10_sigma_p"] - lf0 + lf0)
    np.testing.assert_array_equal(p[:, 2 + N :], s["log10_gamma_p"])
    np.testing.assert_array_equal(p[:, 1], s["gw_log10_gamma_a"])
    np.testing.assert_allclose(dp["red_noise_log10_sigma_r"], s["log10_sigma_p"] - lf0)
