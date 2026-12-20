"""用确定性波形检查几何、频率矩、配对控制和首次决策。"""
from ctypes.util import find_library
import os

import numpy as np
import pytest

from eme_geometry.law import learn
from eme_high.run import PLAN, assignments, decisions, read, span
from eme_high.receiver import create, parameters
from eme_native.build import LIBRARY


def test_protocol_and_offline_controls():
    p = read(PLAN)
    jobs = assignments(p)
    assert len(jobs) == len({x[0] for x in jobs}) == 64
    assert len({x[1] for x in jobs}) == 32
    assert len(p["snrs"]) + len(p["contrasts"]) == 9
    assert p["early_window"] == 5 and p["late_window"] == 80
    for site in p["stations"]:
        hz = span(site)
        a, x = parameters(hz)
        b, y = parameters(hz, product=True)
        assert a.rank == b.rank == 2
        np.testing.assert_allclose(a.prior.sum(-1), b.prior.sum(-1), atol=1e-13)
        np.testing.assert_allclose(a.prior.sum(1), b.prior.sum(1), atol=1e-13)
        np.testing.assert_allclose(x.sum(1), y.sum(1), atol=1e-13)
        assert not np.allclose(x, y)
        m = learn(50, hz, True)
        t = np.arange(4)*256 + 27.5
        dev = create(hz, .3, p["arms"]["product"], native=False)
        np.testing.assert_allclose(b.obs, m.correlation(t[:, None]-t)[..., dev.model.visible])


def test_local_resets_all_state():
    p = read(PLAN)
    hz = span("late")
    t = np.arange(1024)
    y = np.sin(t*.312)*np.exp(1j*.033*t*t)
    k = np.where(np.sin(t[:224])>0, 1., -1.)
    local = create(hz, .4, p["arms"]["local"], native=False)
    combine = create(hz, .4, p["arms"]["combine"], native=False)
    first = combine.step(y, k)[0]
    local.step(y*1j, -k)
    np.testing.assert_array_equal(first, local.step(y, k)[0])


@pytest.mark.skipif(not LIBRARY.exists() or not (os.getenv("EME_FFTW") or find_library("fftw3")),
                    reason="缺少原生内核")
def test_counterfactuals_on_deterministic_input():
    p = read(PLAN)
    ix = list(p["arms"]).index
    y = np.exp(1j*.032*np.arange(3072)**2).reshape(3, -1)
    k = np.where(y.real[:, :224] > 0, 1., -1.)
    results = decisions(span("ata1"), .37, p["arms"], y, k)
    for name in ("local", "post", "online"):
        np.testing.assert_array_equal(results[ix(name)][0][0], results[ix("combine")][0][0])
    for name in ("post", "online"):
        np.testing.assert_array_equal(results[ix(name)][1]["hz"], results[ix("point")][1]["hz"])
