"""确定性核验。无需加载六次原始接收，禁止预抽取验证载荷。"""
from ctypes.util import find_library
import os

import numpy as np
import pytest

from eme_direct.analysis import DTYPE, details, recovery, verify
from eme_direct.receiver import manual
from eme_direct.run import PLAN, RATE, SOURCE, pair, read, submit
from eme_native.build import LIBRARY


def test_design_and_phase_boundary():
    p = read(PLAN)
    assert len(read(SOURCE)["evaluation"])*p["repeats"] == len(set(p["seeds"])) == 12
    assert p["frames"] == 1000 and p["acquisition"] == 5 and len(p["arms"]) == 9
    x = np.ones(1024*1005, complex)*(1-.4j)
    for delta in p["delta_hz"]:
        a, b = pair(p, x, delta)
        assert np.array_equal(a[:499], b[:499])
        assert np.array_equal(a[499, :513], b[499, :513])
        np.testing.assert_allclose(abs(a), abs(b))
        hz = np.angle(b.ravel()[1:]*b.ravel()[:-1].conj())*RATE/(2*np.pi)
        np.testing.assert_allclose(hz[499*1024+512:], delta, atol=2e-8)


def test_censoring_and_natural_trajectory_difference():
    p = read(PLAN)
    d = np.zeros((2, 4, 2, 9, 1000), DTYPE)
    for i, opts in enumerate(p["arms"].values()):
        d["beta"][..., i, :] = opts.get("strength", .5)
    d["hz"] = .9*np.sin(np.arange(1000)*.023)
    d["hz"][0, :, 1, :, 510:] += 7.
    d["hz"][1, :, 1, :, 565:] -= 7.
    verify(p, d)
    wait, _ = recovery(p, d)
    assert (wait[0] == 2).all() and (wait[1] == 13).all()
    d["hz"][1, :, 1, :, 565:570] += 7.
    info = details(p, d)
    assert info["combine"]["wait"] == 8.
    assert info["combine"]["censored"] == 4
    d["hz"][0, 0, 1, 0, 498] += .2
    with pytest.raises(ValueError, match="共同前缀"):
        verify(p, d)


def test_manual_has_identical_components():
    fitted, lag = manual()
    np.testing.assert_array_equal(fitted.prior[0], fitted.prior[1])
    np.testing.assert_array_equal(lag[0], lag[1])
    v = fitted.prior[0].sum(1)
    np.testing.assert_allclose(v[50]/v[0], np.exp(-1.))


@pytest.mark.skipif(not LIBRARY.exists() or not (os.getenv("EME_FFTW") or find_library("fftw3")),
                    reason="缺少原生内核")
def test_receiver_process_accepts_no_data_labels():
    p = read(PLAN)
    y = np.exp(.013j*np.arange(2048)**2).reshape(2, 1024)
    k = np.where(y[:, :224].real > 0, 1., -1.)
    with pytest.raises(ValueError):
        submit(p["arms"], 17., .3, y, np.ones((2, 1024)))
    packed, d = submit(p["arms"], 17., .3, y, k)
    assert packed.shape == (9, 2, 96) and d.shape == (9, 2)
    assert d["residual"].max() < 1.05e-5
