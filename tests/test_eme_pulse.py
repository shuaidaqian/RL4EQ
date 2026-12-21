"""一阶相关的能量、边界时刻、退化路径及在线状态隔离。"""
import os
import numpy as np
import pytest

from eme_pulse.receiver import build, design, factor, learned_rho, mix, ratio
from eme_tracks.train import fit


def test_marginal_and_support():
    a = ratio(learned_rho())
    assert abs(a/(1.+a*a)-learned_rho()) < 1e-14
    p = fit(16.).fitted.prior[0].sum(1)
    q = p*factor(p, a)
    effective = mix(q, a, variance=True)
    assert q[-1] == 0.
    np.testing.assert_allclose(p[:-1], effective[:-1], rtol=1e-12)
    assert 0 < 1-effective.sum() < 1e-5
    assert abs(q.sum()-effective.sum()) < 1e-13
    with pytest.raises(ValueError):
        ratio(.5)
    with pytest.raises(ValueError):
        factor(np.array([1., 0.]), a)


def test_regression_matches_physical_convolution_at_frame_start_and_end():
    a = ratio(.25)
    m = np.zeros(1620)
    m[:1024] = np.sin(np.arange(1024)*.23)
    m[-580:] = np.cos(np.arange(580)*.32)
    g = np.exp(1j*np.arange(581)*.08)
    g[-1] = 0.
    h = mix(g, a)
    for t in (0, 1, 200, 579, 580, 581, 1023):
        k = t-np.arange(581)
        np.testing.assert_allclose(m[k] @ h, design(m, a)[k] @ g, atol=1e-12)


@pytest.mark.skipif(not os.getenv("EME_FFTW"), reason="需要已编译的原生核和 FFTW")
def test_degenerate_and_state_isolation():
    normal = fit(8.).receiver(.5, method="combine", native=True)
    zero = build("track", 8., .5, rho=0.)
    pulse = build("track", 8., .5, rho=learned_rho())
    x = np.where(np.arange(224) % 3, 1., -1.)
    y = np.exp(1j*.457*np.arange(1024))
    for i in (1, 2):
        np.testing.assert_array_equal(normal.step(y*i, x)[0], zero.step(y*i, x)[0])
    first = pulse.step(y, x)[0]
    assert pulse.latent is not None
    old = pulse.latent
    with pytest.raises(ValueError):
        pulse.step(y, x[:-1])
    assert pulse.latent is old and pulse.pending_latent is None
    pulse.reset()
    assert pulse.latent is None and pulse.refiner.edge is None
    np.testing.assert_array_equal(first, pulse.step(y, x)[0])
