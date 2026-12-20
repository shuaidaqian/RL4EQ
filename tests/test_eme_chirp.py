"""用确定性稀疏时变信道验证调频序列方向、缺口隔离和重放。"""
import numpy as np
import pytest

from eme_chirp.estimate import Bands, coefficients, gaps, interpolate, reconstruct, trajectory
from eme_chirp.extract import key, SOURCE, OUTPUT, read
from eme_chirp.geometry import configuration
from eme_chirp.replay import OFFSETS, HOP, WEIGHTS, propagate
from eme_chirp.source import RATE, STEP, TAPS, ideal


def test_independent_geometry():
    data = read(OUTPUT)
    groups = read(SOURCE)
    dev, test = groups["development"], groups["evaluation"]
    assert len(dev) == 1 and len(test) == 6 and not set(dev).intersection(test)
    for stamp in dev+test:
        cfg = configuration(data["table"], stamp)
        np.testing.assert_allclose(list(cfg.values()), list(data["configs"][stamp].values()))
        assert 0 < cfg["span_hz"]/2+1 < 14 < STEP/2
        assert len(key(stamp)) == 15


def test_known_delays_multiple_complex_frequencies():
    b = Bands(RATE, 1, 10.)
    start = 3*RATE
    lag = np.array([0, 1, 34, 289, 580])
    gains = np.array([1., 1j, .5+.2j, -.2j, -.1])
    f = np.rint(lag*STEP) - lag*STEP + np.array([1, -4, 6, -1, 3])
    t = np.arange(RATE)
    x = ideal(t[:, None]+start-lag)
    expected = gains*np.exp((2j*np.pi/RATE)*t[:, None]*f)
    z = (x*expected).sum(1)*ideal(t+start).conj()
    c = coefficients(z, b)
    np.testing.assert_allclose(reconstruct(c, b), z, atol=1e-9)
    h = trajectory(c, b, start)
    np.testing.assert_allclose(h[:, lag], expected[::HOP], atol=2e-10)
    gb = Bands(RATE, 2, 10.)
    np.testing.assert_allclose(reconstruct(coefficients(z[::2], gb), gb, shift=1), z[1::2], atol=1e-9)
    tx = ideal(start+np.arange(10*HOP-TAPS+1, 90*HOP))
    printout = propagate(h, 10*HOP, tx)
    np.testing.assert_allclose(printout, (x*expected).sum(1)[10*HOP:90*HOP], atol=1e-7)
    with pytest.raises(ValueError):
        propagate(h, 0, tx)


def test_weights_and_guarded_gaps():
    assert WEIGHTS.shape == (len(OFFSETS), HOP)
    np.testing.assert_allclose(WEIGHTS.sum(0), 1.)
    np.testing.assert_allclose(WEIGHTS.T @ OFFSETS, np.arange(HOP)/HOP, atol=1e-13)
    mask, inner = gaps(RATE)
    assert inner.sum() == 500 and mask.sum() == 580
    for i in range(-4, 5):
        assert mask[np.flatnonzero(inner)+i].all()
    z = np.exp((2j*np.pi*43/RATE)*np.arange(RATE))
    with pytest.raises(ValueError, match="遮蔽"):
        interpolate(z, mask, Bands(RATE, 1, 10.))
    pred, trace, _ = interpolate(np.where(mask, 0., z), mask, Bands(RATE, 1, 10.))
    assert trace[-1] < trace[0] and np.isfinite(pred).all()
