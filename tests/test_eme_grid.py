"""冻结基线等价、相位连续性和留出访问控制的确定性检查。"""
import numpy as np
import pytest

from eme_bridge.receiver import BoundaryReceiver
from eme_frequency.grid import GridReceiver
from eme_frequency.replay import dataset, turns


def test_same_span_and_phase():
    m = GridReceiver(50, .5)
    old = BoundaryReceiver(50, .5, strength=.5)
    assert m.model.freq.shape==(161,)
    for key in ("freq", "logprior", "rotate", "restore"):
        np.testing.assert_allclose(getattr(m.model, key)[..., ::5], getattr(old.model, key), atol=1e-13)
    assert m.step_hz==.9765625
    z = turns(4, 50, 2, 3.125).ravel()
    f = np.angle(z[1:]*z[:-1].conj())*50000/(2*np.pi)
    np.testing.assert_allclose(f[:2048], 3.125, atol=1e-9)
    np.testing.assert_allclose(f[2048:], -3.125, atol=1e-9)


def test_old_path_and_failed_input():
    device = GridReceiver(50, .25, factor=1)
    original = BoundaryReceiver(50, .25, strength=.5)
    x = np.sign(np.cos(np.arange(224)**2))
    y = np.exp(.04j*np.arange(1024))*np.cos(.07*np.arange(1024)**2)
    for samples in (y, y*1j):
        a, info = device.step(samples, x)
        b, ref = original.step(samples, x)
        np.testing.assert_array_equal(a, b)
        assert info["hz"]==ref["hz"]
    with pytest.raises(ValueError):
        device.step(y, np.zeros(224))
    with pytest.raises(ValueError):
        GridReceiver(50, .25, factor=0)
    with pytest.raises(ValueError):
        dataset("11_30_02")
