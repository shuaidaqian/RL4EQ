"""检查紧凑导频推断、标签接口和跨帧提交。"""
import numpy as np
import pytest

from eme_compact.receiver import CompactReceiver
from eme_frequency.grid import GridReceiver
from eme_soft.online import Setting


def signals():
    t = np.arange(1024)
    return np.exp(1j*t*.05)+.6*np.sin(t*.11), np.where(np.arange(224)%7 < 3, 1., -1.)


@pytest.mark.parametrize("rate", [10, 20, 40, 50])
def test_frequency_agrees_with_full_posterior(rate):
    old = GridReceiver(rate, .8, factor=rate//10)
    new = CompactReceiver(rate, .8)
    f = new.frequency
    assert f.time.shape[1] < len(old.model.freq)
    np.testing.assert_allclose(f.time @ f.spectrum, old.model.rotate, atol=2e-12)
    y, k = signals()
    for i in range(3):
        args = (np.roll(y, i*53), np.roll(k, i*5))
        a, b = old.model.update(*args), f.update(*args)
        np.testing.assert_allclose(a.weight, b.weight, atol=2e-11)
        assert abs(a.hz-b.hz) < 1e-9
        assert np.array_equal(a.known, b.known)


def test_transaction_and_label_isolation(monkeypatch):
    y, k = signals()
    m = CompactReceiver(50, .8, Setting(rank=2, steps=1))
    with pytest.raises(ValueError):
        m.step(y, np.ones(1024))
    z, info = m.step(y, k)
    assert z.shape == (768,) and not info["history"] and not info["propagated"]
    edge, tail, slow = m.refiner.edge, m.previous, m.model.weight
    with monkeypatch.context() as ctx:
        def fail(*args, **kwargs):
            raise ArithmeticError("模拟检测失败")
        ctx.setattr("eme_compact.receiver.detect", fail)
        with pytest.raises(ArithmeticError):
            m.step(y*1j, k)
    assert m.model.weight is slow and m.previous is tail and m.refiner.edge is edge
    assert m.refiner.pending is None
    _, info = m.step(y, k)
    assert info["history"] and info["propagated"]
    m.reset()
    assert m.previous is m.refiner.edge is m.model.weight is None
    np.testing.assert_allclose(m.step(y, k)[0], z)
