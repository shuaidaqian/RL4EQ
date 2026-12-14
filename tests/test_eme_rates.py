"""三种原生符号率与功率递推的确定性检查。"""
import numpy as np
import pytest

from measured_eme.blocks import BlockReceiver, Layout, statistics, partial
from measured_eme.observations import DATA
from measured_eme.rates import acquisition_noise
from measured_eme.receiver import HZ, N


@pytest.mark.parametrize("rate", [10, 20, 40])
def test_physical_support_and_time(rate):
    length = round(11.6*rate)+1
    with np.load(DATA/("maps.npz" if rate == 10 else "fast.npz")) as maps:
        w = maps["train_q1" if rate == 10 else f"train_{rate}_q1"]
    assert w.shape == (length, len(HZ))
    assert w.min() >= 0
    assert np.isclose(w.sum(), 1)
    layout = Layout.clusters(4)
    r = BlockReceiver(layout, w, "joint", False, .2, rate=rate)
    expected = w @ np.exp(2j*np.pi*256*HZ/(1000*rate))
    np.testing.assert_allclose(r.kernels[False][0][1,0], expected, atol=1e-14)
    for m in ("flat", "exp", "product", "joint"):
        assert np.isclose(statistics(w, m).sum(), 1)
    _, mat = partial(np.ones(len(layout.pilots)), layout.pilots, length)
    assert mat.shape == (224, length)
    # 长时延下应保留前一簇的已知符号。
    if rate == 40:
        assert mat[56,256] == 1


def test_power_uses_only_previous_pilots():
    layout = Layout.clusters(4)
    x = np.sign(np.cos(np.arange(N)**2))
    y = x*(.6+.8j)
    with np.load(DATA/"maps.npz") as maps:
        w = maps["train_q2"]
    pilot = x[layout.pilots]
    static = BlockReceiver(layout, w, "joint", False, .2)
    a, b = [BlockReceiver(layout, w, "joint", "power", .2) for _ in range(2)]
    np.testing.assert_allclose(a.step(y, pilot)[0], static.step(y, pilot)[0], atol=1e-10)
    y[layout.data] *= -1j
    b.step(y, pilot)
    np.testing.assert_allclose(a.power, b.power)
    assert (a.power >= .05*a.anchor).all()
    assert not np.allclose(a.power, a.anchor)
    assert not a.previous
    with pytest.raises(ValueError):
        acquisition_noise(np.ones(N), y, 117)
