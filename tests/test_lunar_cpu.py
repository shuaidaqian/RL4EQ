"""比较双系数原生循环和封存结果的逐次迭代、软输出与状态。"""
import os

import numpy as np
import pytest

from lunar_cpu.build import LIBRARY
from lunar_cpu.receiver import CPU
from lunar_transition import Offline
from eme_transfer.run import BUNDLE

pytestmark = pytest.mark.skipif(
    not os.environ.get("EME_FFTW") or not LIBRARY.exists(), reason="需独立的本机单核库和 FFTW3"
)


def waves():
    n = np.arange(1024)
    for i in range(5):
        y = (.4+.001*n)*np.exp(.79j*n**2+.04j*i*n)+.15*np.exp(-.23j*n**2)
        p = np.sign(np.cos(.17*np.arange(224)**2+.53*i))
        yield y, p


@pytest.mark.parametrize("noise,span", [(1., 12.), (.27, 7.9), (.1, 4.1), (.06, 23.5)])
def test_reference(noise, span):
    bundle = Offline.load(BUNDLE).project(span)
    ref, fast = bundle.receiver(noise), CPU(bundle, noise)
    for y, p in waves():
        a, u = ref.step(y, p)
        b, v = fast.step(y, p)
        assert u["strength"] == v["strength"]
        np.testing.assert_array_equal(u["iterations"], v["iterations"])
        np.testing.assert_allclose(a, b, atol=1e-7, rtol=1e-8)
        np.testing.assert_array_equal(a > 0, b > 0)
        # 软尾是软输出的非线性函数，按与软输出相同的绝对误差检查。
        np.testing.assert_allclose(ref.previous, fast.previous, atol=1e-7, rtol=1e-8)
        for x, z in ((ref.message.mean, fast.message.mean),
                     (ref.message.variance, fast.message.variance),
                     (ref.refiner.edge.mean, fast.refiner.edge.mean),
                     (ref.model.weight, fast.model.weight)):
            np.testing.assert_allclose(x, z, rtol=1e-8, atol=1e-9)


def test_fast_reset_and_guard():
    bundle = Offline.load(BUNDLE).project(13.)
    device = CPU(bundle, .3, steps=2, spectral=True, tol=.01)
    y, p = next(waves())
    before = device.step(y, p)[0]
    state = device.message
    with pytest.raises(ValueError):
        device.step(y, p[:-1])
    assert device.message is state
    device.step(y*1j, p)
    device.reset()
    assert np.array_equal(before, device.step(y, p)[0])
    for kw in (dict(steps=0), dict(rounds=-1), dict(steps=4), dict(tol=.01), dict(spectral=True, tol=.3)):
        with pytest.raises(ValueError):
            CPU(bundle, .3, **kw)


def test_unchanged_gain_approximation():
    from dataclasses import replace
    from eme_reliability.readout import Capture
    from eme_native.kernel import Kernel
    from lunar_fast.receiver import refine

    bundle = Offline.load(BUNDLE).project(9.)
    fast = CPU(bundle, .27, steps=2, spectral=True, tol=.01)
    reference = bundle.receiver(.27)
    reference.config = replace(reference.config, steps=2)
    reference.kernel = Capture(Kernel(581, 2, .01), reference.gram,
                               reference.layout.data, reference.kernel.alpha)

    def spectral(rx, pilots):
        reference.kernel.round = 0
        z, info = reference._regression(rx, pilots)
        out, _, err = refine(reference.kernel.inner, reference.kernel.record,
                             reference.layout.data, 2, .5)
        reference.outputs = np.stack((z[reference.layout.data], out))
        assert err <= .0105
        return z, info

    reference._estimate = spectral
    for y, p in waves():
        a, _ = reference.step(y, p)
        b, _ = fast.step(y, p)
        np.testing.assert_allclose(a, b, atol=1e-7, rtol=1e-8)
