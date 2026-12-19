"""原生动态库可选。默认验证代数等价性，具备本机库时另测实际求解与帧间边界。"""
import os
from ctypes.util import find_library
import numpy as np
import pytest

from eme_native.build import LIBRARY
from eme_native.receiver import NativeReceiver, CompactReceiver, posterior_blocks
from eme_soft.online import Setting


needs_kernel = pytest.mark.skipif(
    not LIBRARY.is_file() or not (os.getenv("EME_FFTW") or find_library("fftw3")),
    reason="需先编译并提供 FFTW3 接口")


@pytest.mark.parametrize("rank", [2, 4])
def test_blocks(rank):
    t = np.arange(6*rank*rank).reshape(6, rank, rank)
    def gram(z):
        return z @ z.conj().swapaxes(-1,-2)
    root = np.exp(.12j*t)*np.cos(.74*t)
    root[0] = 0
    diag = gram(np.sin(t*.03)+1j*np.cos(t*.09))
    cov = gram(root)
    a = np.eye(rank)+root.conj().swapaxes(-1,-2) @ diag @ root
    ref = root @ np.linalg.solve(a, root.conj().swapaxes(-1,-2))
    np.testing.assert_allclose(posterior_blocks(cov, diag), ref, atol=1e-12)


@needs_kernel
@pytest.mark.parametrize("rate", [10, 20, 40, 50])
def test_native_reference(rate):
    a = NativeReceiver(rate, .43)
    b = CompactReceiver(rate, .43)
    t, u = np.arange(1024), np.arange(224)
    for i in range(3):
        y = np.sin(t*t*.043+i) + .9j*np.cos(t*t*.071-i)
        pilot = np.where(np.cos((u+3*i)**2*.14) > 0, 1., -1.)
        z, d = a.step(y, pilot)
        x, e = b.step(y, pilot)
        np.testing.assert_allclose(a.model.weight, b.model.weight, atol=2e-11)
        np.testing.assert_allclose(z, x, atol=2e-6)
        np.testing.assert_allclose(a.refiner.edge.mean, b.refiner.edge.mean, atol=2e-6)
        np.testing.assert_allclose(a.refiner.edge.variance, b.refiner.edge.variance, atol=2e-7)
        assert d["history"] == e["history"] and d["residual"] <= 1.05e-5
    a.reset()
    assert a.model.weight is a.refiner.edge is a.previous is None


@needs_kernel
def test_native_rollback(monkeypatch):
    m = NativeReceiver(50, .35)
    y = np.exp(.002j*np.arange(1024)**2)
    p = np.sign(np.cos(.5*np.arange(224)))
    with pytest.raises(ValueError):
        NativeReceiver(50, .35, Setting(rank=3))
    with pytest.raises(ValueError):
        m.step(y, np.ones(1024))
    with pytest.raises(ValueError):
        m.kernel.detect(np.ones((1024,2)), np.ones((581,2)), y, np.ones(1024), p)
    m.step(y, p)
    tail, edge, weights = m.previous, m.refiner.edge, m.model.weight
    def fail(*args):
        raise ArithmeticError
    monkeypatch.setattr(m.kernel, "detect", fail)
    with pytest.raises(ArithmeticError):
        m.step(y*1j, p)
    assert m.previous is tail and m.refiner.edge is edge and m.model.weight is weights
    assert m.refiner.pending is None
