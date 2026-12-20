"""条件高斯导频预测的直接公式、复数方向与状态隔离。"""
from ctypes.util import find_library
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import solve_triangular

from eme_bridge.receiver import Edge, condition as block_condition
from eme_geometry.law import learn
from eme_predict.pilot import condition, whitened_scores
from eme_predict.receiver import Receiver, lag_table
from eme_stream.replay import MODELS
from lunar_eq import Fitted, Receiver as Base
from lunar_eq.build import LIBRARY, SIX


def example():
    t = np.arange(1024)
    return np.exp(.017j*t**2) + .12*np.cos(.15*t), np.where(np.sin(np.arange(224)*.87)<0, -1., 1.)


@pytest.mark.parametrize("rate", (10, 50))
def test_projection_matches_full_five_time_joint_distribution(rate):
    fit = Fitted.load(MODELS / f"r{rate}.npz")
    a = Receiver(fit, .4)
    m = a.model
    pred = a.prediction
    power = m.w[0].sum(-1)
    edge = Edge(np.sqrt(power)*(.6-.8j), .22*power, power)
    mu, cov = condition(pred.power, pred.obs, pred.cross, edge, m.visible, .5)
    centers = m.positions.reshape(4, -1).mean(-1)
    knots = np.r_[0, centers]
    joint = learn(rate, fit.span_hz).correlation(knots[:, None]-knots)
    for q in range(2):
        u, v = block_condition(joint[q].transpose(2, 0, 1), np.eye(5)[0], edge, .5)
        np.testing.assert_allclose(u[m.visible, 1:].T, mu[q], atol=1e-13)
        np.testing.assert_allclose(v[m.visible, 1:, 1:].transpose(1, 2, 0), cov[q], atol=1e-13)
        assert np.linalg.eigvalsh(cov[q].transpose(2, 0, 1)).min() > -1e-12


def test_compact_score_matches_full_rotation_and_residual():
    fitted = Fitted.load(MODELS / "r50.npz")
    a = Receiver(fitted, .2)
    p, m = a.prediction, a.model
    rx, k = example()
    a.step(rx, k)
    original = m.weight.copy()
    known = np.zeros(1025)
    known[m.positions] = k
    c, v, mu = p.parameters(known, k, a.refiner.edge)
    assert np.all(v >= m.noise)
    full = []
    for matrix, variance, mean in zip(c, v, mu, strict=True):
        eye = np.diag_indices(len(k))
        mat = np.tril(matrix) + np.tril(matrix, -1).conj().T
        mat[eye] += variance
        root = np.linalg.cholesky(mat)
        y = rx[m.positions, None]*m.rotate - mean[:, None]
        z = solve_triangular(root, y, lower=True)
        full.append(-(np.abs(z)**2).sum(0) - 2*np.log(np.diag(root).real).sum())
    fast = whitened_scores(c, v, rx[m.positions, None]*p.original.time, p.spectrum, mu)
    np.testing.assert_allclose(fast, full, rtol=1e-10, atol=1e-9)
    assert np.array_equal(original, m.weight)


@pytest.mark.parametrize("moments", [True, False])
def test_history_reset_and_failed_input_do_not_read_data(monkeypatch, moments):
    fit = Fitted.load(MODELS / "r40.npz")
    lag = lag_table(learn(40, fit.span_hz)) if moments else None
    y, k = example()

    def reject(*args, **kwargs):
        raise AssertionError("接收端不可读取文件")

    monkeypatch.setattr(Path, "read_text", reject)
    monkeypatch.setattr(np, "load", reject)
    a, b = Receiver(fit, .3, moments=lag), Receiver(fit, .3, moments=lag)
    if not moments:
        ref = Base(fit, .3)
        disabled = Receiver(fit, .3, beta=0)
        for frame in (y, y*1j):
            np.testing.assert_array_equal(ref.step(frame, k)[0], disabled.step(frame, k)[0])
    first = a.step(y, k)[0]
    b.step(y, k)
    for bad in (np.ones(1024), k * .5, k[:223]):
        with pytest.raises(ValueError):
            a.step(y, bad)
    np.testing.assert_array_equal(a.step(y*1j, k)[0], b.step(y*1j, k)[0])
    a.reset()
    np.testing.assert_array_equal(a.step(y, k)[0], first)


@pytest.mark.skipif(not LIBRARY.exists() or not SIX.exists() or
                    not (os.getenv("EME_FFTW") or find_library("fftw3")), reason="缺少原生内核")
@pytest.mark.parametrize("rate", (10, 20, 40, 50))
def test_native_and_dense_agree_on_consecutive_frames(rate):
    f = Fitted.load(MODELS / f"r{rate}.npz")
    a, b = Receiver(f, .34), Receiver(f, .34, native=True)
    y, k = example()
    for i in range(3):
        frame = y*np.exp(.08j*i)
        if i:
            # 先锁住完全相同的输入，包括上一帧状态。隔离检查导频核的等价性。
            known = np.zeros(1025)
            known[a.model.positions] = k
            scores = []
            for pred in (a.prediction, b.prediction):
                c, v, mu = pred.parameters(known, k, a.refiner.edge)
                rotated = frame[pred.model.positions, None] * pred.original.time
                scores.append(whitened_scores(c, v, rotated, pred.spectrum, mu))
            np.testing.assert_allclose(*scores, atol=1e-9, rtol=1e-11)
        # 全链路独立递推的两种迭代解法分别核对残差及最终硬判决。
        z, d = a.step(frame, k)
        u, e = b.step(frame, k)
        assert max(d["residual"], e["residual"]) <= 1.05e-5
        np.testing.assert_array_equal(z > 0, u > 0)
        assert d["propagated"] == (i > 0)
