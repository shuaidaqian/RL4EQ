"""验证等开销布局、部分已知卷积、短窗预测和标签隔离。"""
import numpy as np
import pytest
from scipy.linalg import block_diag

from measured_eme.blocks import BlockReceiver, Layout, partial, predict, equalize
from measured_eme.observations import DATA
from measured_eme.predictive import kernel
from measured_eme.receiver import A, B, HZ, L, N


def test_masks_and_partial_rows():
    layouts = [Layout.clusters(m) for m in (1, 2, 4, 8)]
    assert np.logical_and.reduce([layout.data for layout in layouts]).sum() == 416
    for layout in layouts:
        ix = layout.pilots
        assert len(np.unique(ix)) == A
        assert layout.data.sum() == N-B
        assert not layout.data[ix].any()
        x, mat = partial(np.sign(np.cos(ix)), ix)
        assert np.count_nonzero(x) == A
        assert np.count_nonzero(mat[0]) == 1
        assert np.all(x[layout.data] == 0)
        for k in (0, 1, 55, 65, A-1):
            np.testing.assert_array_equal(mat[k], [x[j] if j >= 0 else 0
                                                    for j in ix[k]-np.arange(L)])
    with pytest.raises(ValueError):
        Layout.clusters(3)


def test_partial_blocks_dense_reference():
    # 在复数、非对称频谱下检验未知符号功率、共轭和估计方差的方向。
    times = np.array([-N, 0, 256, 743])
    w = np.zeros((L, len(HZ)))
    w[:, 34] = np.arange(L)
    w[:, 25] = L - np.arange(L)
    w /= w.sum()
    k = kernel(w, 1., 0., times[:, None]-times)
    x = np.zeros((3, 2, L))
    x[:, 0, :5] = 1.
    x[:, 1, :8:2] = -1.
    y = np.array([1+2j, .2, -.1j, 2., .1-.2j, .9j])
    m, err = predict(list(zip(x, y.reshape(3, 2))), .25, k[:3, :3], k[3:, :3])
    h = block_diag(*x)
    cov = np.block([[np.diag(c) for c in row] for row in k])
    v = h @ cov[:-L, :-L] @ h.T
    v += np.diag(1.25 - np.diag(v))
    cross = cov[-L:, :-L] @ h.T
    np.testing.assert_allclose(m[0], cross @ np.linalg.solve(v, y), atol=1e-10)
    ref = np.trace(cov[-L:, -L:] - cross @ np.linalg.solve(v, cross.conj().T))
    np.testing.assert_allclose(err[0], ref)


def test_noncontiguous_detection_and_history():
    x = np.sign(np.cos(np.arange(N)))
    layout = Layout.clusters(4)
    pilot = x[layout.pilots]
    known, _ = partial(pilot, layout.pilots)
    h = np.zeros((N, L), complex)
    h[:, 0] = .6+.8j
    y = x*h[:, 0]
    z, residual = equalize(y, known, h, np.full(N, .2))
    np.testing.assert_allclose(z[known == 0], x[known == 0]/1.1)
    assert residual < 1e-10
    with np.load(DATA/"maps.npz") as maps:
        w = maps["train_q1"]
    model = BlockReceiver(layout, w, "joint", True, .2)
    with pytest.raises(ValueError):
        model.step(y, x)
    with pytest.raises(ValueError):
        model.step(np.tile(y, 2), pilot)
    model.step(y, pilot)
    y[known == 0] = 1e6
    np.testing.assert_array_equal(np.concatenate([b[1] for b in model.previous]),
                                  x[layout.pilots]*h[layout.pilots, 0])
    model.step(-y, -pilot)
    assert len(model.previous) == 4
