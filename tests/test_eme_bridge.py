"""用确定性小矩阵检查信息传递和非零均值的正则回归。"""
import numpy as np
import pytest

from eme_bridge.receiver import BoundaryReceiver, Edge, condition, marginal, regress
from eme_soft.online import StreamingReceiver
from eme_soft.state import Regression


def test_edge_recovers_old_posterior_and_matches_augmented_likelihood():
    c = np.array([[[1., .4j], [-.4j, .5]], [[0., 0.], [0., 0.]]])
    row = np.array([.87+.03j, -.2j])
    p = marginal(c, row)
    edge = Edge(np.array([.31+.07j, 0j]), p*.4, p)
    m, q = condition(c, row, edge, 1.)
    np.testing.assert_allclose(m @ row, edge.mean, atol=1e-13)
    np.testing.assert_allclose(marginal(q, row), edge.variance, atol=1e-13)
    m, q = condition(c, row, edge, .5)
    lam = .5*(1./edge.variance[0]-1./p[0])
    ref = np.linalg.inv(np.linalg.inv(c[0])+lam*np.outer(row.conj(), row))
    np.testing.assert_allclose(q[0], ref, atol=1e-13)
    np.testing.assert_allclose(m[0], ref @ row.conj() * .5*edge.mean[0]/edge.variance[0])
    assert np.isfinite(q).all() and not np.any(q[1])


def test_noncentral_regression_against_dense_solution():
    n, l, r = 19, 4, 2
    t = np.arange(n)
    basis = np.exp(.2j*t[:, None]*np.arange(r))
    x = np.sin(.07*t**2)
    hist = np.array([.2, -.7, .6])
    y = np.cos(.3*t)*np.exp(.22j*t)
    reg = Regression(basis, x, l, hist)
    full = np.r_[hist, x]
    mat = (basis[:, None, :]*full[t[:, None]+l-1-np.arange(l)][:, :, None]).reshape(n, -1)
    inv = 1.+.2*np.sin(t)
    prior = .15*np.exp(.43j*np.arange(l*r)).reshape(l, r)
    cov = np.tile(np.array([[.35, .08j], [-.08j, .23]]), (l, 1, 1))
    b, blocks, info = regress(reg, y, inv, prior, cov)
    precision = np.kron(np.eye(l), np.linalg.inv(cov[0]))
    normal = (mat.conj().T*inv)@mat+precision
    ref = np.linalg.solve(normal, mat.conj().T @ (inv*y) + precision @ prior.ravel())
    np.testing.assert_allclose(b.ravel(), ref, atol=2e-5)
    for j in range(l):
        block = slice(j*r, (j+1)*r)
        np.testing.assert_allclose(blocks[j], np.linalg.inv(normal[block, block]), atol=1e-12)
    assert info["residual"]<1.05e-5


def test_repeated_iterations_keep_input_edge_and_reset():
    rx = np.exp(.1j*np.arange(1024))*np.cos(.31*np.arange(1024)**2)
    pilot = np.where(np.sin(np.arange(224)**2)>.1, 1., -1.)
    old, current, off = StreamingReceiver(10, .5), BoundaryReceiver(10, .5), BoundaryReceiver(10, .5, strength=0.)
    z, stats = current.step(rx, pilot)
    assert not stats["propagated"]
    for frame in (rx, rx*1j):
        a = old.step(frame, pilot)[0]
        b = off.step(frame, pilot)[0]
        np.testing.assert_allclose(b, a, atol=1e-8)
        if frame is rx:
            np.testing.assert_allclose(z, a, atol=1e-8)
    saved = current.refiner.edge
    with pytest.raises(ValueError):
        current.step(rx, np.zeros_like(pilot))
    assert current.refiner.edge is saved and current.refiner.pending is None
    assert current.step(rx*1j, pilot)[1]["propagated"]
    current.reset()
    assert current.refiner.edge is None and current.previous is None and current.model.weight is None
    np.testing.assert_allclose(current.step(rx, pilot)[0], z)
