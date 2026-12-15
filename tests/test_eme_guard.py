"""首簇因果预测、复高斯似然及状态重置。"""
import numpy as np
import pytest
from scipy.special import softmax

from eme_bridge.receiver import BoundaryReceiver, Edge
from eme_guard.receiver import GuardedReceiver, mix, pilot_design, predict


def test_design_and_multivariate_likelihood():
    x = pilot_design(np.array([1., -1., 1.]), np.array([-.6, .4]), 3)
    np.testing.assert_array_equal(x, [[1, .4, -.6], [-1, 1, .4], [1, -1, 1]])
    edge = Edge(np.array([.2+.1j, -.4, .1j]), np.array([.1, .07, .01]), np.array([.4, .45, .15]))
    grid = np.array([0., .5, 1.])
    y = np.array([.45, -.12j, .7])
    expected = []
    for rho in grid:
        v = rho*edge.variance+(1.-rho)*edge.reference
        c = x @ np.diag(v) @ x.T + np.diag(.3+(1-x**2)@edge.reference)
        d = y-np.sqrt(rho)*x@edge.mean
        expected.append(-np.vdot(d, np.linalg.solve(c, d)).real-np.linalg.slogdet(c)[1])
    p = predict(edge, x, y, .3, grid)
    np.testing.assert_allclose(p, softmax(expected))
    merged, a = mix(edge, grid, p)
    second = (a*edge.variance+(1.-a)*edge.reference + a*abs(edge.mean)**2)
    np.testing.assert_allclose(merged.variance+abs(merged.mean)**2, second)


def test_unit_continuity_is_identical_and_failed_input_does_not_modify_edge():
    m, other = GuardedReceiver(10, .4, grid=[1.]), BoundaryReceiver(10, .4)
    x = np.sign(np.sin(.3+np.arange(224)**2))
    y = np.cos(.11*np.arange(1024)**2)*np.exp(.23j*np.arange(1024))
    for i in range(2):
        z, diag = m.step(y, x)
        np.testing.assert_allclose(z, other.step(y, x)[0], atol=1e-7)
        assert diag["continuity"] == (1. if i else None)
    edge = m.refiner.edge
    with pytest.raises(ValueError):
        m.step(y, np.zeros_like(x))
    assert m.refiner.edge is edge
    m.reset()
    assert m.refiner.edge is None
