"""相邻帧先验、频率坐标和合法输入边界。"""
import os
import numpy as np
import pytest

from eme_tracks.train import law
from eme_transition.gaussian import Joint, Message, adjoint, conditional, moments
from eme_transition.receiver import build, training
from eme_transition.train import PLAN, RULE, read, select
from measured_eme.receiver import GRID, N


def test_joint_changes_frequency_coordinate():
    span = 23.1
    fitted = training("track", span).fitted
    frequencies = np.array([-12., 1.6, 8.])
    weights = np.array([[.05, .4, .15], [.05, .25, .10]])
    hz, last = weights.sum(0) @ frequencies, -2.9
    joint = Joint(fitted.basis, moments("track", span), frequencies)
    prev, link = joint.pair(weights, hz, last)
    spec = law(span)
    for i in (0, 30, 504):
        cov = np.zeros((4, 4), complex)
        for f, w in zip(frequencies, weights.sum(0), strict=True):
            # 独立按时延条件频率积分，过去和当前帧分别按各自的频率解调。
            carrier = (2j*np.pi/50000)*(f+spec.freq)
            u = np.exp(np.outer(GRID, carrier)-np.outer(GRID, 2j*np.pi*hz/50000))
            v = np.exp(np.outer(GRID-N, carrier)-np.outer(GRID, 2j*np.pi*last/50000))
            a = np.vstack([adjoint(joint.u) @ x for x in (v, u)])
            cov += w*(a*spec.mass[0, i]) @ adjoint(a)
        np.testing.assert_allclose(prev[i], cov[:2, :2], atol=1e-13)
        np.testing.assert_allclose(link[i], cov[2:, :2], atol=1e-13)


def test_message_matches_dense_update():
    a = np.array([[1., .2j, .3, -.6j], [.2, 2., -.4, .5],
                  [.2j, .7, 1., .9], [.3, .6j, .5, .5]])
    joint = a @ adjoint(a)+np.eye(4)
    base = np.array([[.8, .3j], [-.3j, .6]])
    j = np.array([[1.4, -.5j], [.5j, .8]])
    v = np.linalg.inv(j+np.linalg.inv(base))
    eta = np.array([.6j, -.4])
    old = Message((v @ eta)[None], v[None], base[None], 0.)
    for discount in [0., .5, 1.]:
        m, c = conditional(joint[None, 2:, 2:], joint[None, :2, :2], joint[None, 2:, :2],
                           old, discount)
        inv = np.linalg.inv(joint)
        inv[:2, :2] += discount*j
        post = np.linalg.inv(inv)
        np.testing.assert_allclose(c[0], post[2:, 2:], atol=1e-9)
        np.testing.assert_allclose(m[0], post[2:, :2] @ (discount*eta), atol=1e-9)


def test_selection_excludes_last_three():
    p, rule = read(PLAN), read(RULE)
    e = np.ones((11, 4, 8), dtype=int)
    e[:8, :, 1] = 0
    e[8:, :, 1] = 1000
    n = np.tile(rule["centers"], (11, 1))
    d = select(p, e, n, rule)["discount"]
    assert d == {"track": [.25]*4, "hand": [.5]*4, "shared": [.25]*4}


@pytest.mark.skipif(not os.environ.get("EME_FFTW"), reason="需要原生数值库")
def test_first_frame_reset_and_invalid_input():
    p = np.sign(np.cos(np.arange(224)**2*.73))
    x = np.exp(1j*np.arange(1024)**2*.1743)
    for kind in ("hand", "track"):
        ref, dev = [build(kind, 15., read(RULE), .25, v) for v in (None, .5)]
        z = ref.step(x, p)[0]
        assert np.array_equal(z, dev.step(x, p)[0])
        msg = dev.message
        with pytest.raises(ValueError):
            dev.step(x, np.zeros(224))
        assert dev.message is msg
        dev.step(x, p)
        assert np.linalg.eigvalsh(dev.message.variance).min() >= -1e-13
        dev.reset()
        assert dev.message is None
        assert np.array_equal(z, dev.step(x, p)[0])
