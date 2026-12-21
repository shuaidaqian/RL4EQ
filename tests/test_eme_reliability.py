"""检查软判决修正与直接正规方程一致，且不改变原始方差数组。"""
import numpy as np

from eme_native.receiver import posterior_blocks
from eme_reliability.mean import blocks, prepare


def test_linear_blocks_without_wrap():
    t = np.arange(39)
    basis = np.stack([np.exp(.4j*t), np.sin(.23*t)], axis=-1)
    gram = basis[:, :, None].conj()*basis[:, None, :]
    w = 1/(2.+np.sin(t))
    v = np.zeros(60)
    v[[0, 2, 15, 20, 38]] = [.1, .2, .3, .4, .5]
    got = blocks(gram, w, v, 17)
    for l in range(17):
        d = w[l:]*v[:len(t)-l]
        ref = basis[l:].conj().T @ (d[:, None]*basis[l:])
        np.testing.assert_allclose(got[l], ref, atol=1e-12)


def test_corrected_matches_regularized_system():
    prior = np.array([[[2., .25j], [-.25j, 1.]]], complex)
    diag = prior*1.3 + .7*np.eye(2)
    center = np.array([[.5+.2j, -.3j]])
    penalty = np.array([[[1., .3], [.3, 2.]]], complex)
    post = posterior_blocks(prior, diag)
    saved = post.copy()
    m, p = prepare(center, diag, post, penalty)
    prec = np.linalg.inv(prior)
    expected = np.linalg.inv(prec+penalty)
    np.testing.assert_allclose(p, np.linalg.inv(prec+penalty+diag), atol=1e-12)
    np.testing.assert_allclose(m[..., None], expected @ prec @ center[..., None], atol=1e-12)
    np.testing.assert_array_equal(saved, post)
    # 退化投影中没有功率的分量不能被修正项激活。
    c = np.array([[[1., 0.], [0., 0.]]], complex)
    m, p = prepare(np.array([[1., 0.]]), diag, posterior_blocks(c, diag), penalty)
    np.testing.assert_allclose(m, [[.5, 0.]], atol=1e-12)
    np.testing.assert_allclose(p[..., 1, :], 0., atol=1e-12)

def test_extrinsic_and_pilot_mask():
    from eme_reliability.readout import chirp, posterior
    from measured_eme.blocks import Layout
    layout = Layout.clusters(4)
    q = chirp(layout.data)
    assert np.count_nonzero(q) == 768 and not np.any(q[~layout.data])
    assert posterior(np.zeros(8), 1., np.zeros(8), .4, .5) is None
    u = np.linspace(-6., 6., 768)
    a, m = posterior(u, 1., np.zeros(768), .75, .5)
    assert a > 1 and np.all(abs(m/a) <= 1.)


def test_ep_leaves_online_state_unchanged():
    import os
    import pytest
    from eme_tracks.train import fit
    from eme_reliability.mean import Reliable
    from eme_reliability.readout import Readout
    if not os.getenv("EME_FFTW"):
        pytest.skip("原生路径需要 FFTW")
    model = fit(7.9)
    args = model.fitted, .75, model.moments
    m, r = Reliable(*args, alpha=1.), Readout(*args, alpha=1.)
    pilot = np.where(np.arange(224) % 3 == 0, -1., 1.)
    for i in (1., 2.):
        y = np.exp(.079j*np.arange(1024)*i)
        z, _ = m.step(y, pilot)
        out, _ = r.step(y, pilot)
        np.testing.assert_array_equal(z, r.outputs[0])
        np.testing.assert_array_equal(out, r.outputs[-1])
        np.testing.assert_array_equal(r.model.weight, m.model.weight)
        np.testing.assert_array_equal(r.previous, m.previous)
        np.testing.assert_array_equal(r.refiner.edge.mean, m.refiner.edge.mean)
