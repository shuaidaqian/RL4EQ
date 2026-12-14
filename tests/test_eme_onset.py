"""捕获边界、条件似然和模型平均的独立核验。"""
import numpy as np
import pytest

from measured_eme.blocks import mixture, predict
from measured_eme.onset import advance
from measured_eme.receiver import N


def test_conditional_score():
    # 单抽头、每次一个符号，可直接计算第二个观测的条件密度。
    r = .3+.6j
    noise = .2
    a,b = 1.3+.4j, .1-.5j
    obs = [(np.ones((1,1)),np.array([v])) for v in (a,b)]
    cov = np.array([[1.,r.conjugate()],[r,1.]])[:,:,None]
    _,_,s = predict(obs,noise,cov,cov[1:],score_rows=1)
    variance = (1+noise)-abs(r)**2/(1+noise)
    assert s == pytest.approx(-abs(b-r*a/(1+noise))**2/variance-np.log(variance))


def test_total_variance_and_odds():
    m = np.ones((2,3))*1j
    e = np.array([1.,2.])
    mean, var, weight = mixture((m,e,0.), (-m,e,0.))
    assert weight == pytest.approx(.9)
    np.testing.assert_allclose(mean,-.8*m)
    np.testing.assert_allclose(var,e+.09*12)
    assert mixture((m,e,0.),(-m,e,-1e5))[2] == 0


def test_advance_finds_earlier_resolved_energy():
    from scipy.signal import max_len_seq
    head = np.r_[max_len_seq(10)[0]*2.-1, 1.]
    n = 3*N//4
    assert advance(head,head[:n],40)[0] == 0
    signal = (head[:n]+.4*head[8:n+8])*(.2+.5j)
    assert advance(head,signal,40)[0] == 8
    with pytest.raises(ValueError):
        advance(head, np.ones(N), 40)
    with pytest.raises(ValueError):
        advance(np.tile(head,2),signal,40)

def test_projected_reference_removes_sidelobe():
    from measured_eme.precursor import projected
    head = np.sign(np.sin(np.arange(1,N+1)**2))
    n = 3*N//4
    assert advance(head,head[:n],40)[0] == 36
    assert projected(head,head[:n],40)[0] == 0
    signal = (head[:n]+.4*head[8:n+8])*(.2+.5j)
    assert projected(head,signal,40)[0] == 8
