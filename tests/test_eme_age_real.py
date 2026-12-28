"""原始回波的窗口、提交顺序和跨速率外推。"""
import numpy as np
import pytest

from eme_age import real
from eme_age.receiver import predict_without_observation,load


def test_only_pilots_and_complete_all_jobs():
    seen,done = set(),set()
    n = 145
    class Job:
        def __init__(self,k):
            self.k = k
        def result(self):
            done.add(self.k)
            m = self.k[1]-self.k[0]
            return np.zeros((m,96),np.uint8),np.zeros(m),0.
    class Pool:
        def submit(self,call,rate,span,noise,arm,y,p):
            assert call is real.worker and p.shape==(len(y),224)
            assert np.all(p==1) and np.all(y[:,0]==np.arange(y[0,0],y[-1,0]+1))
            k = (int(y[0,0]),int(y[-1,0]+1),arm)
            assert k not in seen
            seen.add(k)
            return Job(k)
    def labels():
        assert seen==done and len(done)==24
        v = -np.ones((n,768))
        for i in range(n):
            v[i,:i]=1
        return v
    y = np.broadcast_to(np.arange(n)[:,None],(n,1024))
    p = np.ones((n,224))
    out = real.score_episode(Pool(),real.read(real.PLAN),50,12.,.3,y,p,labels)
    assert np.array_equal(out["full"][0],np.arange(n))
    assert np.array_equal(out["short"][0],np.arange(n-5,n))
    for i in range(2):
        for stop in (64,88,93):
            assert np.array_equal(out["blocks"][i,0,stop-5:stop],64*(i+1)-5+np.arange(5))
    with pytest.raises(ValueError):
        real.score_episode(Pool(),real.read(real.PLAN),50,12.,.3,y,p[:,:223],labels)


def signals():
    y = np.exp(.015j*np.arange(3*1024)**2).reshape(3,-1)
    pilots = np.where((np.arange(672)*41)%23<12,1.,-1.).reshape(3,-1)
    return y,pilots


def test_general_forecast_agrees_with_two_coefficients():
    d = load(real.BUNDLE,11.).receiver(.3)
    x,p = signals()
    d.step(x[0],p[0])
    w0,m0,e0 = predict_without_observation(d)
    d.pair = d.joint.pair
    w1,m1,e1 = real.forecast(d)
    np.testing.assert_array_equal(w0,w1)
    for a,b in ((m0,m1),(e0,e1)):
        for k in vars(a):
            np.testing.assert_allclose(getattr(a,k),getattr(b,k),atol=5e-11,rtol=1e-8)


@pytest.mark.parametrize("rate",[10,20,40])
def test_cold_prefix_in_different_bases(rate):
    y,p = signals()
    x,h,r = real.worker(rate,31.,.3,"joint",y,p)
    a,t,d = real.worker(rate,31.,.3,"anchor",y,p)
    assert np.array_equal(x[:2],a[:2]) and np.array_equal(h[:2],t[:2])
    assert max(r,d)<=1.05e-5
