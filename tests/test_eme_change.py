"""逐频点枚举验证相邻帧的联合矩，另检验跳变前无状态时的一致性。"""
import numpy as np
import pytest

from eme_change.receiver import Switching,create
from eme_transition.train import read,RULE
from measured_eme.receiver import GRID,N


def test_balance_equal_windows_and_ignore_mixed_frame():
    from eme_change.run import metrics,DTYPE
    a = np.zeros((3,4,2,3,5,96),DTYPE)
    a["errors"][:,:,:,0,:,:] = [1]*96
    a["errors"][:,:,1,1:,:,48] = 700
    a["errors"][:,:,:,1:,0,49:63] = 3
    a["errors"][:,:,:,0,2,:] = 0
    a["errors"][:,:,:,0,4,:] = 0
    s = metrics(a)
    assert s["choice"]==2
    assert s["objective"][1]==3*4*2*96*30
    assert s["objective"][2]==0
    assert np.array(s["event"])[0,1,1,3]==0


def setup_law(mode):
    # 两个散射频率，三个独立的公共频率候选。
    f = np.array([-9.,1.,12.])
    a = np.array([.2,.8])
    v = np.array([-3.5,2.5])
    lags = np.arange(-N,2*N+1,64)
    spec = np.exp(2j*np.pi*v[:,None]*lags/50000)
    table = np.tile(a@spec,(581,1))
    table[-1] = 0
    basis = np.c_[np.ones(N),np.arange(N)/N-.5]
    base = np.array([[.1,.2,.2],[.1,.2,.2]])
    model = Switching(basis,table,f,base,.14,mode)
    model.prior = np.array([[.25,.1,.05],[.2,.25,.15]])
    return model,f,v,a


@pytest.mark.parametrize("mode",["independent","boundary","erase"])
def test_joint_covariance_by_direct_summation(mode):
    g,f,v,mass = setup_law(mode)
    old = g.prior.sum(0)
    before = old@f
    posterior = np.array([[.05,.25,.10],[.1,.2,.3]])
    after = posterior.sum(0)@f
    prior = .86*g.prior+.14*g.base
    fresh = posterior*(.14*g.base/prior)
    unchanged = (posterior-fresh).sum(0)
    result = g.pair(posterior,after,before)
    cov = np.zeros((4,4),complex)
    for i,prev in enumerate(f):
        for j,now in enumerate(f):
            for l,d in enumerate(v):
                for k,e in enumerate(v):
                    p_keep = float(i==j and k==l)*unchanged[i]*mass[l]
                    p_change = old[i]*fresh[:,j].sum()*(mass[l]*mass[k] if mode=="boundary"
                                                         else mass[l]*float(l==k))
                    prev_wave = np.exp(2j*np.pi*((prev+d)*(GRID-N)-before*GRID)/50000)
                    now_wave = np.exp(2j*np.pi*(now+e-after)*GRID/50000)
                    col = np.r_[g.u.conj().T@prev_wave,g.u.conj().T@now_wave]
                    scale = np.full((4,4),p_keep+p_change)
                    if mode=="erase":
                        scale[2:,:2] = scale[:2,2:] = p_keep
                    cov += np.outer(col,col.conj())*scale
    np.testing.assert_allclose(result[0][0],cov[:2,:2],atol=1.e-11,rtol=1.e-12)
    np.testing.assert_allclose(result[1][0],cov[2:,:2],atol=1.e-11,rtol=1.e-12)
    assert np.linalg.eigvalsh(cov).min()>=-1e-10
    assert not result[0][-1].any() and not result[1][-1].any()


def test_change_blind_reset_and_feedback():
    y = np.exp(2j*np.pi*np.arange(2048).reshape(2,-1)**2/827)
    pilots = np.sign(np.sin(.25+np.arange(448))).reshape(2,-1)
    first = None
    for arm in ("joint","old","independent","boundary","erase"):
        d = create(arm,15.,read(RULE),.5,.75)
        a,info = d.step(y[0],pilots[0])
        if first is None:
            first = a
        assert np.array_equal(a,first)
        b,info = d.step(y[1],pilots[1])
        assert info["history"] and np.isfinite(b).all()
        d.reset()
        assert np.array_equal(d.step(y[0],pilots[0])[0],first)
