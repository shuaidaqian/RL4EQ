"""检查实录相位跳变和转频的差异，以及百径三组接收器的交卷规则。"""
import numpy as np
import pytest

from eme_integrated import change as exp
from tests.test_eme_integrated import Recorder


def test_phase_and_slope_differ_at_event_sample():
    y = np.ones((6,1024),complex)
    schedule = [dict(sample=1100,on=True),dict(sample=3678,on=False)]
    for sign in (1,-1):
        z = exp.phase(y,schedule,sign).ravel()
        assert np.all(z[:1100]==1) and np.all(z[3678:]==1)
        assert np.allclose(z[1100:3678],sign*1j)
        r = exp.switches.rotate(y,schedule,7*sign,50000).ravel()
        assert r[1100]==1 and np.all(r[3679:]==r[3678])
        assert np.isclose(np.angle(r[1101])*50000/(2*np.pi),7*sign)
    with pytest.raises(ValueError):
        exp.phase(y,schedule,0)


def test_bound_to_three_pr_arms():
    p = exp.read(exp.PLAN)
    known = np.ones((64,224))
    y = np.ones((64,1024),complex)
    pool = exp.Bound(Recorder())
    assert p["arms"]==[["joint","keep"],["switch","keep"],["switch","test"]]
    for arm in p["arms"]:
        res = pool.submit(exp.receive,exp.dev.BUNDLE,5.,.15,arm,y,known)
        assert res[:5]==(exp.receive,exp.core.PR,5.,.15,arm)
        assert len(res)==7 and res[5] is y and res[6] is known


def test_early_prediction_must_be_paired():
    a = np.zeros((4,2,5,3,64),exp.DTYPE)
    a["strength"] = .75
    w = np.zeros(a.shape+(96,),dtype=np.uint8)
    d = dict(wrong=w,diag=a,noise=np.ones(4))
    w[0,0,4,2,32,0] = 7
    assert exp.check(d).sum()==3
    w[0,0,4,2,31,0] = 3
    with pytest.raises(ValueError):
        exp.check(d)
