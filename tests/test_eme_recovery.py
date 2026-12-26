"""确定性测试不使用研究载荷或抽取新随机数。"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest

from eme_recovery.run import PLAN, read, pair, window, validate_trial, DTYPE
from eme_recovery.analysis import sign_tests, completion, contrasts


def test_phase_continuous():
    plan = dict(read(PLAN), acquisition=0, frames=3, event_frame=1)
    before, after = pair(plan, np.ones(3072,complex), -7)
    assert np.array_equal(before.ravel()[:1537],after.ravel()[:1537])
    assert np.allclose(np.diff(np.unwrap(np.angle(after.ravel()[1536:]))), -14*np.pi/50000)


def test_short_window_calls_blind_receiver():
    i = np.arange(5*1024).reshape(5,-1)
    y = np.exp(2j*np.pi*i**2/827)
    tx = np.sign(np.sin(.25+i))
    with ThreadPoolExecutor(1) as pool:
        a,r = window(pool,dict(read(PLAN),event_frame=2),12.,.5,.75,y,tx)
    assert a.shape == (3,3,5) and r.shape == (2,3)
    assert np.array_equal(a[0,0,2:],r[0])
    assert np.array_equal(a[0,:,:2],a[1,:,:2])


def test_no_cross_condition_leakage():
    a = np.zeros((4,4,3,3,250),DTYPE)
    r = np.zeros((4,4,2,129),DTYPE)
    a["beta"] = r["beta"] = .75
    a["beta"][:,:,:,1] = .5
    inputs = dict(data=a,reset=r,noise=np.ones(4))
    policy = dict(centers=[.02,.05,.1,1.], discount={"shared":[.5,.5,.75,.75]})
    validate_trial(inputs,read(PLAN),policy)
    a["hz"][1,0,1,0,120] = 2.
    with pytest.raises(ValueError,match="扰动前"):
        validate_trial(inputs,read(PLAN),policy)


def test_completion_and_right_censor():
    x = np.array([[1.5,1.,1.,3.],[2.,1.,1.,1.],[1.,1.,2.,0.]])
    assert completion(x).tolist()==[3,4,-1]


def test_trajectory_level_signed_contrasts():
    dates = np.array(["d1"]*10+["d2"]*11)
    a = np.zeros((21,4,4,3,3,250),int)
    r = np.zeros((21,4,4,2,129),int)
    a[:,:,:,1:,:,122:137] = [2]*15
    a[:,:,:,1:,1,122:137] += 3
    a[:,:,:,1:,2,122:137] += 5
    r[:,:,:,1,:5] = 4
    r[:,:,:,0,:5] = 1
    tests = contrasts(a,r,dates,[0,5,10,15])
    assert len(tests)==11 and all(row["supported"] for row in tests.values())
    for k,v in dict(old=3,prediction=5,reduction=2,own_5=4,history_10=3).items():
        assert np.isclose(tests[k]["difference"],v/768)
    row = sign_tests({"ties": np.r_[np.ones(20),0]},dates)["ties"]
    assert row["p"]==22/2**21 and row["ties"]==1
