"""连续接收的判决、档位、边界及单侧方向检验。"""
import numpy as np
import pytest

from eme_long.source import PLAN,read
from eme_long.receiver import decode,tally,DTYPE
from eme_long.run import task,readout,cpu,RULE,dev
from eme_long.analysis import settings,checks,seams,compare


def policies():
    base = dict(centers=[.02,.1,.3,1.],discount={"shared":[.5,.5,.75,.75]})
    trained = dict(centers=base["centers"],discount={k:[.25,.5,.5,.75]
            for k in ("edge","track","product","sphere","measured_sphere")})
    return base,trained


def test_frozen_switch_and_boundary_index():
    plan = read(PLAN)
    base,tuned = policies()
    assert settings(plan,.02,base,tuned)==[.5,.5,.5,.5,.25,.25,.25,.25,.25,.5]
    assert settings(plan,1.,base,tuned)[1]==.5
    for b,t in zip(seams(plan),[60,120,180],strict=True):
        at = 32+.5+(b+5)*1024/50000
        assert at<t<at+.02048
        assert 50<b<9950


def test_score_bounds_and_equal_config():
    plan = read(PLAN)
    a = np.zeros((4,10,10000),DTYPE)
    hashes = np.full((4,10),"a"*64)
    noise = np.array([.02,.1,.3,1.])
    base,tuned = policies()
    for i,n in enumerate(noise):
        a["beta"][i] = np.array(settings(plan,n,base,tuned))[:,None]
    a["residual"][:,-1] = .01
    checks(a,noise,hashes,plan,base,tuned)
    hashes[1,4] = "b"*64
    with pytest.raises(ValueError,match="同参数"):
        checks(a,noise,hashes,plan,base,tuned)
    hashes[1,4] = "a"*64
    a["errors"][0,9,100] = 1
    with pytest.raises(ValueError,match="配对"):
        checks(a,noise,hashes,plan,base,tuned)


def test_exact_direction_bound():
    a = np.ones((7,4,10),int)
    a[:,:,[0,4]]=0
    tests = compare(a,read(PLAN),True)
    assert all(r["holm"]==6/128 and r["supported"] for r in tests.values())
    assert not any(r["supported"] for r in compare(a,read(PLAN),False).values())
    a[3,:,1]=0
    old = compare(a,read(PLAN),True)["old"]
    assert old["ties"]==1 and old["raw"]==8/128 and not old["supported"]


def test_worker_gets_only_wave_and_pilots_and_checks_resume(tmp_path):
    wave,pilots = tmp_path/"y.npy",tmp_path/"p.npy"
    np.save(wave,np.exp(2j*np.pi*np.arange(2048).reshape(2,-1)**2/827))
    np.save(pilots,np.sign(np.cos(.2+np.arange(448))).reshape(2,-1))
    budget = read(cpu.PLAN)["cases"]["two"]
    base = read(dev.POLICY)["policy"]
    plan = read(PLAN)
    joint = settings(plan,.5,base,{**base,"discount":{k:[.5]*4 for k in
                         ["track","edge","product","sphere","measured_sphere"]}})[0]
    tasks = []
    for arm in plan["arms"]:
        beta = joint if arm in ("main","two","periodic","reset") else .5
        dest = tmp_path/f"{arm}.npz"
        task(dest,"abc",arm,14.6,read(RULE),.5,beta,budget,wave,pilots)
        with pytest.raises(ValueError,match="断点"):
            readout(dest,"xyz")
        tasks.append(readout(dest,"abc"))
    truth = np.arange(1536).reshape(2,768)%3==0
    a,h = tally(tasks,truth,plan["arms"])
    assert a.shape==(10,2) and all(len(v)==64 for v in h)
    assert np.array_equal(a[0],a[3])
    assert np.array_equal(a["errors"]-a["errors"][:1],a["arm_only"]-a["ref_only"])
