"""冻结前的确定性校验。不读取新观测图，不生成随机场。"""
from ctypes.util import find_library
from dataclasses import asdict
import os

import numpy as np
import pytest

from eme_external import analysis, fields, run
from eme_geometry.horizons import summary
from eme_geometry.law import learn, rank_for
from eme_moments.experiment import read, DTYPE
from eme_native.build import LIBRARY
from eme_sep16.experiment import schedule
from eme_stress.wave import Path as Motion


def test_external_design():
    p = read(run.PLAN)
    archive = read(run.GEOMETRY)
    w = archive["summary"]["target"]["width"]
    assert abs(summary(archive["spec"],archive["table"])["target"]["width"]-w)<1e-9
    jobs = run.assignments(p)
    assert len(set(p["seeds"])) == len(jobs) == 160
    assert run.manifest() == read(run.LOCK)
    for r in p["rates"]:
        assert rank_for(learn(r,w)) == p["ranks"][str(r)]
        assert sum(s[0]==r for _,s in jobs) == (64 if r==10 else 32)


@pytest.mark.parametrize("rate",[10,20,40,50])
def test_window_rules(monkeypatch,rate):
    p = read(run.PLAN)
    scale = rate//10
    path = Motion("step",3.,-3.,(40*1024+10,))
    physical,_ = schedule(path,scale)
    meta = [{"path":asdict(physical),"scene":[rate,"stockert",q,"step"]} for q in (1,1,2)]
    n = 128*scale
    data = np.zeros((3,4,len(p["arms"]),n),DTYPE)
    data["beta"] = .5
    for i,kw in enumerate(p["arms"].values()):
        data["beta"][:,:,i] = kw.get("strength",.5)
    ref = np.zeros((3,n))
    ref[1] = 3
    ref[2,:] = 3
    a = physical.events[0]//1024+1
    ref[2,a+13*scale:a+16*scale] = 0
    monkeypatch.setattr(analysis,"load_rate",lambda *args:(data,ref,meta))
    out = analysis.analyze(p,None,rate)
    assert out["alpha"] == .05/12
    assert out["arms"]["geometry"]["wait"] == 9.
    assert out["arms"]["geometry"]["snr"][0]["censored"] == 1
    assert not any(x["supported"] for x in out["primary"].values())


@pytest.mark.skipif(not LIBRARY.is_file() or not (os.getenv("EME_FFTW") or find_library("fftw3")),
                    reason="需要原生库")
@pytest.mark.parametrize("rate",[10,20,40,50])
def test_receiver_bank(rate):
    plan = read(run.PLAN)
    t = np.arange(3*1024).reshape(-1,1024)
    x = np.where(np.cos(.017*t*t)>0,1.,-1.)
    y = np.exp(.01j*t**2)+.1*np.sin(t*.004)
    d = fields.evaluate(plan,rate,.74,x,y)
    analysis.verify(plan,rate,d[None,None])
    z = x.copy()
    z[:,np.arange(1024)%256>=56] *= -1
    altered = fields.evaluate(plan,rate,.74,z,y)
    # 改变整段的未知参考只应改变评分，决策和估计路径保持不变。
    np.testing.assert_array_equal(d["errors"]+altered["errors"],768)
    for key in ("hz","q2","residual"):
        np.testing.assert_array_equal(d[key],altered[key])
