"""用已登记的训练波形核对在线保护、模型选择和未来信息隔离。"""
import numpy as np
import pytest

from eme_calibrated_prior.common import OUT, PLAN, SECOND, ORIGINAL_PLAN, LAYOUT, read, digest
from eme_calibrated_prior.receiver import Equalizer, receive
from eme_calibrated_prior.run import gate_counts, manifest
from eme_neural.data import training_plan, waveform
from eme_neural.receiver import receive as second_receive


def test_weights_and_budget():
    p=read(PLAN)
    manifest()
    d=read(OUT/"fit.json")
    assert p["calibration"]==d["calibration"]=="20250910T201826_0"
    assert len(d["files"])==13
    for key,h in d["files"].items():
        assert digest(OUT/f"{key}.npz")==h
        record=read(OUT/f"{key}.json")
        if key=="F1":
            assert record["rows"]==4*96*581 and record["residual"]<1.e-5
            continue
        assert record["forward_error"]<2.e-6
        if key.endswith("_sim"):
            assert record["rows"]==32*4*96*581 and record["steps"]==1308
        elif key.endswith("1"):
            assert record["rows"]==4*96*581 and record["steps"]==48
        else:
            assert record["rows"]==33*4*96*581 and record["steps"]==1356
        assert np.asarray(record["loss"]).shape==(3,12)
    assert read(OUT/"C1.json")["start"]=="C_sim"
    assert read(OUT/"CM.json")["start"]==read(OUT/"CM1.json")["start"]=="CM_sim"
    assert read(OUT/"CD.json")["start"]==read(OUT/"CD1.json")["start"]=="CD_sim"
    assert read(OUT/"C01.json")["start"] is None
    assert read(OUT/"CR1.json")["start"]=="CR1_sim"
    assert read(OUT/"BM.json")["start"]=="BM_sim"


def test_protected_stream():
    p=read(PLAN)
    old=read(ORIGINAL_PLAN)
    item=next(training_plan(old))
    item["frames"]=3
    _,x,y,noise=waveform(item,old)
    pilots=x[:,LAYOUT.pilots]
    for j,on in [(0,True),(3,False)]:
        v=float(noise[j])
        span=item["span"]
        args=span,v,p["arms"],y[j],pilots
        bits,mu,hz,r,(slot,choice)=receive(*args,True)
        assert choice==on and r<=1.05e-5
        base,_,z,_=second_receive(span,v,old["arms"],y[j],pilots,False)
        np.testing.assert_array_equal(hz,z)
        np.testing.assert_array_equal(bits[:5],base[:5])
        b,m,f,_,_=receive(span,v,p["arms"],y[j,:2],pilots[:2],True)
        np.testing.assert_array_equal(b,bits[:,:2])
        np.testing.assert_array_equal(m,mu[:,:2])
        np.testing.assert_array_equal(f,hz[:2])
        for arm in ("C","CM","BM","F","CM1","CR1"):
            eq=Equalizer(span,v,arm,protect=True)
            correct=arm if on else "A"
            assert eq.selected==correct
            for k,w in enumerate(y[j]):
                u,d=eq.step(w,pilots[k])
                assert d["slot"]==slot and d["method"]==correct and hz[k]==d["hz"]
                np.testing.assert_array_equal(np.packbits(u>0),bits[p["arms"].index(correct),k])
    with pytest.raises(ValueError):
        Equalizer(span,v,"unknown")


def test_derived_branches_only_use_acquisition():
    p=read(PLAN)
    counts=np.arange(7*len(p["arms"])).reshape(7,-1)
    act=np.array([True,False,True,False,False,True,True])
    result=gate_counts(counts,act,p)
    assert np.array_equal(result[:,:len(p["arms"])],counts)
    for j,name in enumerate(p["gate_arms"]):
        np.testing.assert_array_equal(result[:,len(p["arms"])+j],
              [counts[i,p["arms"].index(name) if on else 0] for i,on in enumerate(act)])


def test_paired_simulations():
    d=read(OUT/"training.json")
    assert len(d["rows"])==64
    for j in range(32):
        a,b=[d["rows"][f"{name}{j:02}"] for name in ("D","M")]
        assert a["sim"]==b["sim"]==730001+j and a["span"]==b["span"]
    assert abs(d["calibration"]["cross"]-.23911265862136835)<1.e-12
    assert read(PLAN)["calibration"] in read(SECOND/"training.json")["rows"]
