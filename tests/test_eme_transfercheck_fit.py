"""不使用测试分数验证每一步的对齐，以及附加接收器的原轨迹。"""
import numpy as np
from eme_neural.data import LAYOUT, training_plan, waveform
from eme_neural.receiver import receive
from eme_transfercheck.common import OUT, STUDY, PLAN, SECOND, digest, read
from eme_transfercheck.receive import process
from eme_transfercheck.run import ADD, manifest


def test_equal_steps_and_exact_fit():
    manifest()
    p=read(STUDY)
    c=read(STUDY.with_name("eme_abc02_fit.json"))
    for name in ("BR","CR"):
        d=read(OUT/f"{name}.json")
        assert d["rows"]==[p[k]*p["train_frames"]*4*581 for k in ("n_sim","n_cal")]
        assert d["steps"]==[int(np.ceil(s/c["batch"]))*c[k] for s,k in
                            zip(d["rows"],("pre_epochs","cal_epochs"),strict=True)]
        assert d["hash"]==digest(OUT/f"{name}.npz")
        assert np.asarray(d["loss"]).shape==(3,2,12)
        with np.load(OUT/f"{name}.npz") as a, np.load(SECOND/f"{name[0]}.npz") as b:
            assert {k:a[k].shape for k in a}=={k:b[k].shape for k in b}
    f=read(OUT/"F.json")
    assert f["normal"]<1.e-5 and 0<f["fitted_loss"]<=f["initial_loss"]
    assert f["forward_error"]<1.e-10


def test_common_online_history():
    p=read(STUDY)
    item=next(training_plan(p))
    item["frames"]=5
    _,x,y,n=waveform(item,p)
    known=x[:,LAYOUT.pilots].copy()
    args=(item["span"],float(n[1]))
    old,_,hz,_=receive(*args,p["arms"],y[1],known,False)
    for methods in (ADD,read(PLAN)["long_arms"]):
        bits,f,_=process(*args,methods,y[1],known)
        np.testing.assert_array_equal(hz,f)
        for i,arm in enumerate(methods):
            if arm in p["arms"]:
                np.testing.assert_array_equal(bits[i],old[p["arms"].index(arm)])
        small,_,_=process(*args,methods,y[1,:2],known[:2])
        np.testing.assert_array_equal(small,bits[:,:2])
