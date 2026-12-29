"""对两段事后定位单独检查全部时段、接收臂、下界与原主方法逐位重现。"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.special import erfc

DOC = Path(__file__).resolve().parents[1]/"docs"
PLAN = DOC/"protocols/eme_event_replay01.json"
DIR = DOC/"results"/PLAN.stem
OLD = DOC/"results/eme_integrated01"


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def test_event_day():
    plan = read(PLAN)
    prior = read(OLD/"summary.json")["rows"]
    summary = read(DIR/"summary.json")
    assert read(DIR/"run.json")["inputs"]==read(PLAN.with_suffix(".lock.json"))
    assert list(summary)==plan["stamps"]==[k for k in prior if k.startswith("20261011")]
    for k,r in summary.items():
        here = DIR/(k+".npz")
        old = OLD/here.name
        assert sha256(here.read_bytes()).hexdigest()==r["sha256"]
        assert sha256(old.read_bytes()).hexdigest()==prior[k]["sha256"]
        with np.load(here,allow_pickle=False) as f,np.load(old,allow_pickle=False) as a:
            wrong,diag = f["wrong"],f["diag"]
            assert wrong.dtype==np.uint8 and wrong.shape==(4,15,6,64,96)
            assert np.array_equal(wrong[:,:,0],a["wrong"][:,:,0,:64])
            assert (wrong[:,:,:,0]==wrong[:,:,:1,0]).all()
            assert diag.shape==wrong.shape[:-1]
            assert not diag["renewed"][:,:,[0,3]].any() and not diag["renewed"][...,0].any()
            assert diag["renewed"].sum((1,3)).tolist()==r["triggers"]
            assert np.isfinite(diag["residual"]).all() and diag["residual"].max()<=1.05e-5
            assert f["error"].item()==r["convolution_error"]<1.e-9
            q,p = f["oracle"],f["power"]
            assert p.shape==(960,) and np.isfinite(p).all() and p.min()>0
            assert q.shape==(4,960) and q.min()>=0 and q.max()<=.5 and np.all(np.diff(q,axis=0)<=0)
            # Q(√(2x)) 在 x>0 时凸。逐数据位求均值至少为平均列能量代入的值。
            snr = 10.**(np.array(plan["levels"])/10.)
            assert (q+1.e-14 >= .5*erfc(np.sqrt(p*snr[:,None]))).all()
            n = np.unpackbits(wrong,axis=-1).sum(-1,dtype=np.int64)
            assert n[:,-1].sum(-1).tolist()==r["last_block"]
            for tag,s in [("all",slice(64)),("early",slice(5)),("late",slice(59,64))]:
                assert n[...,s].sum((1,3)).tolist()==r[tag]["errors"]
                np.testing.assert_allclose(q.reshape(4,15,64)[...,s].mean((1,2)),r[tag]["bound"])
