"""复核两套父接收器的原始判决摘要、触发条件与实录计数。"""
from hashlib import sha256

import numpy as np

from tests.test_eme_linear_eval_archive import ROOT,read


def decisions(d):
    assert np.all((d["residual"]>=0)&(d["residual"]<=1.05e-5))
    assert not d["renewed"][...,0].any()
    assert not d["renewed"][...,[0,3],:].any()
    assert np.array_equal(d["renewed"],d["strength"]==0)
    for i in (1,4):
        assert np.array_equal(d["renewed"][...,i,1:],d["reset_probability"][...,i,1:]>.5)
    for i in (2,5):
        assert np.array_equal(d["renewed"][...,i,1:],d["log_ratio"][...,i,1:]>np.log(49))


def test_measured_innovation():
    root = ROOT/"results/eme_innovation_real01"
    old = ROOT/"results/eme_switch_real01"
    assert read(root/"run.json")["inputs"]==read(ROOT/"protocols/eme_innovation01.lock.json")
    rows = read(root/"summary.json")
    reference = read(old/"summary.json")["rows"]
    assert set(rows)==set(reference) and sum(r["frames"] for r in rows.values())==1969
    for name,row in rows.items():
        path,base = (f/(name+".npz") for f in (root,old))
        assert sha256(path.read_bytes()).hexdigest()==row["sha256"]
        assert sha256(base.read_bytes()).hexdigest()==reference[name]["sha256"]
        with np.load(path,allow_pickle=False) as a,np.load(base,allow_pickle=False) as b:
            mask = a["wrong"]
            d = a["diag"]
            assert d.shape==(6,row["frames"]) and mask.shape==d.shape+(96,)
            e = np.unpackbits(mask,axis=-1).sum(-1,dtype=np.int64)
            decisions(d)
            assert np.all(mask[1:,0]==mask[0,0])
            assert row["errors"]==e.sum(1).tolist()
            assert row["renewals"]==d["renewed"].sum(1).tolist()
            for i,j in [(0,0),(3,1)]:
                assert np.array_equal(e[i],b["data"][0,j]["errors"])
                assert a["decisions"][i]==b["decisions"][0,j]
                for h in (i+1,i+2):
                    if not d["renewed"][h].any():
                        assert a["decisions"][i]==a["decisions"][h]
                        assert np.array_equal(mask[i],mask[h])
