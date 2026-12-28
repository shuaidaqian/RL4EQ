"""脱离信道生成器和接收程序，逐位复核百径受控会话。"""
from hashlib import sha256

import numpy as np

from tests.test_eme_linear_eval_archive import ROOT,read,equal,verify


def test_modelcase_archive():
    name = "eme_modelcase01"
    folder = ROOT/"results"/name
    file = ROOT/"protocols"/(name+".json")
    plan,bank,s = read(file),read(folder/"bank.json"),read(folder/"summary.json")
    assert bank["inputs"]==read(file.with_suffix(".lock.json"))
    assert list(s["rows"])==list(bank["rows"]) and len(s["rows"])==24
    assert [r["seed"] for r in bank["rows"].values()]==plan["seeds"]
    span = np.array([str(r["span"]) for r in bank["rows"].values()])
    assert span.tolist()==["5","12","19","24"]*6
    for k,digest in bank["models"].items():
        assert sha256((folder/(k+".npz")).read_bytes()).hexdigest()==digest
    counts = []
    for case,row in s["rows"].items():
        source = folder/(case+".npz")
        assert sha256(source.read_bytes()).hexdigest()==row["sha256"]
        with np.load(source,allow_pickle=False) as d:
            equal(row["noise"],d["noise"])
            assert np.isfinite(d["hz"]).all() and np.all(d["noise"]>0)
            assert 0<=d["residual"].min()<=d["residual"].max()<=1.05e-5
            mask = d["wrong"]
            assert mask.shape==(4,6,512,96) and mask.dtype==np.uint8
            assert np.array_equal(mask[:,0,0],mask[:,2,0])
            assert np.array_equal(mask[:,0,:2],mask[:,1,:2])
            errors = np.unpackbits(mask,axis=-1).sum(-1,dtype=np.int64)
        assert row["errors"]==errors.sum(-1).tolist()
        counts.append(errors)
    e = np.stack(counts)
    assert s["bits_per_arm"]==24*4*512*768
    equal(e.sum((0,1,3))/s["bits_per_arm"],s["ber"])
    equal(e.mean((0,3))/768,s["by_snr"])
    equal(e[...,:5].mean((0,3))/768,s["first"])
    equal(e[...,256:].mean((0,3))/768,s["late"])
    for label in set(span):
        equal(e[span==label].mean((0,3))/768,s["by_span"][label])
    delta = {k:(e[:,:,i]-e[:,:,j]).mean((1,2))/768
             for k,(i,j) in plan["comparisons"].items()}
    verify(s,delta,span,"by_span",4)
