"""从每帧误码重算万帧主窗、方向、跨界帧和两步差异。"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/"docs/results"
OUT = RESULTS/"eme_long01"


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def test_complete_long_records():
    from eme_long.analysis import summarize
    plan = read(ROOT/"docs/protocols/eme_long01.json")
    baseline = read(RESULTS/"eme_transition_train01/summary.json")["policy"]
    tuned = read(RESULTS/"eme_long_tune01/summary.json")["policy"]
    bank = read(OUT/"bank.json")
    assert bank["inputs"]==read(ROOT/"docs/protocols/eme_long01.score.lock.json")
    assert [v["seed"] for v in bank["rows"].values()]==plan["seeds"]
    result = summarize(OUT,bank["rows"],plan,baseline,tuned)
    assert result==read(OUT/"summary.json")


def test_independent_long_statistics():
    plan = read(ROOT/"docs/protocols/eme_long01.json")
    s = read(OUT/"summary.json")
    arrays = []
    for name,row in s["rows"].items():
        with np.load(OUT/(name+".npz"),allow_pickle=False) as f:
            a = f["data"]
        assert a.shape==(4,10,10000)
        e = a["errors"]
        assert row["late"]==e[...,5000:].sum(-1).tolist()
        arrays.append(e)
        wrong = e[:,9].sum(1)-e[:,0].sum(1)
        disagreement = np.array(row["fast_disagreed"])
        assert np.all(disagreement>=abs(wrong)) and not np.any((disagreement-wrong)%2)
    errors = np.stack(arrays)
    assert errors.shape==(7,4,10,10000) and s["bits"]==215040000
    assert np.allclose(errors.sum((0,1,3))/s["bits"],s["ber"],atol=1e-14,rtol=0)
    assert np.allclose(errors[...,5000:].sum((0,1,3))*2/s["bits"],s["late_ber"],atol=1e-14,rtol=0)
    raw = []
    for k,(l,r) in plan["comparisons"].items():
        d = errors[:,:,l,5000:].sum((1,2))-errors[:,:,r,5000:].sum((1,2))
        assert d.tolist()==s["tests"][k]["per_track"]
        p = binom.sf((d>0).sum()-1,7,.5)
        assert p==s["tests"][k]["raw"]
        raw.append((p,k))
    v = 0.
    for j,(p,k) in enumerate(sorted(raw)):
        v = min(1.,max(v,p*(6-j)))
        assert s["tests"][k]["holm"]==v
        assert s["tests"][k]["supported"]==(v<.05 and s["tests"][k]["difference"]>0 and s["eligible"])
    for time,frame in zip((60,120,180),s["boundary"],strict=True):
        start = plan["start"]*50000+plan["first"]+(int(frame)+plan["acquisition"])*1024
        assert start<time*50000<start+1024
    for window,records in s["restart"].items():
        left,right = map(int,window.split("-"))
        idx = np.concatenate([np.arange(i+left-1,i+right) for i in range(100,10000,100)])
        expected = np.take(errors[:,:,[0,3]],idx,axis=-1).mean((0,3))/768
        assert np.allclose(expected,records,rtol=0,atol=1e-14)
