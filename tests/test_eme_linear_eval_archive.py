"""独立从逐帧计数和符号偏移核算五日方向、窗口与多重比较结果。"""
from hashlib import sha256
import json
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"docs"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def equal(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-14)


def records(name):
    folder = ROOT/"results"/name
    file = ROOT/"protocols"/(name+".json")
    p,bank,s = read(file),read(folder/"bank.json"),read(folder/"summary.json")
    assert bank["inputs"]==read(file.with_suffix(".lock.json"))
    assert list(s["rows"])==list(bank["rows"]) and len(s["rows"])==21
    assert [r["seed"] for r in bank["rows"].values()]==p["seeds"]
    data = []
    for stamp,row in s["rows"].items():
        source = folder/(stamp+".npz")
        assert sha256(source.read_bytes()).hexdigest()==row["sha256"]
        with np.load(source,allow_pickle=False) as f:
            a = f["data"]
            equal(f["noise"],row["noise"])
        e = a["errors"].astype(np.int64)
        assert e.min()>=0 and e.max()<=768
        if "errors" in row:
            assert row["errors"]==e.sum(-1).tolist()
        else:
            assert np.array_equal(a[:,:,0,:,:80],a[:,:,1,:,:80])
            assert np.array_equal(a[:,:,0,:,:80],a[:,:,2,:,:80])
        data.append(e)
    return p,s,np.stack(data)


def verify(s,diffs,groups=None,key="by_date",count=5):
    dates = np.array([k[:8] for k in s["rows"]] if groups is None else groups)
    assert len(set(dates))==count and set(diffs)==set(s["tests"])
    raw = {}
    for k,delta in diffs.items():
        r = s["tests"][k]
        equal(r["per_track"],delta)
        equal(r["difference"],np.mean(delta))
        for day in set(dates):
            equal(r[key][day],np.mean(delta[dates==day]))
        w = int((delta>0).sum())
        assert r["wins"]==w and r["ties"]==int((delta==0).sum())
        raw[k] = sum(comb(len(delta),j) for j in range(w,len(delta)+1))/2**len(delta)
        assert r["p"]==raw[k]
    bound = 0.
    for j,k in enumerate(sorted(raw,key=raw.get)):
        bound = min(1.,max(bound,(len(raw)-j)*raw[k]))
        r = s["tests"][k]
        assert r["holm"]==bound
        assert r["supported"]==(bound<.05 and r["difference"]>0 and min(r[key].values())>0)


def test_linear_eval():
    p,s,e = records("eme_linear_eval01")
    assert e.shape==(21,4,7,1000) and s["bits"]==64512000
    equal(e.sum((0,1,3))/s["bits"],s["ber"])
    equal(e.mean((0,3))/768,s["by_snr"])
    equal(e[...,0].mean(0)/768,s["first"])
    equal(e[...,500:].mean((0,3))/768,s["late"])
    for day,d in s["by_day"].items():
        equal(e[[k.startswith(day) for k in s["rows"]]].mean((0,3))/768,d)
    diff = {}
    for k,(i,j) in p["comparisons"].items():
        diff[k] = (e[:,:,i]-e[:,:,j]).mean((1,2))/768
    verify(s,diff)
