"""直接从每位错误标志重算同刻效应，独立校验窗口对齐与多重比较。"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from tests.test_eme_linear_eval_archive import verify,equal

ROOT = Path(__file__).resolve().parents[1]/"docs"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def unpack(name):
    folder = ROOT/"results"/name
    p = read(ROOT/"protocols"/(name+".json"))
    bank = read(folder/"bank.json")
    s = read(folder/"summary.json")
    assert bank["inputs"]==read(ROOT/"protocols"/(name+".lock.json"))
    assert list(s["rows"])==list(bank["rows"])
    assert [r["seed"] for r in bank["rows"].values()]==p["seeds"]
    data = []
    for stamp,row in s["rows"].items():
        f = folder/(stamp+".npz")
        assert sha256(f.read_bytes()).hexdigest()==row["sha256"]
        with np.load(f,allow_pickle=False) as d:
            equal(d["noise"],row["noise"])
            b = d["wrong"]
            assert b.shape==(4,15,3,93,96)
            for start in (0,64,88):
                assert np.array_equal(b[:,:,0,start],b[:,:,2,start])
                assert np.array_equal(b[:,:,0,start:start+2],b[:,:,1,start:start+2])
            errors = np.unpackbits(b,axis=-1).sum(-1,dtype=np.int64)
            assert errors[...,:64].sum((1,3)).tolist()==row["errors"]
            data.append(errors)
    return p,s,np.stack(data)


def contrasts(name):
    p,s,e = unpack(name)
    assert s["bits_per_arm"]==len(e)*4*960*768
    equal(s["by_age"],e[...,:64].mean((0,2))/768)
    equal(s["all_frames"],e[...,:64].mean((0,2,4))/768)
    dates = np.array([k[:8] for k in s["rows"]])
    for n in (3,5):
        for k,j in [("64",64),("24",88),("5",93)]:
            vals = e[...,j-n:j].mean((2,4))/768
            equal(s[f"matched{n}"][k],vals.mean(0))
            for day in set(dates):
                equal(s["by_day"][day][f"matched{n}"][k],vals[dates==day].mean(0))
    effects = {}
    for i,db in enumerate(p["snrs"]):
        online,anchor,fresh = (e[:,i,:,k] for k in range(3))
        gap = anchor-online
        def avg(x):
            return x.mean((1,2))/768
        effects[f"own_{db}"] = avg(online[:,:,88:93]-online[:,:,59:64])
        effects[f"growth_{db}"] = avg(gap[:,:,61:64]-gap[:,:,90:93])
        effects[f"late_{db}"] = avg(gap[:,:,59:64])
        effects[f"channel_{db}"] = avg((fresh-online)[:,:,59:64])
        effects[f"natural_{db}"] = avg(online[:,:,:5]-online[:,:,59:64])
    return s,e,effects


def test_age_statistics():
    s,e,effects = contrasts("eme_age01")
    assert len(e)==21 and len(effects)==20
    verify(s,effects)
