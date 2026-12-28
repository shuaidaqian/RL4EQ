"""以每一段的原有位掩码检查两批轨迹、首尾窗口、日期与联合多重检验。"""
from hashlib import sha256
from math import comb

import numpy as np

from tests.test_eme_linear_eval_archive import ROOT,read,equal


def test_projection_pairing():
    folder = ROOT/"results/eme_projection01"
    protocol = ROOT/"protocols/eme_projection01.json"
    p,s,b = read(protocol),read(folder/"summary.json"),read(folder/"bank.json")
    assert b["inputs"]==read(protocol.with_suffix(".lock.json"))
    assert [r["seed"] for r in b["rows"].values()]==p["seeds"]
    assert len({r["source"] for r in b["rows"].values()})==len(b["rows"])==76
    assert list(s["rows"])==list(b["rows"])
    a = read(ROOT/"results/eme_age01/bank.json")["rows"]
    b55 = read(ROOT/"results/eme_age55/bank.json")["rows"]
    assert list(b["rows"])==[*a,*b55]
    effects = []
    for key,refs in [("A",a),("B",b55)]:
        out = s["cohorts"][key]
        rows = []
        for name,ref in refs.items():
            r = s["rows"][name]
            path = folder/(name+".npz")
            assert ref["source"]==b["rows"][name]["source"]
            assert sha256(path.read_bytes()).hexdigest()==r["sha256"]
            with np.load(path,allow_pickle=False) as f:
                mask = f["wrong"]
                assert mask.shape==(4,2,8,96,96)
                equal(f["noise"],r["noise"])
                assert np.isfinite(f["hz"]).all()
                assert 0<=f["residual"].min()<=f["residual"].max()<=1.05e-5
                e = np.unpackbits(mask,axis=-1).sum(-1,dtype=np.int64)
            assert r["errors"]==e.sum((1,3)).tolist()
            rows.append(e)
        data = np.stack(rows)
        n = len(data)
        dates = np.array([k[:8] for k in refs])
        assert out["bits_per_arm"]==n*4*2*96*768
        equal(data.sum((0,1,2,4))/out["bits_per_arm"],out["ber"])
        equal(data.mean((0,2,4))/768,out["by_snr"])
        equal(data.mean((0,1,4))/768,out["by_window"])
        for day in set(dates):
            equal(data[dates==day].mean((0,1,2,4))/768,out["by_date"][day])
        for k,(left,right) in p["comparisons"].items():
            l,r = (p["arms"].index(v) for v in (left,right))
            t = out["tests"][k]
            d = (data[:,:,:,l]-data[:,:,:,r]).sum((1,2,3))/(4*192*768)
            equal(d,t["per_track"])
            equal(d.mean(),t["difference"])
            for day in set(dates):
                equal(d[dates==day].mean(),t["by_date"][day])
            w = int((d>0).sum())
            assert w==t["wins"] and t["ties"]==int((d==0).sum())
            assert t["p"]==sum(comb(n,i) for i in range(w,n+1))/2**n
            effects.append(t)
    assert len(effects)==16
    h = 0.
    for i,t in enumerate(sorted(effects,key=lambda r:r["p"])):
        h = min(1.,max(h,(16-i)*t["p"]))
        equal(t["holm"],h)
        assert t["supported"]==(h<.05 and t["difference"]>0 and min(t["by_date"].values())>0)
    assert s["replicated"]==[k for k in p["comparisons"]
                             if all(r["tests"][k]["supported"] for r in s["cohorts"].values())]
