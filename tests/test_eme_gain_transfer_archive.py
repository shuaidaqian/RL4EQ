"""从新刺激归档重建统计，逐位复核原始波形及 SP 基线。"""
from hashlib import sha256
from math import comb

import numpy as np

from tests.test_eme_gain_dev_archive import DOC,OUT as DEV,read,verify_one

DIR = DOC/"results/eme_gain_transfer01"
OBS = DOC/"results/eme_gain_real01"
PLAN = DOC/"protocols/eme_gain_transfer01.json"


def test_real():
    report = read(OBS/"summary.json")
    ref = DOC/"results/eme_integrated_change_real01"
    s = read(ref/"summary.json")
    assert read(OBS/"run.json")["inputs"]==read(PLAN.with_suffix(".lock.json"))
    assert report["selected"]==read(DEV/"summary.json")["select"]
    assert len(s["rows"])==6 and list(report["rows"])==list(s["rows"])
    for k,r in report["rows"].items():
        path = OBS/(k+".npz")
        old = ref/path.name
        assert sha256(path.read_bytes()).hexdigest()==r["sha256"]
        assert sha256(old.read_bytes()).hexdigest()==s["rows"][k]["sha256"]
        with np.load(path,allow_pickle=False) as f,np.load(old,allow_pickle=False) as g:
            np.testing.assert_array_equal(f["decisions"][:,0],g["decisions"][:,2])
            w,d = f["wrong"],f["diag"]
            np.testing.assert_array_equal(w[:,0],g["wrong"][:,2])
            assert np.all(w[1:,:,:40]==w[:1,:,:40]) and w.shape==(5,3,r["frames"],96)
            e = np.unpackbits(w,axis=-1).sum(-1,dtype=np.int64)
            offsets = [a["sample"]//1024 for a in s["rows"][k]["events"]]
            assert r["early"]==sum(e[...,t:t+16].sum(-1) for t in offsets).tolist()
            assert r["errors"]==e.sum(-1).tolist()
            assert r["renewals"]==d["renewed"].sum(2).tolist()
            assert np.isfinite(d["residual"]).all() and d["residual"].max()<=1.05e-5
            np.testing.assert_allclose(d["gain"].mean(2),r["mean_gain"])


def test_extra_inputs_and_directions():
    p = read(PLAN)
    report = read(DIR/"summary.json")
    bank = read(DIR/"bank.json")
    assert list(bank["rows"])==list(report["rows"]) and len(bank["rows"])==55
    assert bank["inputs"]==read(PLAN.with_suffix(".lock.json"))
    assert [r["seed"] for r in bank["rows"].values()]==p["seeds"]
    assert set(report["rows"]).isdisjoint(read(DEV/"summary.json")["rows"])
    original = read(DOC/"results/eme_integrated_change01/bank.json")["rows"]
    assert list(bank["rows"])==list(original)
    assert set(p["seeds"]).isdisjoint(r["seed"] for r in original.values())
    winner = read(DEV/"summary.json")["select"]
    assert winner==report["selected"] and winner in ("power","pilot")
    i = p["arms"].index(winner)
    raw,gates,info = [],[],[]
    for k,r in report["rows"].items():
        assert bank["rows"][k]["source"]==original[k]["source"]
        w,e,d,n = verify_one(DIR,k,r,(4,2,7,3,64))
        assert np.isfinite(n).all() and n.min()>0
        raw.append(e)
        gates.append(d["renewed"])
        info.append(d["gain"])
    data,g,u = map(np.stack,(raw,gates,info))
    for key,(a,b) in dict(all=(0,64),early=(32,48),late=(48,64),onset=(32,33),during=(33,40),
                          off=(40,41),after=(41,48)).items():
        y = data[...,a:b]
        r = report["windows"][key]
        assert r["bits"]==55*4*2*(b-a)*768
        assert y.sum((0,1,2,5)).tolist()==r["counts"] and y.sum((0,2,5)).tolist()==r["by_snr"]
        assert g[...,a:b].sum((0,1,2,5)).tolist()==r["changes"]
        np.testing.assert_allclose(u[...,a:b].mean((0,1,2,5)),r["mean_gain"])
    days = np.array([k[:8] for k in report["rows"]])
    bounds,conditions = {},{}
    for condition in ("gain","mild","deep"):
        x = data[:,:,:,p["cases"].index(condition),:,32:48].sum((1,2,4))
        for j in (0,3-i):
            k = condition+"_"+p["arms"][j]
            v = (x[:,j]-x[:,i])/(768*16*8)
            r = report["tests"][k]
            assert r["per_track"]==v.tolist() and abs(v.mean()-r["difference"])<1.e-14
            wins = int((v>0).sum())
            assert r["wins"]==wins and r["ties"]==(v==0).sum()
            groups = {s:float(v[days==s].mean()) for s in set(days)}
            assert len(groups)==3 and groups==r["by_date"]
            bounds[k] = sum(comb(55,j) for j in range(wins,56))/2**55
            assert bounds[k]==r["p"]
            conditions[k] = v.mean()>0 and min(groups.values())>0
    adjusted = 0.
    assert set(report["tests"])==set(bounds)
    for j,k in enumerate(sorted(bounds,key=bounds.get)):
        adjusted = min(1.,max(adjusted,(6-j)*bounds[k]))
        assert report["tests"][k]["holm"]==adjusted
        assert report["tests"][k]["supported"]==bool(adjusted<.05 and conditions[k])
