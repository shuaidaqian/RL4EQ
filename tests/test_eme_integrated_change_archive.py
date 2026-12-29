"""从错误位掩码和触发记录重做三日变化试验与实录干预统计。"""
from hashlib import sha256

import numpy as np

from tests.test_eme_linear_eval_archive import ROOT,read,equal,verify

PLAN = ROOT/"protocols/eme_integrated_change01.json"


def unpack(path,row):
    assert sha256(path.read_bytes()).hexdigest()==row["sha256"]
    with np.load(path,allow_pickle=False) as f:
        w,d = f["wrong"],f["diag"]
        if "noise" in row:
            equal(row["noise"],f["noise"])
    assert np.array_equal(d["renewed"],d["strength"]==0)
    assert np.array_equal(d["renewed"][...,2,:],d["log_ratio"][...,2,:]>np.log(49))
    assert not d["renewed"][...,:2,:].any() and not d["renewed"][...,0].any()
    assert np.all(w[...,0:1,0,:]==w[...,1:,0,:])
    no_stop = ~d["renewed"][...,2,:].any(-1)
    assert np.array_equal(w[...,2,:,:][no_stop],w[...,1,:,:][no_stop])
    return w,np.unpackbits(w,axis=-1).sum(-1,dtype=np.int64),d["renewed"]


def test_pr_switch_real():
    folder = ROOT/"results/eme_integrated_change_real01"
    rows = read(folder/"summary.json")["rows"]
    assert read(folder/"run.json")["inputs"]==read(PLAN.with_suffix(".lock.json"))
    old = ROOT/"results/eme_projection_real01"
    refs = read(old/"summary.json")
    assert set(rows)==set(refs) and sum(len(t["events"]) for t in rows.values())==20
    for k,r in rows.items():
        w,e,g = unpack(folder/(k+".npz"),r)
        assert w.shape==(5,3,r["frames"],96)
        previous = old/(k+".npz")
        assert sha256(previous.read_bytes()).hexdigest()==refs[k]["sha256"]
        with np.load(previous,allow_pickle=False) as f:
            assert np.array_equal(w[0,0],f["wrong"][3])
        assert np.all(w[1:,:,:40]==w[:1,:,:40])
        starts = [t["sample"]//1024 for t in r["events"]]
        assert starts==list(range(40,r["frames"],96))
        assert r["errors"]==e.sum(-1).tolist()
        for v,b in [("early",e),("renewals",g)]:
            assert r[v]==sum(b[...,k:k+16].sum(-1) for k in starts).tolist()


def test_pr_switch_sim():
    folder = ROOT/"results/eme_integrated_change01"
    p,s,b = read(PLAN),read(folder/"summary.json"),read(folder/"bank.json")
    assert b["inputs"]==read(PLAN.with_suffix(".lock.json"))
    assert [r["seed"] for r in b["rows"].values()]==p["seeds"]
    orig = read(ROOT/"results/eme_age55/bank.json")["rows"]
    assert list(s["rows"])==list(b["rows"])==list(orig) and len(orig)==55
    assert set(orig).isdisjoint(read(ROOT/"results/eme_innovation01/bank.json")["rows"])
    errors,events = [],[]
    for name,r in s["rows"].items():
        assert orig[name]["source"]==b["rows"][name]["source"]
        w,e,g = unpack(folder/(name+".npz"),r)
        assert w.shape==(4,2,5,3,64,96) and np.all(w[:,:,1:,:,:32]==w[:,:,:1,:,:32])
        assert r["early"]==e[...,32:48].sum((0,1,4)).tolist()
        errors.append(e)
        events.append(g)
    data,gates = np.stack(errors),np.stack(events)
    tests = {}
    for h,case in enumerate(p["cases"]):
        windows = dict(event=(32,33),after1_3=(33,36),after4_7=(36,40),after8_15=(40,48),
                       early=(32,48),late=(48,64),all=(0,64))
        for k,(i,j) in windows.items():
            e = data[:,:,:,h,:,i:j]
            d = s["windows"][case][k]
            assert d["bits"]==55*4*2*(j-i)*768
            assert d["counts"]==e.sum((0,1,2,4)).tolist()
            assert d["renewals"]==gates[:,:,:,h,:,i:j].sum((0,1,2,4)).tolist()
            equal(d["ber"],e.sum((0,1,2,4))/d["bits"])
            equal(d["by_snr"],e.mean((0,2,4))/768)
        if h:
            for key,(i,j) in p["comparisons"].items():
                a = data[:,:,:,h,i,32:48]-data[:,:,:,h,j,32:48]
                tests[case+"_"+key] = a.sum((1,2,3))/(4*2*16*768)
    assert len(tests)==12
    verify(s,tests,count=3)
