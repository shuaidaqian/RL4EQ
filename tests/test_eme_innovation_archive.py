"""用逐位记录独立复核 5 种输入与 6 个接收器，重算恢复效应与 Holm 上界。"""
from hashlib import sha256

import numpy as np

from tests.test_eme_innovation_real_archive import decisions
from tests.test_eme_linear_eval_archive import ROOT,read,equal,verify


def test_innovation_counts():
    folder = ROOT/"results/eme_innovation01"
    plan = ROOT/"protocols/eme_innovation01.json"
    p,s,bank = read(plan),read(folder/"summary.json"),read(folder/"bank.json")
    assert bank["inputs"]==read(plan.with_suffix(".lock.json"))
    assert list(s["rows"])==list(bank["rows"]) and len(s["rows"])==21
    assert [r["seed"] for r in bank["rows"].values()]==p["seeds"]
    errors,gates = [],[]
    for name,row in s["rows"].items():
        path = folder/(name+".npz")
        assert sha256(path.read_bytes()).hexdigest()==row["sha256"]
        with np.load(path,allow_pickle=False) as f:
            equal(f["noise"],row["noise"])
            m,d = f["wrong"],f["diag"]
            assert m.shape==(4,4,5,6,64,96)
            decisions(d)
            assert np.all(m[:,:,1:,:,:32]==m[:,:,:1,:,:32])
            assert np.all(d[:,:,1:,:,:32]==d[:,:,:1,:,:32])
            assert np.all(m[...,1:,0,:]==m[...,0:1,0,:])
            e = np.unpackbits(m,axis=-1).sum(-1,dtype=np.int64)
            g = d["renewed"]
            assert row["early"]==e[...,32:48].sum((0,1,4)).tolist()
            assert row["renewals"]==g[...,32:48].sum((0,1,4)).tolist()
            for i in (0,3):
                for j in (i+1,i+2):
                    idx = ~g[...,j,:].any(-1)
                    assert np.array_equal(m[...,i,:,:][idx],m[...,j,:,:][idx])
            errors.append(e)
            gates.append(g)
    e,g = np.stack(errors),np.stack(gates)
    contrasts = {}
    for h,condition in enumerate(p["cases"]):
        windows = {"event":(32,33),"after1_3":(33,36),"after4_7":(36,40),
                   "after8_15":(40,48),"early":(32,48),"late":(48,64),"all":(0,64)}
        for k,(l,r) in windows.items():
            a = e[:,:,:,h,:,l:r]
            rec = s["windows"][condition][k]
            assert rec["bits"]==21*4*4*(r-l)*768
            assert rec["counts"]==a.sum((0,1,2,4)).tolist()
            assert rec["renewals"]==g[:,:,:,h,:,l:r].sum((0,1,2,4)).tolist()
            equal(rec["ber"],a.sum((0,1,2,4))/rec["bits"])
            equal(rec["by_snr"],a.mean((0,2,4))/768)
        if h:
            for key,(i,j) in p["comparisons"].items():
                v = e[:,:,:,h,i,32:48]-e[:,:,:,h,j,32:48]
                contrasts[condition+"_"+key] = v.mean((1,2,3))/768
    assert len(contrasts)==24
    verify(s,contrasts)
