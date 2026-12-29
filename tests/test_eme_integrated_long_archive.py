"""逐位重算百径接收器在七条连续一万帧中的四项预定检验。"""
from hashlib import sha256

import numpy as np

from tests.test_eme_linear_eval_archive import ROOT,read,equal,verify


def test_long_pr_archive():
    folder = ROOT/"results/eme_integrated_long01"
    protocol = ROOT/"protocols/eme_integrated_long01.json"
    p,s,b = read(protocol),read(folder/"summary.json"),read(folder/"bank.json")
    assert b["inputs"]==read(protocol.with_suffix(".lock.json"))
    assert [r["seed"] for r in b["rows"].values()]==p["seeds"]
    original = read(ROOT/"results/eme_long01/bank.json")["rows"]
    assert list(s["rows"])==list(b["rows"])==list(original)
    assert len(s["rows"])==7 and s["bits_per_arm"]==215040000
    arrays = []
    for k,r in s["rows"].items():
        assert b["rows"][k]["source"]==original[k]["source"]
        assert b["rows"][k]["seed"]!=original[k]["seed"]
        path = folder/(k+".npz")
        assert sha256(path.read_bytes()).hexdigest()==r["sha256"]
        with np.load(path,allow_pickle=False) as f:
            equal(f["noise"],r["noise"])
            mask = f["wrong"]
            assert mask.shape==(4,2,10000,96) and mask.dtype==np.uint8
            assert np.array_equal(mask[:,0,:2],mask[:,1,:2])
            assert np.array_equal(f["hz"][:,0,:2],f["hz"][:,1,:2])
            assert np.isfinite(f["hz"]).all()
            assert 0<=f["residual"].min()<=f["residual"].max()==r["max_residual"]<=1.05e-5
            e = np.unpackbits(mask,axis=-1).sum(-1,dtype=np.int64)
        assert e.sum(-1).tolist()==r["errors"]
        arrays.append(e)
    e = np.stack(arrays)
    equal(e.sum((0,1,3))/s["bits_per_arm"],s["ber"])
    equal(e.mean((0,3))/768,s["by_snr"])
    equal(e[...,5000:].mean((0,3))/768,s["late"])
    block = []
    for j in range(10):
        a = e[...,1000*j:1000*(j+1)]
        equal(a.mean((0,3))/768,np.array(s["by_thousand"])[...,j])
        block.append((a[:,:,1]-a[:,:,0]).sum((1,2))/(4*1000*768))
    online,anchor = e[:,:,0],e[:,:,1]
    def rate(x):
        return x.sum((1,2))/(x.shape[1]*x.shape[2]*768)
    late = rate((anchor-online)[...,5000:])
    effects = dict(late=late,growth=late-rate((anchor-online)[...,2:5]),
                   sustained=np.min(block,axis=0),own=rate(online[...,:5])-rate(online[...,5000:]))
    verify(s,effects,count=1)
