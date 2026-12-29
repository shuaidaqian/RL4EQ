"""从逐位结果重建连续混合变化表，核对原样输入、逐帧选择和同输入后的判决差。"""
from hashlib import sha256

import numpy as np

from tests.test_eme_gain_guard_archive import DOC,read,reconstruct

OUT = DOC/"results/eme_gain_stream01"
OLD = DOC/"results/eme_integrated_long01"


def test_mixed_continuous_archive():
    p = read(DOC/"protocols/eme_gain_stream01.json")
    s = read(OUT/"summary.json")
    fit = read(DOC/"results/eme_gain_guard01/training.json")
    before = read(OLD/"summary.json")["rows"]
    assert read(OUT/"run.json")["inputs"]==read(DOC/"protocols/eme_gain_stream01.lock.json")
    assert list(s["rows"])==list(before) and len(before)==7 and s["arms"]==p["arms"]
    for j,(name,row) in enumerate(s["rows"].items()):
        src,path = [d/(name+".npz") for d in (OLD,OUT)]
        assert sha256(path.read_bytes()).hexdigest()==row["sha256"]
        assert sha256(src.read_bytes()).hexdigest()==before[name]["sha256"]
        with np.load(path,allow_pickle=False) as f,np.load(src,allow_pickle=False) as g:
            w,y,active,n = f["wrong"],f["logp"],f["active"],f["noise"]
            assert w.shape==(2,4,7,2048,96) and w.dtype==np.uint8
            assert np.array_equal(n,g["noise"])
            assert np.array_equal(w[0,:,:2],g["wrong"][:,:,:2048])
            assert np.array_equal(w[0,:,:,:32],w[1,:,:,:32])
            assert np.array_equal(w[:,:,0,:2],w[:,:,1,:2])
            assert np.all(np.isfinite(f["residual"])) and f["residual"].max()<=1.05e-5
        centers = np.array(fit["centers"])
        slots = np.searchsorted(np.sqrt(centers[1:]*centers[:-1]),n)
        limits = np.asarray(fit["limits"])[3-slots]
        for k in range(2):
            np.testing.assert_array_equal(reconstruct(y[k,:,None,None,:],limits)[:,0,0],active[k])
        for a,b in ((3,5),(4,6)):
            assert np.array_equal(w[:,:,a][active],w[:,:,b][active])
            assert np.array_equal(w[:,:,2][~active],w[:,:,b][~active])
        mask = np.ones(2048,bool)
        tags = {"all":np.arange(2048)}
        assert len(row["events"])==32
        for i,r in enumerate(row["events"]):
            start = 32+64*i
            assert r==dict(frame=start,offset=256*((i//4+j)%4),sign=(-1)**(j+i//16),
                           kind=p["types"][(i+j)%4])
            mask[start:start+8+int(r["offset"]>0)] = False
        assert np.array_equal(y[0][:,mask],y[1][:,mask])
        for case in p["types"]:
            ticks = np.array([r["frame"] for r in row["events"] if r["kind"]==case])
            assert ticks.shape==(8,)
            for label,a,b in [("early",0,16),("return",9,16),("late",16,32)]:
                tags[case+"_"+label] = (ticks[:,None]+np.arange(a,b)).ravel()
        counts = np.unpackbits(w,axis=-1).sum(-1,dtype=np.int64)
        diff = np.unpackbits(w[0]^w[1],axis=-1).sum(-1,dtype=np.int64)
        assert set(tags)==set(row["windows"])
        for tag,ix in tags.items():
            ref = row["windows"][tag]
            a = counts[...,ix].sum(-1)
            assert a.tolist()==ref["by_snr"]
            assert a.sum(1).tolist()==ref["errors"] and ref["bits"]==len(ix)*4*768
            assert active[...,ix].sum((1,2)).tolist()==ref["active"]
            flips = diff[...,ix].sum((0,2))
            assert flips.tolist()==ref["flips"]
            assert np.all(flips>=abs((a[1]-a[0]).sum(0)))
            assert np.all((flips-(a[1]-a[0]).sum(0))%2==0)
    for tag,record in s["groups"].items():
        for field,v in record.items():
            assert np.sum([row["windows"][tag][field] for row in s["rows"].values()],axis=0).tolist()==v
