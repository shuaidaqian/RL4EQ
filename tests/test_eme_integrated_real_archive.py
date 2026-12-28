"""核对六段真实收发信号、固定先验的原有判决、末尾与完整块窗口。"""
from hashlib import sha256

import numpy as np

from tests.test_eme_linear_eval_archive import ROOT,read,equal


def test_integrated_real_counts():
    base = ROOT/"results/eme_projection_real01"
    folder = ROOT/"results/eme_integrated_real01"
    assert read(folder/"run.json")["inputs"]==read(ROOT/"protocols/eme_integrated01.lock.json")
    ref,s = read(base/"summary.json"),read(folder/"summary.json")
    assert set(s["rows"])==set(ref) and len(ref)==6
    stats = s["stats"]
    data,tail,blocks = [],[],[]
    for stamp,r in s["rows"].items():
        path,old = (f/(stamp+".npz") for f in (folder,base))
        assert sha256(path.read_bytes()).hexdigest()==r["sha256"]
        assert sha256(old.read_bytes()).hexdigest()==ref[stamp]["sha256"]
        with np.load(path,allow_pickle=False) as f,np.load(old,allow_pickle=False) as g:
            e,m,b = f["full"],f["short"],f["blocks"]
            assert e.shape==(3,ref[stamp]["frames"]) and m.shape==(3,5)
            baseline = np.unpackbits(g["wrong"][3],axis=-1).sum(-1,dtype=np.int64)
            assert np.array_equal(e[0],baseline)
            np.testing.assert_allclose(f["hz"],g["hz"][3],atol=1e-10,rtol=0)
        assert np.array_equal(b[0,:,:64],e[:,:64]) and r["errors"]==e.sum(1).tolist()
        for x in (e,m,b[...,:64],b[...,64:88],b[...,88:]):
            assert np.all((x>=0)&(x<=768))
            assert np.array_equal(x[...,0,:2],x[...,1,:2])
            assert np.array_equal(x[...,0,0],x[...,2,0])
        data.append(e)
        tail.append(np.stack([m,e[:,-5:]]))
        blocks.extend(b)
        for length in (5,3):
            assert r[f"last{length}"]==tail[-1][...,-length:].sum(-1).tolist()
            assert r[f"blocks{length}"]==[b[...,j-length:j].sum((0,2)).tolist() for j in (93,88,64)]
    assert stats["bits"]==1512192 and stats["blocks"]==len(blocks)==27
    equal(stats["ber"],np.hstack(data).mean(1)/768)
    diffs = np.stack([x[1:].sum(1)-x[0].sum() for x in data])
    assert stats["signs"]==[(np.sign(diffs)==v).sum(0).tolist() for v in (1,0,-1)]
    for length in (3,5):
        equal(stats[f"last{length}"],np.stack(tail)[...,-length:].mean((0,3))/768)
        for i,stop in enumerate([93,88,64]):
            equal(stats[f"blocks{length}"][i],np.stack(blocks)[...,stop-length:stop].mean((0,2))/768)
