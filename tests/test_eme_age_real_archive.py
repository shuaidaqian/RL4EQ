"""按帧重新累计原始录波两类末窗，并核对前一轮连续接收结果。"""
from hashlib import sha256

import numpy as np

from tests.test_eme_linear_eval_archive import ROOT,read,equal


def test_original_age_replay():
    base = ROOT/"results"
    folder = base/"eme_age_real01"
    s = read(folder/"summary.json")
    assert read(folder/"run.json")["inputs"]==read(ROOT/"protocols/eme_age_real01.lock.json")
    old = {}
    for source in ("eme_transition_real01","eme_transfer01"):
        for k,r in read(base/source/"summary.json").items():
            old[k] = (r,base/source/(k+".npz"))
    assert len(old)==37 and s["failed"]==["21_36_54_00"]
    assert set(s["rows"])==set(old)-set(s["failed"])
    for k in s["failed"]:
        assert old[k][0]["status"]=="failed" and not (folder/(k+".npz")).exists()
    for speed,total in [("50",27),("40",7),("20",0),("10",0)]:
        stats = s["by_rate"][speed]
        all_e,last,blocks = [],[],[]
        for k,row in s["rows"].items():
            if row["rate"]!=int(speed):
                continue
            original,src = old[k]
            n = original["frames"]
            path = folder/(k+".npz")
            assert row["frames"]==n and row["rate"]==original.get("rate",50)
            assert sha256(path.read_bytes()).hexdigest()==row["sha256"]
            assert sha256(src.read_bytes()).hexdigest()==original["sha256"]
            with np.load(path,allow_pickle=False) as a,np.load(src,allow_pickle=False) as b:
                e,m,windows = a["full"],a["short"],a["blocks"]
                assert e.shape==(3,n) and m.shape==(3,5) and windows.shape==(n//64,3,93)
                assert np.array_equal(e[0],b["data"][0]["errors"])
                np.testing.assert_allclose(a["hz"],b["data"][0]["hz"],rtol=0,atol=1e-10)
                assert 0<=a["residual"]<=1.05e-5
            for x in [e,m,*[windows[...,i:j] for i,j in [(0,64),(64,88),(88,93)]]]:
                assert np.all((x>=0)&(x<=768))
                assert np.array_equal(x[...,0,:2],x[...,1,:2])
                assert np.array_equal(x[...,0,0],x[...,2,0])
            if n>=64:
                assert np.array_equal(windows[0,:,:64],e[:,:64])
            assert row["errors"]==e.sum(1).tolist()
            all_e.append(e)
            last.append(np.stack([m,e[:,-5:]]))
            blocks.extend(windows)
            for length in (5,3):
                assert row[f"last{length}"]==last[-1][...,-length:].sum(-1).tolist()
                assert row[f"blocks{length}"]==[
                    windows[...,j-length:j].sum((0,2)).tolist() for j in (93,88,64)]
        assert stats["blocks"]==len(blocks)==total and stats["segments"]==len(all_e)
        assert stats["bits"]==sum(e.shape[-1] for e in all_e)*768
        equal(stats["ber"],np.hstack(all_e).mean(1)/768)
        diff = np.array([e[1:].sum(1)-e[0].sum() for e in all_e])
        assert stats["signs"]==[(np.sign(diff)==v).sum(0).tolist() for v in (1,0,-1)]
        for length in (3,5):
            equal(stats[f"last{length}"],np.stack(last)[...,-length:].mean((0,3))/768)
            if total:
                for i,stop in enumerate([93,88,64]):
                    data = np.stack(blocks)[...,stop-length:stop]
                    equal(stats[f"blocks{length}"][i],data.mean((0,2))/768)
            else:
                assert f"blocks{length}" not in stats
