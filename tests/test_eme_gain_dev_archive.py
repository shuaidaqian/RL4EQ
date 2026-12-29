"""从逐位归档独立复算公共电压尺度筛查，检查配对前缀、估噪和选择方向。"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

DOC = Path(__file__).resolve().parents[1]/"docs"
OUT = DOC/"results/eme_gain_dev01"
DEV = DOC/"results/eme_innovation01"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def test_dev_training_scale():
    value = read(DOC/"results/eme_gain_fit01/scale.json")
    source = DOC/"results/eme_tracks_train01/summary.json"
    assert value["source"]==sha256(source.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    assert len(value["moment"])==11 and all(k[:8]=="20250910" for k in value["moment"])
    s = np.sqrt(np.mean(list(value["moment"].values())))
    assert np.isclose(s,value["log_rms"]) and np.isclose(40*s/np.log(10),value["step_db"])


def verify_one(folder,k,record,shape):
    path = folder/(k+".npz")
    assert sha256(path.read_bytes()).hexdigest()==record["sha256"]
    with np.load(path,allow_pickle=False) as f:
        w,d,n = f["wrong"],f["diag"],f["noise"]
    assert w.shape==(*shape,96) and w.dtype==np.uint8 and d.shape==shape
    assert np.all(w[:,:,:,:,:32]==w[:,:,:1,:,:32])
    assert np.all(w[:,:,:,:,0]==w[:,:,:,:1,0])
    assert np.all(d[:,:,:,:,:32]==d[:,:,:1,:,:32])
    assert np.all(d["gain"][...,0]==1.) and np.all(d["gain"][:,:,:,0]==1.)
    assert np.array_equal(d["strength"]==0,d["renewed"])
    assert np.isfinite(d["residual"]).all() and 0<=d["residual"].min()<=d["residual"].max()<=1.05e-5
    e = np.unpackbits(w,axis=-1).sum(-1,dtype=np.int64)
    assert record["counts"]==e[...,32:48].sum((0,1,4)).tolist()
    return w,e,d,n


def test_dev_summary():
    s = read(OUT/"summary.json")
    lock = read(DOC/"protocols/eme_gain_dev01.lock.json")
    assert read(OUT/"run.json")["inputs"]==lock
    assert list(s["rows"])==list(read(DEV/"bank.json")["rows"]) and len(s["rows"])==21
    data,gates,levels = [],[],[]
    for k,row in s["rows"].items():
        w,e,d,n = verify_one(OUT,k,row,(4,4,2,3,64))
        with np.load(DEV/(k+".npz"),allow_pickle=False) as prev:
            np.testing.assert_array_equal(n,prev["noise"])
        data.append(e)
        gates.append(d["renewed"])
        levels.append(d["gain"])
    errors,clears,volts = map(np.stack,(data,gates,levels))
    for key,(i,j) in dict(all=(0,64),early=(32,48),late=(48,64),onset=(32,33),during=(33,40),
                          off=(40,41),after=(41,48)).items():
        r = s["windows"][key]
        a = errors[...,i:j]
        x = a.sum((1,2,5))
        assert r["counts"]==x.sum(0).tolist() and r["bits"]==21*4*4*(j-i)*768
        assert r["wins"]==(x[:,:,:1]>x).sum(0).tolist() and r["ties"]==(x[:,:,:1]==x).sum(0).tolist()
        assert r["by_snr"]==a.sum((0,2,5)).tolist()
        assert r["changes"]==clears[...,i:j].sum((0,1,2,5)).tolist()
        np.testing.assert_allclose(r["mean_gain"],volts[...,i:j].mean((0,1,2,5)),rtol=1.e-13)
    a = errors[...,32:48].sum((0,1,2,5))
    gain = a[1,0]-a[1]
    net = np.where(gain>0,gain-np.maximum(0,a[0]-a[0,0]),0)
    assert net.tolist()==s["net"]
    assert s["select"]==(["sp","power","pilot"][net.argmax()] if net.max()>0 else None)
