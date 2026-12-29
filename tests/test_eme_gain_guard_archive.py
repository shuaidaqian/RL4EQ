"""只用归档复核开关。独立计算训练阈值、滞回轨迹及两路选择后的误码。"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

DOC = Path(__file__).resolve().parents[1]/"docs"
OUT = DOC/"results/eme_gain_guard01"
LOCK = DOC/"protocols/eme_gain_guard01.lock.json"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def reconstruct(logp,limits):
    # 以额外的参考电平数组并行计算所有序列。负无穷表示关闭。
    reference = np.full(logp.shape[:-1],-np.inf)
    on = np.zeros(logp.shape,bool)
    for t in range(1,logp.shape[-1]):
        now,prev = logp[...,t],logp[...,t-1]
        start = (reference==-np.inf)&(prev-now>limits[:,None,None])
        stop = (reference!=-np.inf)&(reference-now<=limits[:,None,None]*.5)
        reference[start] = prev[start]
        reference[stop] = -np.inf
        on[...,t] = np.isfinite(reference)
    return on


def test_threshold_and_gate():
    fit = read(OUT/"training.json")
    choice = read(OUT/"inputs.json")
    assert fit["inputs"]==choice["inputs"]==read(LOCK)
    assert digest(OUT/"training.json")==choice["training"]
    assert digest(OUT/"training.npz")==fit["sha256"]
    assert all(t.startswith("20250910") for t in fit["tracks"])
    assert fit["snrs"]==[0,5,10,15]
    with np.load(OUT/"training.npz",allow_pickle=False) as f:
        logs = f["logp"]
    assert logs.shape==(11,4,192)
    m = np.max(np.abs(logs[:,:,1:]-logs[:,:,:-1]),axis=-1)
    np.testing.assert_array_equal(m,fit["maximum"])
    limits = m.max(0)
    np.testing.assert_array_equal(limits,fit["limits"])
    np.testing.assert_allclose(10*limits/np.log(10),fit["power_drop_db"])
    centers = np.array(fit["centers"])
    assert len(choice["rows"])==61
    for k,row in choice["rows"].items():
        f = OUT/"switches"/(k+".npz")
        assert digest(f)==row["sha256"]
        with np.load(f,allow_pickle=False) as z:
            active,logp = z["active"],z["logp"]
        assert np.isfinite(logp).all() and list(active.shape)==list(logp.shape)==row["shape"]
        assert active.dtype==bool and not active[...,0].any()
        bins = (np.asarray(row["noise"])[:,None]**2>centers[1:]*centers[:-1]).sum(1)
        assert limits[::-1][bins].tolist()==row["limits"]
        np.testing.assert_array_equal(reconstruct(logp,limits[::-1][bins]),active)
        assert active.sum((0,1,3)).tolist()==row["active"]


def test_recomputed_per_bit():
    s = read(OUT/"summary.json")
    choice = read(OUT/"inputs.json")
    live = read(OUT/"live.json")
    assert live["inputs"]==read(LOCK) and digest(OUT/"inputs.json")==live["choices"]
    assert digest(OUT/"live.json")==s["live"] and list(s["rows"])==list(choice["rows"])
    raw = read(DOC/"results/eme_integrated_change_real01/summary.json")["rows"]
    assert set(live["rows"])=={next(iter(s["rows"])),*raw}
    assert s["live_bits"]==(1969+4*2*7*64)*768
    for kind,st in (("sim","transfer"),("raw","real")):
        ref = DOC/"results"/f"eme_gain_{st}01"
        previous = read(ref/"summary.json")["rows"]
        for k,r in previous.items():
            target = s["rows"][k]
            assert target["source"]==kind
            f = ref/(k+".npz")
            assert digest(f)==target["reference"]==r["sha256"]
            with np.load(f,allow_pickle=False) as z,np.load(OUT/"switches"/f.name,allow_pickle=False) as g:
                wrong,mask = z["wrong"],g["active"]
            if kind=="raw":
                wrong = wrong[None,None]
            base = wrong[:,:,:,0]
            new = wrong[:,:,:,2]
            picked = base.copy()
            picked[mask] = new[mask]
            assert target["picked"]==sha256(picked.tobytes()).hexdigest()
            if k in live["rows"]:
                entry = live["rows"][k]
                n = 1 if kind=="raw" else 56
                assert len(entry["streams"])==n and all(len(d)==64 for d in entry["streams"])
                assert entry["frames"]*768==target["live_bits"]
                assert entry["active"]==int(mask[:,:,:n].sum())
            e = np.unpackbits(np.stack([base,new,picked],axis=3),axis=-1).sum(-1,dtype=np.int64)
            start = [32] if kind=="sim" else [event["sample"]//1024 for event in raw[k]["events"]]
            window = np.concatenate([t+np.arange(16) for t in start])
            for name,ix in (("all",np.arange(e.shape[-1])),("early",window),("late",window+16)):
                row = target[name]
                assert e[...,ix].sum((0,1,4)).tolist()==row["errors"]
                assert mask[...,ix].sum((0,1,3)).tolist()==row["active"]
                if kind=="sim":
                    assert e[...,ix].sum((1,4)).tolist()==row["by_snr"]
        for name in ("all","early","late"):
            total = s[kind][name]
            values = [s["rows"][k][name] for k in previous]
            err = np.array([v["errors"] for v in values])
            assert err.sum(0).tolist()==total["errors"]
            assert total["wins"]==(err[:,:,0]>err[:,:,2]).sum(0).tolist()
            assert total["ties"]==(err[:,:,0]==err[:,:,2]).sum(0).tolist()
            assert np.sum([v["active"] for v in values],axis=0).tolist()==total["selected"]
            assert sum(v["frames"] for v in values)==total["frames"]==total["bits"]//768
            if kind=="sim":
                assert np.sum([v["by_snr"] for v in values],axis=0).tolist()==total["by_snr"]
