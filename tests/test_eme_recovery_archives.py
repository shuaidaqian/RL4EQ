"""对恢复记录用独立计算核对各项差和频率回稳时间。"""
from pathlib import Path
import json

import numpy as np
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"docs/results/eme_recovery01"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def test_recovery_separate_reconstruction_from_saved_traces():
    result = read(OUT/"summary.json")
    counts = np.zeros((4,3,130),int)
    dates = []
    deltas = []
    for name in result["rows"]:
        dates.append(name[:8])
        with np.load(OUT/(name+".npz"),allow_pickle=False) as f:
            track,restart = f["data"],f["reset"]
        assert np.array_equal(track[:,:,0,0,121:],restart[:,:,0])
        v = {}
        for i,snr in enumerate([0,5,10,15]):
            r = restart["errors"][i]/768.
            d = r[...,:5].mean((0,-1))-r[...,40:50].mean((0,-1))
            v[f"own_{snr}"] = d[1]
            v[f"history_{snr}"] = d[1]-d[0]
        early = track["errors"][...,122:137].mean((0,1,-1))/768
        late = track["errors"][...,-15:].mean((0,1,-1))/768
        change = early[1:].mean(0)-early[0]
        v["old"] = (early[1:,1]-early[1:,0]).mean()
        v["reduction"] = change[0]-(late[1:,0]-late[0,0]).mean()
        v["prediction"] = change[2]-change[0]
        deltas.append(v)
        # 单独用逐帧计数器核对连续三次达标，不复用原滑窗实现。
        for j,step in ((1,7.),(2,-7.)):
            gap = abs(track["hz"][:,:,j,:,122:]-track["hz"][:,:,0,:,122:]-step)
            for snr,rep,arm in np.ndindex(4,4,3):
                run,hit = 0,-1
                for i,err in enumerate(gap[snr,rep,arm],1):
                    run = run+1 if err<=1.5 else 0
                    if run==3:
                        hit = i
                        break
                counts[snr,arm,hit+1] += 1
    assert np.array_equal(counts,result["completion"])
    assert (counts.sum(-1)==168).all()
    assert len(set(dates))==5 and len(dates)==21
    assert set(deltas[0])==set(result["tests"])
    for k,row in result["tests"].items():
        a = np.array([d[k] for d in deltas])
        assert np.allclose(a,row["per_track"],atol=1e-14,rtol=0)
        for day in set(dates):
            assert abs(a[np.array(dates)==day].mean()-row["by_date"][day])<1e-14
        assert np.isclose(binom.sf((a>1e-14).sum()-1,21,.5),row["p"],rtol=1e-12,atol=0)
