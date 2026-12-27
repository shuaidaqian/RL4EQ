"""验证原始录波的实测对照与既有原始判决完全对应。"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1]/"docs/results"


def test_real_comparison():
    folder = RESULTS/"eme_linear_real01"
    old = RESULTS/"eme_transition_real01"
    rows,base = (json.loads((f/"summary.json").read_text(encoding="utf8")) for f in (folder,old))
    assert list(rows)==list(base) and len(rows)==6
    assert sum(v["frames"] for v in rows.values())*768==1512192
    for name,v in rows.items():
        p = folder/(name+".npz")
        assert sha256(p.read_bytes()).hexdigest()==v["sha256"]
        assert v["noise"]==base[name]["noise"]
        with np.load(p,allow_pickle=False) as f,np.load(old/p.name,allow_pickle=False) as g:
            a = f["data"]
            assert a.shape==(7,v["frames"])
            assert a["errors"].sum(1).tolist()==v["errors"]
            assert np.array_equal(a[0],g["data"][0])
            assert np.all(a["beta"][[2,3]]==1)
            for i,j in [(0,4),(1,5)]:
                if np.array_equal(a["beta"][i],a["beta"][j]):
                    assert np.array_equal(a[i],a[j])
