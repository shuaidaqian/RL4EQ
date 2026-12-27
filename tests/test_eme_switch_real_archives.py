"""以事件索引重算计数，不需要本地原始录波。"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"docs/results/eme_switch_real01"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def test_original_and_event_pairing():
    plan = read(ROOT/"docs/protocols/eme_switch_real01.json")
    summary = read(OUT/"summary.json")
    original = read(OUT.parent/"eme_transition_real01/summary.json")
    assert len(summary["events"])==120 and len(summary["rows"])==6
    assert set(summary["rows"])==set(original)
    seen = set()
    for name,r in summary["rows"].items():
        with np.load(OUT/(name+".npz"),allow_pickle=False) as f:
            d = f["data"]
        assert r["natural"][:1]==original[name]["errors"][:1]
        assert r["natural"][2]==original[name]["errors"][1]
        assert np.array_equal(d["errors"][0].sum(-1),r["natural"])
        for ev in (z for z in summary["events"] if z["record"]==name):
            shift = ev["shift"]
            j = plan["shifts"].index(shift)
            t = ev["first_frame"]-1
            assert (name,shift,t) not in seen
            seen.add((name,shift,t))
            ix = (t-plan["first_event"])//plan["stride"]
            assert t==40+96*ix+int(ix%6!=0) and ev["on"]==(ix%2==0)
            for start,end,n,v in ((0,15,"natural","active"),(32,48,"late_natural","late_active")):
                e = d["errors"][:,:,t+start:t+end].sum(-1)
                assert e[0].tolist()==ev[n] and e[j].tolist()==ev[v]
            delta = d["hz"][j,:,t:t+48]-d["hz"][0,:,t:t+48]-(shift if ev["on"] else 0)
            for i,row in enumerate(abs(delta)<=1.5):
                first = next((k for k in range(3,49) if row[k-3:k].all()),-1)
                assert first==ev["response"][i]
