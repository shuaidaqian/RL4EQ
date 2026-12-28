"""分别重建 76 段的 20 项主方向与同刻 8 项一位分辨尺度。"""
from math import prod

import numpy as np

from tests.test_eme_age_archives import contrasts,ROOT,read
from tests.test_eme_age55_archive import inspect_scale
from tests.test_eme_linear_eval_archive import verify,equal


def test_integrated_age():
    s,e,v = contrasts("eme_integrated01")
    assert len(e)==76 and len(v)==20
    dates = np.array([k[:8] for k in s["rows"]])
    assert list(s["rows"])==list(read(ROOT/"results/eme_projection01/bank.json")["rows"])
    verify(s,v)
    for group,sl in (("A",slice(21)),("B",slice(21,None))):
        for k,values in v.items():
            r = s["groups"][group][k]
            equal(r["mean"],values[sl].mean())
            assert r["wins"]==(values[sl]>0).sum()
            assert r["ties"]==(values[sl]==0).sum()
    diff = (e[...,59:64]-e[...,83:88]).sum((2,4))
    checks,bounds = {},{}
    for label,b in (("own",diff[...,0]),("gap",diff[...,1]-diff[...,0])):
        for db,x in zip([0,5,10,15],b.T,strict=True):
            k = f"{label}_{db}"
            r = s["secondary"][k]
            assert r["per_track"]==x.tolist()
            assert r["sensitivity"]=={str(t):int((abs(x)<15*t).sum()) for t in (.5,2)}
            by_date = [inspect_scale(r["by_date"][day],x[dates==day]) for day in set(dates)]
            checks[k] = inspect_scale(r,x) and all(by_date)
            n,h = len(x),r["hits"]
            bounds[k] = 1. if h<=n/2 else prod((n/(2*u))**u for u in (h,n-h) if u)
            equal(r["p"],bounds[k])
    high = 0.
    for j,k in enumerate(sorted(bounds,key=bounds.get)):
        high = min(1.,max(high,(8-j)*bounds[k]))
        equal(s["secondary"][k]["holm"],high)
        assert s["secondary"][k]["supported"]==bool(high<.05 and checks[k])
