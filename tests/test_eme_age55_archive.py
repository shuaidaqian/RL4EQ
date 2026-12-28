"""独立复核 55 段的主比较、严格一位尺度、分日期条件和多重校正。"""
from collections import Counter
from math import prod

import numpy as np

from tests.test_eme_age_archives import contrasts,read,ROOT
from tests.test_eme_linear_eval_archive import equal,verify


def inspect_scale(row,delta):
    assert row["count"]==len(delta)
    assert row["hits"]==int((abs(delta)<15).sum())
    equal(row["mean_bits"],np.mean(delta)/15)
    equal(row["mean_abs_bits"],np.mean(abs(delta))/15)
    return row["hits"]*2>len(delta) and abs(delta.sum())<15*len(delta)


def test_age55_replicate():
    s,e,diffs = contrasts("eme_age55")
    assert len(e)==55 and len(diffs)==20
    assert set(s["rows"]).isdisjoint(read(ROOT/"results/eme_age01/summary.json")["rows"])
    dates = np.array([stamp[:8] for stamp in s["rows"]])
    assert Counter(dates)=={"20250621":5,"20250911":37,"20250916":13}
    verify(s,diffs,count=3)
    assert len(s["secondary"])==8
    delta = (e[...,59:64]-e[...,83:88]).sum((2,4))
    bounds,passes = {},{}
    for label,d in [("own",delta[...,0]),("gap",delta[...,1]-delta[...,0])]:
        for db,x in zip((0,5,10,15),d.T,strict=True):
            k = f"{label}_{db}"
            r = s["secondary"][k]
            assert r["per_track"]==x.tolist()
            assert r["sensitivity"]=={str(t):int((abs(x)<15*t).sum()) for t in (.5,2)}
            group = [inspect_scale(r["by_date"][dt],x[dates==dt]) for dt in set(dates)]
            passes[k] = inspect_scale(r,x) and all(group)
            # 直接以似然比的乘积核对指数形式，避开对 0 取对数。
            h,n = r["hits"],len(x)
            bounds[k] = 1. if 2*h<=n else prod((n/(2*m))**m for m in (h,n-h) if m)
            equal(r["p"],bounds[k])
    high = 0.
    for j,k in enumerate(sorted(bounds,key=bounds.get)):
        high = min(1.,max(high,(8-j)*bounds[k]))
        equal(s["secondary"][k]["holm"],high)
        assert s["secondary"][k]["supported"]==bool(high<.05 and passes[k])
