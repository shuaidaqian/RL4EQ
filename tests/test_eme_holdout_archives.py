"""不依赖本地原始波形，从逐帧归档独立计数与复核方向。"""
from math import comb
import csv
import json
from pathlib import Path

import numpy as np

from eme_holdout.analysis import summarize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"docs/results/eme_holdout01"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def test_rebuild_from_frames():
    plan = read(ROOT/"docs/protocols/eme_holdout01.json")
    policy = read(OUT.parent/"eme_transition_train01/summary.json")["policy"]
    assert read(OUT/"bank.json")["inputs"] == read(ROOT/"docs/protocols/eme_holdout01.lock.json")
    assert read(OUT/"summary.json") == summarize(OUT,plan,policy)


def test_independent_sign_bounds_and_all_exceptions():
    plan = read(ROOT/"docs/protocols/eme_holdout01.json")
    data = read(OUT/"summary.json")
    err = np.array([r["errors"] for r in data["rows"].values()])
    assert err.shape == (55,4,12)
    assert data["bits"] == 168960000
    assert err.sum((0,1)).tolist() == data["total_errors"]
    assert np.allclose(err.sum((0,1))/data["bits"],data["ber"],rtol=0,atol=1e-14)
    tests = data["comparisons"]
    raw = []
    nonwins = []
    for name,(a,b) in plan["tests"].items():
        diff = err[:,:,a]-err[:,:,b]
        count = int((diff.sum(1)>0).sum())
        row = tests[name]
        assert row["positive"] == count
        assert row["decrease"] == int(diff.sum())
        val = sum(comb(55,i) for i in range(count,56))/2**55
        assert np.isclose(val,row["p_bound"],rtol=1e-12,atol=0)
        raw.append((val,name))
        for stamp,r in zip(data["rows"],diff,strict=True):
            for db,v in zip([*plan["snrs"],"all"],[*r,r.sum()],strict=True):
                if v<=0:
                    nonwins.append((stamp,name,str(db),int(v)))
    maximum = 0.
    for j,(p,name) in enumerate(sorted(raw)):
        row = tests[name]
        maximum = min(1.,max(maximum,p*(12-j)))
        assert np.isclose(maximum,row["holm"],rtol=1e-12,atol=0)
        assert row["supported"] == (maximum<.05 and row["decrease"]>0 and min(row["by_date"].values())>0)
    with (OUT/"exceptions.csv").open(encoding="utf8",newline="") as f:
        archived = [(r["record_utc"],r["comparison"],r["snr_db"],int(r["difference"])) for r in csv.DictReader(f)]
    assert archived == nonwins
