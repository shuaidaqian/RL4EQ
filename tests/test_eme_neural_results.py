"""逐位记录与判据的独立一致性核对。"""
from collections import Counter
import numpy as np

from eme_neural.data import OUT, PLAN, PR, digest, read, training_plan
from eme_neural.run import LOCK, fingerprint
from scripts.report_eme_abc02 import report, tables


def test_separation_and_provenance():
    p = read(PLAN)
    src = list(training_plan(p))
    assert len(src)==65 and len({x["seed"] for x in src})==65
    calibration = [x for x in src if x["src"]!="sim"]
    assert len(calibration)==33
    assert all(x["id"].startswith("20250910") for x in calibration)
    assert set(Counter(x["sha"] for x in calibration).values())=={3}
    assert min(np.diff(p["first"]))>(p["acquisition"]+p["train_frames"])*1024+10*500
    lock=read(LOCK)
    assert lock["files"]==fingerprint()
    assert lock["files"]["PR"]==digest(PR)
    items = lock["items"]
    assert len(items)==len({i["seed"] for i in items})==76
    assert set(i["seed"] for i in items).isdisjoint({i["seed"] for i in src}|set(p["starts"]))
    assert set(i["sha"] for i in items).isdisjoint({x["sha"] for x in calibration})
    assert len({i["id"][:8] for i in items})==5
    assert not any(i["id"].startswith("20250910") for i in items)
    for k,h in read(OUT/"fit.json")["files"].items():
        assert digest(OUT/(k+".npz"))==h and read(OUT/(k+".json"))["forward_error"]<2.e-6


def test_coverage_and_metrics():
    stat = report()
    assert stat==read(OUT/"stats.json")
    assert tables(stat)==(OUT/"tables.md").read_text(encoding="utf-8")
    t,a,r = stat["trace"], stat["arms"], stat["real"]
    assert t["bits"]==76*4*192*768 and r["bits"]==1512192
    assert r["errors"][0]==84981 and len(r["segment"])==6
    assert np.sum(t["by_snr"],axis=0).tolist()==t["errors"]
    assert np.sum(t["frame_errors"],axis=1).tolist()==t["errors"]
    assert np.sum([r["first_192"],r["after_192"]],axis=0).tolist()==r["errors"]
    m = t["mse"]
    np.testing.assert_allclose(np.mean(m["by_snr"],axis=0),m["overall"])
    assert np.all(np.asarray(m["overall"])>0)
    assert len(a)==7 and len(t["tests"])==len(read(PLAN)["contrasts"])==7
    for j,k in enumerate(a):
        q = t["versus_C"][k]
        assert q["fixed"]-q["introduced"]==t["errors"][j]-t["errors"][a.index("C")]
        assert 0<=q["both"]<=q["mse_wins"]<=76
        assert 0<=q["fixed"]<=t["errors"][j] and 0<=q["introduced"]<=t["errors"][a.index("C")]


def test_criteria_and_counts():
    s=read(OUT/"stats.json")
    t=s["trace"]
    a=s["arms"]
    rows=read(OUT/"summary.json")["rows"]["trace"]
    for v in t["tests"]:
        j,k=a.index(v["before"]),a.index(v["after"])
        gaps=[sum(z[j]-z[k] for z in r["errors"]) for r in rows.values()]
        assert v["wins"]==sum(d>0 for d in gaps)
        assert v["ties"]==gaps.count(0)
        assert sum(gaps)==sum(v["by_snr"])==sum(v["by_day"].values())==v["net"]
        assert v["adjusted"]>=v["p"]
        assert v["support"]==(v["adjusted"]<.05 and v["net"]>0 and all(
            q>0 for q in v["by_day"].values()))
