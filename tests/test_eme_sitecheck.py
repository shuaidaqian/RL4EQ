"""跨站来源、几何、逐位归档和方法排序的独立检查。"""
import numpy as np
from eme_sitecheck.sources import selected,config
from eme_sitecheck.run import (LOCK,PLAN,OUT,CONFIG,REGISTRY,read,manifest,audit)
from scripts.report_eme_abc05 import report,tables


def test_site_catalog_and_geometry():
    raw=read(OUT/"source.json")["records"]
    samples=selected()
    assert len(raw)==32 and len(samples)==16 and sum(r["shared"] for r in samples)==9
    assert set(raw)==set(x for r in samples for x in r["rx"])
    assert all(x.split("/")[-1].startswith("wsrt_moon_") for x in raw)
    assert len({r["raw"] for r in raw.values()})==32
    sky=read(OUT/"geometry.json")
    assert len(sky["sources"])==4 and set(sky["table"])=={"wsrt","dwingeloo"}
    for row in sky["rows"]:
        np.testing.assert_allclose(list(row["geo"].values()),list(config(sky["table"],row["stamp"]).values()),
                                   atol=1.e-10,rtol=1.e-12)
        assert 2.<row["geo"]["delay_s"]<3.
    assert read(LOCK)["files"]==manifest()


def test_stimuli():
    p=read(PLAN)
    jobs=read(LOCK)["items"]
    assert [r["stimulus"] for r in jobs]==list(range(p["eval_seed"],p["eval_seed"]+16))
    seeds=set(x["stimulus"] for x in jobs)
    rows=read(REGISTRY)["experiments"]
    own=[v for v in rows if v["experiment"]==p["experiment"]]
    assert len(own)==1 and own[0]["status"]=="completed" and set(own[0]["seeds"])==seeds
    for v in rows:
        if v["experiment"]!=p["experiment"]:
            assert seeds.isdisjoint(v["seeds"])
    assert audit(p,read(CONFIG),jobs)==read(OUT/"summary.json")


def test_external_aggregation():
    s=report()
    assert read(OUT/"stats.json")==s
    assert tables(s)==(OUT/"tables.md").read_text(encoding="utf-8")
    t=s["counts"]
    assert len(s["names"])==16 and sum(q["shared"] for q in s["source"].values())==9
    assert t["all"]["bits"]==16*256*4*768
    for k in ("bits","errors","active","snr"):
        np.testing.assert_array_equal(t["all"][k],np.add(t["shared"][k],t["extra"][k]))
    assert len(s["arms"])==25
    assert sum(len(v) for v in s["tests"].values())==22
    for family in s["tests"].values():
        for q in family:
            assert len(q["segments"])==16 and q["wins"]==sum(x>0 for x in q["segments"])
            assert q["net"]==sum(q["segments"])==q["extra"]+q["shared"]==sum(q["by_day"].values())
            i,j=(s["arms"].index(q[side]) for side in ("before","after"))
            assert q["net"]==t["all"]["errors"][i]-t["all"]["errors"][j]
            assert q["support"]==(q["adjusted"]<.05 and min(q["by_day"].values())>0 and q["extra"]>0)
