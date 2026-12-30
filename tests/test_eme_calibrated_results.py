"""独立核对刺激隔离、误码掩码、保护计分与第四轮判据。"""
from math import comb
import numpy as np
from eme_calibrated_prior.common import OUT, PLAN, REGISTRY, SECOND, THIRD, read
from eme_calibrated_prior.run import LOCK, audit, manifest
from scripts.report_eme_abc04 import statistics,render


def test_seeds_and_windows():
    p,locked=read(PLAN),read(LOCK)
    assert locked["files"]==manifest()
    assert len(locked["items"])==76
    original=read(SECOND/"receive.lock.json")["items"]
    for a,b in zip(original,locked["items"],strict=True):
        assert a["sha"]==b["sha"] and a["id"]==b["id"]
        assert a["seed"]!=b["stimulus"]
        assert a["first"]+(p["acquisition"]+a["frames"])*1024+5000<b["first"]
        assert b["first"]+(p["acquisition"]+b["frames"])*1024+5000<2400*500
    registry=read(REGISTRY)["experiments"]
    subsets={r["experiment"]:r for r in registry}
    for kind,k,amount in (("training","sim_seed",32),("evaluation","eval_seed",76)):
        row=subsets[p["experiment"]+"_"+kind]
        assert row["status"]=="completed"
        assert row["seeds"]==list(range(p[k],p[k]+amount))
        for record in registry:
            if record["experiment"]!=row["experiment"]:
                assert set(record["seeds"]).isdisjoint(row["seeds"])


def test_masks_and_summary():
    p=read(PLAN)
    s=read(OUT/"summary.json")
    assert s==audit(p,read(LOCK)["items"])
    assert len(s["arms"])==len(set(s["arms"]))==25
    result=statistics()
    assert result==read(OUT/"stats.json")
    assert render(result)==(OUT/"tables.md").read_text(encoding="utf-8")
    t,r=result["trace"],result["real"]
    previous=read(THIRD/"stats.json")["short"]
    shared=[previous["arms"].index(name) for name in result["arms"][:8]]
    assert r["bits"]==1512192 and r["errors"][:8]==[previous["real"][i] for i in shared]
    assert t["bits"]==76*4*96*768 and t["per_snr"]*4==t["bits"]
    assert np.asarray(t["by_snr"])[p["primary"]].sum(0).tolist()==t["errors"]
    np.testing.assert_allclose(np.asarray(t["mse_snr"])[p["primary"]].mean(0),t["mse"])
    assert np.isfinite(t["mse_snr"]).all() and np.min(t["mse_snr"])>0
    for rows in s["rows"].values():
        for v in rows.values():
            for active,err in zip(v["active"],v["errors"],strict=True):
                for k in p["gate_arms"]:
                    assert err[s["arms"].index("G"+k)]==err[s["arms"].index(k if active else "A")]


def test_family_directions_and_gate():
    d,p=read(OUT/"stats.json"),read(PLAN)
    t,a,r=d["trace"],d["arms"],d["real"]
    active={}
    for family,tests in d["tests"].items():
        assert [[q["before"],q["after"]] for q in tests]==p[family]
        for q in tests:
            x,y=q["before"],q["after"]
            i,j=a.index(x),a.index(y)
            assert q["net"]==t["errors"][i]-t["errors"][j]==sum(q["by_day"].values())
            assert np.array(q["all_snr"])[p["primary"]].sum()==q["net"]
            assert sum(q["real"])==r["errors"][i]-r["errors"][j]
            prob=sum(comb(76,k) for k in range(q["wins"],77))/2**76
            np.testing.assert_allclose(prob,q["p"],rtol=1.e-12,atol=0.)
            assert q["support"]==(min(q["by_day"].values())>0 and q["adjusted"]<.05)
            assert q["conservative"]==(q["holm_all"]<.05 and q["support"])
            active[x,y]=q["support"]
    assert len(active)==22
    for method in ("C","CM"):
        g="G"+method
        gaps=[z[0]-z[a.index(g)] for z in t["by_snr"]]
        assert d["decisions"][g]==(active["A",g] and active[method,g] and min(gaps[2:])>=0)
    assert d["decisions"]["transfer_full"]==(active["CR","CM"] and active["C0","CM"])
    assert d["decisions"]["transfer_limited"]==(active["CR1","CM1"] and active["C01","CM1"])
