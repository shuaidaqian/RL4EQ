"""补充实验的错误计数与配对推断复算。"""
from math import comb
import numpy as np
from eme_transfercheck.common import OUT, SECOND, PREV, PLAN, read
from scripts.report_eme_abc03 import long_stats, short_stats, tables


def test_archive_and_layout():
    p=read(PLAN)
    d=read(OUT/"stats.json")
    s,l=short_stats(p),long_stats(p)
    assert dict(short=s,long=l)==d
    assert tables(s,l)==(OUT/"tables.md").read_text(encoding="utf-8")
    assert s["bits"]==44_826_624 and s["real_bits"]==1_512_192
    assert l["bits"]==215_040_000 and len(l["names"])==7
    assert sum(s["real_sizes"])==s["real_bits"]
    old=read(SECOND/"stats.json")
    assert s["arms"][:7]==old["arms"]
    assert s["errors"][:7]==old["trace"]["errors"]
    assert s["real"][:7]==old["real"]["errors"]
    assert np.sum(s["snr"],axis=0).tolist()==s["errors"]
    assert np.sum(l["snr"],axis=0).tolist()==l["errors"]
    assert np.sum(l["blocks"],axis=1).tolist()==l["errors"]
    assert np.sum(np.asarray(l["blocks"])[:,5:],axis=1).tolist()==l["late"]


def test_exact_counts_and_joint_criterion():
    d=read(OUT/"stats.json")
    for kind,n in (("short",76),("long",7)):
        study=d[kind]
        assert len(study["tests"])==5
        for v in study["tests"]:
            i,j=(study["arms"].index(v[k]) for k in ("before","after"))
            assert v["net"]==study["errors"][i]-study["errors"][j]
            if kind=="short":
                assert sum(v["by_snr"])==sum(v["by_day"].values())==v["net"]
                assert sum(v["real"])==study["real"][i]-study["real"][j]
                all_pos=min(v["by_day"].values())>0
            else:
                wins=sum(x>0 and y>0 for x,y in zip(v["segments"],v["tail"],strict=True))
                assert wins==v["wins"]
                assert sum(v["segments"])==sum(v["snr"])==sum(v["blocks"])==v["net"]
                assert v["late"]==sum(v["tail"])==sum(v["blocks"][5:])
                assert v["late"]==study["late"][i]-study["late"][j]
                all_pos=wins==7 and v["late"]>0
            p=sum(comb(n,k) for k in range(v["wins"],n+1))/2**n
            np.testing.assert_allclose(v["p"],p,rtol=1.e-12,atol=0.)
            assert v["p"]<=v["adjusted"]<=1.
            assert v["support"]==(v["adjusted"]<.05 and all_pos and v["net"]>0)


def test_long_original_packed_bits():
    for k in read(OUT/"stats.json")["long"]["names"]:
        with np.load(PREV/(k+".npz"),allow_pickle=False) as a, np.load(
                OUT/"long"/(k+".npz"),allow_pickle=False) as b:
            np.testing.assert_array_equal(a["wrong"][:,0],b["wrong"][:,0])
            np.testing.assert_array_equal(a["hz"][:,0],b["hz"])
            assert b["wrong"].shape==(4,6,10000,96)
            assert np.max(b["residual"])<=1.05e-5
