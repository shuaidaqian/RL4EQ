"""整合图表必须能由按时段记录复算，每个结果集只列一次，方法顺序由名称决定。"""
import csv
import json
from io import StringIO
import numpy as np

from scripts.eme_abc_overview import DEST, data, get, page, csv_report, primary


def test_linked_counts():
    info=data()
    sets=info["studies"]
    assert set(sets)=={"short","real","long","fresh","wsrt","prior","prior_real","rate10","rate20","rate40","score_stockert","score_wsrt",
                       "activation_stockert","activation_wsrt","activation_real"}
    for k,n in (("short",44826624),("real",1512192),("long",215040000),
                ("fresh",22413312),("wsrt",12582912),("prior",44826624),("prior_real",1512192),
                ("rate10",470*768),("rate20",47*768),("rate40",672*768),
                ("score_stockert",44826624),("score_wsrt",9437184),
                ("activation_stockert",44826624),("activation_wsrt",9437184),("activation_real",1512192)):
        d=sets[k]
        x,bits=primary(d)
        assert bits.sum()==n and np.min(x)>=0 and np.all(x<=bits[:,None])
        assert len(set(d["keys"]))==len(d["keys"])
        assert len(d["arms"])==len(set(d["arms"]))
    for r,files in [(10,11),(20,1),(40,4)]:
        group=sets["rate"+str(r)]
        assert group["rate"]==r and len(group["keys"])==files
        assert all(k.startswith("20211216T") for k in group["keys"])
        assert not group["tests"]
    for g in ("stockert","wsrt","real"):
        d=sets["activation_"+g]
        assert d["activation"] and len(d["arms"])==27 and len(d["tests"])==(0 if g=="real" else 13)
        x,_=primary(d)
        stat=get(9,"stats")[g]["all"]
        assert x.sum(0).tolist()==[stat["errors"][a] for a in d["arms"]]
    assert len(sets["real"]["arms"])==41
    for site in ("stockert","wsrt"):
        q=sets["score_"+site]
        assert q["calibrated"] and len(q["tests"])==11
        assert next(v["support"] for v in q["tests"] if (v["before"],v["after"])==("TF","TCR"))
    assert primary(sets["real"])[0][:,sets["real"]["arms"].index("TC")].sum()==84056
    for field in ("real","long"):
        d=sets[field]
        assert d["history"]==["A","B","C","C0","CR","F"]
        a,_=primary(d)
        e={name:int(a[:, i].sum()) for i,name in enumerate(d["arms"])}
        assert e["A"]-e["C"]-e["PA"]+e["PC"]=={"real":1294,"long":112971}[field]
    assert sum(sets["wsrt"]["shared"])==9
    assert [sets["fresh"]["levels"][i] for i in sets["fresh"]["main"]]==[0,5,10,15]
    real=sets["real"]
    main,_=primary(real)
    for s in (get(2,"stats")["real"]["segment"],get(3,"short")["rows"]["real"]):
        for k,v in s.items():
            row=v["errors"][0] if isinstance(v,dict) else v
            arms=get(3,"stats")["short"]["arms"] if isinstance(v,dict) else get(2,"stats")["arms"]
            assert row==[main[real["keys"].index(k),real["arms"].index(key)] for key in arms]


def test_explorer_and_csv():
    info=data()
    html=(DEST/"compare.html").read_text(encoding="utf8")
    assert page(info)==html
    body=html.split('<script id="evidence" type="application/json">',1)[1].split("</script>",1)[0]
    assert json.loads(body)==info and "<script src=" not in html
    raw=(DEST/"summary.csv").read_text(encoding="utf-8-sig")
    assert raw==csv_report(info)
    rows=list(csv.DictReader(StringIO(raw)))
    assert len(rows)==sum(len(k["arms"]) for k in info["studies"].values())
    for d in info["studies"].values():
        selected=[r for r in rows if r["范围"]==d["title"]]
        assert [r["方法"] for r in selected]==d["arms"]
        for row in selected:
            n,e=int(row["计分位"]),int(row["错误位"])
            assert abs(float(row["BER"])-e/n)<5.01e-11
            assert int(row["相对A净少错"])==int(selected[0]["错误位"])-e
    assert (DEST/"summary.png").read_bytes()[:8]==b"\x89PNG\r\n\x1a\n"


def test_joint_wins_do_not_use_the_full_run_only():
    d=data()["studies"]["long"]
    x,_=primary(d)
    q=next(v for v in d["tests"] if v["before"]=="C0" and v["after"]=="C")
    gap=x[:,d["arms"].index("C0")]-x[:,d["arms"].index("C")]
    assert (gap>0).sum()==1 and q["wins"]==0 and q["joint"]
