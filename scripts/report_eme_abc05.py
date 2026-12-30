"""逐组核对同发与独有记录，禁止按重构分数删减来源。"""
import numpy as np
from eme_sitecheck.run import CONFIG,PLAN,OUT,OBS,read,check,digest,write
from scripts.report_eme_abc import holm,test_family
from scripts.report_eme_abc04 import decisions


def report():
    p,q=read(CONFIG),read(PLAN)
    s=read(OUT/"summary.json")
    arms,rows=s["arms"],s["rows"]
    source=read(OBS)["records"]
    a=np.array([v["errors"] for v in rows.values()],dtype=np.int64)
    shared=np.array([v["shared"] for v in rows.values()])
    check(a.shape==(16,7,25) and shared.sum()==9 and list(rows)==list(source),"跨站记录不全")
    act=np.array([v["active"] for v in rows.values()])
    ms=[]
    for k,v in rows.items():
        path=OUT/"trace"/(k+".npz")
        check(v["sha256"]==digest(path),"跨站归档摘要改变")
        with np.load(path,allow_pickle=False) as z:
            m=z["mse"].mean(-1)
            indices=[p["arms"].index(n) for n in p["gate_arms"]]
            guarded=np.where(z["active"][:,None],m[:,indices],m[:,:1])
            ms.append(np.concatenate([m,guarded],axis=-1))
    sel=q["primary"]
    main=a[:,sel]
    counts={}
    for group,which in (("all",np.ones(len(a),dtype=bool)),("shared",shared),("extra",~shared)):
        bits=int(which.sum())*q["frames"]*768
        counts[group]=dict(bits=bits*len(sel),per_snr=bits,active=act[which].sum(0).tolist(),
                           errors=main[which].sum((0,1)).tolist(),snr=a[which].sum(0).tolist(),
                           mse=np.stack(ms)[which][:,sel].mean((0,1)).tolist())
    groups={}
    for family in ("main","limited","gate"):
        tests=test_family(main,list(rows),arms,p[family])
        for v in tests:
            i,j=(arms.index(v[n]) for n in ("before","after"))
            gaps=a[:,:,i]-a[:,:,j]
            step=gaps[:,sel].sum(1)
            v.update(segments=step.tolist(),all_snr=gaps.sum(0).tolist(),
                     shared=int(step[shared].sum()),extra=int(step[~shared].sum()))
            v["support"]=v["support"] and v["extra"]>0
        groups[family]=tests
    all_tests=sum(groups.values(),[])
    check(len(all_tests)==22,"比较项不完整")
    for v,val in zip(all_tests,holm([r["p"] for r in all_tests]),strict=True):
        v.update(holm_all=float(val),conservative=bool(v["support"] and val<.05))
    return dict(arms=arms,names=list(rows),tests=groups,counts=counts,
                decisions=decisions(p,arms,a,groups),source={k:dict(shared=v["shared"],
                closure=v["checks"]["closure"],skill=v["checks"]["skill"],span=v["geo"]["span_hz"])
                for k,v in source.items()})


def tables(s):
    a=s["arms"]
    out=["# WSRT 双日全量对照","",
         "主档合并 0、5、10、15 dB。正数为后者少错的位数。独有指相对原 Stockert 清单新增的七个时段。"]
    def line(label,values):
        out.append("| "+str(label)+" | "+" | ".join(map(str,values))+" |")
    def header(label,names):
        out.append("")
        line(label,names)
        out.append("|---"+"|---:"*len(names)+"|")
    tot=s["counts"]["all"]
    header("方法",["总误码","全部 BER","同发 BER","独有 BER","主档 MSE"])
    for j,k in enumerate(a):
        rates=[f'{v["errors"][j]*100/v["bits"]:.6f}%' for v in s["counts"].values()]
        line(k,[tot["errors"][j],*rates,f'{tot["mse"][j]:.7f}'])
    snr=[f"{v} dB" for v in read(PLAN)["snr"]]
    header("方法",snr)
    line("启用校正时段数",tot["active"])
    for j,k in enumerate(a):
        line(k,[f'{v[j]*100/tot["per_snr"]:.6f}%' for v in tot["snr"]])
    for g,title in (("main","全量校准"),("limited","单窗有标签校准"),("gate","分档保护")):
        out.extend(["","## "+title])
        def name(v):
            return v["before"]+" − "+v["after"]
        header("配对净减",["全部","同发","独有","10 月 11 日","10 月 24 日","胜段","平局",
                       "族内 Holm","22 项 Holm","站内达标"])
        for v in s["tests"][g]:
            line(name(v),[v["net"],v["shared"],v["extra"],*v["by_day"].values(),v["wins"],
                          v["ties"],f'{v["adjusted"]:.6g}',f'{v["holm_all"]:.6g}',
                          "是" if v["support"] else "否"])
        header("各档净减",snr)
        for v in s["tests"][g]:
            line(name(v),v["all_snr"])
    out.extend(["","## 来源与重建检查","",
                "预测分数为人工留出接收样点的预测效果。闭合误差只检查两条重建路径的一致性。"])
    header("UTC 时段",["同发","多普勒全宽 Hz","缺口预测分数","相对闭合误差"])
    for k,v in s["source"].items():
        line(k,["是" if v["shared"] else "否",f'{v["span"]:.4f}',f'{v["skill"]:.5f}',
                f'{v["closure"]:.3g}'])
    return "\n".join(out)+"\n"


if __name__=="__main__":
    s=report()
    write(OUT/"stats.json",s)
    (OUT/"tables.md").write_text(tables(s),encoding="utf8",newline="\n")
    print(s["decisions"])
    print(s["counts"]["all"]["active"])
