"""第四轮的预先判据、窗口与分档诊断。回放、实测发射和按捕获切换的结果分开计算。"""
import numpy as np
from scripts.report_eme_abc import holm,test_family
from eme_calibrated_prior.common import PLAN, OUT, read, digest, check, write


def input_metrics():
    """训练监督的描述统计不涉及评估标签。"""
    d=read(OUT/"training.json")
    sim={}
    for k in ("D","M"):
        v=[r for name,r in d["rows"].items() if name.startswith(k)]
        z=[q["channel"] for q in v]
        sim[k]={key:np.mean([x[key] for x in z],axis=0).tolist() for key in z[0]}
        sim[k]["teacher_error"]=np.mean([x["mse"] for x in v],axis=0).tolist()
    return dict(sim=sim,calibration=d["calibration"])


def arrays(p,rows,arms):
    trace=rows["trace"]
    actual=rows["real"]
    ms,frames,noise=[],[],[]
    for k,r in trace.items():
        path=OUT/"trace"/(k+".npz")
        check(digest(path)==r["sha256"],"文件摘要失效")
        with np.load(path,allow_pickle=False) as z:
            a=z["mse"]
            order=np.array([p["arms"].index(x) for x in p["gate_arms"]])
            protected=np.where(z["active"][:,None,None],a[:,order],a[:,:1])
            ms.append(np.concatenate([a,protected],axis=1).mean(axis=-1))
            noise.append(z["noise"])
    for k,r in actual.items():
        path=OUT/"real"/(k+".npz")
        check(digest(path)==r["sha256"],"实发摘要改变")
        with np.load(path,allow_pickle=False) as z:
            frames.append(z["wrong"].shape[2])
    def errors(group):
        return np.array([r["errors"] for r in group.values()],dtype=np.int64)
    t=errors(trace)
    a=errors(actual)[:,0]
    act=np.array([v["active"] for v in trace.values()])
    check(t.shape==(76,7,len(arms)) and a.shape==(6,len(arms)),"接收曝光量不全")
    return t,a,np.array(frames)*768,act,np.stack(ms),np.stack(noise)


def comparisons(p,arms,t,e,names):
    groups={}
    for family in ("main","limited","gate"):
        registered=test_family(t[:,p["primary"]],names,arms,p[family])
        for v in registered:
            j,k=(arms.index(v[key]) for key in ("before","after"))
            gap=t[:,:,j]-t[:,:,k]
            v.update(all_snr=gap.sum(0).tolist(),real=(e[:,j]-e[:,k]).tolist())
            z=gap[:,p["primary"]].sum(1)
            v.update(median=float(np.median(z)),range=[int(z.min()),int(z.max())])
        groups[family]=registered
    combined=[q for group in groups.values() for q in group]
    check(len(combined)==22,"预定比较缺失")
    for v,q in zip(combined,holm([v["p"] for v in combined]),strict=True):
        v["holm_all"]=float(q)
        v["conservative"]=bool(v["support"] and q<.05)
    return groups


def decisions(p,arms,t,groups):
    passed={(q["before"],q["after"]):q["support"]
            for family in groups.values() for q in family}
    def better(after,*before):
        return all(passed[x,after] for x in before)
    results=dict(transfer_full=better("CM","CR","C0"),
                 transfer_limited=better("CM1","CR1","C01"),
                 adjacent_full=better("CM","CD"),adjacent_limited=better("CM1","CD1"),
                 hybrid_raw=better("C","A","B"),hybrid_matched=better("CM","A","BM"))
    for target in ("C","CM"):
        k="G"+target
        gap=(t[:,:,0]-t[:,:,arms.index(k)]).sum(0)
        require=p["primary"][2:]+p["boundary"]
        results[k]=bool(better(k,"A",target) and (gap[require]>=0).all())
    return results


def statistics():
    p=read(PLAN)
    data=read(OUT/"summary.json")
    rows=data["rows"]
    arms=data["arms"]
    t,e,n,on,mse,nv=arrays(p,rows,arms)
    primary=p["primary"]
    groups=comparisons(p,arms,t,e,list(rows["trace"]))
    real=dict(names=list(rows["real"]),bits=int(n.sum()),errors=e.sum(0).tolist(),
              equal=(e/n[:,None]).mean(0).tolist(),short=e[n<n.max()].sum(0).tolist(),
              short_bits=int(n[n<n.max()].sum()),by_segment=e.tolist(),
              active=[v["active"][0] for v in rows["real"].values()])
    per=t.shape[0]*p["frames"]*768
    trace=dict(bits=per*len(primary),per_snr=per,errors=t[:,primary].sum((0,1)).tolist(),
               by_snr=t.sum(0).tolist(),snr_db=p["snr"],active=on.sum(0).tolist(),
               quantiles=np.quantile(nv,[0.,.5,1.],axis=0).tolist(),
               mse=mse[:,primary].mean((0,1)).tolist(),mse_snr=mse.mean(0).tolist())
    return dict(arms=arms,training=input_metrics(),real=real,trace=trace,tests=groups,
                decisions=decisions(p,arms,t,groups))


def render(s):
    arms=s["arms"]
    t,r=s["trace"],s["real"]
    out=["# 接收端百径投影和校准标签量对照","",
         "主结果只合计 0、5、10、15 dB。6.5、7.5、8.5 dB 单独检查切换边界。正误码差有利于后者。","",
         f'四档每方法 {t["bits"]:,} 位，每档 {t["per_snr"]:,} 位。六次原始实发共 {r["bits"]:,} 位。']
    def line(label,vals):
        out.append("| "+str(label)+" | "+" | ".join(map(str,vals))+" |")
    def header(label,vals):
        out.append("")
        line(label,vals)
        out.append("|---"+"|---:"*len(vals)+"|")
    def pct(x,n):
        return f"{x*100/n:.6f}%"
    header("方法",["四档误码","四档 BER","复信道 MSE","实发误码","实发 BER","实发等权","实发去最长"])
    for j,k in enumerate(arms):
        line(k,[t["errors"][j],pct(t["errors"][j],t["bits"]),f'{t["mse"][j]:.7f}',
                r["errors"][j],pct(r["errors"][j],r["bits"]),pct(r["equal"][j],1),
                pct(r["short"][j],r["short_bits"])])
    out.extend(["","## 分档 BER 和捕获保护","",
                "G 前缀按接收机原有的捕获分档开关。启用数只统计使用校正的时段，分母为 76。"])
    header("方法",[f"{x} dB" for x in t["snr_db"]])
    line("G 启用数",t["active"])
    for j,k in enumerate(arms):
        line(k,[pct(v[j],t["per_snr"]) for v in t["by_snr"]])
    for family,title in (("main","全量校准"),("limited","单窗有标签校准"),("gate","捕获分档保护")):
        tests=s["tests"][family]
        out.extend(["",f"## {title}","",
                    "胜段为四档合并后严格少错的时段。达标按对应族的校正值和五天同向判定。22 项同时校正另列。"])
        def name(v):
            return v["before"]+" − "+v["after"]
        header("比较",["净减","胜段","平局","原始 p","族内 Holm","22 项 Holm","实发净减","达标"])
        for v in tests:
            line(name(v),[v["net"],v["wins"],v["ties"],f'{v["p"]:.6g}',
                          f'{v["adjusted"]:.6g}',f'{v["holm_all"]:.6g}',sum(v["real"]),
                          "是" if v["support"] else "否"])
        header("分档净减",[f"{x} dB" for x in t["snr_db"]])
        for v in tests:
            line(name(v),v["all_snr"])
        header("分日净减",list(tests[0]["by_day"]))
        for v in tests:
            line(name(v),list(v["by_day"].values()))
        header("实发逐段净减",[k.replace("_",":") for k in r["names"]])
        for v in tests:
            line(name(v),v["real"])
    out.extend(["","## 分档复抽头均值的平方误差和","","仅针对复轨迹。真实 BPSK 无可对照的真信道。"])
    header("方法",[f"{x} dB" for x in t["snr_db"]])
    for j,k in enumerate(arms):
        line(k,[f"{v[j]:.7f}" for v in t["mse_snr"]])
    return "\n".join(out)+"\n"


if __name__=="__main__":
    s=statistics()
    write(OUT/"stats.json",s)
    (OUT/"tables.md").write_text(render(s),encoding="utf-8",newline="\n")
    print("判据",s["decisions"])
    print("开启段数",s["trace"]["active"])
