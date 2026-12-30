"""复算补充对照。不同证据分开汇总，短流和长流分别控制五个问题的多重性。"""
import numpy as np
from scipy.stats import binom
from scripts.report_eme_abc import test_family,holm
from eme_transfercheck.common import PLAN,OUT,read,write,check,digest


def short_stats(p):
    rows=read(OUT/"short.json")["rows"]
    arms=p["short_arms"]
    def counts(group):
        return np.array([v["errors"] for v in rows[group].values()],dtype=np.int64)
    e=counts("trace")
    r=counts("real")[:,0]
    check(e.shape==(76,4,10) and r.shape==(6,10),"形状不符")
    sizes=[]
    for k in rows["real"]:
        with np.load(OUT/"real"/(k+".npz"),allow_pickle=False) as z:
            sizes.append(z["wrong"].shape[2]*768)
    n=np.array(sizes)
    tests=test_family(e,list(rows["trace"]),arms,p["short_contrasts"])
    for q in tests:
        j,k=arms.index(q["before"]),arms.index(q["after"])
        q["real"]=(r[:,j]-r[:,k]).tolist()
    return dict(arms=arms,bits=76*4*192*768,errors=e.sum((0,1)).tolist(),snr=e.sum(0).tolist(),
                real_names=list(rows["real"]),real_sizes=sizes,real_bits=int(n.sum()),
                real=r.sum(0).tolist(),real_equal=(r/n[:,None]).mean(0).tolist(),
                real_short=r[n<n.max()].sum(0).tolist(),tests=tests)


def long_tests(e,arms,pairs):
    tests=[]
    for x,y in pairs:
        d=e[:,:,arms.index(x)]-e[:,:,arms.index(y)]
        all_d=d.sum((1,2))
        late=d[:,:,5:].sum((1,2))
        wins=int(((all_d>0)&(late>0)).sum())
        tests.append(dict(before=x,after=y,net=int(all_d.sum()),late=int(late.sum()),
                          segments=all_d.tolist(),tail=late.tolist(),wins=wins,
                          snr=d.sum((0,2)).tolist(),blocks=d.sum((0,1)).tolist(),
                          p=float(binom.sf(wins-1,len(e),.5))))
    for row,q in zip(tests,holm([r["p"] for r in tests]),strict=True):
        row["adjusted"]=float(q)
        row["support"]=bool(row["wins"]==7 and row["net"]>0 and row["late"]>0 and q<.05)
    return tests


def long_stats(p):
    rows=read(OUT/"long.json")["rows"]["long"]
    data=[]
    for k,r in rows.items():
        fp=OUT/"long"/(k+".npz")
        check(digest(fp)==r["sha256"],"长流摘要变更")
        with np.load(fp,allow_pickle=False) as z:
            b=z["wrong"].reshape(4,6,10,1000,96)
            v=np.unpackbits(b,axis=-1).sum((3,4),dtype=np.int64)
            check(v.sum(-1).tolist()==r["errors"],"长流计数有误")
            data.append(v)
    e=np.stack(data)
    check(e.shape==(7,4,6,10),"长流不全")
    a=p["long_arms"]
    return dict(arms=a,names=list(rows),bits=7*4*10000*768,errors=e.sum((0,1,3)).tolist(),
                late=e[:,:,:,5:].sum((0,1,3)).tolist(),snr=e.sum((0,3)).tolist(),
                blocks=e.sum((0,1)).tolist(),tests=long_tests(e,a,p["long_contrasts"]))


def tables(s,l):
    out=["# 等计算量和连续时长对照","","正值表示前者改用后者后少错的位数。所有比率使用各自计分位数。",""]
    def line(label,vals):
        out.append("| "+label+" | "+" | ".join(map(str,vals))+" |")
    def header(label,vals):
        out.append("")
        line(label,vals)
        out.append("|---"+"|---:"*len(vals)+"|")
    def rates(label,e,n):
        line(label,[f"{100*x/n:.6f}%" for x in e])
    for d,label in [(s,"五日短回放"),(l,"同日七段万帧")]:
        out.extend(["",f"## {label}","",f'每组 {d["bits"]:,} 位。'])
        header("指标",d["arms"])
        line("误码",d["errors"])
        rates("全程",d["errors"],d["bits"])
        for db,v in zip([0,5,10,15],d["snr"],strict=True):
            rates(f"{db} dB",v,d["bits"]//4)
        if d is l:
            rates("后半",l["late"],l["bits"]//2)
        else:
            rates("实发按位",s["real"],s["real_bits"])
            rates("实发按段等权",s["real_equal"],1)
            rates("实发去最长",s["real_short"],s["real_bits"]-max(s["real_sizes"]))
        cs=d["tests"]
        names=[v["before"]+" − "+v["after"] for v in cs]
        header("比较",["全程净减","后半净减" if d is l else "实发净减","胜段","单侧 p","Holm","达标"])
        for name,v in zip(names,cs,strict=True):
            line(name,[v["net"],v["late"] if d is l else sum(v["real"]),v["wins"],
                       f'{v["p"]:.6g}',f'{v["adjusted"]:.6g}',"是" if v["support"] else "否"])
        header("分档净减",names)
        for j,db in enumerate([0,5,10,15]):
            line(f"{db} dB",[(v["snr"] if d is l else v["by_snr"])[j] for v in cs])
        if d is s:
            header("分日净减",names)
            for k in cs[0]["by_day"]:
                line(k,[v["by_day"][k] for v in cs])
            header("实发逐段净减",names)
            for j,k in enumerate(s["real_names"]):
                line(k,[v["real"][j] for v in cs])
        else:
            header("每段全程 / 后半净减",names)
            for j,k in enumerate(l["names"]):
                line(k,[f'{v["segments"][j]} / {v["tail"][j]}' for v in cs])
            header("连续帧区间",names)
            for j in range(10):
                line(f"{1000*j+1}–{1000*(j+1)}",[v["blocks"][j] for v in cs])
    return "\n".join(out)+"\n"


if __name__=="__main__":
    p=read(PLAN)
    s,l=short_stats(p),long_stats(p)
    write(OUT/"stats.json",dict(short=s,long=l))
    (OUT/"tables.md").write_text(tables(s,l),encoding="utf-8",newline="\n")
    print(l["arms"],l["errors"],l["late"])
    print([(v["before"],v["net"],v["late"],v["wins"],v["support"]) for v in l["tests"]])
