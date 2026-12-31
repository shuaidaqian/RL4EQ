"""从每个时段的整数错误计数生成离线对照页、CSV 和跨轮图。无需访问外部数据。"""
from io import StringIO
from pathlib import Path
import csv
import json
import numpy as np
from eme_abc.common import ROOT,read,check

DEST=ROOT/"docs/eme_abc"
TEMPLATE=Path(__file__).with_name("eme_abc_explorer.html")
BASE=[0,5,10,15]
NAMES={
    "A":"原有 PR-J 接收机",
    "B":"原始百径预训练后直接预测复均值",
    "C":"原始百径预训练后校正物理均值",
    "B0":"直接预测，仅实测校准",
    "C0":"物理残差，仅实测校准",
    "L":"仿射权重，随机梯度训练",
    "S":"屏蔽相邻抽头的 C",
    "BR":"直接预测，实测直训匹配总步数",
    "CR":"物理残差，实测直训匹配总步数",
    "F":"实测校准的仿射权重，最小二乘",
    "BM":"接收网格和相关匹配，直接预测",
    "CM":"接收网格和相关匹配，物理残差",
    "CD":"接收网格匹配，不加邻近相关",
    "C1":"原始百径预训练，单窗校准",
    "CM1":"接收网格和相关匹配，单窗校准",
    "CD1":"接收网格匹配，无相关，单窗校准",
    "C01":"单窗实测直训，48 步",
    "CR1":"单窗重复直训，匹配总步数",
    "F1":"单窗拟合仿射权重，最小二乘",
}
FIRST={"A":NAMES["A"],"B":"直接预测时延功率","C":"校正物理功率先验",
       "B0":"直接预测时延功率，仅实测校准","C0":"校正物理功率，仅实测校准",
       "L":"仿射权重校正物理功率"}
for k in ("B","C","BM","CM","CR","F","CM1","CR1"):
    NAMES["G"+k]=NAMES[k]+"，捕获分档保护"


for k in ("B","C","F","CM"):
    NAMES[k+"N"]=NAMES[k]+"，使用原生特征网格"
for k in ("A","B","C","F"):
    NAMES["R"+k]=NAMES[k]+"，逐帧清空跟踪状态"


for k in ("A","B","C","C0","CR","F"):
    NAMES["P"+k]=k+"，仅首帧写入跨帧信道证据"


for k in ("B","C","B0","C0","BR","CR","F","CM"):
    NAMES["T"+k]=k+" 与 A 的软判决，按训练日数据位校准"


for k in ("B","C","B0","C0","BR","CR"):
    NAMES[k+"I"]=k+" 的同深度恒等激活对照"
    NAMES["T"+k+"I"]=k+"I 与 A 的软判决组合"


def get(j,name):
    return read(ROOT/f"docs/results/eme_abc0{j}/{name}.json")


def compact(tests):
    return [{k:q[k] for k in ("before","after","net","wins","adjusted","support")} for q in tests]


def study(title,subtitle,arms,rows,frames,stats,*,tests=(),snr=None,first=False,site=False):
    levels=BASE if snr is None else snr
    main=[i for i,n in enumerate(levels) if n in BASE or n=="实发"]
    keys=list(rows)
    shared=[bool(v.get("shared",False)) for v in rows.values()] if site else []
    bits=[n*768 for n in ([frames]*len(keys) if type(frames)==int else frames)]
    matrix=np.array([r["errors"] for r in rows.values()],dtype=np.int64)
    check(matrix.shape==(len(keys),len(levels),len(arms)),"逐段结果失配")
    check(sum(bits)*len(main)==stats["bits"] and len(keys)==len(bits),"计分位数不符")
    check(matrix[:,main].sum((0,1)).tolist()==stats["errors"],"逐段结果无法重构汇总")
    pairs=compact(tests)
    for pair,origin in zip(pairs,tests,strict=True):
        i,j=[arms.index(pair[k]) for k in ("before","after")]
        d=(matrix[:,main,i]-matrix[:,main,j]).sum(1)
        win=d>0
        if "tail" in origin:
            check(np.array_equal(d,origin["segments"]),"长流行顺序不一致")
            win&=np.array(origin["tail"])>0
            pair["joint"]=True
        check(int(d.sum())==pair["net"] and int(win.sum())==pair["wins"],"比较方向错误")
    return dict(title=title,subtitle=subtitle,arms=arms,rows=matrix.tolist(),keys=keys,bits=bits,
                levels=levels,main=main,first=first,shared=shared,tests=pairs)


def data():
    s1,s2,s3,s4,s5=[get(j,"stats") for j in range(1,6)]
    f1=get(1,"summary")["rows"]
    f3=get(3,"short")["rows"]
    f4=get(4,"summary")["rows"]
    s=s3["short"]
    l=s3["long"]
    levels=s4["trace"]["snr_db"]
    frames=[n//768 for n in s["real_sizes"]]
    # 实发记录按时刻连接到原始行，不能因为不同轮的列顺序不同而错配。
    actual={k:dict(errors=[r["errors"][0].copy()]) for k,r in f4["real"].items()}
    arms=s4["arms"].copy()
    check(set(actual)==set(f3["real"])==set(f1["real"]),"实发时段不一致")
    for i,name in enumerate(s["arms"]):
        for k,r in f3["real"].items():
            v=actual[k]["errors"][0]
            if name in arms:
                check(v[arms.index(name)]==r["errors"][0][i],"实发同名接收机错误掩码不一致")
            else:
                v.append(r["errors"][0][i])
        if name not in arms:
            arms.append(name)
    reference=s4["real"]["errors"]+[s["real"][i] for i,k in enumerate(s["arms"]) if k not in s4["arms"]]
    by_name=dict(zip(s["real_names"],frames,strict=True))
    check(list(s2["real"]["segment"])==list(f3["real"]),"二、三轮实发顺序错误")
    check(s2["trace"]["errors"]==s["errors"][:7],"不能重复合并二、三轮的同一短流")
    def all_tests(d):
        return sum(d["tests"].values(),[])
    studies={
        "short":study("Stockert · 五日短回放","第二、三轮共用 76 段，192 帧。只替换当帧末级检测的复信道均值。",
                      s["arms"],f3["trace"],192,s,tests=s2["trace"]["tests"]+s["tests"]),
        "real":study("Stockert · 真实 BPSK","2025-06-21 六段原始发射。按位合并，最长记录权重较大。没有真实信噪比标签。",
                     arms,actual,[by_name[k] for k in actual],dict(bits=s["real_bits"],errors=reference),
                     snr=["实发"]),
        "long":study("Stockert · 连续万帧","第三轮。2026-10-24 七段，每段每档连续 10,000 帧，始终保留跨帧状态。",
                     l["arms"],get(3,"long")["rows"]["long"],10000,l,tests=l["tests"]),
        "fresh":study("Stockert · 新窗口","第四轮。五日 76 段，改从第 18 秒开始，96 帧。三个边界档仅作额外检查。",
                      s4["arms"],f4["trace"],96,s4["trace"],tests=all_tests(s4),snr=levels),
        "wsrt":study("WSRT · 跨站检验","第五轮。双日 16 段，256 帧。9 段与 Stockert 同发，7 段为新增时刻。",
                     s5["arms"],get(5,"summary")["rows"],256,s5["counts"]["all"],
                     tests=all_tests(s5),snr=levels,site=True),
        "prior":study("首轮 · 会话功率先验","五日 76 段，192 帧。B、C 仅在捕获时决定功率先验，定义与后几轮不同。",
                      s1["arms"],f1["trace"],192,s1["trace"],tests=s1["trace"]["tests"],first=True),
        "prior_real":study("首轮 · 相同六段实发","首轮只学习会话功率先验。与逐帧方法重复使用同六段发射，不重复计数。",
                           s1["arms"],f1["real"],[by_name[k] for k in f1["real"]],s1["real"],
                           first=True,snr=["实发"])
    }
    # 第七轮使用前几轮相同的计分位，附加首帧后只做预测的列，不扩大样本量。
    for field in ("long","real"):
        ref=get(7,field)
        d=studies[field]
        check(set(ref["rows"])==set(d["keys"]) and ref["states"]==["joint","anchor"],
              "两条历史的评分时段不同")
        loc=[d["arms"].index(k) for k in ref["arms"]]
        for i,t in enumerate(d["keys"]):
            full,anchor=ref["rows"][t]["errors"]
            check(len(d["rows"][i])==len(full)==len(anchor),"历史分档不全")
            for j,v in enumerate(d["rows"][i]):
                check([v[z] for z in loc]==full[j],"相同历史的接收结果出现偏差")
                v.extend(anchor[j])
        d["arms"].extend(["P"+k for k in ref["arms"]])
        d["history"]=ref["arms"]
        d["subtitle"]+=" 第七轮补充首帧后只预测的 P 组，保留各自软尾。"
        check(np.array(primary(d)[0][:,-len(loc):]).sum(0).tolist()==
              [get(7,field+".stats")["all"]["all"]["errors"]["anchor"][k] for k in ref["arms"]],
              "预测路径的累计计数错误")
    # 第八轮在两个接收站改用独立载荷和新窗口。实发六段按键对齐，不多计位数。
    score=get(8,"stats")
    for label,place in (("stockert","Stockert"),("wsrt","WSRT")):
        src=get(8,label)
        ref=score[label]
        target=ref["all"]
        tests=[]
        for name,rule in ref["tests"].items():
            u,v=name.split("_")
            tests.append(dict(before=u,after=v,net=target["changes"][name]["net"],wins=rule["wins"],
                              adjusted=rule["holm"],support=rule["supported"]))
        totals=dict(bits=target["bits"],errors=[target["errors"][k] for k in src["arms"]])
        d=study(place+" · 软判决校准","第八轮。独立载荷与新窗口，各 192 帧。用训练日四个主档拟合软判决权重，中间三档单独检查。",
                src["arms"],src["rows"],192,totals,tests=tests,snr=levels,site=label=="wsrt")
        studies["score_"+label]=dict(d,calibrated=True)
    extra=get(8,"real")
    r=studies["real"]
    for i,k in enumerate(r["keys"]):
        raw=extra["rows"][k]["errors"][0]
        v=r["rows"][i][0]
        for j,name in enumerate(extra["arms"]):
            if name in r["arms"]:
                check(v[r["arms"].index(name)]==raw[j],"第八轮实发原有计数不符")
            else:
                v.append(raw[j])
    r["arms"].extend([k for k in extra["arms"] if k not in r["arms"]])
    check(all(len(v[0])==len(r["arms"]) for v in r["rows"]),"实发接入标定读出失败")
    r["calibrated"]=True
    # 第九轮同名网络使用新的成对初始化，分开展示，实发是同一批录波。
    matched=get(9,"stats")
    for label,place in (("stockert","Stockert 回放"),("wsrt","WSRT 回放"),("real","六段实发")):
        src=get(9,label)
        ref=matched[label]
        target=ref["all"]
        tests=[]
        for name,rule in ref.get("tests",{}).items():
            u,v=name.split("_")
            tests.append(dict(before=u,after=v,net=target["changes"][name]["net"],wins=rule["wins"],
                              adjusted=rule["holm"],support=rule["supported"]))
        totals=dict(bits=target["bits"],errors=[target["errors"][k] for k in src["arms"]])
        desc="第九轮。三组新初始化，逐对匹配样本、初值和训练步骤。"
        desc+="沿用同六段实发。" if label=="real" else "独立刺激，每段 192 帧。"
        d=study(place+" · 激活对照",desc,src["arms"],src["rows"],[r["frames"] for r in src["rows"].values()],
                totals,tests=tests,snr=["实发"] if label=="real" else BASE,site=label=="wsrt")
        studies["activation_"+label]=dict(d,activation=True,calibrated=True)
    # 每种速率单列，先合并同一文件里的多次发射。捕获失败只在研究记录中计数。
    r6=get(6,"stats")
    arms6=get(6,"summary")["arms"]
    for rate in (40,20,10):
        r=r6[str(rate)+"/all"]
        files=r["by_file"]
        rows={"20211216T"+k.replace("_",""):dict(errors=[[v["errors"][a] for a in arms6]])
              for k,v in files.items()}
        summary=dict(bits=r["bits"],errors=[r["errors"][a] for a in arms6])
        d=study(f"Dwingeloo · 实发 {rate} 千符号/秒",
                f"第六轮。2021-12-16 同夜回溯，{r['slots']} 次有效发射合并为 {r['files']} 份原始文件。"
                +("另有一次捕获失败，没有计入 BER。" if rate==10 else "")
                +"日期、速率、设备与 2025 年实发均不同。",arms6,rows,
                [v["frames"] for v in files.values()],summary,snr=["实发"])
        studies["rate"+str(rate)]=dict(d,rate=rate)
    # 万帧的预设胜段同时要求第二个五千帧改善，不能沿用短流的普通胜段定义。
    for pair in l["tests"]:
        all_wins=sum(d>0 for d in pair["segments"])
        check(all_wins>=pair["wins"],"长流联合计数错误")
    return dict(studies=studies,methods=NAMES,priors=FIRST)


def primary(d):
    x=np.array(d["rows"],dtype=np.int64)[:,d["main"]].sum(1)
    return x,np.array(d["bits"],dtype=np.int64)*len(d["main"])


def csv_report(info):
    b=StringIO()
    w=csv.writer(b,lineterminator="\n")
    w.writerow(["范围","方法","含义","计分位","错误位","BER","相对A净少错","相对A每百万位净少错",
                "时段数","相对A全程胜段","平局","相对A等权日期每百万位净少错"])
    for d in info["studies"].values():
        x,bits=primary(d)
        n=int(bits.sum())
        days=np.array([k[:8] if "T" in k else "20250621" for k in d["keys"]])
        for i,key in enumerate(d["arms"]):
            e=int(x[:,i].sum())
            delta=x[:,0]-x[:,i]
            avg=float(np.mean([delta[days==k].sum()/bits[days==k].sum()
                               for k in sorted(set(days))]))
            w.writerow([d["title"],key,info["priors" if d["first"] else "methods"][key],n,e,
                        f"{e/n:.10f}",int(delta.sum()),f"{delta.sum()*1.e6/n:.4f}",len(bits),
                        int((delta>0).sum()),int((delta==0).sum()),f"{avg*1.e6:.4f}"])
    return b.getvalue()


def page(info):
    base=TEMPLATE.read_text(encoding="utf8")
    check(base.count("__EVIDENCE__")==1,"缺少数据占位")
    raw=json.dumps(info,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    return base.replace("__EVIDENCE__",raw.replace("</","<\\/"))


def build():
    info=data()
    DEST.mkdir(exist_ok=True,parents=True)
    (DEST/"compare.html").write_text(page(info),encoding="utf-8",newline="\n")
    (DEST/"summary.csv").write_text(csv_report(info),encoding="utf-8-sig",newline="\n")
    from scripts.plot_eme_abc import plot
    plot(info,DEST/"summary.png")


if __name__=="__main__":
    build()
