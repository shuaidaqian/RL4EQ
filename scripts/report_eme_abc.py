"""复核 01 批的每段误码，按预定窗口生成成对比较。只读判决，不重新训练。"""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

from eme_abc.common import OUT, PLAN, read, digest, check, write

WINDOWS = [(0,5), (5,24), (24,96), (96,192)]


def holm(p):
    p = np.asarray(p)
    idx = np.argsort(p)
    result = np.empty_like(p, dtype=float)
    result[idx] = np.minimum(1., np.maximum.accumulate(p[idx]*np.arange(len(p),0,-1)))
    return result


def test_family(errors, names, arms, contrasts):
    """输入为 时段×信噪比×方法。平局计未胜，每段只给一票。"""
    dates = np.array([n[:8] for n in names])
    rows = []
    for x,y in contrasts:
        d = errors[:,:,arms.index(x)]-errors[:,:,arms.index(y)]
        z = d.sum(1, dtype=np.int64)
        by = {day:int(z[dates == day].sum()) for day in sorted(set(dates.tolist()))}
        wins = int((z>0).sum())
        rows.append(dict(before=x, after=y, net=int(z.sum()), wins=wins, ties=int((z==0).sum()),
                         by_day=by, by_snr=d.sum(0).tolist(), p=float(binom.sf(wins-1,len(z),.5))))
    for r,q in zip(rows, holm([r["p"] for r in rows]), strict=True):
        r.update(adjusted=float(q), support=bool(q<.05 and r["net"]>0 and min(r["by_day"].values())>0))
    return rows


def arrays(folder, group, rows):
    a, c = [], []
    for key, r in rows.items():
        path = folder/group/(key+".npz")
        check(digest(path)==r["sha256"], "误码封存摘要不一致")
        with np.load(path, allow_pickle=False) as f:
            e = np.unpackbits(f["wrong"], axis=-1).sum(-1, dtype=np.int64)
            check(e.sum(-1).tolist()==r["errors"], "误码与摘要不一致")
            a.append(e)
            if "cells" in f.files:
                c.append(f["cells"])
    return a, c


def summarize(folder, p):
    data = read(folder/"summary.json")["rows"]
    arms = p["arms"]
    errors, cells = arrays(folder, "trace", data["trace"])
    et = np.stack(errors)
    by = et.sum(-1)
    n = et.shape[0]*et.shape[1]*et.shape[-1]*768
    t = dict(bits=n, errors=by.sum((0,1)).tolist(), by_snr=by.sum(0).tolist(),
             dates=dict(Counter(k[:8] for k in data["trace"])),
             tests=test_family(by,list(data["trace"]),arms,p["contrasts"]),
             windows={f"{i+1}-{j}":et[...,i:j].sum((0,3)).tolist()
                      for i,j in WINDOWS if j<=et.shape[-1]})
    if cells:
        t["first4"]=np.stack(cells)[...,:4].sum(-1).mean((0,1)).tolist()
    actual, _ = arrays(folder, "real", data["real"])
    bits = np.array([x.shape[-1]*768 for x in actual])
    e = np.stack([x[0].sum(-1) for x in actual])
    short = bits<max(bits)
    a = dict(bits=int(bits.sum()), short_bits=int(bits[short].sum()), errors=e.sum(0).tolist(),
             equal=(e/bits[:, None]).mean(0).tolist(), short=e[short].sum(0).tolist(),
             segment=dict(zip(data["real"], e.tolist(), strict=True)),
             differences={f"{x}-{y}":(e[:,arms.index(x)]-e[:,arms.index(y)]).tolist()
                          for x,y in p["contrasts"]})
    a["prefixes"]={f"{i+1}-{j}":np.stack([v[0,:,i:j].sum(-1) for v in actual]).sum(0).tolist()
                   for i,j in WINDOWS}
    return dict(arms=arms, trace=t, real=a)


def render(s):
    t, r, arms = s["trace"],s["real"],s["arms"]
    out=[]
    def line(label, vs):
        out.append("| "+label+" | "+" | ".join(map(str,vs))+" |")
    def header(cols):
        line(cols[0],cols[1:])
        out.append("|---"+"|---:"*(len(cols)-1)+"|")
    def ber(name,e,n):
        line(name,[f"{100*a/n:.5f}%" for a in e])
    out.extend(["# 同一在线均衡器的离线学习对照","",
                "各组使用相同计分位置。表内 BER 按位合并，除特别说明外差值按前者错误数减后者，正值有利于后者。","",
                "## 实测信道轨迹加合成载荷与噪声",""])
    header(["统计量"]+arms)
    line("全程误码",t["errors"])
    ber("全程",t["errors"],t["bits"])
    for db, e in zip((0,5,10,15), t["by_snr"], strict=True):
        ber(f"{db} dB", e, t["bits"]//4)
    count = sum(t["dates"].values())
    for (i,j), values in zip(WINDOWS, t["windows"].values()):
        ber(f"第 {i+1}–{j} 帧", np.sum(values,axis=0), count*4*(j-i)*768)
    out.extend(["","## 预设比较","",f"每组 {t['bits']:,} 位。以 {count} 个时段为单位，先在段内汇总四档。胜段不含平局。",""])
    header(["前者减后者","净少错位","胜段","平局","单侧 p","Holm 调整","全部判据通过"])
    for test in t["tests"]:
        line(f'{test["before"]} − {test["after"]}',
             [test["net"],test["wins"],test["ties"],f'{test["p"]:.6g}',
              f'{test["adjusted"]:.6g}',"是" if test["support"] else "否"])
    out.extend(["","## 各日与各档的配对误码差",""])
    days=sorted(t["dates"])
    header(["比较"]+[f'{v}（{t["dates"][v]} 段）' for v in days])
    for test in t["tests"]:
        line(f'{test["before"]} − {test["after"]}',[test["by_day"][d] for d in days])
    out.append("")
    header(["比较","0 dB","5 dB","10 dB","15 dB"])
    for test in t["tests"]:
        line(f'{test["before"]} − {test["after"]}',test["by_snr"])
    out.extend(["","## 原始 BPSK 实发","",f'同一观测日，总计 {r["bits"]:,} 位，去掉最长记录后为 {r["short_bits"]:,} 位。时刻行的单位为错位数。',""])
    header(["统计量"]+arms)
    line("全程误码",r["errors"])
    ber("按位汇总",r["errors"],r["bits"])
    ber("六段等权",r["equal"],1)
    ber("去掉最长段",r["short"],r["short_bits"])
    for name, v in r["segment"].items():
        line(name.replace("_",":"), v)
    return "\n".join(out)+"\n"


if __name__ == "__main__":
    d=summarize(OUT,read(PLAN))
    write(OUT/"stats.json",d)
    (OUT/"tables.md").write_text(render(d),encoding="utf8", newline="\n")
    print(render(d).split("## 原始")[1][:376])
    print("主比较", [t["support"] for t in d["trace"]["tests"]])
