"""按符号位置计算受扰后的完整帧，区分自然输入和条件误码代价。"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"docs"
OUT = ROOT/"results/eme_switching01"
METHODS = ["双系数","重选","旧端点"]


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def header(title,cols):
    return ["",f"## {title}","","| 分组 | "+" | ".join(cols)+" |","|---|"+"---:|"*len(cols)]


def rate(k,v):
    return f"| {k} | "+" | ".join(f"{100*x:.5f}" for x in v)+" |"


def threshold(a,b):
    if a==b==0:
        return "始终相同"
    if a==0:
        return "除零外均有利" if b>0 else "无"
    if b==0:
        return "小于 100%" if a<0 else "无"
    if a<0<b:
        return "全范围"
    if b<0<a:
        return "无"
    side = "高于" if a>0 else "低于"
    return f"{side} {100*a/(a+b):.4f}%"


def events(p,s):
    with (OUT/"events.csv").open("w",encoding="utf8",newline="") as f:
        w = csv.writer(f)
        w.writerow(["utc","snr_db","window","shift_hz","offset","first_full_frame","bits",*p["arms"]])
        for name,row in s["rows"].items():
            with np.load(OUT/(name+".npz"),allow_pickle=False) as pack:
                e = pack["data"]["errors"]
            for i,db in enumerate(p["snrs"]):
                for j,amp in enumerate(row["amplitudes"]):
                    t = p["event_frame"]+int(p["offsets"][j]!=0)
                    for h,sign in enumerate((0,1,-1)):
                        err = e[i,j,h,:,t:t+15].sum(-1)
                        w.writerow([name,db,j+1,sign*amp,p["offsets"][j],t+1,15*768,*err])


def table(p,s):
    md = ["# 频率重选 · 五日配对回放","",
          "误码率以百分数计，差值以百分点计。下文的受扰主窗取首个完整受扰帧起的 15 帧，两个方向等权。"
          "额外误码率等于受扰减同一时刻无扰。自然全窗包含每次启动期。","",
          "[方案](../../protocols/eme_switching01.json) · [逐事件计数](events.csv) · [汇总](summary.json)"]
    n,f = np.asarray(s["natural"]),np.asarray(s["first15"])
    groups = [("全部",n.mean(0),f.mean(0))]
    groups.extend((f"{d} dB",u,v) for d,u,v in zip(p["snrs"],n,f,strict=True))
    groups.extend((day,np.mean(r["natural"],0),np.mean(r["first15"],0)) for day,r in s["by_day"].items())
    labels = ["受扰 "+m for m in METHODS]
    extra = ["额外 "+m for m in METHODS]
    md.extend(header("按档位和日期",["自然全窗 "+m for m in METHODS]+labels))
    for k,u,v in groups:
        md.append(rate(k,[*u,*v[1:].mean(0)]))
    md.extend(header("主窗的同刻比较",["同刻无扰 "+m for m in METHODS]+extra))
    for k,u,v in groups:
        md.append(rate(k,[*v[0],*(v[1:].mean(0)-v[0])]))
    md.extend(header("幅度和方向",labels+extra))
    for amp,values in s["by_amplitude"].items():
        v = np.mean(values,0)
        for sign,x in [("±",v[1:].mean(0)),("+",v[1]),("−",v[2])]:
            md.append(rate(f"{sign}{amp} Hz",[*x,*(x-v[0])]))
    md.extend(header("信噪比和幅度",labels+extra))
    for amp,values in s["by_amplitude"].items():
        for db,v in zip(p["snrs"],np.asarray(values),strict=True):
            md.append(rate(f"{db} dB · ±{amp} Hz",[*v[1:].mean(0),*(v[1:].mean(0)-v[0])]))
    md.extend(header("完整受扰帧号",labels+extra))
    for k,values in s["windows"].items():
        v = np.mean(values,0)
        md.append(rate(k,[*v[1:].mean(0),*(v[1:].mean(0)-v[0])]))
    md.extend(header("前者减重选",["误码差","率差","正 / 平 / 负","原始上界","Holm","支持"]))
    names = {f"step_{a}":f"±{a} Hz 双系数" for a in p["amplitudes"]}
    names.update(old="全幅度旧端点",extra="全幅度双系数额外误码")
    for k,label in names.items():
        t = s["tests"][k]
        w,tie = t["wins"],t["ties"]
        denom = 21*4*(2 if k.startswith("step_") else 6)*2*15*768
        flag = "是" if t["supported"] else "否"
        md.append(f'| {label} | {round(t["difference"]*denom):+,} | {100*t["difference"]:+.5f} | '
                  f'{w} / {tie} / {21-w-tie} | {t["p"]:.6g} | {t["holm"]:.6g} | {flag} |')
    md.extend(header("分日差值",list(names.values())))
    for day in s["by_day"]:
        md.append(rate(day,[s["tests"][k]["by_date"][day] for k in names]))
    md.extend(header("按输入位混合时的经验界点",["自然重选减双系数 a","受扰双系数减重选 b","重选更低的受扰占比"]))
    for k,u,v in groups:
        a = u[1]-u[0]
        b = (v[1:,0]-v[1:,1]).mean()
        md.append(f"| {k} | {100*a:+.6f} | {100*b:+.6f} | {threshold(a,b)} |")
    md.extend(["","设 p 为从受扰主窗抽取的输入位比例，其他位从自然全窗抽取。混合误码差为 $(1-p)a-pb$。"
               "该估计只描述所取窗口的线性组合，未计入事件之间可能的长期影响，无法估算实际频率突变的发生率。"])
    (OUT/"tables.md").write_text("\n".join(md)+"\n",encoding="utf8")


if __name__=="__main__":
    plan = read(ROOT/"protocols/eme_switching01.json")
    result = read(OUT/"summary.json")
    assert len(result["rows"])==21 and len(result["tests"])==5
    events(plan,result)
    table(plan,result)
