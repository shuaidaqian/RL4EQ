"""从逐段归档汇总同谱对照。对实录按位数加权，合成回放另列逐日权重。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"docs"
PLAN = ROOT/"protocols/eme_linear_eval01.json"
REAL = ROOT/"results/eme_linear_real01"
OUT = ROOT/"results/eme_linear_eval01"
NAMES = ["后验共享","平稳共享","后验全权","平稳全权","后验单独拟合","平稳单独拟合","频率重选"]


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def header(title,cols=NAMES):
    return ["",f"## {title}","","| 分组 | "+" | ".join(cols)+" |","|---|"+"---:|"*len(cols)]


def rate(k,row):
    return f"| {k} | "+" | ".join(f"{100*x:.5f}" for x in row)+" |"


def count(k,row):
    return f"| {k} | "+" | ".join(f"{x:,}" for x in row)+" |"


def real():
    records = read(REAL/"summary.json")
    n = np.array([768*r["frames"] for r in records.values()])
    errors = np.array([r["errors"] for r in records.values()])
    assert n.sum()==1512192 and errors.shape==(6,7)
    md = ["# 原始 BPSK 的七个同谱配置","",
          "共享沿用已有主方法的折扣。全权取历史折扣 1。单独拟合允许两者分开选折扣。所有 BER 以百分数计。"]
    md.extend(header("逐段误码，括号内为位数"))
    for name,nn,e in zip(records,n,errors,strict=True):
        md.append(count(f"{name}（{nn:,}）",e))
    md.append(count("总数",errors.sum(0)))
    md.extend(header("逐段 BER"))
    for name,nn,e in zip(records,n,errors,strict=True):
        md.append(rate(name,e/nn))
    md.append(rate("按位加权",errors.sum(0)/n.sum()))
    md.extend(header("前者减后者",["误码差","差值（百分点）","正 / 平 / 负"]))
    for i,j in read(PLAN)["comparisons"].values():
        d = errors[:,i]-errors[:,j]
        md.append(f"| {NAMES[i]}减{NAMES[j]} | {d.sum():+,} | {d.sum()*100/n.sum():+.5f} | "
                  f"{(d>0).sum()} / {(d==0).sum()} / {(d<0).sum()} |")
    (REAL/"tables.md").write_text("\n".join(md)+"\n",encoding="utf8")


def evaluation():
    p,s = read(PLAN),read(OUT/"summary.json")
    md = ["# 五日同谱预测对照","",
          "BER 单位为百分数，差为百分点。共享折扣沿用已有主方法，全权取 1，单独拟合见[训练结果](../eme_linear_fit01/README.md)。",
          "各组每种方法计 64,512,000 位。[逐段计数](by_track.csv) · [方案](../../protocols/eme_linear_eval01.json) · [原始统计](summary.json)"]
    with (OUT/"by_track.csv").open("w",newline="",encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["utc","snr_db","bits",*["/".join(a) for a in p["arms"]]])
        for stamp,r in s["rows"].items():
            for db,e in zip(p["snrs"],r["errors"],strict=True):
                w.writerow([stamp,db,768000,*e])
    for k,title in [("by_snr","全程"),("first","首帧"),("late","后 500 帧")]:
        md.extend(header(title))
        md.extend(rate(f"{db} dB",row) for db,row in zip(p["snrs"],s[k],strict=True))
        md.append(rate("等权",np.mean(s[k],axis=0)))
    md.extend(header("按观测日"))
    for day,rows in s["by_day"].items():
        n = sum(stamp.startswith(day) for stamp in s["rows"])
        md.append(rate(f"{day}（{n} 段）",np.mean(rows,axis=0)))
    md.append(rate("逐日等权",np.mean(list(s["by_day"].values()),axis=(0,1))))
    md.append(rate("逐段等权",s["ber"]))
    cols = ["误码差","差值","正 / 平 / 负","单侧上界","Holm","支持"]
    md.extend(header("前者减后者",cols))
    totals = np.sum([r["errors"] for r in s["rows"].values()],axis=(0,1))
    for k,(i,j) in p["comparisons"].items():
        r = s["tests"][k]
        w,t = r["wins"],r["ties"]
        flag = "是" if r["supported"] else "否"
        md.append(f'| {NAMES[i]}减{NAMES[j]} | {totals[i]-totals[j]:+,} | {100*r["difference"]:+.5f} | '
                  f'{w} / {t} / {21-w-t} | {r["p"]:.6g} | {r["holm"]:.6g} | {flag} |')
    md.extend(header("按上面六项顺序逐日列出差值",[str(j) for j in range(1,7)]))
    for day in s["by_day"]:
        md.append(rate(day,[s["tests"][k]["by_date"][day] for k in p["comparisons"]]))
    (OUT/"tables.md").write_text("\n".join(md)+"\n",encoding="utf8")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("eval","real"))
    (real if cli.parse_args().mode=="real" else evaluation)()
