"""只用接收后逐帧归档和摘要生成万帧的分组表。"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"docs/results/eme_long01"
NAMES = ["双系数主方法","原端点","逐帧重置","每百帧重启","双系数单独调参","端点单独调参",
         "实测边缘乘积","指数时延与均匀环","实测时延与均匀环","两步轻量"]
TESTS = ["原端点减主方法","重置减主方法","端点减双系数（单独调参）","边缘乘积减双系数（单独调参）",
         "指数时延均匀环减双系数（单独调参）","实测时延均匀环减双系数（单独调参）"]


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def columns(values, signed=False):
    return " | ".join(f"{100*x:+.5f}" if signed else f"{100*x:.5f}" for x in values)


def paired(plan,s):
    with (OUT/"by_track.csv").open("w",newline="",encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["utc","snr_db","window","bits",*plan["arms"]])
        for name,row in s["rows"].items():
            for i,db in enumerate(plan["snrs"]):
                for k,n in [("errors",10000),("late",5000)]:
                    w.writerow([name,db,k,n*768,*row[k][i]])
    with (OUT/"by_thousand.csv").open("w",newline="",encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["utc","snr_db","first","last","bits",*plan["arms"]])
        for name in s["rows"]:
            with np.load(OUT/(name+".npz"),allow_pickle=False) as pack:
                e = pack["data"]["errors"].reshape(4,10,10,1000).sum(-1)
            for i,db in enumerate(plan["snrs"]):
                for j in range(10):
                    w.writerow([name,db,1000*j+1,1000*(j+1),768000,*e[i,:,j]])


def table(plan,s):
    md = ["# 连续 10,000 帧的完整对照","",
          "误码率为百分数，差值为百分点。信噪比各档、七条固定轨迹等权。对照 5 至 9 各自按同一训练日的新载荷选择历史折扣。","",
          "[分段误码](by_track.csv) · [每千帧误码](by_thousand.csv) · [预登记](../../protocols/eme_long01.json) · [原始统计](summary.json)",""]
    for title,k in (("主窗 · 第 5,001 至 10,000 帧","late_"),("全程 · 第 1 至 10,000 帧","")):
        md.extend([f"## {title}","","| 方法 | 0 dB | 5 dB | 10 dB | 15 dB | 总体 |","|---|---:|---:|---:|---:|---:|"])
        for j,name in enumerate(NAMES):
            values = [r[j] for r in s[k+"by_snr"]]+[s[k+"ber"][j]]
            md.append(f"| {name} | {columns(values)} |")
        md.append("")
    md.extend(["## 六个预定方向","",
               "按每段后五千帧的四档总差严格大于零计胜。所有试验均保留平局。校正值保留可能出现的小样本离散性。","",
               "| 前者减后者 | 差值 | 减少误码 | 胜 / 平 / 负 | 单侧上界 | Holm | 支持 |",
               "|---|---:|---:|---:|---:|---:|:---:|"])
    for name,k in zip(TESTS,plan["comparisons"],strict=True):
        row = s["tests"][k]
        w,t = row["wins"],row["ties"]
        flag = "是" if row["supported"] else "否"
        md.append(f'| {name} | {100*row["difference"]:+.5f} | {row["decrease"]:,} | {w} / {t} / {7-w-t} | '
                  f'{row["raw"]:.6g} | {row["holm"]:.6g} | {flag} |')
    md.extend(["","## 末五千帧各段的误码差","",
        "UTC 为原文件的开始时刻，按上表列顺序，正值有利于减号后的方法。后四列均为各自调参的版本。","",
        "| 时刻 | 旧端点 | 重置 | 端点 | 边缘乘积 | 指数时延均匀环 | 实测时延均匀环 |","|---|---:|---:|---:|---:|---:|---:|"])
    for i,name in enumerate(s["rows"]):
        delta = [s["tests"][k]["per_track"][i]/(4*5000*768) for k in plan["comparisons"]]
        md.append(f"| {name[-6:]} | {columns(delta,True)} |")
    md.extend(["","## 周期性重启减同一时刻连续运行","",
               "每段首次启动不计入。每次重启只清接收状态，沿用会话初始估噪。","",
               "| 帧龄 | 0 dB | 5 dB | 10 dB | 15 dB |","|---|---:|---:|---:|---:|"])
    for k,m in s["restart"].items():
        md.append(f"| {k} | {columns(np.diff(m,axis=-1).ravel(),True)} |")
    md.extend(["","## 探测参考的重复处","",
               "每处只取跨越边界的帧及其前后各 50 帧。合成载荷自身没有连续重复。未做断点显著性检验。","",
               "| 发射秒 | 跨界帧（从 1 开始） | 版本 | 前 50 帧 | 跨界帧 | 后 50 帧 |","|---:|---:|---|---:|---:|---:|"])
    for second,(i,values) in zip((60,120,180),s["boundary"].items(),strict=True):
        for j in (0,1,9):
            v = [np.mean(values[k],axis=0)[j] for k in ("before","mixing","after")]
            md.append(f"| {second} | {int(i)+1} | {NAMES[j]} | {columns(v)} |")
    md.extend(["","## 轻量与主方法的逐位差异","",
               "分开记录净多错误码和判决不同的位数。不同方向的正误变化可以抵消。","",
               "| SNR | 主方法误码 | 两步误码 | 多错 | 判决不一致 |","|---|---:|---:|---:|---:|"])
    e = np.sum([r["errors"] for r in s["rows"].values()],axis=0)
    mismatch = np.sum([r["fast_disagreed"] for r in s["rows"].values()],axis=0)
    for i,db in enumerate(plan["snrs"]):
        a,b = e[i,0],e[i,9]
        md.append(f"| {db} | {a:,} | {b:,} | {b-a:+,} | {mismatch[i]:,} |")
    (OUT/"tables.md").write_text("\n".join(md)+"\n",encoding="utf8")


if __name__=="__main__":
    design = read(ROOT/"docs/protocols/eme_long01.json")
    result = read(OUT/"summary.json")
    assert len(result["rows"])==7 and len(result["ber"])==10
    paired(design,result)
    table(design,result)
