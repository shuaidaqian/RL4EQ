"""从逐位核验后的摘要列出三种幅度机制的结果。"""
import argparse
import json
from pathlib import Path

import numpy as np

DOC = Path(__file__).resolve().parents[1]/"docs"
DB = [0,5,10,15]
METHOD = {"sp":"SP","power":"功率法","pilot":"导频法"}
CASE = {"natural":"自然","slope":"频率阶跃","jump":"相位跳变","gain":"0.50 × 8 帧",
        "path":"路径切换","mild":"0.70 × 4 帧","deep":"0.35 × 12 帧"}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def row(key,n,bits):
    a,b,c = map(int,n)
    return f"| {key} | {100*a/bits:.5f} | {100*b/bits:.5f} | {100*c/bits:.5f} | {a-b:+,} | {a-c:+,} |"


def header(lines,name):
    lines.extend(["",f"## {name}","",
                  "| 条件 | SP | 功率法 | 导频法 | SP 减功率法，位 | SP 减导频法，位 |",
                  "|---|---:|---:|---:|---:|---:|"])


def synthetic(folder,summary):
    plan = read(DOC/"protocols"/(folder.name+".json"))
    cases = plan["cases"]
    data = summary["windows"]
    lines = ["# 公共电压尺度比较","",f"共 {len(summary['rows'])} 条复轨迹。各表 BER 用百分数，末两列给出相对原 SP 少错的位数。"]
    for group,label in (("early","变化所在帧和后 15 帧"),("late","后第 16–31 帧"),("all","全 64 帧")):
        r = data[group]
        header(lines,f"{label}，每行各 {r['bits']:,} 位")
        for k,n in zip(cases,r["counts"],strict=True):
            lines.append(row(CASE[k],n,r["bits"]))
    if "tests" in summary:
        lines.extend(["","## 主窗预定方向","",
                      "| 条件和对照 | 差，百分点 | 胜 / 平 / 负 | 校正上界 | 预定判据 |",
                      "|---|---:|---:|---:|---:|"])
        for key,r in summary["tests"].items():
            case,control = key.split("_")
            w,t = r["wins"],r["ties"]
            title = f"{CASE[case]} · {METHOD[control]} 减{METHOD[summary['selected']]}"
            lines.append(f"| {title} | {r['difference']*100:+.5f} | {w} / {t} / {len(summary['rows'])-w-t} | "
                         f"{r['holm']:.4g} | {'支持' if r['supported'] else '未通过'} |")
    r = data["early"]
    header(lines,"分档主窗")
    for i,k in enumerate(cases):
        for db,n in zip(DB,r["by_snr"],strict=True):
            lines.append(row(CASE[k]+f" · {db} dB",n[i],r["bits"]//4))
    lines.extend(["","## 原 SP 发生历史清除的次数与两种尺度校正的动作","",
                  "各格按 SP、功率法、导频法排列。尺度为接收端所选电压比的平均值，不能视作真实通道增益估计。","",
                  "| 条件 | 窗口 | 清除帧数 | 平均电压比 |","|---|---|---:|---:|"])
    for i,k in enumerate(cases):
        for tag,name in (("onset","当帧"),("during","1–7"),("off","8"),("after","9–15"),("late","16–31")):
            record = data[tag]
            cleared = " / ".join(map(str,record["changes"][i]))
            scale = " / ".join(f"{x:.4f}" for x in record["mean_gain"][i])
            lines.append(f"| {CASE[k]} | {name} | {cleared} | {scale} |")
    return lines


def actual(summary):
    original = read(DOC/"results/eme_integrated_change_real01/summary.json")["rows"]
    size = sum(r["frames"] for r in summary["rows"].values())*768
    windows = sum(len(r["events"]) for r in original.values())*16*768
    lines = ["# 原始波形与人工相位旋转","",
             "六段同日原始 BPSK。以下 BER 为百分数。两种干预使用原有 20 个开关时刻，未额外注入幅度变化。"]
    items = list(summary["rows"].values())
    for key,n,name in [("errors",size,"全段"),("early",windows,"变化所在帧及后 15 帧")]:
        header(lines,f"{name}，单一方向每行各 {n:,} 位")
        totals = np.sum([r[key] for r in items],axis=0)
        for label,counts in zip(["自然","+7 Hz","−7 Hz","+π/2","−π/2"],totals,strict=True):
            lines.append(row(label,counts,n))
        lines.append(row("频率正负合并",totals[1:3].sum(0),2*n))
        lines.append(row("相位正负合并",totals[3:].sum(0),2*n))
    header(lines,"未经干预，每段全程")
    for k,r in summary["rows"].items():
        lines.append(row(k,r["errors"][0],r["frames"]*768))
    return lines


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group",choices=("dev","transfer","real"))
    group = parser.parse_args().group
    folder = DOC/"results"/f"eme_gain_{group}01"
    s = read(folder/"summary.json")
    text = actual(s) if group=="real" else synthetic(folder,s)
    (folder/"tables.md").write_text("\n".join(text)+"\n",encoding="utf8",newline="\n")
