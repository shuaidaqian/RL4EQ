"""生成因果选择的三路表格。相同分母，直接列出逐位误码和选择次数。"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"docs/results"
DIR = ROOT/"eme_gain_guard01"
SIM = ["自然","频率阶跃","相位跳变","0.50 × 8 帧","路径切换","0.70 × 4 帧","0.35 × 12 帧"]
RAW = ["自然","+7 Hz","−7 Hz","+π/2","−π/2"]


def fields(label,counts,size,on):
    a,b,c = map(int,counts)
    n = size*768
    return (f"| {label} | {a:,} | {b:,} | {c:,} | {a-c:+,} | {b-c:+,} | "
            f"{on:,} / {size:,} | {100*c/n:.5f}% |")


def table(lines,tag):
    lines.extend(["",f"## {tag}","",
                  "| 条件 | SP 错误 | 常开错误 | 按需错误 | SP 减按需 | 常开减按需 | 选校正帧 / 全部 | 按需 BER |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])


def report(s):
    lines = ["# 同一波形的逐帧选择","",
             "常开为导频尺度校正。按需表示在接收功率急降后改用该路的输出。两路状态始终独立运行。"
             "误码和差值均用位，正差有利于按需。动作数按帧计。"]
    for kind,labels,title in [("sim",SIM,"三日复轨迹"),("raw",RAW,"六段原始波形")]:
        for part,name in [("early","主窗 0–15"),("late","后窗 16–31"),("all","全程")]:
            d = s[kind][part]
            table(lines,f"{title} · {name}")
            for k,label in enumerate(labels):
                lines.append(fields(label,d["errors"][k],d["frames"],d["selected"][k]))
            if kind=="raw":
                for j,label in [(1,"频率合并"),(3,"相位合并")]:
                    lines.append(fields(label,np.sum(d["errors"][j:j+2],axis=0),
                                        d["frames"]*2,sum(d["selected"][j:j+2])))
    table(lines,"按原始发射时刻分列自然全程")
    for k,r in s["rows"].items():
        if r["source"]=="raw":
            d = r["all"]
            lines.append(fields(k,d["errors"][0],d["frames"],d["active"][0]))
    table(lines,"三日复轨迹各档主窗")
    d = s["sim"]["early"]
    used = np.zeros((4,7),int)
    for k,r in s["rows"].items():
        if r["source"]=="sim":
            with np.load(DIR/"switches"/(k+".npz"),allow_pickle=False) as z:
                used += z["active"][...,32:48].sum((1,3))
    if used.sum(0).tolist()!=d["selected"]:
        raise ValueError("选择计数不一致")
    for j,case in enumerate(SIM):
        for i,db in enumerate((0,5,10,15)):
            lines.append(fields(f"{case} · {db} dB",d["by_snr"][i][j],d["frames"]//4,used[i,j]))
    (DIR/"tables.md").write_text("\n".join(lines)+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    report(json.loads((DIR/"summary.json").read_text(encoding="utf8")))
