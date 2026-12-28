"""将帧龄干预的全部方向、轨迹、日期和分辨尺度导出成表。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"docs/results"
LEVELS = [0,5,10,15]
NAMES = dict(own="同刻自身改善",growth="冻结优势增长",late="长历史冻结优势",
             channel="长历史相对每帧重估的增量",natural="自然首尾改善")


def read(folder):
    return json.loads((folder/"summary.json").read_text(encoding="utf8"))


def head(title,cols):
    return ["",f"## {title}","","| 分组 | "+" | ".join(cols)+" |","|---|"+"---:|"*len(cols)]


def line(k,vals):
    return f"| {k} | "+" | ".join(f"{v*100:.5f}" for v in vals)+" |"


def table(path,s):
    n = len(s["rows"])
    md = [f"# {n} 段同刻帧龄干预","",
          "BER 单位为百分数，差为百分点。各条轨迹等权。每段四档，各 15 块，先在段内合并。"
          "帧龄 5、24、64 代表同一目标窗的三种接收起点。冻结优势 G 为冻结组减持续组。","",
          "[逐轨迹差值](by_track.csv) · [完整精度](summary.json) · [方法](../../eme_age_method.md)"]
    labels = ["持续更新","冻结首帧证据","每帧重估","G"]
    for length in (5,3):
        md.extend(head(f"同一末 {length} 帧",labels))
        for i,db in enumerate(LEVELS):
            for t in (5,24,64):
                v = s[f"matched{length}"][str(t)][i]
                md.append(line(f"{db} dB · {t-length+1}–{t}",[*v,v[1]-v[0]]))
    md.extend(head("长历史自然时间窗",labels))
    for i,db in enumerate(LEVELS):
        for k,x in s["natural"].items():
            v = x[i]
            md.append(line(f"{db} dB · {k}",[*v,v[1]-v[0]]))
        v = s["all_frames"][i]
        md.append(line(f"{db} dB · 全部",[*v,v[1]-v[0]]))
    md.extend(head("二十个预定方向",["误码差","差值","正 / 平 / 负","原始上界","Holm","支持"]))
    keys = []
    for name,label in NAMES.items():
        for db in LEVELS:
            k = f"{name}_{db}"
            keys.append(k)
            r = s["tests"][k]
            w,t = r["wins"],r["ties"]
            d = r["difference"]
            err = round(d*n*15*768*(3 if name=="growth" else 5))
            passed = "是" if r["supported"] else "否"
            md.append(f'| {label} · {db} | {err:+,} | {100*d:+.5f} | {w} / {t} / {n-w-t} | '
                      f'{r["p"]:.5g} | {r["holm"]:.5g} | {passed} |')
    md.extend(head("逐日方向",list(NAMES.values())))
    for day in s["by_day"]:
        for db in LEVELS:
            md.append(line(f"{day} · {db} dB",[s["tests"][f"{a}_{db}"]["by_date"][day] for a in NAMES]))
    with (path/"by_track.csv").open("w",encoding="utf8",newline="") as f:
        w = csv.writer(f)
        w.writerow(["utc",*keys])
        for i,stamp in enumerate(s["rows"]):
            w.writerow([stamp,*[s["tests"][k]["per_track"][i] for k in keys]])
    md.extend(["","逐段 CSV 使用无量纲率差。正值有利于持续组。增长只比较同一末三帧，"
               "同刻自身、长历史优势和自然首尾比较均用五帧。自然首尾的两个物理窗口不同。"])
    if "secondary" in s:
        md.extend(head("同刻长历史减中历史，每五帧相差几位",
                       ["平均有符号差","平均绝对差","少于半位","少于一位","少于两位","Holm","主尺度符合"]))
        for key,label in (("own","持续自身"),("gap","冻结优势")):
            for db in LEVELS:
                r = s["secondary"][f"{key}_{db}"]
                ok = "是" if r["supported"] else "否"
                md.append(f'| {label} · {db} | {r["mean_bits"]:+.5f} | {r["mean_abs_bits"]:.5f} | '
                          f'{r["sensitivity"]["0.5"]} | {r["hits"]} | {r["sensitivity"]["2"]} | {r["holm"]:.6g} | {ok} |')
        md.extend(["",f"命中数分母均为 {n}。只检验少于一位的主尺度，其余阈值作描述。"
                   "分日期的均差和命中数可在统计汇总的 secondary 中核对。"])
    (path/"tables.md").write_text("\n".join(md)+"\n",encoding="utf8")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",choices=["eme_age01","eme_age55","eme_integrated01"])
    path = ROOT/p.parse_args().folder
    table(path,read(path))
