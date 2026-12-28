"""汇总接收侧的百径校准与等矩对照，保持两批数据和原始波形相互分开。"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"docs"
OUT = ROOT/"results/eme_projection01"
REAL = ROOT/"results/eme_projection_real01"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def head(title,cols):
    return ["","## "+title,"","| 条件 | "+" | ".join(cols)+" |","|---|"+"---:|"*len(cols)]


def line(title,values):
    return f"| {title} | "+" | ".join(str(v) for v in values)+" |"


def pct(title,ratios):
    return line(title,[f"{x*100:.5f}" for x in ratios])


def measured(p):
    d = read(REAL/"summary.json")
    e = np.array([r["errors"] for r in d.values()])
    n = np.array([r["frames"] for r in d.values()])*768
    md = ["# 既有 BPSK 接收先验回溯","","[接收端功率和条件分布定义](../eme_projection_fit01/README.md) · "
          "[逐段计数](summary.json)"]
    md.extend(head("BER，百分数",p["arms"]))
    for name,v in zip(d,e/n[:,None],strict=True):
        md.append(pct(name,v))
    md.append(pct("按位合并",e.sum(0)/n.sum()))
    md.append(pct("按段等权",(e/n[:,None]).mean(0)))
    md.extend(head("各对照净误码数，右侧较好记正",[*d,"合计"]))
    for l,r in p["comparisons"].values():
        v = e[:,p["arms"].index(l)]-e[:,p["arms"].index(r)]
        md.append(line(l+" − "+r,[*v,v.sum()]))
    (REAL/"tables.md").write_text("\n".join(md)+"\n",encoding="utf8")


def simulation(p):
    s = read(OUT/"summary.json")
    md = ["# 接收先验两批复核","","[术语和统计量](../eme_projection_fit01/README.md) · "
          "[逐段统计](summary.json)","","BER 单位为百分数，差为百分点。以右侧接收器少错为正。"]
    for group,v in s["cohorts"].items():
        size = 21 if group=="A" else 55
        md.extend(head(f"{group} 组 {size} 段 BER",p["arms"]))
        md.append(pct("全部",v["ber"]))
        for key,row in zip(p["snrs"],v["by_snr"],strict=True):
            md.append(pct(f"{key} dB",row))
        for key,row in zip(("前 96 帧","后 96 帧"),v["by_window"],strict=True):
            md.append(pct(key,row))
        for day,row in v["by_date"].items():
            md.append(pct(day,row))
        md.extend(head(f"{group} 组方向",["净少错位","差值","正 / 平 / 负","Holm","最小日均差","支持"]))
        for k,(l,r) in p["comparisons"].items():
            t = v["tests"][k]
            wins,ties = t["wins"],t["ties"]
            md.append(line(l+" − "+r,[round(t["difference"]*v["bits_per_arm"]),f'{100*t["difference"]:+.5f}',
                                       f'{wins} / {ties} / {size-wins-ties}',f'{t["holm"]:.5g}',
                                       f'{100*min(t["by_date"].values()):+.5f}',"是" if t["supported"] else "否"]))
    (OUT/"tables.md").write_text("\n".join(md)+"\n",encoding="utf8")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("real","sim"))
    (measured if cli.parse_args().stage=="real" else simulation)(read(ROOT/"protocols/eme_projection01.json"))
