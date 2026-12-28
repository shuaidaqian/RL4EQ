"""逐段导出 2025 与 2021 年原始 BPSK 的连续和同刻重启比较。"""
import json
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).resolve().parents[1]/"docs/results/eme_age_real01"


def line(k,vals):
    return f"| {k} | "+" | ".join(f"{v*100:.5f}" for v in vals)+" |"


def table():
    s = json.loads((FOLDER/"summary.json").read_text(encoding="utf8"))
    md = ["# 原始波形的持续接收与同刻重启","","BER 单位为百分数，差为百分点。速率单位为千符号每秒。"
          "G 等于冻结首帧证据组 BER 减持续组 BER。正值有利于持续组。","",
          "[实验方案](../../protocols/eme_age_real01.json) · [逐段计数](summary.json)","",
          "## 整段连续接收","","| 速率 | 成功段 | 评分位数 | 持续 | 冻结 | 逐帧重估 | G | 对冻结正/平/负 | 对逐帧正/平/负 |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for rate,r in s["by_rate"].items():
        v = r["ber"]
        count = [" / ".join(map(str,row)) for row in np.array(r["signs"]).T]
        md.append(line(f'{rate} | {r["segments"]} | {r["bits"]}',[*v,v[1]-v[0]])+" "+" | ".join(count)+" |")
    md.extend(["","另有捕获失败的时段 "+", ".join(s["failed"])+"，无法定义解调 BER。"])
    for prefix,title in (("last","每段最后的共同时间窗"),("blocks","全部完整 64 帧块的共同时间窗")):
        md.extend(["","## "+title,"","每个时段或块等权。末 5 帧用于比较接收器自身，末 3 帧用于比较 G 的增长。","",
                   "| 速率 | 数量 | 历史长度 | 末五帧持续 | 冻结 | 逐帧重估 | G | 末三帧 G | 自身较短历史改善 | G 较短历史增长 |",
                   "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for rate,r in s["by_rate"].items():
            if prefix=="blocks" and not r["blocks"]:
                continue
            n = r["blocks"] if prefix=="blocks" else r["segments"]
            v = np.array(r[prefix+"5"])
            b = np.array(r[prefix+"3"])
            gap = b[:,1]-b[:,0]
            keys = ["5","24","64"] if prefix=="blocks" else ["5","整段"]
            for i,k in enumerate(keys):
                md.append(line(f"{rate} | {n} | {k}",[*v[i],v[i,1]-v[i,0],gap[i],
                                                     v[0,0]-v[i,0],gap[i]-gap[0]]))
    md.extend(["","## 每段的误码数","","时间编号保持原始归档形式。2021 年的尾号为时段序号。"
               "最后两列分别按 3840 和 2304 位计数。","",
               "| 时间编号 | 速率 | 帧数 | 持续 | 冻结 | 逐帧重估 | 末五帧自身少错 | 末三帧 G 净增 |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for k,r in s["rows"].items():
        e = r["errors"]
        short,long = r["last5"]
        g = np.diff(np.array(r["last3"])[:,:2],axis=1).ravel()
        vals = [r["rate"],r["frames"],*e,short[0]-long[0],g[1]-g[0]]
        md.append(f"| {k} | "+" | ".join(map(str,vals))+" |")
    (FOLDER/"tables.md").write_text("\n".join(md)+"\n",encoding="utf8")


if __name__=="__main__":
    table()
