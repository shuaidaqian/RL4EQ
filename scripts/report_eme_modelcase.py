"""按全宽、信噪比和时间窗列出百径受控试验的六组结果。"""
import json
from pathlib import Path

import numpy as np

PATH = Path(__file__).resolve().parents[1]/"docs/results/eme_modelcase01"


def table():
    s = json.loads((PATH/"summary.json").read_text(encoding="utf8"))
    md = ["# 百径受控会话分组结果","",
          "BER 单位为百分数。每条会话 512 帧，各展宽 6 条，每帧按 768 个数据位计分。"
          "前三列共享实测联合先验，后三列共享持续更新。","",
          "[时延和频谱定义](README.md) · [逐会话统计](summary.json)"]
    for title,k in (("全程","by_snr"),("起始五帧","first"),("后 256 帧","late"),
                    ("各展宽全程","by_span")):
        md.extend(["","## "+title,"",
                   "| 条件 | 实测持续 | 冻结 | 逐帧重估 | 指数时延与环 | 百径与环 | 百径与实测条件谱 |",
                   "|---|---:|---:|---:|---:|---:|---:|"])
        rows = s[k].items() if k=="by_span" else [("",s[k])]
        for label,arr in rows:
            for db,col in zip(("0 dB","5 dB","10 dB","15 dB","合并"),[*arr,np.mean(arr,axis=0)],strict=True):
                name = f"{label} Hz · {db}" if label else db
                md.append(f"| {name} | "+" | ".join(f"{v*100:.5f}" for v in col)+" |")
    md.extend(["","## 预先指定的全程差值","",
               "单位为百分点。正值表示减号右侧误码更低。分组差只用于检查方向。","",
               "| 差值 | 总体 | 5 Hz | 12 Hz | 19 Hz | 24 Hz | 正 / 平 / 负 | Holm |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"])
    pairs = dict(frozen="冻结 − 实测持续",local="逐帧重估 − 实测持续",
                 pdp_ring="指数时延与环 − 百径与环",pdp_measured="实测持续 − 百径与实测条件谱",
                 matched="百径与实测条件谱 − 百径与环")
    for k,title in pairs.items():
        t = s["tests"][k]
        values = [t["difference"],*[t["by_span"][h] for h in ("5","12","19","24")]]
        wins,ties = t["wins"],t["ties"]
        md.append(f"| {title} | "+" | ".join(f"{v*100:.5f}" for v in values)
                  +f' | {wins} / {ties} / {24-wins-ties} | {t["holm"]:.5g} |')
    (PATH/"tables.md").write_text("\n".join(md)+"\n",encoding="utf8")


if __name__=="__main__":
    table()
