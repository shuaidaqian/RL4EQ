"""从冻结汇总导出全部恢复窗口、净收益与触发代价。"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"docs"
OUT = ROOT/"results/eme_innovation01"
ARMS = ("J","JF","JP","S","SF","SP")
TITLES = {"natural":"自然","slope":"频率阶跃","jump":"相位跳变","gain":"短时衰减","path":"路径切换"}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def start(name,titles=ARMS):
    return ["","## "+name,"","| 条件 | "+" | ".join(titles)+" |","|---|"+"---:|"*len(titles)]


def line(k,vals):
    return f"| {k} | "+" | ".join(str(x) for x in vals)+" |"


def pct(k,vals):
    return line(k,[f"{100*x:.5f}" for x in vals])


def table():
    s = read(OUT/"summary.json")
    p = read(ROOT/"protocols/eme_innovation01.json")
    w = s["windows"]
    md = ["# 五日回放中的受扰恢复","","[六种组合与干预定义](../../eme_innovation_method.md) · "
          "[段级统计](summary.json)","","J 为原双系数，S 为两侧变频。F 表示频率重选就清回归历史，"
          "P 表示比较导频的两个信道似然。BER 为百分数，差值为百分点。主窗含变化所在帧和随后 15 帧。"]
    for title,name in [("主窗 BER","early"),("后续第 16–31 帧 BER","late"),("全部 64 帧 BER","all")]:
        md.extend(start(title))
        for k,t in TITLES.items():
            md.append(pct(t,w[k][name]["ber"]))
    md.extend(start("主窗额外 BER，相对同一时刻的自然输入"))
    for k,t in TITLES.items():
        v = np.array(w[k]["early"]["ber"])-w["natural"]["early"]["ber"]
        md.append(pct(t,v))
    md.extend(start("主窗内清除回归历史的帧数，每列每条件 5376 帧"))
    for k,t in TITLES.items():
        md.append(line(t,w[k]["early"]["renewals"]))
    md.extend(start("24 项预定方向",["净少错位","差值","正 / 平 / 负","Holm","最小日均差","支持"]))
    for k,t in TITLES.items():
        if k=="natural":
            continue
        for label,(i,j) in p["comparisons"].items():
            r = s["tests"][k+"_"+label]
            wins,ties = r["wins"],r["ties"]
            v = w[k]["early"]["counts"]
            md.append(line(t+" · "+ARMS[i]+" − "+ARMS[j],
                           [v[i]-v[j],f'{100*r["difference"]:+.5f}',f'{wins} / {ties} / {21-wins-ties}',
                            f'{r["holm"]:.5g}',f'{100*min(r["by_date"].values()):+.5f}',
                            "是" if r["supported"] else "否"]))
    md.extend(start("分档主窗 BER"))
    for k,t in TITLES.items():
        for db,vals in zip(p["snrs"],w[k]["early"]["by_snr"],strict=True):
            md.append(pct(f"{t} · {db} dB",vals))
    md.extend(start("变化所在帧及各后续窗 BER"))
    for k,t in TITLES.items():
        for key,z in (("event","所在帧"),("after1_3","1–3"),("after4_7","4–7"),
                      ("after8_15","8–15"),("late","16–31")):
            md.append(pct(f"{t} · {z}",w[k][key]["ber"]))
    (OUT/"tables.md").write_text("\n".join(md)+"\n",encoding="utf8")


if __name__=="__main__":
    table()
