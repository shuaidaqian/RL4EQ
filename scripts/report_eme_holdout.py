"""检查完整的留出集汇总，生成全部预定方向与非胜例，不读取原始波形。"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"docs/results/eme_holdout01"
NAMES = ["双系数联合谱", "旧端点", "同折扣端点", "双系数固定 0.5", "固定高斯同折扣", "固定高斯自选折扣",
         "实测边缘乘积", "逐帧重置", "几何缩放高斯", "指数时延与均匀环", "实测时延与均匀环", "实测时延与二阶矩"]
LABELS = NAMES[1:]+["旧端点对双系数固定 0.5"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def details(plan,s):
    src = s["rows"]
    with (OUT/"exceptions.csv").open("w",encoding="utf8",newline="") as f:
        w = csv.writer(f)
        w.writerow(["record_utc","comparison","snr_db","first_errors","second_errors","difference"])
        for test,(i,j) in plan["tests"].items():
            counts = []
            for stamp,row in src.items():
                e = np.array(row["errors"], dtype=np.int64)
                for db, v in zip([*plan["snrs"],"all"], [*e,e.sum(0)], strict=True):
                    if v[i]<=v[j]:
                        w.writerow([stamp,test,db,v[i],v[j],v[i]-v[j]])
                        counts.append(db)
            c = s["comparisons"][test]
            if (counts.count("all")!=c["negative"]+c["ties"]
                    or len(counts)-counts.count("all")!=c["lost_cells"]+c["ties_cells"]):
                raise ValueError("非胜例计数不符")
    with (OUT/"by_track.csv").open("w",encoding="utf8",newline="") as f:
        w = csv.writer(f)
        w.writerow(["record_utc","snr_db","bits"]+["/".join(x) for x in plan["arms"]])
        for stamp,row in src.items():
            for db,e in zip(plan["snrs"],row["errors"],strict=True):
                w.writerow([stamp,db,plan["frames"]*768,*e])


def rate(v):
    return f"{v*100:.4f}"


def signed(v):
    return f"{v*100:+.5f}"


def table(plan,s):
    h = ["# 留出 55 段的完整统计", "",
         "每段四档，每档 768,000 位。各表 BER 为百分数，差值为百分点。只在段内配对，不把帧或档位当作独立重复。","",
         "[按段误码](by_track.csv) · [全部不胜例](exceptions.csv) · [未舍入汇总](summary.json) · [固定方案](../../protocols/eme_holdout01.json)","",
         "## 十二种配置", "",
         "| 配置 | 0 dB | 5 dB | 10 dB | 15 dB | 55 段等权 | 3 日等权 | 误码数 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for i,name in enumerate(NAMES):
        values = [row[i] for row in s["by_snr"]]+[s["ber"][i],s["day_equal"][i]]
        h.append(f"| {name} | "+" | ".join(map(rate,values))+f' | {s["total_errors"][i]:,} |')
    h.extend(["","## 全部预登记检验","",
          "前十一行用各对照减双系数联合谱，末行用旧端点减固定 0.5 的双系数。正值有利于后者。胜平负按每段四档总误码，校正包含下表所有行。","",
          "| 配对 | 全体差 | 6 月 21 日 | 9 月 11 日 | 9 月 16 日 | 胜/平/负 | 单侧上界 | Holm | 支持 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|:---:|"])
    for name,k in zip(LABELS, plan["tests"],strict=True):
        r = s["comparisons"][k]
        rates = [r["difference"]]+[r["by_date"][d] for d in sorted(plan["dates"])]
        flag = "是" if r["supported"] else "否"
        h.append(f"| {name} | "+" | ".join(map(signed,rates))+
                 f' | {r["positive"]}/{r["ties"]}/{r["negative"]} | {r["p_bound"]:.3g} | {r["holm"]:.3g} | {flag} |')
    h.extend(["","## 自然时间窗","",
          "保留衰落变化，窗长不等。重置指每帧清空接收状态。","",
          "| 帧 | SNR | 主方法 | 旧端点 | 重置 | 旧端点减主方法 | 重置减主方法 |",
          "|---|---:|---:|---:|---:|---:|---:|"])
    for title,rows in zip(["1","2–8","9–100","101–500","501–1000"],s["windows"],strict=True):
        for db,r in zip(plan["snrs"],rows,strict=True):
            h.append(f"| {title} | {db} | {rate(r[0])} | {rate(r[1])} | {rate(r[7])} | "
                     f"{signed(r[1]-r[0])} | {signed(r[7]-r[0])} |")
    (OUT/"tables.md").write_text("\n".join(h)+"\n",encoding="utf8")


def figure(plan,s):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = next(font for font in ("Microsoft YaHei","SimHei","Noto Sans CJK SC","SimSun")
                                        if font in fonts)
    plt.rcParams["axes.unicode_minus"] = False
    fig,axes = plt.subplots(1,2,figsize=(11.1,5.15),gridspec_kw={"width_ratios":[1,1.36]})
    fig.subplots_adjust(left=.095,right=.98,bottom=.22,top=.78,wspace=.64)
    fig.text(.044,.92,"实测复轨迹回放    55 段的配对误码差",fontsize=16,fontweight="bold",color="#112f49")
    fig.text(.044,.855,"各对照 BER 减双系数联合谱 BER，正值表示主方法少错。每段四档等权。",fontsize=10,color="#35536b")
    a = axes[0]
    for j,label,color in [(1,"旧端点","#005f73"),(6,"实测边缘乘积","#b55323"),(7,"逐帧重置","#697999")]:
        diff = 100*np.array(s["comparisons"][list(plan["tests"])[j-1]]["by_snr"])
        a.plot(plan["snrs"],diff,label=label,marker="o",color=color,linewidth=2)
    a.set_xticks(plan["snrs"])
    a.set_xlabel("信噪比（dB）")
    a.set_ylabel("误码差（百分点）")
    a.legend(loc="upper right",fontsize=9,frameon=False)
    dates = sorted(plan["dates"])
    b = axes[1]
    ids = [1,3,5,6,8,9,10,11]
    yy = np.arange(len(ids))
    for d,color,offset,mark in zip(dates,["#005f73","#b55323","#506db2"],[-.18,0.,.18],["o","^","s"],strict=True):
        x = [(s["by_date"][d][j]-s["by_date"][d][0])*100 for j in ids]
        b.scatter(x,yy+offset,label=f'{d[4:6]}/{d[6:]}（{plan["dates"][d]} 段）',marker=mark,color=color,s=27)
    b.set_yticks(yy,[NAMES[j] for j in ids],fontsize=9)
    b.invert_yaxis()
    b.set_xlabel("分日期误码差（百分点）")
    b.axvline(0,color="#405366",lw=.9)
    b.legend(loc="lower center",bbox_to_anchor=(.5,.998),ncol=3,fontsize=8,frameon=False,columnspacing=.6,handletextpad=.2)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(color="#e3eaf0",lw=.8)
        ax.spines[["top","right"]].set_visible(False)
    fig.text(.044,.037,"CAMRAS 2025 双站 ZC 探测。载荷和噪声为合成配对输入。图中选列对照，完整十二项检验见统计表。",fontsize=9,color="#35536b")
    fig.savefig(OUT/"paired.png",dpi=170,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plan = read(ROOT/"docs/protocols/eme_holdout01.json")
    data = read(OUT/"summary.json")
    if len(data["rows"]) != 55 or len(plan["arms"]) != 12:
        raise ValueError("未完成全部预定组别")
    details(plan,data)
    table(plan,data)
    figure(plan,data)
