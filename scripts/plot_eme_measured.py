"""从归档的实测接收结果生成开发对照图，无需重放波形。"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]/"docs/results"
DEST = ROOT/"eme_calibrate_dev01"


def rows(folder):
    return [json.loads(s) for s in (folder/"frames.jsonl").read_text(encoding="utf8").splitlines()]


def main():
    mpl.rcParams.update({"font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","SimHei"],
                         "axes.unicode_minus":False, "font.size":11,
                         "text.color":"#122d40","axes.labelcolor":"#364f60",
                         "xtick.color":"#364f60","ytick.color":"#364f60"})
    scored = rows(DEST)
    fig, axes = plt.subplots(2,3,figsize=(14,7.6),height_ratios=[1.2,1])
    fig.subplots_adjust(left=.072, right=.98, top=.80, bottom=.165, hspace=.53,wspace=.25)
    fig.text(.055,.935,"月面实测回放   /   离线先验与在线校准",fontsize=20,weight="bold")
    fig.text(.055,.875,"相同定时与导频预算，按各速率的相同数据位配对。上排为全程误码率，下排为联合先验下逐帧估计的残余频偏。",fontsize=12)
    for col,rate in enumerate((10,20,40)):
        source = [r for r in scored if r["session"]==f"{rate}k"]
        def select(name,sec):
            return sorted([r for r in source if r["mode"]==name and r["history"]==sec],
                          key=lambda r:r["frame"])
        ax, line = axes[:,col]
        for a in (ax,line):
            a.spines[:].set_visible(False)
            a.tick_params(length=0,pad=7)
            a.grid(axis="y",color="#dee6eb",linewidth=.9)
            a.set_axisbelow(True)
        ax.set_title(f"{rate} ksymbol/s",loc="left",weight="bold",pad=14)
        if not col:
            ax.set_ylabel("误码率（%）")
            line.set_ylabel("估计频偏（Hz）")
        ymax = 0
        for i,(seconds,color,label) in enumerate(((0,"#9aaebd","仅本帧"),(.5,"#00746b","保留历史评分"))):
            yy = []
            for name in ("exp","product","joint"):
                group = select(name+"_cfo",seconds)
                yy.append(100*sum(r["errors"] for r in group)/sum(r["bits"] for r in group))
            bars = ax.bar(np.arange(3)+(i-.5)*.38,yy,.35,color=color,label=label)
            ax.bar_label(bars,fmt="%.2f",padding=4,fontsize=10)
            ymax = max(ymax,*yy)
            f = select("joint_cfo",seconds)
            line.plot([r["frame"]*1.024/rate for r in f],[r["hz"] for r in f],
                      label=label,c=color,lw=1.7)
        line.set_xlabel("数据段时间（秒）")
        ax.set_xticks(np.arange(3),["手工指数","实测边缘乘积","实测联合"])
        ax.set_ylim(0,1.24*ymax)
        line.set_xlim(0,2.45)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper right",
               bbox_to_anchor=(.978,.97),ncol=2,frameon=False)
    fig.text(.055,.053,"资料来自 CAMRAS 与 Zenodo 5918529，同晚三段探测序列。各列纵轴独立。频偏为接收机的等效估计，无独立真值。",fontsize=11,color="#506577")
    fig.savefig(DEST/"comparison.png",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
