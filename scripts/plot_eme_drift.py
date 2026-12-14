"""按频偏变化时刻对齐模拟会话，显示三种相同联合先验的差异。"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]/"docs/results/eme_drift_dev02"


def main():
    mpl.rcParams.update({"font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","SimHei"],
                         "axes.unicode_minus":False, "font.size":11,
                         "text.color":"#122d40","axes.labelcolor":"#364f60",
                         "xtick.color":"#364f60","ytick.color":"#364f60"})
    rows = [json.loads(line) for line in (ROOT/"frames.jsonl").read_text().splitlines()]
    plan = json.loads((ROOT/"summary.json").read_text(encoding="utf8"))["protocol"]
    fig,axes = plt.subplots(2,4,figsize=(15.6,7.4),sharex=True,sharey="row")
    fig.subplots_adjust(left=.068,right=.985,top=.80,bottom=.18,hspace=.20,wspace=.13)
    fig.text(.045,.931,"频偏改变后，历史评分何时失效？",fontsize=20,weight="bold")
    fig.text(.045,.87,"实测统计约束仿真   /   10 ksymbol/s   /   每档 8 个配对会话   /   在相对帧 0 注入 8 Hz 频率阶跃，相位连续",fontsize=12)
    for col,db in enumerate(plan["snrs"]):
        up,down = axes[:,col]
        for ax in (up,down):
            ax.axvspan(-.1,.1,color="#e0e3e8")
            ax.spines[:].set_visible(False)
            ax.grid(axis="y",color="#dce5ea")
            ax.set_axisbelow(True)
            ax.set_xticks([-4,0,4,8,12])
            ax.tick_params(length=0,pad=7)
            ax.set_xlim(-5,12)
        up.set_title(f"{db} dB",loc="left",pad=12,weight="bold")
        down.set_xlabel("相对帧")
        if not col:
            up.set_ylabel("频率平均绝对误差（Hz）")
            down.set_ylabel("相对仅本帧的误码率差（百分点）")
        target = np.arange(-5,13)
        for h,color,label in (("current","#7791a3","仅本帧"),("discount","#c75b28","指数遗忘"),
                              ("reset","#00746b","保留重置概率")):
            data = [r for r in rows if r.get("snr")==db and r["mode"]=="joint" and r["history"]==h]
            groups = [[r for r in data if r["frame"]==i+plan["event"]] for i in target]
            assert all(len(g)==8 for g in groups)
            mae = [np.mean([abs(r["hz"]-r["injected"]) for r in group]) for group in groups]
            ber = np.array([100*sum(r["errors"] for r in g)/sum(r["bits"] for r in g) for g in groups])
            if h=="current":
                baseline=ber
            kw=dict(color=color,label=label,lw=1.9,linestyle="--" if h=="current" else "-")
            up.plot(target,mae,**kw)
            down.plot(target,ber-baseline,**kw)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper right",
               bbox_to_anchor=(.99,.975),ncol=3,frameon=False)
    fig.text(.045,.046,"下排正值表示误码更多。所有方法均使用相同联合先验。模拟切换用于检验历史信息的影响，真实月面录音另列。",fontsize=11,color="#466075")
    fig.savefig(ROOT/"event.png",dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
