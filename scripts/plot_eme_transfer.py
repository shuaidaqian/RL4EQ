"""从归档逐帧记录重绘留出结果，不依赖原始电压文件。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FOLDER = Path(__file__).resolve().parents[1] / "docs/results/eme_stockert_transfer01"


def figure():
    raw = (FOLDER/"11_30_02"/"frames.jsonl").read_text(encoding="utf8")
    rows = [json.loads(s) for s in raw.splitlines()]
    counts = {name: np.array([r["errors"] for r in rows if r["arm"] == name])
              for name in ("online", "base", "local", "frequency", "tail", "fitted", "exp")}
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei"],
                         "axes.unicode_minus": False, "font.size": 11, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titlepad": 12,
                         "axes.edgecolor": "#c8d4de", "text.color": "#173047", "axes.labelcolor": "#173047",
                         "xtick.color": "#41586b", "ytick.color": "#41586b"})
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(11, 7.3), layout="constrained")
    fig.suptitle("Stockert 月面回波   /   50 ksymbol/s   /   1,459 帧连续留出回放", fontsize=16, weight="bold")
    t = (np.arange(len(counts["online"]))+1)*.02048
    for panel in (ax, bx):
        panel.grid(axis="y", color="#e4ebf0")
        panel.set(xlim=(0, 30), xticks=np.arange(0, 31, 5))
        panel.set_axisbelow(True)
    ax.set_title("A    每个点为截至该时刻的连续 50 帧，窗口长 1.024 秒", loc="left")
    for name, label, color in [("base", "仅导频", "#b75b26"), ("online", "联合先验在线候选", "#006794")]:
        series = np.convolve(counts[name], np.ones(50)/50, mode="valid")*100/768
        ax.plot(t[49:], series, label=label, color=color, lw=2)
    ax.set_ylabel("数据位误码率  (%)")
    ax.legend(ncol=2, frameon=False, loc="upper right")
    ax.set_ylim(4, 24)
    bx.set_title("B    对照误码数减在线候选误码数，正值表示候选少错", loc="left")
    bx.axhline(0, color="#778999", lw=.85)
    for name, label, color, style in [
        ("local", "仅本帧", "#006794", "-"), ("frequency", "仅慢变量", "#0c9276", "--"),
        ("tail", "仅前帧符号", "#7555aa", "-"), ("fitted", "拟合指数", "#be8127", "--"),
        ("exp", "手工指数", "#ad4737", "-")]:
        y = (counts[name]-counts["online"]).cumsum()
        bx.plot(t, y, label=label, color=color, lw=2, ls=style)
        bx.text(30.1, y[-1], f"{y[-1]:+,}", va="center", color=color, size=10)
    bx.set(ylim=(-1500, 4000), xlabel="从首个数据帧开始的时间  (s)", ylabel="累计净少错位数")
    bx.legend(ncol=3, frameon=False, loc="upper left", fontsize=10)
    fig.savefig(FOLDER/"transfer.png", dpi=160)
    return fig


if __name__ == "__main__":
    figure()
