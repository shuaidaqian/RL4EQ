"""按原始实录、实测复轨迹回放和配对重启干预分别展示，避免合并不同证据。"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.plot_eme_chirp import style, decorate, read, INK, GRAY

RESULTS = ROOT / "docs/results"
GREEN, AMBER, BLUE = "#087967", "#B25121", "#265392"


def paired():
    s = read(RESULTS / "eme_validation01/summary.json")
    a = s["arms"]
    r = read(RESULTS / "eme_calibrated_real01/summary.json")
    fig, (l, m) = plt.subplots(1, 2, figsize=(12, 5.9), gridspec_kw={"width_ratios": [1, 1.45]})
    fig.subplots_adjust(left=.071, right=.957, top=.714, bottom=.195, wspace=.31)
    fig.text(.046, .906, "跨帧历史能稳定减少误码，先验形状的优势随记录变化", color=INK,
             fontsize=17, weight="bold")
    fig.text(.047, .832, "50 千符号/秒    /    相同回归校准与末级检测    /    仅比较同一数据集中的配对结果",
             color=GRAY, fontsize=10.5)
    labels = [("持续均衡", GREEN), ("手设先验", BLUE), ("逐帧重置", AMBER)]
    for i, (name, color) in enumerate(labels):
        z = [row["errors"][[0, 1, 3][i]]/row["frames"]/7.68 for row in r.values()]
        l.plot(np.arange(6), z, "o" if i != 1 else "^", color=color, ms=6.4, label=name)
    for j, row in enumerate(r.values()):
        l.vlines(j, row["errors"][0]/row["frames"]/7.68, row["errors"][3]/row["frames"]/7.68,
                 color="#ACBBC8", lw=1.2, zorder=0)
    l.set(xticks=np.arange(6), xticklabels=["短 1", "短 2", "短 3", "短 4", "短 5", "长"], ylim=(4, 10.7))
    l.set_ylabel("误码率（%）", color=GRAY)
    l.set_title("A   六段原始 BPSK 录波", loc="left", color=INK, pad=13, weight="bold")
    l.legend(ncol=3, loc="upper left", bbox_to_anchor=(-.09, -.125), frameon=False,
             fontsize=8.7, columnspacing=1, handletextpad=.3)
    decorate(l, "y")
    m.set_title("B   十二段探测复轨迹上的合成载荷回放", loc="left", color=INK, pad=13, weight="bold")
    delta = np.stack([np.array(a[k]["records"])-a["calibrated"]["records"]
                      for k in ("local", "original", "analytic")])
    x = np.arange(12)
    for i, name in enumerate(("逐帧重置", "去掉两项改进", "手设先验")):
        m.scatter(x, delta[i], marker=("o", "s", "^")[i], s=34, color=(AMBER, GREEN, BLUE)[i], label=name)
    for v in (3.5, 7.5):
        m.axvline(v, color="#CFD8DE", lw=1)
    m.axhline(0, color=GRAY, lw=.8)
    m.set(xticks=[1.5, 5.5, 9.5], xticklabels=["6 月 21 日", "9 月 11 日", "9 月 16 日"], xlim=(-.6, 11.6))
    m.set_ylabel("对照减主方案（BER 百分点）", color=GRAY)
    m.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.13), fontsize=9.2, frameon=False)
    decorate(m, "y")
    fig.text(.047, .028, "左图为同一观测日的回溯评分。右图各点在同一探测记录内对两组载荷和四档信噪比等权平均，正值表示主方案少错。", color=GRAY, fontsize=9.1)
    fig.savefig(RESULTS / "eme_validation01/paired.png", dpi=175, facecolor="white")
    plt.close(fig)


def restart():
    folder = RESULTS / "eme_restart01"
    s = read(folder / "summary.json")
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 7.5))
    fig.subplots_adjust(left=.087, right=.969, top=.781, bottom=.139, wspace=.21, hspace=.53)
    fig.text(.046, .916, "同一时刻保留历史与重新起步的判决差距", color=INK, fontsize=17, weight="bold")
    fig.text(.046, .86, "每点汇总同一帧龄的五帧    /    四十八组新载荷与噪声    /    每组十八个连续窗口", color=GRAY, fontsize=10)
    for j, (db, c) in enumerate(s["curves"].items()):
        ax = axes.flat[j]
        for k, label, col in [("restart", "重新起步", AMBER), ("continuous", "保持连续", GREEN)]:
            ax.plot((np.arange(10)+.5)*.1024, np.array(c[k]).reshape(10, 5).mean(1),
                    label=label, color=col, lw=1.9, marker="o", ms=4.5)
        decorate(ax, "y")
        ax.set_title(db+" dB", loc="left", color=INK, weight="bold", pad=10)
        ax.set_title(f"初段差 {c['early_gap']:.3f} 个百分点", loc="right", color=GRAY, fontsize=9)
        if j % 2 == 0:
            ax.set_ylabel("误码率（%）", color=GRAY)
        if j > 1:
            ax.set_xlabel("距重启时刻（秒）", color=GRAY)
        if j == 0:
            ax.legend(frameon=False)
    fig.text(.046, .035, "固定此前已评分的十二段复轨迹。每个比较共享当前帧、导频和估噪。该机制实验不能替代单次长流首尾的预登记检验。", color=GRAY, fontsize=9.2)
    fig.savefig(folder / "matched.png", dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    style()
    paired()
    if (RESULTS / "eme_restart01/summary.json").exists():
        restart()
