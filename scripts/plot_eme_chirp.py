"""由六次双站探测的归档功率与留出分数绘图，无需原始 IQ。"""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eme_chirp.extract import digest, key, read

FOLDER = ROOT / "docs/results/eme_chirp01"
INK, GRAY, GRID = "#172E47", "#496276", "#DCE6EA"
COLORS = ["#9B4711", "#DD7A21", "#184E8D", "#28788D", "#09775C", "#609965"]


def style():
    font = next((n for n in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei")
                 if n in {v.name for v in fontManager.ttflist}), None)
    if font is None:
        raise RuntimeError("需要可显示中文的字体")
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False, "font.size": 10})


def decorate(ax, axis="x"):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, pad=6, colors=GRAY)
    ax.grid(axis=axis, color=GRID, linewidth=.7)
    ax.set_axisbelow(True)


def render(output):
    style()
    src = read(FOLDER / "summary.json")
    path = FOLDER / "profiles.npz"
    if src["profiles_sha256"] != digest(path):
        raise ValueError("功率归档摘要不符")
    fig = plt.figure(figsize=(12, 9))
    lines = fig.add_gridspec(6, 1, left=.134, right=.695, top=.777, bottom=.409, hspace=.15)
    bars = fig.add_axes([.74, .409, .19, .368])
    cdf = fig.add_axes([.134, .121, .8, .179])
    fig.text(.041, .932, "六段月面探测中恢复的时变抽头与缺口重建", fontsize=18, weight="bold", color=INK)
    fig.text(.043, .879, "Dwingeloo 至 Stockert  /  2025 年  /  每段 24 秒、每秒 100 个抽头向量  /  橙色为 6 月，蓝绿为 9 月",
             color=GRAY, fontsize=10.5)
    fig.text(.134, .815, "总抽头能量相对各段平均值的变化（dB）", color=INK, weight="bold", fontsize=11)
    fig.text(.739, .815, "连续缺口重建得分", color=INK, weight="bold", fontsize=11)
    bars.set_xlim(0., .8)
    bars.set_ylim(-.5, 5.5)
    bars.set_xticks([0., .2, .4, .6, .8])
    bars.set_yticks([])
    decorate(bars)
    with np.load(path, allow_pickle=False) as arrays:
        data = list(src["records"].items())
        profiles = [arrays[key(k)+"_power"] for k, _ in data]
        db = [10*np.log10(x.reshape(-1, 5).mean(1)/x.mean()) for x in profiles]
        lim = max(3, int(np.ceil(max(np.max(abs(d)) for d in db))))
        for i, (stamp, rec) in enumerate(data):
            color = COLORS[i]
            label = stamp[5:].replace("T", "  ")
            ax = fig.add_subplot(lines[i, 0])
            decorate(ax)
            ax.set_xticks(range(0, 25, 4))
            ax.set_yticks([])
            if i < 5:
                ax.set_xticklabels([])
            ax.set_ylim(-lim, lim)
            ax.set_xlim(0., 24.)
            ax.text(-.03, .5, label, ha="right", va="center", transform=ax.transAxes, color=color, fontsize=9.5)
            x = np.arange(len(db[i]))/20.+.025
            ax.axhline(0., color=GRID, lw=1.)
            ax.plot(x, db[i], color=color, lw=1.05)
            ax.fill_between(x, db[i], 0, color=color, alpha=.14)
            score = rec["checks"]["gaps"]["skill"]
            bars.barh(5-i, score, color=color, height=.48)
            bars.text(score+.014, 5-i, f"{score:.3f}", va="center", color=color)
            pdp = arrays[key(stamp)+"_pdp"]
            cdf.plot(np.arange(len(pdp))*.02, np.cumsum(pdp)*100./pdp.sum(), lw=1.9, color=color)
    fig.text(.134, .35, f"横轴为提取起点后的秒数，各行取 50 ms 平均，范围统一为 ±{lim} dB。每行中线为 0 dB。", color=GRAY)
    decorate(cdf, "both")
    cdf.set_title("自首抽头起的累计能量（%）", loc="left", weight="bold", color=INK, pad=9, fontsize=11)
    cdf.set_xlim(0., 11.6)
    cdf.set_xticks([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11.6])
    cdf.set_ylim(0., 102.)
    cdf.set_yticks([0, 25, 50, 75, 90, 100])
    cdf.axhline(90., color=INK, lw=.8, ls="--")
    cdf.set_xlabel("相对时延（ms）", color=GRAY)
    fig.text(.043, .027, "右上得分为 1 减残差能量与评分观测能量之比，每段含 240 处 1 ms 缺口。图中均为探测处理结果。", color=GRAY)
    fig.savefig(output, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    render(parser.parse_args().output)
