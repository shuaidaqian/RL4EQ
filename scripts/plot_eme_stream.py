"""绘制长录波滑动误码、净少错数和反向对照。"""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.ticker import StrMethodFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eme_stream.replay import PLAN, digest, read, summarize


def render(output):
    plan = read(PLAN)
    folder = ROOT / "docs/results" / plan["experiment"]
    key = plan["sessions"][0]
    info = read(folder / "summary.json")[key]
    path = folder / f"{key}.npz"
    if info["sha256"] != digest(path):
        raise ValueError("回放归档有改动")
    with np.load(path, allow_pickle=False) as f:
        data = f["data"]
    if summarize(plan, data) != info["arms"]:
        raise ValueError("统计不符")
    err = {name: d["errors"].astype(float) for name, d in zip(plan["arms"], data, strict=True)}
    font = next((n for n in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei")
                 if n in {v.name for v in fontManager.ttflist}), None)
    if font is None:
        raise RuntimeError("需要中文字体")
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False, "font.size": 10})
    ink, gray = "#122F47", "#465E71"
    palette = dict(geometry=("#00786E", "几何缩放与端点传递"), online=("#AC541A", "去掉端点传递"),
                   local=("#677E95", "逐帧重置"), raw=("#2660A9", "去掉几何缩放"),
                   product=("#873367", "改用边缘乘积"), post=("#AA7619", "附加频率不确定性"))
    fig = plt.figure(figsize=(12, 8.2))
    grid = fig.add_gridspec(2, 2, left=.087, right=.968, top=.784, bottom=.15, hspace=.62,
                            wspace=.22, height_ratios=[1.15, 1.])
    main = fig.add_subplot(grid[0, :])
    history, prior = (fig.add_subplot(grid[1, j]) for j in range(2))
    fig.text(.045, .928, "同一段 30 秒月面回波上，历史收益主要来自复抽头传递",
             fontsize=18, weight="bold", color=ink)
    fig.text(.046, .875, "Dwingeloo 至 Stockert   /   2025-06-21   /   50 千符号每秒   /   1,459 帧   /   1,120,512 个遮蔽评分位",
             color=gray, fontsize=11)
    end = np.arange(1, len(err["geometry"]) + 1) * .02048
    for ax in (main, history, prior):
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlim(0, 30)
        ax.tick_params(length=0, pad=7, colors=gray)
        ax.grid(axis="y", color="#D8E2E9", linewidth=.7)
        ax.set_axisbelow(True)
    for name in ["local", "online", "geometry"]:
        color, label = palette[name]
        main.plot(end[49:], np.convolve(err[name], np.ones(50)/384., "valid"),
                  color=color, label=label, lw=1.65)
    main.set_title("连续 50 帧的滑动 BER (%)", loc="left", color=ink, weight="bold", pad=10)
    main.legend(ncol=3, frameon=False, loc="lower right", bbox_to_anchor=(1., 1.01))
    for ax, names, title in [(history, ["local", "online"], "累计少错位数，历史对照"),
                             (prior, ["raw", "product", "post"], "累计少错位数，统计先验对照")]:
        ax.axhline(0, lw=.7, color=ink)
        for name in names:
            color, label = palette[name]
            delta = np.cumsum(err[name]-err["geometry"])
            ax.plot(end, delta, lw=1.9, color=color, label=f"{label}  {delta[-1]:+,.0f}")
        ax.set_title(title, loc="left", color=ink, weight="bold", pad=12)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.legend(frameon=False, ncol=1, fontsize=9, loc="upper left", facecolor="white", framealpha=.93)
        ax.set_xlabel("评分时间（秒）", color=gray)
    fig.text(.046, .042, "下排为对照错误减去主候选错误，正值代表主候选更好。各图的纵轴范围不同。已评分录波上的回顾性比较。",
             color=gray)
    fig.savefig(output, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    render(parser.parse_args().output)
