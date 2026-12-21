"""展示两类资料上相同先验相对于解析对照的效应方向。"""
from pathlib import Path
import argparse
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.plot_eme_chirp import style, decorate, INK, GRAY, read


def render(path):
    style()
    s = read(ROOT / "docs/results/eme_tracks_dev01/paired.json")
    n = [s["arms"].index(x) for x in ("combine", "q2", "track", "product", "delay")]
    hand = s["arms"].index("hand")
    data = np.vstack([s["real"]["ber_percent"], s["old"]["ber_percent"]])
    gains = (data[:, [hand]]-data[:, n]).T
    labels = ["历史图双先验", "固定平方权重", "复轨迹联合谱", "复轨迹边缘乘积", "仅学时延边缘"]
    fig = plt.figure(figsize=(11.9, 5.35))
    fig.text(.042, .9, "实录与复轨迹回放中，离线先验的收益随观测条件变化", weight="bold",
             fontsize=16, color=INK)
    fig.text(.044, .823, "相对 1 ms 指数时延、2 Hz 高斯频谱对照的 BER 降幅（百分点）    /    正值表示少错",
             fontsize=10.4, color=GRAY)
    for j in range(5):
        ax = fig.add_axes([.19+.157*j+(.024 if j else 0), .19, .135, .50])
        decorate(ax)
        ax.axvline(0, lw=.9, color=GRAY)
        ax.set_title(["BPSK 实录", "回放 0 dB", "5 dB", "10 dB", "15 dB"][j],
                     fontsize=11, color=INK, loc="center", pad=13)
        for i, g in enumerate(gains[:, j]):
            c = "#087967" if g > 0 else "#AC5221"
            ax.barh(i, g, height=.52, color=c, alpha=.88)
            ax.text(g+(.015 if g > 0 else -.015), i, f"{g:+.3f}", ha="left" if g > 0 else "right",
                    va="center", color=c, fontsize=9)
        ax.set(ylim=(4.6, -.6), xlim=(-.875, .50), xticks=[-.5, 0], yticks=np.arange(5))
        ax.set_yticklabels(labels if not j else [])
    fig.text(.043, .046, "六段实录按数据位加权，SNR 未人为分档。回放复用六条旧轨迹各一组波形。两类资料单独评分，仅用于开发。", fontsize=9.1, color=GRAY)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    render(parser.parse_args().path)
