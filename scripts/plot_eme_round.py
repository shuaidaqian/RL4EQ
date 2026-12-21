"""仅用归档汇总绘制高速候选的起步表现、历史收益和先验反例。"""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.plot_eme_chirp import style, decorate, INK, GRAY, read
from eme_moments.experiment import load_rate


def startup(root, path):
    s = read(root / "eme_high01/summary.json")
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.9))
    fig.subplots_adjust(left=.084, right=.925, top=.762, bottom=.14, hspace=.57, wspace=.29)
    fig.text(.046, .922, "50 千符号/秒下，起步误码率与跨帧历史收益", fontsize=17,
             color=INK, weight="bold")
    fig.text(.047, .865, "64 个随机场   /   每点为 102.4 ms 窗的平均 BER   /   每幅图最右的小横线为末 1.6384 秒均值",
             color=GRAY, fontsize=10.5)
    teal, warm = "#08776A", "#AC5423"
    p = read(root.parent / "protocols/eme_high01.json")
    err = load_rate(p, root / "eme_high01", 50)[0]["errors"]/7.68
    for i, (db, ax) in enumerate(zip(s["time"], axes.flat, strict=True)):
        v = s["time"][db]
        for name, label, c in [("local", "逐帧重置", warm), ("combine", "持续均衡", teal)]:
            e = err[:, i, list(p["arms"]).index(name)]
            early = e[:, :80].reshape(-1, 16, 5).mean((0, 2))
            late = e[:, -80:].mean()
            x = (np.arange(16)+.5)*.1024
            ax.plot(x, early, marker="o", lw=1.8, ms=4, label=label, color=c)
            ax.plot([1.77, 1.95], [late]*2, color=c, lw=2.5)
            ax.text(2., late, f"{late:.2f}", va="center", fontsize=9, color=c)
            if name == "combine":
                assert np.allclose(early, np.array(v["startup"])*100)
                assert np.isclose(late, v["last"]*100)
        decorate(ax, "y")
        ax.set_title(f"{db} dB", loc="left", weight="bold", color=INK, pad=8)
        ax.set_xlim(0., 2.24)
        ax.set_ylabel("BER (%)", color=GRAY)
        ax.set_xticks([0, .4, .8, 1.2, 1.6, 1.86], ["0", "0.4", "0.8", "1.2", "1.6", "末段"])
        ax.axvline(1.69, linestyle=":", color=GRAY, lw=1.)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncol=2,
               bbox_to_anchor=(.927, .841), frameon=False)
    fig.text(.047, .047, "横轴为评分起点后的秒数。图中未展示中间时段。四张图纵轴范围不同。波形来自实测统计约束仿真。",
             color=GRAY)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def recorded(root, path):
    s = read(root / "eme_direct01/summary.json")
    fig, axes = plt.subplots(1, 2, figsize=(12.1, 6.1))
    fig.subplots_adjust(left=.155, right=.960, bottom=.221, top=.706, wspace=.355)
    fig.text(.044, .901, "六段实测复轨迹上，历史有效，联合先验仍有差距",
             fontsize=17, weight="bold", color=INK)
    fig.text(.045, .825, "同一时段、同一虚拟载荷比较。横轴为对照 BER 减主候选 BER，单位为百分点。向右表示主候选少错。",
             fontsize=10.5, color=GRAY)
    values = list(s["records"].values())
    for j, (ax, title, comparisons) in enumerate(zip(
            axes, ["历史信息的贡献", "不同离线先验的差异"],
            [[("local", "逐帧重置"), ("online", "去掉两处端点")],
             [("hand", "手设指数高斯"), ("product", "边缘乘积")]], strict=True)):
        ax.set_title(title, loc="left", color=INK, pad=14, weight="bold")
        decorate(ax)
        ax.axvline(0, color=INK, lw=1.)
        for i, (key, label) in enumerate(comparisons):
            y = np.arange(6)[::-1] + (.14 if i == 0 else -.14)
            x = [(v[key]["natural"]["ber"]-v["combine"]["natural"]["ber"])*100 for v in values]
            c = ["#08776A", "#2761A1", "#B44D17", "#8B4587"][j*2+i]
            ax.hlines(y, 0, x, lw=2.4, color=c, alpha=.55)
            ax.scatter(x, y, s=38, color=c, label=label, zorder=3)
        ax.set_yticks(np.arange(6)[::-1], [k[5:].replace("T", "  ") for k in s["records"]] if j == 0 else [])
        ax.set_ylim(-.48, 5.48)
        ax.axhline(3.5, color="#ACBBC5", ls="--", lw=.7)
        ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.085), fontsize=9)
    fig.text(.046, .043, "50 千符号/秒，两个观测日。六段各 20.48 秒，两次载荷、四档信噪比等权。左右图尺度不同。", color=GRAY)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    out = parser.parse_args().output
    out.mkdir(exist_ok=True, parents=True)
    style()
    startup(ROOT / "docs/results", out / "startup.png")
    recorded(ROOT / "docs/results", out / "paired.png")
