"""从冻结归档绘制切换响应，另存各档全部分项，绝不重抽随机场。"""
import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eme_external.run import PLAN, read
from eme_moments.experiment import load_rate

RESULT = ROOT / "docs/results/eme_external01"
ARMS = {"local": ("逐帧重置", "#87949F"), "online": ("不传复抽头", "#A74D18"),
        "geometry": ("传复抽头", "#00643E"), "post": ("附加频率不确定性", "#3056C9")}


def curves(plan, rate):
    data, _, sessions = load_rate(plan, RESULT, rate)
    indices = [list(plan["arms"]).index(s) for s in ARMS]
    ber = data["errors"][:, :, indices] / 768.
    k = rate // 10
    rows = []
    for d, info in zip(ber, sessions, strict=True):
        parts = []
        for t in info["path"]["events"]:
            j = t // 1024
            u = np.concatenate((d[..., j-3*k:j], d[..., j+1:j+1+16*k]), axis=-1)
            parts.append(u.reshape(len(plan["snrs"]), len(indices), 19, k).mean((0, 3)))
        if parts:
            rows.append(np.mean(parts, 0))
    return 100 * np.mean(rows, 0)


def render(output):
    plan = read(PLAN)
    results = read(RESULT / "summary.json")
    font = next((s for s in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei")
                 if s in {v.name for v in fontManager.ttflist}), None)
    if font is None:
        raise RuntimeError("需要中文字体")
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False, "font.size": 10})
    ink, gray = "#122F47", "#465E71"
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.6))
    fig.subplots_adjust(left=.072, right=.964, top=.766, bottom=.13, hspace=.48, wspace=.19)
    fig.text(.044, .933, "跨帧复抽头能降低全程误码，也会延长突变后的短暂失配",
             weight="bold", fontsize=17, color=ink)
    fig.text(.045, .884, "Stockert 月面回波统计约束仿真   /   每窗 102.4 ms   /   同场多次突变先平均，再对场与四档信噪比等权",
             color=gray, fontsize=10.5)
    x = np.arange(-3, 16)
    for ax, rate in zip(axes.flat, plan["rates"], strict=True):
        z = curves(plan, rate)
        ax.axvspan(-.5, 2.5, color="#FCEDDD", zorder=0)
        ax.axvline(-.5, lw=.8, color="#AC6936")
        for (name, (label, color)), vals in zip(ARMS.items(), z, strict=True):
            assert np.allclose([vals[3:6].mean(), vals[6:14].mean()],
                               np.array(results[str(rate)]["arms"][name]["changes"]) * 100)
            ax.plot(x, vals, ls="--" if name == "post" else "-", lw=2, label=label, color=color,
                    marker="o" if name == "geometry" else None, markersize=3)
        ax.set_title(f"{rate} 千符号/秒", color=ink, weight="bold", loc="left", pad=9)
        ax.set_ylabel("BER (%)", color=gray)
        ax.set_xlim(-3.2, 15.2)
        ax.set_xticks([-3, 0, 3, 6, 9, 12, 15])
        ax.tick_params(length=0, pad=5, colors=gray)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.grid(axis="y", color="#D8E2E9", linewidth=.7)
        ax.set_axisbelow(True)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(.039, .86), ncol=4, frameon=False, handlelength=3.6, columnspacing=3)
    fig.text(.045, .044, "横轴为相对窗序号。省略切换所在帧，从下一个完整帧开始编号 0。淡橙色为预定的前 307.2 ms。各图纵轴范围不同。",
             color=gray)
    fig.savefig(output / "switch.png", dpi=145)
    plt.close(fig)
    with (output / "diagnostics.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["ksym_s", "arm", "snr_db", "ber", "hz_mae", "first", "last", "early", "late",
                    "wait_windows", "censored", "events"] + [f"eighth_{j+1}" for j in range(8)])
        for key, group in results.items():
            for name, a in group["arms"].items():
                for b in a["snr"]:
                    w.writerow([key, name, b["snr"], b["ber"], b["mae"], b["first"], b["last"],
                                *b["changes"], b["wait"], b["censored"], b["events"], *b["eighths"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    render(args.output)
