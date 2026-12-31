"""只从归档统计绘制同一批数据的校正增量，纵轴始终为每百万计分位净少错。"""
import os
import numpy as np

from eme_abc.common import ROOT, read

OUT = ROOT/"docs/results/eme_abc07"


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    from matplotlib.patches import FancyBboxPatch, Rectangle

    families = {f.name for f in fm.fontManager.ttflist}
    font = os.getenv("EME_PLOT_FONT") or next((k for k in (
        "Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC", "SimHei")
        if k in families), None)
    if not font:
        raise RuntimeError("请设置 EME_PLOT_FONT")
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [font, "DejaVu Sans"],
                         "axes.unicode_minus": False})
    data = read(OUT/"long.stats.json")
    real = read(OUT/"real.stats.json")["all"]["all"]
    main = data["all"]
    color = {"joint": "#006f60", "anchor": "#bc512c"}
    ink, note, grid = "#132f42", "#536878", "#dae4e7"
    fig = plt.figure(figsize=(14, 8.2), dpi=145, facecolor="#eff4f5")

    def text(x, y, message, size=11, c=ink, bold=False, ha="left"):
        fig.text(x, y, message, fontsize=size, color=c, ha=ha, va="center",
                 weight="bold" if bold else "normal")

    def box(x, y, w, h):
        fig.add_artist(FancyBboxPatch((x, y), w, h, transform=fig.transFigure, zorder=-1,
                                       boxstyle="round,pad=.004,rounding_size=.012",
                                       facecolor="white", edgecolor=grid, linewidth=.8))

    def yplot(pos, lo, hi, ticks):
        ax = fig.add_axes(pos)
        ax.set(ylim=(lo, hi), yticks=ticks)
        ax.grid(axis="y", color=grid, linewidth=.8)
        ax.set_axisbelow(True)
        ax.axhline(0, color="#889ba5", lw=1.25)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, pad=8, labelsize=10.5, colors=note)
        return ax

    def net(record, mode):
        return record["changes"][mode+"_A_C"]["per_million"]

    text(.04, .939, "C 能比 A 少错多少，取决于哪些观测写入下一帧", 21, bold=True)
    text(.04, .885, "50 千符号/秒  ·  每百万位的净少错位数  ·  正值表示 C 更好，负值表示 A 更好", 12, note)
    for i, (mode, label) in enumerate((("joint", "持续更新"), ("anchor", "首帧后只传播预测"))):
        x = .645+.121*i
        fig.add_artist(Rectangle((x, .877), .011, .016, color=color[mode], transform=fig.transFigure))
        text(x+.018, .885, label, 11, color[mode], True)
    box(.034, .36, .49, .456)
    box(.541, .36, .425, .456)
    text(.052, .777, "连续回放的十个千帧窗口", 14, bold=True)
    text(.052, .735, "每个窗口合并七条轨迹、四个信噪比", 10.5, note)
    text(.56, .777, "同一万帧回放按信噪比分开", 14, bold=True)
    text(.56, .735, "持续更新在高信噪比下仍有校正损失", 10.5, note)
    left = yplot([.09, .431, .403, .266], -370, 370, [-300, -150, 0, 150, 300])
    t = np.arange(1, 11)
    left.set(xticks=t, xlim=(.55, 10.45))
    right = yplot([.603, .431, .338, .266], -760, 870, [-600, -300, 0, 300, 600])
    levels = ("0", "5", "10", "15")
    right.set_xticks(np.arange(4), [k+" dB" for k in levels])
    for i, mode in enumerate(("joint", "anchor")):
        c = color[mode]
        y = [net(main[f"block{k:02d}"], mode) for k in t]
        left.plot(t, y, color=c, linewidth=2, marker="o" if i == 0 else "s", ms=5)
        left.fill_between(t, 0, y, color=c, alpha=.07)
        xx = np.arange(4)+(i-.5)*.36
        vals = [net(data[k]["all"], mode) for k in levels]
        right.bar(xx, vals, width=.32, color=c)
        for k, v in zip(xx, vals):
            right.text(k, v+(62 if v >= 0 else -70), f"{v:+.0f}", ha="center", va="center",
                       color=c, fontsize=10, weight="bold")
    text(.294, .378, "千帧窗口序号", 9.5, note, ha="center")
    for i, (label, entry) in enumerate((("万帧回放合计", main["all"]),
                                        ("六次实发合计", real),
                                        ("实发去掉最长段", read(OUT/"real.stats.json")["all"]["short"]))):
        x = .034+.316*i
        box(x, .112, .3, .195)
        text(x+.016, .271, label, 12.5, bold=True)
        text(x+.016, .228, f"{entry['bits']:,} 个计分位", 10, note)
        for j, mode in enumerate(("joint", "anchor")):
            xx = x+.016+j*.142
            v = net(entry, mode)
            text(xx, .168, f"{v:+.1f}", 18, color[mode], True)
            text(xx+.093, .167, "持续" if not j else "预测", 10, note)
    text(.035, .056, "每条路径均使用当前帧波形和导频。回放在实测复轨迹上合成 BPSK，实发另用同日六段原始录波。", 10.5, note)
    fig.savefig(OUT/"history.png", facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    plot()
