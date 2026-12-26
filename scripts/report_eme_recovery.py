"""把已封存的恢复结果转换为图表，按原时间窗保留所有预定方向。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"docs/results/eme_recovery01"
LABELS = ("主方法","旧端点","关闭导频端点预测")
SNR = [0,5,10,15]
COLORS = ["#006a73","#bf5127","#596fa0","#8c659f"]


def fmt(n):
    return f"{n*100:+.5f}"


def table(s):
    md = ["# 五日恢复实验的完整统计","",
          "BER 用百分数，差值用百分点。频率估计比较正负阶跃相对同一时刻自然波形的响应。所有方向在看到结果之前登记。","",
          "## 十一项方向","",
          "own 为重启后前 5 帧减第 41 至 50 帧的 BER，history 再减去相同时间连续运行的首尾差。old 为阶跃后首 15 个完整帧的旧端点减主方法。reduction 为主方法相对自然波形的额外 BER 在首 15 帧减末 15 帧。prediction 为关闭预测相对主方法的额外 BER 增量，首 15 帧。","",
          "| 项 | 总体差 | 25/06/21 | 25/09/11 | 25/09/16 | 26/10/11 | 26/10/24 | 胜 / 平 / 负 | Holm | 支持 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"]
    for k,v in s["tests"].items():
        cols = [fmt(v["difference"]),*map(fmt,v["by_date"].values())]
        sign = "是" if v["supported"] else "否"
        w,t = v["wins"],v["ties"]
        md.append(f'| {k} | {" | ".join(cols)} | {w} / {t} / {21-w-t} | {v["holm"]:.4g} | {sign} |')
    md.extend(["","## 未预告阶跃","",
               "首段与末段各 15 帧，分别与同刻自然波形比较。混合帧单独归档，不纳入首段。","",
               "| 档位 | 接收机 | 首段自然 | +7 Hz | −7 Hz | 首段平均额外 | 末段平均额外 |",
               "|---|---|---:|---:|---:|---:|---:|"])
    start = np.array(s["first15"])
    last = np.array(s["shock"]["114-128"]["ber"])
    for i,db in enumerate(SNR):
        for j,arm in enumerate(LABELS):
            z,y = start[i,:,j],last[i,:,j]
            md.append(f"| {db} | {arm} | {100*z[0]:.4f} | {100*z[1]:.4f} | {100*z[2]:.4f} | "
                      f"{fmt(z[1:].mean()-z[0])} | {fmt(y[1:].mean()-y[0])} |")
    md.extend(["","## 连续三帧的频差响应","",
               "每档每方法共 168 次配对事件。分位数为首次达到相应累计比例的完整帧编号，含三帧确认。128 帧内未命中记为右删失。末段比例为最后 15 帧中单帧偏差在 1.5 Hz 以内的比例。","",
               "| 档位 | 接收机 | P50 | P95 | 右删失 | 末段比例 |","|---|---|---:|---:|---:|---:|"])
    for i,db in enumerate(SNR):
        for j,arm in enumerate(LABELS):
            hist = np.array(s["completion"][i][j])
            def quantile(p):
                ids = np.flatnonzero(hist[1:].cumsum()>=hist.sum()*p)
                return int(ids[0]) if len(ids) else "未达"
            md.append(f'| {db} | {arm} | {quantile(.5)} | {quantile(.95)} | {hist[0]} | '
                      f'{100*s["late_fraction"][i][j]:.3f}% |')
    (OUT/"tables.md").write_text("\n".join(md)+"\n",encoding="utf8")


def plot(s):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = next(k for k in ("Microsoft YaHei","SimHei","Noto Sans CJK SC","SimSun")
                                      if k in fonts)
    plt.rcParams["axes.unicode_minus"] = False
    fig,axes = plt.subplots(1,2,figsize=(11.6,4.9))
    fig.subplots_adjust(left=.085,right=.98,bottom=.25,top=.76,wspace=.23)
    fig.text(.04,.914,"丢失历史与频偏跳变的影响",fontsize=17,fontweight="bold",color="#112f49")
    fig.text(.04,.844,"五日 21 条实测复轨迹，误码差以同一时刻的连续自然波形为参照。",fontsize=10,color="#35536b")
    items = [(k,np.diff(v,axis=-1).ravel()) for k,v in s["restart"].items() if k!="1-5"]
    a,b = axes
    def curves(ax,items,names):
        x = np.arange(len(items))
        for i,name in enumerate(names):
            ax.plot(x,[r[i]*100 for _,r in items],lw=1.95,marker="o",ms=5,color=COLORS[i],label=name)
        ax.set_xticks(x,[k.replace("-","–").replace("1–1","1") if k=="1-1" else k.replace("-","–")
                        for k,_ in items],rotation=25,fontsize=9)
        ax.legend(frameon=False,loc="upper right",fontsize=9)
        ax.axhline(0,lw=.75,color="#405366")
        ax.grid(color="#e3eaf0",lw=.7)
        ax.spines[["top","right"]].set_visible(False)
    curves(a,items,[str(db)+" dB" for db in SNR])
    a.set_ylabel("额外 BER（百分点）")
    a.set_xlabel("自然波形重启后的帧号")
    paired = []
    for k,row in s["shock"].items():
        x = np.mean(row["ber"],axis=0)
        paired.append((k,x[1:].mean(0)-x[0]))
    curves(b,paired,LABELS)
    b.set_xlabel("阶跃后的完整帧号")
    fig.text(.04,.035,"时间窗长度不等。右图为正负 7 Hz 的人工阶跃，四个信噪比档位等权。误码差回到零附近不代表绝对误码率为零。",
             fontsize=9,color="#35536b")
    fig.savefig(OUT/"paired.png",dpi=150,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    result = json.loads((OUT/"summary.json").read_text(encoding="utf8"))
    table(result)
    plot(result)
