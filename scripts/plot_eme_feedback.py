"""显示同一随机场上随速率和噪声改变的误码增量。"""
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
from scripts.audit_eme_feedback import PLAN, read, check


def render(output):
    plan = read(PLAN)
    font = next((n for n in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei")
                 if n in {v.name for v in fontManager.ttflist}), None)
    if font is None:
        raise RuntimeError("需要中文字体")
    plt.rcParams.update({"font.family":font,"axes.unicode_minus":False,"font.size":11})
    ink, gray = "#142D40","#486073"
    palette = {10:"#087F79",50:"#AB4E17"}
    errors = {rate:check(rate,plan)[0]["errors"].mean(-1)*(100./768.) for rate in palette}
    names = list(plan["arms"])
    fig, axes = plt.subplots(1,2,figsize=(13,6.7))
    fig.subplots_adjust(left=.09,right=.89,bottom=.19,top=.75,wspace=.54)
    fig.text(.042,.912,"历史信息对误码的影响随符号率和噪声变化",fontsize=20,weight="bold",color=ink)
    fig.text(.043,.852,"每个浅色点代表一个随机场，实心菱形和右侧数字为 32 场平均。横轴向右表示标题中的前者少错。",color=gray)
    for j,(ax,left,right,title) in enumerate(zip(axes,["half","predict4"],["product","half"],
                                                  ["联合先验相对边缘乘积","导频调权 K4 相对固定半强度"],strict=True)):
        ax.set_title(title,loc="left",color=ink,pad=15,weight="bold")
        ax.set_ylim(-.52,4.52)
        ax.set_yticks(range(5),["四档均值","15 dB","10 dB","5 dB","0 dB"])
        ax.tick_params(axis="both",length=0,pad=7,colors=gray)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.axhspan(-.49,.49,color="#EFF4F6",zorder=0)
        ax.grid(axis="x",color="#DEE6EC",linewidth=.7,zorder=1)
        ax.axvline(0,color=ink,lw=1.25,zorder=2)
        for rate,offset in [(10,.146),(50,-.146)]:
            gains = errors[rate][:,:,names.index(right)]-errors[rate][:,:,names.index(left)]
            vals = np.column_stack((gains.mean(1),gains[:,::-1]))
            for i,x in enumerate(vals.T):
                y = i+offset
                color = palette[rate]
                ax.scatter(x,np.full(x.shape,y),s=15,color=color,alpha=.28,edgecolors="none",zorder=3)
                ax.scatter(x.mean(),y,marker="D",s=47,color=color,edgecolors="white",lw=.65,zorder=4)
                ax.text(1.035,y,f"{x.mean():+.3f}",color=color,va="center",
                        transform=ax.get_yaxis_transform(),size=10)
        ax.set_xlabel("误码率降低量（百分点）",color=ink,labelpad=9)
    for i,(rate,col) in enumerate(palette.items()):
        fig.text(.043+i*.194,.059,f"◆  {rate} 千符号/秒",color=col,weight="bold")
    fig.text(.465,.059,"双站实测统计约束仿真  /  开发回放  /  每场 13.1072 秒",color=gray,fontsize=10)
    fig.savefig(output,dpi=160,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    render(parser.parse_args().output)
