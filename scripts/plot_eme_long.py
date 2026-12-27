"""使用归档汇总重绘连续万帧配对实验，保留刻度与分组边界。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"docs/results"
NAVY,TEAL,ORANGE,GRAY = "#15344d","#00786e","#bd511b","#506b83"
COLORS = [TEAL,ORANGE,GRAY,"#7152a2"]


def read(folder):
    return json.loads((ROOT/folder/"summary.json").read_text(encoding="utf8"))


def setup():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    name = next(f for f in ("Microsoft YaHei","Noto Sans CJK SC","SimHei","SimSun") if f in fonts)
    plt.rcParams.update({"font.family":name,"axes.unicode_minus":False,"font.size":10,
                         "text.color":NAVY,"axes.labelcolor":NAVY,"axes.edgecolor":"#b9cfda",
                         "xtick.color":NAVY,"ytick.color":NAVY,"legend.frameon":False})


def panel(title,subtitle,widths=(1.,1.),left=.075,gap=.28):
    fig,axes = plt.subplots(1,2,figsize=(11.6,5.35),gridspec_kw={"width_ratios":widths})
    fig.subplots_adjust(left=left,right=.975,wspace=gap,bottom=.224,top=.70)
    fig.text(.041,.917,title,fontsize=16,weight="bold")
    fig.text(.041,.847,subtitle,fontsize=10,color=GRAY)
    for ax in axes:
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(length=0,pad=6,labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y",lw=.7,c="#deebef")
    return fig,*axes


def end(fig,folder,text):
    fig.text(.041,.043,text,fontsize=9,color=GRAY)
    fig.savefig(ROOT/folder/"paired.png",facecolor="white",dpi=175)
    plt.close(fig)


def series(ax,x,y,k,label):
    ax.plot(x,y,marker=["o","s","^","D"][k],color=COLORS[k],
            ms=4,lw=1.9 if k==0 else 1.5,label=label,clip_on=False)


def frame(ax,title,xlabel,cols=3):
    ax.set_title(title,loc="left",fontsize=11,weight="bold",pad=27)
    ax.set_xlabel(xlabel,labelpad=9,fontsize=9)
    ax.legend(loc="lower left",bbox_to_anchor=(-.015,1.005),ncol=cols,fontsize=8.5,
              columnspacing=1.2,handlelength=1.7,handletextpad=.5,borderaxespad=0)


def long():
    folder = "eme_long01"
    s = read(folder)
    fig,a,b = panel("连续接收 10,000 帧    历史收益能维持多久",
                    "同一观测日的 7 条实测复轨迹，每条连续运行 204.8 秒。左图按轨迹和信噪比等权，右图在同一时刻只改变历史。")
    v = 100*np.mean(s["thousand"],axis=0)
    a.axvspan(5.5,10.5,facecolor="#e6f4f1",zorder=0)
    for j,i,label in [(0,0,"双系数"),(1,1,"原端点"),(2,2,"逐帧重置")]:
        series(a,np.arange(1,11),v[i],j,label)
    a.set(xticks=np.arange(1,11),xlim=(.5,10.5))
    frame(a,"A    每千帧平均 BER（%）","连续接收时间（千帧） · 浅色为预先指定的主窗")
    rest = np.asarray(list(s["restart"].values()))
    diff = 100*(rest[:,:,1]-rest[:,:,0])
    labels = [k.replace("-","–") if k!="1-1" else "1" for k in s["restart"]]
    for i,db in enumerate([0,5,10,15]):
        series(b,np.arange(len(rest)),diff[:,i],i,f"{db} dB")
    b.set_xticks(np.arange(len(rest)),labels,rotation=18 if len(rest)>7 else 0)
    b.axhline(0,color="#809aab",lw=.9,zorder=0)
    frame(b,"B    周期重启减同刻连续接收（百分点）","重启后的帧号 · 每 100 帧清空一次接收状态",4)
    end(fig,folder,"CAMRAS 2026 年 10 月 24 日探测。载荷与噪声为合成配对输入。右图每段排除最初启动，合并 99 次重启，窗口之间不独立。")


if __name__=="__main__":
    setup()
    long()
