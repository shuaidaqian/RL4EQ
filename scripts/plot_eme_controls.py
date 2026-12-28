"""用公开汇总重绘同刻帧龄、频率重选、历史折扣三个比较。"""
import argparse
import json

import numpy as np

from plot_eme_long import plt,setup,ROOT,read,panel,series,frame,end,TEAL,ORANGE,GRAY


def ages(folder):
    s = read(folder)
    fig,axes = plt.subplots(1,4,figsize=(12.5,5.0))
    fig.subplots_adjust(left=.058,right=.98,wspace=.32,bottom=.24,top=.659)
    fig.text(.035,.91,"同一时刻的接收对比    多保留几帧历史是否有帮助",size=16,weight="bold")
    fig.text(.035,.837,f'共 {len(s["rows"])} 条实测复轨迹。每次都在同一末五帧评分，横轴表示此前和当前共接收多少帧。各图纵轴为 BER（%），量程不同。',size=10,color=GRAY)
    y = np.array([s["matched5"][k] for k in ("5","24","64")])*100
    for i,a in enumerate(axes):
        a.set_title(f"{5*i} dB",fontsize=11,weight="bold",loc="left",pad=10)
        a.grid(axis="y",lw=.7,c="#deebef")
        a.spines[["top","right","left"]].set_visible(False)
        a.tick_params(length=0,pad=6,labelsize=9)
        a.set_xticks([0,1,2],["5 帧","24 帧","64 帧"])
        a.set_xlim(-.13,2.18)
        a.margins(y=.16)
        for j,k in [(2,"每帧重估信道"),(1,"冻结首帧证据"),(0,"持续更新")]:
            series(a,np.arange(3),y[:,i,j],j,k)
        a.set_xlabel(f"长历史 G = {y[-1,i,1]-y[-1,i,0]:+.3f} 个百分点",size=8.5,labelpad=10)
    handles,labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles[::-1],labels[::-1],loc="upper right",bbox_to_anchor=(.98,.832),ncol=3,fontsize=9)
    end(fig,folder,"G 为冻结组减持续组。估计增长时另用末三帧，排除最初必然相同的两个判决。CAMRAS 实测轨迹，合成载荷与噪声。连线只标明帧龄次序。")


def switching():
    folder = "eme_switching01"
    s = read(folder)
    fig,a,b = panel("公共频率突变    允许重选时改变斜率的代价与收益",
                    "五日 21 条实测复轨迹。相同输入配对比较，档位、方向和事件等权平均，接收机无法预知突变时刻。")
    v = np.asarray(list(s["windows"].values())).mean(1)
    diff = 100*(v[:,1:].mean(1)-v[:,0])
    labels = [k.replace("-","–") if k!="1-1" else "1" for k in s["windows"]]
    for j,i,m in [(0,1,"重选"),(1,0,"双系数"),(2,2,"原端点")]:
        series(a,np.arange(len(diff)),diff[:,i],j,m)
    a.set_xticks(np.arange(len(diff)),labels)
    a.axhline(0,color="#809aab",lw=.9,zorder=0)
    frame(a,"A    受扰减同刻无扰 BER（百分点）","首个完整受扰帧起的帧号")
    normal = np.mean(s["natural"],axis=0)
    events = [np.mean(np.asarray(x)[:,1:,:],axis=(0,1)) for x in s["by_amplitude"].values()]
    block = 100*np.array([normal,*events])
    for j,i,m in [(0,1,"重选"),(1,0,"双系数"),(2,2,"原端点")]:
        b.scatter(np.arange(4)+(j-1)*.14,block[:,i],s=42,c=[TEAL,ORANGE,GRAY][j],marker=["o","s","^"][j],label=m)
    b.set_xticks(range(4),["自然全窗","±3 Hz","±7 Hz","±11 Hz"])
    b.set_xlim(-.48,3.48)
    b.margins(y=.12)
    frame(b,"B    自然输入与受扰主窗 BER（%）","受扰主窗仅取前 15 个完整帧")
    end(fig,folder,"CAMRAS 2025 与 2026 年探测。合成载荷和噪声，人工施加相位连续频移。全体 252 个方向与事件组合，统计单位为 21 条轨迹。")


def linear():
    s = read("eme_linear_eval01")
    raw = read("eme_linear_real01")
    d = json.loads((ROOT.parent/"protocols/eme_linear_eval01.json").read_text(encoding="utf8"))
    fig,a,b = panel("相同实测谱和两系数状态下的历史预测",
                    "前者减后者的 BER 差，正值有利于后者。小圆点是分段差，菱形是按计分位数加权的总体差。",
                    left=.223,gap=.12)
    names = ["平稳减后验 · 共享折扣","平稳全权减后验共享折扣","平稳减后验 · 均全权",
             "平稳减后验 · 单独拟合","后验全权减共享折扣","平稳全权减共享折扣"]
    n = np.array([v["frames"]*768 for v in raw.values()])
    e = np.array([v["errors"] for v in raw.values()])
    for j,ax in enumerate((a,b)):
        ax.grid(False)
        ax.grid(axis="x",lw=.7,c="#deebef")
        ax.axvline(0,color="#7792a5",lw=1.1)
        ax.set(ylim=(5.56,-.56))
        ax.set_yticks(np.arange(6),names if j==0 else [""]*6)
        ax.set_title(["A    实测轨迹合成回放（21 段）","B    原始 BPSK 回放（6 段）"][j],
                     fontsize=11,weight="bold",loc="left",pad=16)
        ax.set_xlabel("BER 差（百分点）",fontsize=9,labelpad=9)
        for i,(k,(u,v)) in enumerate(d["comparisons"].items()):
            if j==0:
                vals = np.array(s["tests"][k]["per_track"])
                avg = np.mean(vals)
            else:
                vals = (e[:,u]-e[:,v])/n
                avg = (e[:,u]-e[:,v]).sum()/n.sum()
            ax.scatter(vals*100,i+np.linspace(-.18,.18,len(vals)),s=14,c="#7e9db0",alpha=.76)
            ax.scatter(avg*100,i,marker="D",c=TEAL if avg>=0 else ORANGE,s=53,edgecolor="white",lw=.7,zorder=4)
    end(fig,"eme_linear_eval01","两图横轴各自标度。实测轨迹使用新载荷与噪声，原始录波为同日回溯。全权表示历史折扣等于 1，均沿用同一套导频和末级检测。")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",choices=("eme_age01","eme_age55","eme_integrated01","eme_linear_eval01","eme_switching01"))
    setup()
    name = cli.parse_args().folder
    if name.startswith("eme_age") or name=="eme_integrated01":
        ages(name)
    elif name=="eme_linear_eval01":
        linear()
    else:
        switching()
