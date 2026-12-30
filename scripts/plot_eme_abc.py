"""用逐段错误掩码统计绘制可直接阅读的跨轮比较图。"""
import os
from pathlib import Path
import numpy as np
from scripts.eme_abc_overview import DEST,data,primary


def plot(info,target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    from matplotlib.patches import FancyBboxPatch,Rectangle

    family=os.environ.get("EME_PLOT_FONT")
    if not family:
        candidates=("Microsoft YaHei","Noto Sans CJK SC","Source Han Sans SC","PingFang SC","SimHei")
        names={f.name for f in fm.fontManager.ttflist}
        family=next((f for f in candidates if f in names),None)
    if family is None:
        raise RuntimeError("请通过 EME_PLOT_FONT 指定已安装的中文字体")
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":[family,"DejaVu Sans"],
                         "axes.unicode_minus":False,"axes.spines.left":False,"axes.spines.right":False,
                         "axes.spines.top":False,"axes.spines.bottom":False})
    ink="#122e40"
    muted="#4c6473"
    green="#087963"
    orange="#bc522c"
    blue="#315f9c"
    col="#b0c6d7"
    grid="#dce6eb"
    fig=plt.figure(figsize=(14,9.1),facecolor="#f0f4f6",dpi=155)

    def text(x,y,s,size=11,c=ink,strong=False,**kw):
        return fig.text(x,y,s,fontsize=size,color=c,weight="bold" if strong else "normal",
                        ha=kw.pop("ha","left"),va="center",**kw)

    def card(x,y,w,h):
        fig.add_artist(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.004,rounding_size=0.012",
                                       transform=fig.transFigure,facecolor="white",edgecolor=grid,
                                       linewidth=.8,zorder=-1))

    def clean(ax):
        ax.set_facecolor("none")
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=7,labelsize=10,colors=muted)

    def delta(d,baseline,method):
        x,n=primary(d)
        return (x[:,d["arms"].index(baseline)]-x[:,d["arms"].index(method)]).sum()*1.e6/n.sum()

    cases=info["studies"]
    keys=["short","long","fresh","wsrt","real"]
    labels=["Stockert  五日短回放","Stockert  连续万帧","Stockert  新窗口","WSRT  跨站回放","Stockert  真实 BPSK"]
    text(.037,.959,"地月地通信    /    研究点二                                     离线训练与在线持续均衡",11,green,True)
    text(.037,.908,"逐帧校正减少误码，仿真预训练的增益不稳定",22,ink,True)
    text(.038,.867,"单位为每百万计分位少错的位数。正值为候选改善，负值为候选变差。表内数值来自各自配对波形。",11,muted)
    card(.035,.493,.93,.342)
    text(.055,.802,"01   与原接收机 A 相比，仿射校正 F 已取得大部分收益",14,ink,True)
    for x,c,label in ((.055,col,"F 相对 A 少错"),(.208,green,"C 相对 F 额外少错")):
        fig.add_artist(Rectangle((x,.762),.013,.013,transform=fig.transFigure,color=c))
        text(x+.019,.768,label,10.3,muted)
    text(.76,.769,"F",10,muted,True,ha="right")
    text(.847,.769,"C",10,muted,True,ha="right")
    text(.944,.769,"额外少错",10,green,True,ha="right")
    ax=fig.add_axes([.211,.517,.463,.225])
    clean(ax)
    f=np.array([delta(cases[k],"A","F") for k in keys])
    c=np.array([delta(cases[k],"A","C") for k in keys])
    xx=np.arange(len(keys))
    ax.barh(xx,f,height=.46,color=col)
    ax.barh(xx,c-f,left=f,height=.46,color=green)
    ax.set(xlim=(0,685),ylim=(4.5,-.5),yticks=xx,yticklabels=labels,xticks=[])
    for j in xx:
        y=.517+.225*(.9-j*.2)
        text(.76,y,f"{f[j]:.1f}",11,muted,ha="right")
        text(.847,y,f"{c[j]:.1f}",11,ink,ha="right")
        text(.944,y,f"{c[j]-f[j]:+.1f}",11,green,True,ha="right")
    card(.035,.107,.451,.354)
    card(.502,.107,.463,.354)
    text(.055,.425,"02   原始预训练 C 相对等步数实测直训 CR",12.9,ink,True)
    text(.055,.389,"两者结构一致，第一阶段分别使用仿真或实测样本。",10,muted)
    ax=fig.add_axes([.183,.145,.276,.217])
    clean(ax)
    d=[delta(cases[k],"CR","C") for k in keys]
    ax.axvline(0,color="#a2b4c0",lw=.9,zorder=0)
    ax.barh(xx,d,.41,color=[green if x>0 else orange for x in d])
    ax.set(yticks=xx,yticklabels=["五日短回放","连续万帧","新窗口","WSRT 回放","真实 BPSK"],
           xticks=[],xlim=(-42,69),ylim=(4.5,-.5))
    for j,v in enumerate(d):
        ax.text(v+np.sign(v)*2,j,f"{v:+.1f}",color=green if v>0 else orange,
                va="center",ha="left" if v>=0 else "right",fontsize=10.5,fontweight="bold")
    text(.522,.425,"03   采样网格匹配的 CM 相对 A",12.9,ink,True)
    for x,color,label in ((.522,blue,"Stockert 新窗口"),(.698,green,"WSRT 跨站回放")):
        fig.add_artist(Rectangle((x,.383),.013,.013,transform=fig.transFigure,color=color))
        text(x+.019,.389,label,10,muted)
    ax=fig.add_axes([.578,.173,.359,.19])
    clean(ax)
    for k,color,mark in (("fresh",blue,"o"),("wsrt",green,"s")):
        ds=cases[k]
        z=np.array(ds["rows"],dtype=np.int64).sum(0)
        v=(z[:,0]-z[:,ds["arms"].index("CM")])*1.e6/sum(ds["bits"])
        ax.plot(np.arange(7),v,color=color,lw=2.1,marker=mark,ms=5.4,
                markeredgecolor="white",markeredgewidth=.7)
    ax.set(xticks=np.arange(7),xticklabels=["0","5","6.5","7.5","8.5","10","15"],
           yticks=[-100,0,300,600,900],ylim=(-185,975),xlim=(-.18,6.18))
    ax.grid(axis="y",color=grid,linewidth=.75)
    ax.axhline(0,color="#879eaa",lw=1.)
    text(.76,.126,"信噪比（dB，按测试档排列）",9.2,muted,ha="center")
    text(.038,.067,"图 01 和 02 使用 0、5、10、15 dB 四档或原始实发。F 为仿射系数模型，C 为物理残差网络。",10,muted)
    text(.038,.034,"真实 BPSK 仅同日六段。其余均为实测复轨迹加合成载荷与噪声，时段有重叠，不跨表合并或外推为独立日期。",10,muted)
    fig.savefig(Path(target),dpi=155,facecolor=fig.get_facecolor(),metadata={"Software":"EME ABC"})
    plt.close(fig)


if __name__=="__main__":
    plot(data(),DEST/"summary.png")
