"""只使用末块逐帧归档画出被选中时段的误码与两类判别。"""
import csv
import numpy as np

from plot_eme_long import ROOT,TEAL,ORANGE,GRAY,NAVY,plt,setup,end


def draw():
    folder = "eme_event_replay01"
    with (ROOT/folder/"last_frames.csv").open(encoding="utf8") as f:
        rows = [r for r in csv.DictReader(f) if r["record"]=="20261011T094957"
                and r["snr_db"]=="15" and int(r["frame"])>=949]
    def series(k):
        return np.array([float(r[k]) for r in rows])
    x = series("frame")
    if not np.array_equal(x,np.arange(949,961)):
        raise ValueError("末块不完整")
    fig,(a,b) = plt.subplots(2,1,figsize=(10,5.55),height_ratios=[3.4,1.25],sharex=True)
    fig.subplots_adjust(left=.101,right=.964,bottom=.209,top=.735,hspace=.178)
    fig.text(.048,.91,"同一段复轨迹上，两次集中误码的响应不同",size=16,weight="bold")
    fig.text(.048,.842,"2026 年 10 月 11 日 09:49:57 UTC   /   15 dB   /   逐帧 768 个数据位   /   事后选取最后 12 帧",size=10,color=GRAY)
    for ax in (a,b):
        ax.set_axisbelow(True)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(length=0,pad=7,labelsize=9)
        for t in [953,959]:
            ax.axvspan(t-.37,t+.37,facecolor="#f7eadb",zorder=0)
    a.grid(axis="y",color="#deebef")
    a.set_ylim(-5,245)
    a.set_ylabel("误码数（位）",fontsize=9)
    for k,label,c,marker in [("J","主方法 J",GRAY,"s"),("S","变频 S",NAVY,"d"),
                             ("SF","按频率重选清除 SF",ORANGE,"^"),("SP","按导频证据清除 SP",TEAL,"o")]:
        a.plot(x,series(k),marker=marker,ms=4.7,color=c,lw=1.7,label=label)
    a.legend(loc="lower left",bbox_to_anchor=(0,1.009),ncol=4,fontsize=9,borderaxespad=0)
    a.tick_params(labelbottom=False)
    b.set_yticks([0,1],["SP 清除","SF 清除"])
    b.set_ylim(-.58,1.58)
    b.set_xlim(948.6,960.4)
    b.set_xticks(x)
    for i,k,c in [(0,"SP",TEAL),(1,"SF",ORANGE)]:
        use = series(k+"_renew").astype(bool)
        b.scatter(x[~use],np.full((~use).sum(),i),facecolors="white",edgecolors="#adbfc9",s=25)
        b.scatter(x[use],np.full(use.sum(),i),color=c,s=45)
    b.set_xlabel("捕获后的评分帧号",labelpad=8,fontsize=9)
    end(fig,folder,"实心点表示该帧清除历史回归项。各策略保留自身的跨帧状态。实测复轨迹叠加合成 BPSK 与噪声。")


if __name__=="__main__":
    setup()
    draw()
