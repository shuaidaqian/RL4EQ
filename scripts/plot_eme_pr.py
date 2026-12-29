"""把百径先验校准、同段误码差和原始录音的持续对照画成可复核的图。"""
import json

import numpy as np

from plot_eme_long import ROOT,plt,NAVY,TEAL,ORANGE,GRAY,setup,read,panel,end,frame


def prior():
    folder = "eme_projection01"
    plan = json.loads((ROOT.parent/"protocols/eme_projection01.json").read_text(encoding="utf8"))
    fig,a,b = panel("从百径传播参考到接收先验    离线学到了什么",
                    "左图按原有 0.1 毫秒单元汇总。右图在同一段波形上只替换先验，正值表示校准百径 PR 误码更少。")
    groups = np.minimum((np.arange(581)+1)//5,100)
    for key,color,label,style in (("P0R",GRAY,"百径参考","--"),("UR",ORANGE,"等矩指数",":"),
                                  ("PR",TEAL,"校准百径","-")):
        with np.load(ROOT/"eme_projection_fit01"/(key+".npz"),allow_pickle=False) as f:
            w = np.bincount(groups,weights=f["mass"].sum(1))[:-1]
        a.plot(np.arange(100)*.1,10*np.log10(w/w.sum()),lw=2,ls=style,color=color,label=label)
    a.set_ylabel("单元功率占比（dB）",size=9)
    a.set_xlim(0,9.9)
    frame(a,"前 100 个单元的归一化功率","量化时延（毫秒）")
    rows = read(folder)["rows"]
    errors = np.array([r["errors"] for r in rows.values()])
    if errors.shape!=(76,4,8) or plan["arms"][2:5]!=["P0R","PR","UR"]:
        raise ValueError("轨迹或先验顺序不同")
    diff = (errors[:,:,[2,4]]-errors[:,:,[3]]).mean(1)*100/(192*768)
    b.axhline(0,lw=.9,color=NAVY)
    for pos,(label,sl,c) in enumerate([("前 21 段",slice(21),TEAL),("另 55 段",slice(21,None),ORANGE)]):
        for j,x in enumerate(diff[sl].T):
            offset = 3*j+pos
            q = np.linspace(-.27,.27,len(x))
            b.scatter(offset+q,np.sort(x),s=10,alpha=.78,edgecolors="none",color=c,label=label if j==0 else None)
            b.hlines(x.mean(),offset-.33,offset+.33,color=NAVY,lw=1.8)
            b.text(offset,.94,f"{x.mean():+.3f}",ha="center",size=8.5,color=NAVY,transform=b.get_xaxis_transform())
    b.set_xticks([.5,3.5],["百径参考减 PR","等矩指数减 PR"])
    b.set_ylim(min(-.036,diff.min()-.023),max(.34,diff.max()+.055))
    b.set_xlim(-.7,4.7)
    b.set_ylabel("配对 BER 差（百分点）",size=9)
    frame(b,"76 条复轨迹的逐段差值","点按差值排序，横杠和顶部数字表示组均值",2)
    end(fig,folder,"CAMRAS 双站探测轨迹，载荷与噪声为合成。每段两窗各 96 帧，四档等权。两组相应日期有重叠。")


def original():
    folder = "eme_integrated_real01"
    data = read(folder)["rows"]
    keys = sorted(data)
    weights = np.array([data[k]["frames"] for k in keys])*768
    values = np.array([data[k]["errors"] for k in keys])*100
    y = values/weights[:,None]
    avg = values.sum(0)/weights.sum()
    fig,a,b = panel("同一段原始 BPSK    跨帧信道信息有多大作用",
                    "六次发射均在 2025 年 6 月 21 日。三种方法共用百径校准先验、捕获噪声估计和每帧 224 个已知导频。",
                    widths=(1.58,1),gap=.2)
    colors = [TEAL,ORANGE,GRAY]
    names = ["持续更新","冻结首帧证据","逐帧重估"]
    marks = ["o","s","^"]
    for i,row in enumerate(y):
        a.vlines(i,row.min(),row.max(),color="#acc3d0",lw=1.2)
    for j in (1,2,0):
        a.scatter(np.arange(len(y))+.065*(j-1),y[:,j],s=33,marker=marks[j],c=colors[j],label=names[j],zorder=4)
    a.set_xticks(np.arange(len(y)),[k.replace("_",":") for k in keys],size=8.5)
    a.set_xlim(-.5,len(y)-.5)
    a.set_ylim(0, max(y.max()+1.,11))
    a.set_ylabel("数据位 BER（%）",size=9)
    frame(a,"六次发射逐段比较","观测起始时刻（UTC）")
    b.set_title("合并全部数据位",fontsize=11,loc="left",weight="bold",pad=27)
    b.set_ylim(a.get_ylim())
    b.bar(np.arange(3),avg,color=colors,width=.62)
    for j,total in enumerate(avg):
        b.text(j,total+.23,f"{total:.3f}%",size=10,weight="bold",ha="center",color=colors[j])
    b.set_xticks(np.arange(3),names,size=8.6)
    b.set_xlabel(f"合计 {weights.sum():,} 个数据位",labelpad=9,fontsize=9)
    end(fig,folder,f"CAMRAS、Dwingeloo 与 Astropeiler Stockert 的 50 千符号每秒实录。首段占 {weights[0]/weights.sum():.1%} 的数据位。六段属于同一观测日。")


if __name__=="__main__":
    setup()
    prior()
    original()
