"""从一次捕获的连续接收归档，重建按段、按档、按事件窗口的净误码和逐位残留。"""
import csv

import numpy as np

from plot_eme_long import ROOT,read,setup,plt,TEAL,GRAY,ORANGE,NAVY

OUT = ROOT/"eme_gain_stream01"
NAMES = {"joint":"J","anchor":"冻结 J","sp":"SP","power":"常开功率","pilot":"常开导频",
         "guard_power":"按需功率","guard_pilot":"按需导频"}
CASES = {"slope":"频率阶跃","jump":"相位偏移","attenuation":"电压降至 0.60","path":"路径切换"}
WINDOWS = {"early":"0–15","return":"9–15","late":"16–31"}


def column(label,errors,flips,size):
    a,b = errors
    return f"| {label} | {100*a/size:.5f} | {100*b/size:.5f} | {b-a:+,} | {flips:,} |"


def table(lines,title):
    lines.extend(["",f"## {title}","","| 方案 | 原样 BER | 混合 BER | 混合减原样，位 | 判决不同，位 |",
                  "|---|---:|---:|---:|---:|"])


def generate(s):
    lines = ["# 连续混合变化的同波形成对计数","",
             "各 BER 为百分数。原样和混合共用真实复轨迹、合成载荷和噪声。按需两组使用同一组开关。",
             "每段只有一次捕获，窗口之间不清除状态。第 9 帧起两种输入的波形逐样点相同。"]
    for key,d in s["groups"].items():
        if key=="all":
            label = "全程"
        else:
            kind,t = key.split("_")
            label = f"{CASES[kind]} · 相对第 {WINDOWS[t]} 帧"
        table(lines,f"{label}，每种输入 {d['bits']:,} 位")
        for j,k in enumerate(s["arms"]):
            lines.append(column(NAMES[k],np.array(d["errors"])[:,j],d["flips"][j],d["bits"]))
        lines.extend(["",f"原样、混合选用校正输出的帧数分别为 {d['active'][0]:,}、{d['active'][1]:,}，分母各为 {d['bits']//768:,} 帧。"])
    lines.extend(["","## 各档全程 BER","","| 方案 | 0 dB | 5 dB | 10 dB | 15 dB |","|---|---:|---:|---:|---:|"])
    d = s["groups"]["all"]
    for j,k in enumerate(s["arms"]):
        for i,condition in enumerate(["原样","混合"]):
            vals = 400*np.array(d["by_snr"])[i,:,j]/d["bits"]
            lines.append(f"| {NAMES[k]} · {condition} | "+" | ".join(f"{v:.5f}" for v in vals)+" |")
    (OUT/"tables.md").write_text("\n".join(lines)+"\n",encoding="utf8",newline="\n")
    with (OUT/"paired.csv").open("w",encoding="utf8",newline="") as f:
        wr = csv.writer(f,lineterminator="\n")
        wr.writerow(["session","range","arm","bit_count","natural_errors","mixed_errors",
                     "mixed_minus_natural","different_decisions","natural_active_frames","mixed_active_frames"])
        for name,row in s["rows"].items():
            for key,d in row["windows"].items():
                for j,arm in enumerate(s["arms"]):
                    a,b = np.array(d["errors"])[:,j]
                    wr.writerow([name,key,arm,d["bits"],a,b,b-a,d["flips"][j],*d["active"]])


def draw(s):
    base = {k:[] for k in CASES}
    for name,row in s["rows"].items():
        with np.load(OUT/(name+".npz"),allow_pickle=False) as f:
            w = f["wrong"][:,:,[0,2,6]]
        errors = np.unpackbits(w,axis=-1).sum(-1,dtype=np.int32)
        diff = np.unpackbits(w[1]^w[0],axis=-1).sum(-1,dtype=np.int32)
        for r in row["events"]:
            t = r["frame"]
            z = np.stack([errors[1]-errors[0],diff])[...,t:t+32]
            base[r["kind"]].append(z)
    setup()
    fig,axes = plt.subplots(2,4,figsize=(13.5,6.3))
    fig.subplots_adjust(left=.075,right=.98,bottom=.19,top=.73,wspace=.315,hspace=.38)
    fig.text(.041,.918,"多次变化后，判决还会受过去影响多久",size=16,weight="bold")
    fig.text(.041,.853,"七段各连续接收 2,048 帧。每个变化持续 8 帧时长，允许帧中开始。从相对第 9 帧起，混合和原样接收的样本逐点相同。",size=10,color=GRAY)
    for j,(case,name) in enumerate(CASES.items()):
        delta,flips = np.mean(base[case],axis=(0,2))/768*100
        a,b = axes[:,j]
        a.set_title(name,loc="left",pad=10,fontsize=11,weight="bold")
        for ax in (a,b):
            ax.grid(axis="y",lw=.7,color="#deebef")
            ax.spines[["top","right","left"]].set_visible(False)
            ax.tick_params(length=0,pad=6,labelsize=8.5)
            ax.set_axisbelow(True)
        a.axhline(0,color="#8195a3",lw=.9)
        a.axvspan(-.3,8.5,color="#f9efdf",zorder=0)
        a.set_xticks([0,4,8,12,16,24,31])
        a.set_xlim(-.3,31.4)
        b.set_xlim(8.8,31.4)
        b.set_xticks([9,12,16,20,24,28,31])
        for i,(label,c,m) in enumerate([("J",GRAY,"s"),("SP",ORANGE,"^"),("按需导频",TEAL,"o")]):
            a.plot(np.arange(32),delta[i],color=c,lw=1.5,label=label,marker=m,ms=3.4,markevery=3)
            b.plot(np.arange(9,32),flips[i,9:],color=c,lw=1.5,marker=m,ms=3.4,markevery=3)
        b.set_ylim(bottom=0)
        b.set_xlabel("相对帧号",labelpad=7,size=9)
    axes[0,0].set_ylabel("额外 BER（百分点）",size=9)
    axes[1,0].set_ylabel("判决不同的比例（%）",size=9)
    handles,labels = axes[0,-1].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper right",bbox_to_anchor=(.985,.97),ncol=3,fontsize=9)
    fig.text(.041,.04,"上排为同一方法混合变化减原样输入的 BER，下排只统计样本完全相同的恢复时段。各图纵轴量程不同。对月实测复轨迹，合成 BPSK 与噪声。",size=9,color=GRAY)
    fig.savefig(OUT/"paired.png",dpi=155,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    s = read(OUT.name)
    generate(s)
    draw(s)
