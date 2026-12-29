"""用原始未干预波形的同一时段抵消自然难度差。仅做事后描述。"""
from hashlib import sha256

import numpy as np

from plot_eme_long import ROOT,setup,read,panel,end,frame,series

FOLDER = "eme_integrated_change_real01"
RANGES = [(0,1),(1,4),(4,8),(8,16),(16,32)]


def counts():
    records = []
    for k,r in read(FOLDER)["rows"].items():
        path = ROOT/FOLDER/(k+".npz")
        if sha256(path.read_bytes()).hexdigest()!=r["sha256"]:
            raise ValueError("归档文件变化")
        with np.load(path,allow_pickle=False) as f:
            errors = np.unpackbits(f["wrong"],axis=-1).sum(-1,dtype=np.int64)
        # 样点向下取整，帧中变化的当帧也计入。不能从下一整帧开始。
        windows = [errors[...,t:t+32] for t in [e["sample"]//1024 for e in r["events"]]]
        a = np.stack(windows)
        if a.shape[1:]!=(5,3,32) or a[...,0:16].sum((0,3)).tolist()!=r["early"]:
            raise ValueError("变化窗口与原协议不一致")
        records.append(a)
    e = np.concatenate(records)
    if len(e)!=20:
        raise ValueError("应有二十个配对时刻")
    changes = np.stack([e[:,j:j+2].sum(1)-2*e[:,0] for j in (1,3)])
    return np.stack([changes[...,i:j].sum((1,3)) for i,j in RANGES],axis=-1)


def draw():
    x = counts()
    den = np.array([j-i for i,j in RANGES])*40*768
    y = x/den*100
    setup()
    fig,a,b = panel("在原始波形上加入变化，额外误码如何消退",
                    "各曲线减去本方法在同一时段未经干预的 BER。正负两个方向合并，横轴按变化发生后的帧数分窗。")
    for j,(ax,title) in enumerate(((a,"相位连续的频率阶跃（±7 Hz）"),(b,"相位跳变（±π/2）"))):
        ax.axhline(0,color="#516e84",lw=.7)
        ax.set_xticks(range(5),["当帧","1–3","4–7","8–15","16–31"])
        ax.set_xlim(-.15,4.15)
        ax.set_ylim(-.18,y[j].max()*1.11)
        if not j:
            for i,label in [(0,"J"),(1,"S、SP 重合")]:
                series(ax,np.arange(5),y[j,i],i,label)
        else:
            for i,label in enumerate(["J","S","SP"]):
                series(ax,np.arange(5),y[j,i],i,label)
        frame(ax,title,"距变化所在帧的帧数")
        ax.set_ylabel("额外 BER（百分点）",size=9)
    end(fig,FOLDER,"两图纵轴量程不同。六段同日实录共 20 个开关时刻。每种变化的正负方向共用底层噪声，含帧中变化。分窗曲线为回溯描述。")
    print(x.tolist())


if __name__=="__main__":
    draw()
