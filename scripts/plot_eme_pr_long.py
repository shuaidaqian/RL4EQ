"""用逐位记录复算七段的千帧下限及自然首尾差。"""
import numpy as np

from plot_eme_long import ROOT,TEAL,ORANGE,GRAY,NAVY,setup,panel,end,frame


def draw():
    src = ROOT/"eme_integrated_long01"
    rows = []
    for path in sorted(src.glob("*.npz")):
        with np.load(path,allow_pickle=False) as f:
            rows.append(np.unpackbits(f["wrong"],axis=-1).sum(-1,dtype=np.int64))
    e = np.stack(rows)
    if e.shape!=(7,4,2,10000):
        raise ValueError("万帧输出缺失")
    g = (e[:,:,1]-e[:,:,0])/7.68
    k = g.reshape(7,4,10,1000).mean(3)
    d = k.mean(1)
    growth = (g[:,:,5000:].mean(2)-g[:,:,2:5].mean(2)).mean(1)
    own = (e[:,:,0,:5].mean(2)-e[:,:,0,5000:].mean(2)).mean(1)/7.68
    setup()
    fig,a,b = panel("连续接收 204.8 秒    相对优势与自身误码分开看",
                    "每个点对应一条实测复轨迹的四档均值。G 为同一时段冻结组减持续组 BER，差值以百分点表示。")
    i = np.arange(1,11)
    for j,y in enumerate(d):
        a.plot(i,y,c="#b0c6cd",lw=1,marker="o",markersize=3,label=None if j else "逐段")
    a.plot(i,d.mean(0),lw=2,marker="o",ms=4,c=TEAL,label="七段平均")
    a.set_xticks(i)
    a.set_ylabel("冻结减持续（百分点）",size=9)
    a.set_ylim(0,d.max()+.17)
    frame(a,"各千帧窗口的 G 均为正","连续的第几个千帧区间")
    b.axhline(0,c=GRAY,lw=1.)
    j = np.arange(1,8)
    b.scatter(j-.08,growth,c=TEAL,s=37,label="G 增长")
    b.scatter(j+.08,own,c=ORANGE,s=35,marker="s",label="持续自身改善")
    b.set_xticks(j)
    b.set_xlim(.5,7.5)
    b.margins(y=.17)
    b.set_ylabel("早晚比较（百分点）",size=9)
    frame(b,"同一轨迹的两种早晚变化","按观测时间排列的七段复轨迹")
    end(fig,src.name,"G 增长取后 5000 帧减第 3–5 帧。自身改善取首五帧减后 5000 帧。均为同日实测复轨迹与合成载荷、噪声。")
    print(int((k>0).sum()),k.min(),d.min(),growth.mean(),own.mean())


if __name__=="__main__":
    draw()
