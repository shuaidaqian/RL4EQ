"""双路相干合并、载频比时间伸缩校准与已知前缀复核。"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, lstsq
from numpy.lib.stride_tricks import sliding_window_view

from .acquire import FS, FRAME, HEADER, LENGTH, SPS, capture, recording, samples, source
from .archive import ROOT, MANIFEST, filehash, load

FC = 1299500000
FIT = 3072
QUIET = 8192


def align(raw, start, hz, first, count, *, stretch=True):
    """按接收样本坐标做三阶 Lagrange 插值。补偿传播频移造成的符号时钟伸缩。"""
    a = first*SPS
    t = np.arange(a,a+count*SPS)* (1/(1+hz/FC) if stretch else 1.)
    t0 = np.floor(t).astype(int)
    frac = t-t0
    base = t0[0]
    y = samples(raw,start+base-1,start+t0[-1]+3)
    i = 1 + t0-base
    f = frac
    z = (y[i-1]*(-f*(f-1)*(f-2)/6) + y[i]*((f+1)*(f-1)*(f-2)/2)
         -y[i+1]*((f+1)*f*(f-2)/2)+y[i+2]*((f+1)*f*(f-1)/6))
    z *= np.exp((-2j*np.pi*hz/FS)*t)
    return z.reshape(count,SPS).mean(1)


def combine_weights(quiet, active):
    if quiet.ndim!=2 or active.ndim!=2 or quiet.shape[1]!=2 or active.shape[1]!=2:
        raise ValueError("需两路静默和活动样本")
    cn = quiet.conj().T @ quiet / len(quiet)
    cy = active.conj().T @ active / len(active)
    values,vectors = eigh(cy,cn)
    if values[-1]<=1. or not np.isfinite(values).all():
        raise ValueError("捕获段功率不足")
    w = vectors[:,-1]
    w *= np.exp(-1j*np.angle(w[0]))
    return w,values


def power(y):
    return float(np.mean(abs(y)**2))


def calibration(quiet, active):
    """只读静默区与已知捕获区。保持单位平均信号功率。"""
    noise = power(quiet)
    signal = power(active)-noise
    if not 0 < signal < np.inf or not 0 < noise < np.inf:
        raise ValueError("信号或噪声功率异常")
    return np.sqrt(signal),noise/signal


def heldout(head, y):
    mat = sliding_window_view(head,LENGTH)[:,::-1]
    k = FIT-LENGTH+1
    taps,_,rank,_ = lstsq(mat[:k],y[LENGTH-1:FIT])
    if rank!=LENGTH:
        raise ValueError("已知段卷积矩阵列秩不足")
    residual = y[FIT:]-mat[k:]@taps
    return dict(prediction_error_ratio=power(residual)/power(y[FIT:]),
                early_energy=float(np.sum(abs(taps[:56])**2)),
                late_energy=float(np.sum(abs(taps[56:])**2)))


class Front:
    def __init__(self, session, *, stretch=True):
        self.session = session
        self.tx = recording(session["ref"])
        self.rx = [recording(p) for p in session["rx"]]
        self.frames = (len(self.tx)//SPS-HEADER)//FRAME
        self.head = source(self.tx,0,HEADER)
        self.stretch = stretch
        peaks = [capture(raw,self.head) for raw in self.rx]
        self.start = min(p["start"] for p in peaks)
        self.hz = float(np.mean([p["hz"] for p in peaks]))
        if max(p["last_read"] for p in peaks) > self.start+HEADER*SPS:
            raise ValueError("两路搜索超过已知捕获区")
        if abs(peaks[0]["hz"]-peaks[1]["hz"])>15:
            raise ValueError("两路公共频移估计分歧过大")
        # 三阶插值需要边缘样本。合并和功率估计仅使用前 FIT−1 个符号。
        self.quiet = np.stack([align(x,20000,self.hz,0,QUIET,stretch=False) for x in self.rx],axis=-1)
        self.active = self.block(0,HEADER-1)
        w,eigs = combine_weights(self.quiet,self.active[:FIT-1])
        self.weights = dict(ch0=np.array([1.,0.]),ch1=np.array([0.,1.]),both=w)
        self.stats = dict(peaks=peaks,common_hz=self.hz,start=self.start,frames=self.frames,
                          stretch=stretch,eigenvalues=eigs.tolist(),
                          combiner=[[float(v.real),float(v.imag)] for v in w])
        self.scale, self.noise = {},{}
        for key,v in self.weights.items():
            self.scale[key],self.noise[key] = calibration(self.quiet@v,self.active[:FIT-1]@v)

    def block(self, first, length):
        return np.stack([align(raw,self.start,self.hz,first,length,stretch=self.stretch)
                         for raw in self.rx],axis=-1)

    def stream(self, channels=("both",)):
        # 按一帧读取。插值所用的至多两个样本造成固定的滤波延迟，未读取后续符号标签。
        for i in range(self.frames):
            a = HEADER+i*FRAME
            y = self.block(a,FRAME)
            x = source(self.tx,a,a+FRAME)
            yield x, {k:y@self.weights[k]/self.scale[k] for k in channels}


def audit(s):
    front = Front(s)
    # 发射站监听仅在分析时定位本地起点，不传入 Front。
    direct = capture(recording(s["monitor"]),front.head,direct=True)
    result = dict(**front.stats,direct=direct,lag_s=(front.start-direct["peak"])/FS,arms={})
    for k,w in front.weights.items():
        y = front.active@w/front.scale[k]
        result["arms"][k] = dict(noise=front.noise[k],
                                 ratio_db=float(-10*np.log10(front.noise[k])),
                                 **heldout(front.head[:-1],y))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    plan = json.loads((ROOT/"docs/protocols/eme_stockert_capture01.json").read_text(encoding="utf8"))
    selected = {s["id"]:s for s in load() if s["id"] in plan["sessions"]}
    out = dict(purpose="development",protocol=plan,manifest=filehash(MANIFEST),
               results={k:audit(selected[k]) for k in plan["sessions"]})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8") as f:
        json.dump(out,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
