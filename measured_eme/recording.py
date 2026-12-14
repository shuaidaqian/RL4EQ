"""Zenodo 5918529 实测波形回放。已知前缀用于同步，后续按固定掩码隐藏参考。"""
import json

import numpy as np
from scipy.linalg import lstsq

from .observations import files
from .receiver import A, L, N, design

FS = 2_000_000
BASE = 200_000
STAMPS = {10: "20_13", 20: "20_53", 40: "21_23"}


def read_pair(rate, paths):
    tx = f"prn-bpsk-{rate}khz.sigmf"
    rx = f"camras-txrx-2021_12_16_22_{STAMPS[rate]}.sigmf"
    for name in (tx, rx):
        m = json.loads(paths[name+"-meta"].read_text(encoding="utf8"))["global"]
        if m["core:sample_rate"] != FS or m["core:datatype"] != "cf32_le":
            raise ValueError("采样率或 IQ 格式异常")
    if m["camras:tx_file"] != tx:
        raise ValueError("收发记录未配对")
    x, y = (np.memmap(paths[n+"-data"], mode="r", dtype="<c8") for n in (tx, rx))
    samples = FS // (1000*rate)
    # 用已知首符号内部相位增量估计数字中频，舍入至 1 Hz。
    f0 = int(round(np.angle(np.vdot(x[:samples-1], x[1:samples]))*FS/(2*np.pi)))
    if f0 != BASE:
        raise ValueError("发射参考的频率与整周期积分不匹配")
    mix = np.exp(-2j*np.pi*np.arange(10)*f0/FS)
    bb = y.reshape(-1, 10) @ mix / 10
    labels = np.sign((x[::samples]/x[0]).real)
    if not np.all(np.isin(labels, (-1., 1.))):
        raise ValueError("参考不是双极性 BPSK")
    return labels.astype(float), bb, samples//10


def locate(s, k, head, start, stop):
    """只用捕获帧前 512 个符号，差分频移搜索范围约 ±4.7 kHz。"""
    n = N//2
    a, b = round(start*BASE), round(stop*BASE)
    buf = np.cumsum(np.r_[0., s[a:b+(n+2)*k]])
    y = (buf[k::k]-buf[:-k:k])/k
    df = BASE/k/len(y)
    reference = np.fft.fft(head[:n], len(y)).conj()
    spectrum = np.fft.fft(y)
    best = (-1., 0, 0.)
    for i in range(round(-4700/df), round(4700/df)+1, max(1, int(.75*len(y)/n))):
        score = abs(np.fft.ifft(np.roll(spectrum, -i)*reference)[:(b-a)//k])
        j = int(score.argmax())
        best = max(best, (float(score[j]), a+j*k, i*df))
    # 只在粗峰附近用捕获帧前 3/4 的已知序列细化。
    n = 3*N//4
    offsets = best[1]+np.arange(-4*k, 4*k+1)
    if offsets[0] < 0 or offsets[-1]+n*k >= len(s):
        raise ValueError("捕获区间越界")
    base = offsets[0]
    cs = np.cumsum(np.r_[0., s[base:offsets[-1]+n*k]])
    ix = (offsets-base)[:, None]+np.arange(n)*k
    sym = (cs[ix+k]-cs[ix])/k
    freq = best[2]+np.arange(-64,65)*BASE/k/(n*16)
    waves = np.exp(-2j*np.pi*np.outer(np.arange(n)*k/BASE, freq))
    peaks = abs((sym*head[:n]) @ waves)
    i, j = np.unravel_index(peaks.argmax(), peaks.shape)
    return int(offsets[i]), float(freq[j]), float(peaks[i,j]/np.linalg.norm(sym[i])/np.sqrt(n))


def synchronize(s, k, header):
    """所有时间窗为本次开发录音的相对秒数，不依赖 UTC 绝对时间。"""
    if len(header) != N:
        raise ValueError("只允许独立已知捕获帧")
    direct, _, _ = locate(s, k, header, .19, .21)
    echo, cfo, peak = locate(s, k, header, 2.70, 2.87)
    last = max(round(2.87*BASE)+(N//2+2)*k, echo+(3*N//4+8)*k)
    if last > echo+N*k:
        raise ValueError("捕获超出首帧，拒绝使用数据段辅助同步")
    return dict(direct_sample=direct, echo_sample=echo, lag_s=(echo-direct)/BASE,
                cfo_hz=cfo, normalized_peak=peak)


def matched(s, k, offset, cfo, count):
    samples = s[offset:offset+k*count]
    if len(samples) != k*count:
        raise ValueError("回波记录不足")
    rot = np.exp(-2j*np.pi*cfo*np.arange(len(samples))/BASE)
    return (samples*rot).reshape(count, k).mean(1)


def prepare():
    paths = {entry["name"]: path for entry, path in files("zenodo")}
    sync = {}
    for rate in STAMPS:
        tx, s, k = read_pair(rate, paths)
        hit = synchronize(s, k, tx[:N].copy())
        sync[str(rate)] = hit
        if rate == 10:
            count = len(tx)//N*N
            wave = matched(s, k, hit["echo_sample"], hit["cfo_hz"], count)
            scale = float(np.sqrt(np.mean(abs(wave[:N])**2)))
            reference, wave = tx[:count].reshape(-1,N), (wave/scale).reshape(-1,N)
            obs = wave[0,L-1:512]
            x = design(reference[0,:512])
            h, _, rank, _ = lstsq(x,obs)
            noise = float(np.sum(abs(x@h-obs)**2)/(len(obs)-rank))
            acq = reference[0,-A:].copy(), wave[0,-A:].copy()
            hit.update(rms=scale, noise=noise, frames=len(wave)-1)
    return sync, acq, noise, wave[1:], reference[1:]


if __name__ == "__main__":
    print(json.dumps(prepare()[0], indent=2))
