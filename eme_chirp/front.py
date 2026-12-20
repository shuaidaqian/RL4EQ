"""仅用静默和前 2.5 秒活动区同步。积分补偿两程传播的相位与时钟伸缩。"""
import numpy as np

from eme_stockert.acquire import samples
from eme_stockert.front import combine_weights, power
from .source import FS, SPS, RATE, STEP, FC, ideal


def align(raw, start, geo, begin, count, stretch=True):
    # 每次处理不超过一秒，避免整段重采样驻留大量临时数组。
    out = np.empty(count, complex)
    for offset in range(0, count, RATE):
        n = min(RATE, count-offset)
        t = np.arange((begin+offset)*SPS, (begin+offset+n)*SPS)/FS
        cycles = geo["hz"]*t + .5*geo["slope_hz_s"]*t*t
        ix = (t-cycles/FC)*FS if stretch else t*FS
        base = np.floor(ix).astype(int)
        frac = ix-base
        u = samples(raw, start+base[0]-1, start+base[-1]+3)
        j = base-base[0]+1
        a = frac
        z = (u[j-1]*(-a*(a-1)*(a-2)/6.) + u[j]*((a+1)*(a-1)*(a-2)/2.)
             - u[j+1]*((a+1)*a*(a-2)/2.) + u[j+2]*((a+1)*a*(a-1)/6.))
        z *= np.exp((-2j*np.pi)*cycles)
        out[offset:offset+n] = z.reshape(n, SPS).mean(1)
    return out


def channels(raw, start, geo, begin, count):
    return np.stack([align(x, start, geo, begin, count) for x in raw], axis=1)


def sync(raw, geo):
    # 参考发射约在记录开始 1 秒后。候选延迟最多相差 2.56 ms。
    start = round((geo["delay_s"]+1)*FS)
    quiet = channels(raw, FS//4, geo, 0, RATE)
    begin = RATE//4
    active = channels(raw, start, geo, begin, 2*RATE)
    weights, eig = combine_weights(quiet, active)
    best = None
    ref = ideal(np.arange(begin, begin+2*RATE)).conj()
    lags = np.arange(-128, 129)
    idx = np.rint(2*STEP*lags).astype(int)[:, None] + np.arange(-26, 27)
    for sub in range(-2, 3):
        values = active if sub == 0 else channels(raw, start+sub, geo, begin, 2*RATE)
        z = (values @ weights)*ref
        freq = abs(np.fft.fft(z))**2
        summed = freq[idx].sum(1)
        peak = int(np.argmax(summed))
        best_row = float(summed[peak])
        if best is None or best_row > best[0]:
            best = (best_row, int(lags[peak]), sub, float(summed[peak]/np.median(summed)))
    _, lag, sub, ratio = best
    if abs(lag) == 128:
        raise ValueError("估计时延达到预设范围边缘")
    # 前移一个符号，保留分数时延的前游能量。与实际 BPSK 回放采用相同符号长度。
    first = start + sub + (lag-1)*SPS
    if first + (begin+2*RATE)*SPS + 512 > start+round(2.5*FS):
        raise ValueError("同步区超界")
    return weights, dict(coarse=start, start=first, lag=lag, sub=sub, peak_over_median=ratio,
                         eigenvalues=eig.tolist(), noise=power(quiet @ weights),
                         weights=np.stack((weights.real, weights.imag), axis=1).tolist())


def dechirp(raw, geo, weights, start, first=3, duration=24):
    begin, total = first*RATE, duration*RATE
    y = channels(raw, start, geo, begin, total) @ weights
    return y*ideal(np.arange(begin, begin+total)).conj()
