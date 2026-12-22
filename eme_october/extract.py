"""适配 2026 偶长度 ZC。保持原 50 千符号网格、保护带和缺口验证。"""
from hashlib import sha256
from time import sleep
from urllib.request import Request, urlopen

import numpy as np

from eme_chirp.estimate import Bands, coefficients, gains, gaps, interpolate, skill
from eme_chirp.extract import describe, key
from eme_chirp.source import TAPS, FS, RATE
from eme_stockert.acquire import samples
from eme_stockert.front import combine_weights
from eme_validation.run import digest, read, write_json
from .catalog import BASE, CACHE, ROOT, fetch
from .sky import CARRIER, SKY


class Grid(Bands):
    @property
    def centers(self):
        return np.rint(self.seconds*self.offset*np.arange(TAPS)).astype(np.int64)


def prefix(meta, secs):
    name = meta[:-4]+"data"
    p = CACHE / (name+".first"+str(secs))
    n = secs*FS*4
    if not p.exists():
        for i in range(4):
            try:
                req = Request(BASE+name, headers={"Range": f"bytes=0-{n-1}"})
                with urlopen(req,timeout=100) as r:
                    if r.status == 206 and not r.headers["Content-Range"].startswith(f"bytes 0-{n-1}/"):
                        raise ValueError("非预期分段")
                    b = r.read(n)
                if len(b) != n:
                    raise OSError("文件长度不足")
                p.write_bytes(b)
                break
            except OSError:
                if i == 3:
                    raise
                sleep(2)
    header = fetch(meta)
    info = read(header)
    capture = info["captures"][0]
    if (info["global"]["core:sample_rate"] != FS or info["global"]["core:datatype"] != "ci16_le"
            or capture["core:frequency"] != CARRIER or capture["core:sample_start"] != 0 or p.stat().st_size != n):
        raise ValueError("采样配置不符")
    return np.memmap(p, dtype="<i2", mode="r").reshape(-1, 2), dict(name=name, seconds=secs,
        capture=capture["core:datetime"], meta=digest(header), sha256=digest(p))


def ideal(t, length, q):
    return np.exp((-1j*np.pi/length)*((q*t*t) % (2*length)))


def tx_check(meta, length, q):
    rx, log = prefix(meta, 27)
    peak = 0.
    for i in range(27):
        z = rx[i*FS:(i+1)*FS].reshape(-1, 5, 2)
        if not np.all(z == z[:, :1]):
            raise ValueError("参考矩形脉冲错误")
        x = (z[:,0,0]+1j*z[:,0,1])/32767
        phase = ideal(i*RATE+np.arange(RATE), length, q)
        peak = max(peak, float(np.max(abs(x-x[0]/phase[0]*phase))))
    if peak > 1e-4:
        raise ValueError("偶长度 ZC 参考与相位不符")
    return dict(log, error=peak)


def aligned(raw, start, geo, first, size):
    t = np.arange(5*first, 5*(first+size))/FS
    cycles = t*(geo["hz"]+.5*t*geo["slope_hz_s"])
    position = (t-cycles/CARRIER)*FS
    base = np.floor(position).astype(int)
    a = position-base
    j = base-base[0]+1
    phase = np.exp(-2j*np.pi*cycles)
    def channel(x):
        u = samples(x,start+base[0]-1,start+base[-1]+3)
        v = (u[j-1]*(-a*(a-1)*(a-2)/6.) + u[j]*((a+1)*(a-1)*(a-2)/2.)
             - u[j+1]*((a+1)*a*(a-2)/2.) + u[j+2]*((a+1)*a*(a-1)/6.))
        return (v*phase).reshape(-1,5).mean(1)
    return np.stack([channel(x) for x in raw],axis=1)


def signal(raw, geo, length, q):
    step = RATE*q/length
    first = round((geo["delay_s"]+1)*FS)
    quiet = aligned(raw, FS//4, geo, 0, RATE)
    active = aligned(raw, first, geo, RATE//4, 2*RATE)
    w, _ = combine_weights(quiet, active)
    lag = np.arange(-128,129)
    search = np.rint(2*step*lag).astype(int)[:,None]+np.arange(-27,28)
    ref = ideal(RATE//4+np.arange(2*RATE),length,q).conj()
    options = []
    for j in range(-2,3):
        y = active if j == 0 else aligned(raw, first+j, geo, RATE//4, 2*RATE)
        e = (abs(np.fft.fft((y@w)*ref))**2)[search].sum(1)
        options.append((float(e.max()), j, int(lag[e.argmax()]), float(e.max()/np.median(e))))
    _, sub, offset, ratio = max(options)
    if abs(offset) == 128:
        raise ArithmeticError("同步达到搜索边缘")
    start = first+sub+(offset-1)*5
    z = np.concatenate([aligned(raw,start,geo,i*RATE,RATE)@w for i in range(3,27)])
    return z*ideal(3*RATE+np.arange(len(z)),length,q).conj(), dict(start=start,lag=offset,sub=sub,peak=ratio)


def recover(z, width, length, q):
    step = RATE*q/length
    b = Grid(len(z), 1, width, step)
    missing, test = gaps(len(z))
    pred, _, _ = interpolate(np.where(missing,0.,z),missing,b)
    quality = skill(z[test],pred[test[missing]])
    gain, floor = gains(z,b)
    a = coefficients(z,b)*gain
    spec = np.zeros((2400,TAPS),complex)
    spec[b.offsets] = a.T
    ell = np.arange(TAPS)
    dt = b.centers/b.seconds-ell*step
    cycles = (q/length)*ell*(ell/2-3*RATE)
    phase = np.exp(2j*np.pi*((np.arange(2400)/100)[:,None]*dt+cycles%1.))
    h = (np.fft.ifft(spec,axis=0)*2400)*phase
    if not np.isfinite(h).all() or np.linalg.norm(h) == 0:
        raise ArithmeticError("无效轨迹")
    from eme_chirp.estimate import reconstruct
    t = (3*RATE+np.arange(len(h))*500)[:,None]
    ref = ideal(t-np.arange(TAPS),length,q)*ideal(t,length,q).conj()
    exact = reconstruct(a,b)[::500]
    err = float(np.linalg.norm((ref*h).sum(1)-exact)/np.linalg.norm(exact))
    if err > 1e-6:
        raise ArithmeticError("偶序列重构闭合失败")
    return h, dict(skill=quality,noise=floor,step=step,width=width,closure=err)


def process(row, store):
    name = row["tx"]
    length,q = (1500000,1351) if "q1351-" in name else (3000000,2707)
    tx = tx_check(name,length,q)
    raw, logs = zip(*(prefix(r,32) for r in row["rx"]),strict=True)
    if logs[0]["capture"] != logs[1]["capture"]:
        raise ValueError("双通道未对齐")
    geo = row["geo"]
    z, timing = signal(raw,geo,length,q)
    h, checks = recover(z,geo["span_hz"]/2+1,length,q)
    path = store / (key(row["stamp"])+".npy")
    with path.open("xb") as f:
        np.save(f,h,allow_pickle=False)
    return dict(tx=tx,receivers=list(logs),geo=geo,timing=timing,checks=checks,stats=describe(h),hash=digest(path))
