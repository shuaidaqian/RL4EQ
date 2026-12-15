"""50 ksymbol/s BPSK 捕获。仅在已知独立头部匹配时频，输出参考时刻与粗频移。"""
import numpy as np
from scipy.fft import fft, ifft, next_fast_len

from .archive import data, local

FS = 250000
SPS = 5
RATE = FS//SPS
HEADER = 5120
FRAME = 1024
LENGTH = 581


def recording(name):
    return np.memmap(local(data(name)),dtype="<i2",mode="r").reshape(-1,2)


def samples(raw,a,b):
    if a<0 or b>len(raw) or b<=a:
        raise ValueError("读取范围超出接收记录")
    return raw[a:b].astype(float).view(np.complex128).ravel()


def source(raw, a, b):
    if a<0 or b*SPS>len(raw) or b<=a:
        raise ValueError("发射参考长度异常")
    tx = raw[a*SPS:b*SPS].reshape(-1,SPS,2)
    if (tx[:,:,0].any() or not np.all(tx[:,:,1]==tx[:,0:1,1])
            or not np.isin(tx[:,0,1],[-32767,32767]).all()):
        raise ValueError("该段发射参考不满足五点矩形双极性符号约定")
    return tx[:,0,1].astype(float)/32767


def scan(raw,head,begin,end,limit):
    """搜索已知前 2048 码元。粗频率步长不超过 0.5 个相关主瓣。"""
    if head.shape!=(HEADER,) or not np.isin(head,[-1,1]).all():
        raise ValueError("捕获输入限于已知头段")
    n = 2048
    a, b = round(begin*FS), round(end*FS)
    count = (b-a)//SPS+1
    end_sample = a+SPS*(count+n-1)
    y = samples(raw,a,end_sample).reshape(-1,SPS).mean(1)
    size = next_fast_len(max(len(y),2*n))
    ref = fft(head[:n],size).conj()
    sig = fft(y,size)
    df = RATE/size
    k = int(np.ceil(limit/df))
    c = np.cumsum(np.r_[0.,abs(y)**2])
    norm = np.sqrt(n*np.maximum(c[n:]-c[:-n],1e-20))
    best = -1.
    for i in range(-k,k+1,max(1,int(.5*size/n))):
        z = abs(ifft(np.roll(sig,-i)*ref)[:count]) / norm
        j = z.argmax()
        if z[j]>best:
            best, center, hz = float(z[j]), int(a+j*SPS), float(i*df)
    return center,hz,best,end_sample


def refine(raw, head, center, hz):
    """细化到原始样本，在局部搜索多个强延迟上的公共频率。"""
    n = 3072
    # 相对粗峰搜索前后各一毫秒。多普勒采用 1 Hz 步长。
    a, b = center-250, center+250+n*SPS
    y = samples(raw,a,b)
    ps = np.cumsum(np.r_[0., y])
    z = (ps[SPS:]-ps[:-SPS])/SPS
    ix = np.arange(0,501)[:,None] + np.arange(n)[None,:]*SPS
    syms = z[ix]
    frequencies = hz + np.arange(-32,33)
    rot = np.exp((-2j*np.pi/RATE)*np.outer(np.arange(n),frequencies))
    rho = abs((syms*head[:n]) @ rot)**2/np.maximum(n*np.sum(abs(syms)**2,axis=1)[:,None],1e-20)
    profile = rho[:500].reshape(-1,SPS,len(frequencies))
    score = (profile**2).sum(axis=0)
    phase,fi = np.unravel_index(score.argmax(),score.shape)
    profile = rho[phase::SPS,fi]
    peak = int(profile.argmax())
    threshold = np.log(len(profile)/.001)/n
    support = np.flatnonzero(profile>threshold)
    if not len(support):
        raise ValueError("未发现可信相关峰")
    first = int(support[0])
    return dict(start=int(a+phase+first*SPS),peak=int(a+phase+peak*SPS),
                leading=peak-first,hz=float(frequencies[fi]),power=float(profile[peak]),
                first_power=float(profile[first]),threshold=float(threshold),
                support_count=len(support),last_read=b)


def capture(raw, head, *, direct=False):
    # 时间窗取自开发记录。只适用于本组同日数据。
    begin,end,limit = (.98,1.015,300) if direct else (3.38,3.425,4800)
    center,hz,rho,last = scan(raw,head,begin,end,limit)
    result = refine(raw,head,center,hz)
    result.update(coarse_sample=center,coarse_hz=hz,coarse_corr=rho,
                  last_read=max(last,result["last_read"]))
    if result["last_read"]>result["start"]+SPS*HEADER:
        raise ValueError("捕获读取超出已知头部，拒绝该记录")
    return result


def integrate(raw, start, hz, n, first=0):
    """以接收原始采样率去旋转再做五点积分，允许按连续符号编号分块。"""
    a = start+SPS*first
    y = samples(raw,a,a+n*SPS)
    v = y*np.exp((-2j*np.pi*hz/FS)*(np.arange(len(y))+SPS*first))
    return v.reshape(-1,SPS).mean(1)
