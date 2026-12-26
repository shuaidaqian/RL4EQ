"""整段反演。重复周期边界不拼接复抽头，保留原始相位。"""
import numpy as np
from scipy.fft import ifft

from eme_chirp.estimate import coefficients, gains, gaps, interpolate, reconstruct, skill
from eme_chirp.extract import describe
from eme_october.extract import aligned, combine_weights, Grid, TAPS
from .source import (ARCHIVE, TRACKS, FS, RATE, LENGTH, Q, digest, ideal, key,
                     old, read, samples, write_json)


def dechirp(raw, row, start, stop):
    saved = read(old(row))
    geo = row["geo"]
    first = round((geo["delay_s"]+1)*FS)
    # 合并权只使用旧片头的静默段和短活动段，不看随后 206 秒。
    quiet = aligned(raw,FS//4,geo,0,RATE)
    active = aligned(raw,first,geo,RATE//4,2*RATE)
    w,_ = combine_weights(quiet,active)
    anchor = saved["timing"]["start"]
    def position(t):
        cycles = t*(geo["hz"]+.5*t*geo["slope_hz_s"])
        return anchor+int(np.floor((t-cycles/1299650000)*FS))
    left,right = position(start)-1,position(stop)+3
    if left<32*FS or right>min(map(len,raw)):
        raise ValueError("新片段与旧复轨迹重叠或超出文件")
    z = np.empty((stop-start)*RATE,complex)
    for i,s in enumerate(range(start,stop)):
        ref = ideal(s*RATE+np.arange(RATE),LENGTH,Q)
        y = aligned(raw,anchor,geo,s*RATE,RATE)@w
        z[i*RATE:(i+1)*RATE] = y*ref.conj()
    return z,dict(left_sample=left,right_exclusive_bound=right,
                  weights=[[float(x.real),float(x.imag)] for x in w])


def separated(a, b, start):
    # 时延对应的理想拍频一般不在 FFT 栅格上。保留中心频偏和首样本相位。
    n = b.seconds*100
    ell = np.arange(TAPS)
    dt = b.centers/b.seconds-ell*b.offset
    cycles = (Q/LENGTH)*ell*(ell/2-start*RATE)
    h = np.empty((n,TAPS),complex)
    for j in range(0,TAPS,32):
        k = min(TAPS,j+32)
        spec = np.zeros((n,k-j),complex)
        spec[b.offsets] = a[j:k].T
        phase = np.exp(2j*np.pi*((np.arange(n)/100)[:,None]*dt[j:k]+cycles[j:k]%1.))
        h[:,j:k] = (ifft(spec,axis=0)*n)*phase
    return h


def check(h, a, b, start):
    exact = reconstruct(a,b)[::500].copy()
    fitted = np.empty_like(exact)
    for i in range(0,len(h),400):
        t = (start*RATE+np.arange(i,min(len(h),i+400))*500)[:,None]
        ref = ideal(t-np.arange(TAPS),LENGTH,Q)*ideal(t,LENGTH,Q).conj()
        fitted[i:i+400] = (ref*h[i:i+400]).sum(1)
    rel = float(np.linalg.norm(fitted-exact)/np.linalg.norm(exact))
    if not rel<1e-6:
        raise ValueError("连续复轨迹无法重建保留频带")
    return rel


def recover(z, width, start):
    b = Grid(len(z),1,width,RATE*Q/LENGTH)
    missing,test = gaps(len(z))
    pred,_,_ = interpolate(np.where(missing,0.,z),missing,b)
    truth = z[test]
    guess = pred[test[missing]]
    qual = skill(truth,guess)
    by_time = [skill(u,v) for u,v in zip(np.array_split(truth,10),np.array_split(guess,10),strict=True)]
    gain,floor = gains(z,b)
    a = coefficients(z,b)*gain
    h = separated(a,b,start)
    rel = check(h,a,b,start)
    increments = np.linalg.norm(np.diff(h,axis=0),axis=1)
    boundaries = [(t-start)*100-1 for t in (60,120,180)]
    return h,dict(width=width, step=b.offset, skill=qual, skill_deciles=by_time, noise=floor,
                  closure=rel, increment_percentiles=np.percentile(increments,[50,95,99,100]).tolist(),
                  boundary_increments=increments[boundaries].tolist(),
                  boundary_ranks=[float(np.mean(increments<=increments[j])) for j in boundaries])


def extract(rows,files,plan):
    TRACKS.mkdir(exist_ok=True)
    failures = {}
    for row in rows:
        ident = key(row["stamp"])
        out = ARCHIVE/(ident+".json")
        dest = TRACKS/(ident+".npy")
        if out.exists():
            if digest(dest)!=read(out)["sha256"]:
                raise ValueError("已归档的复轨迹变化")
            continue
        try:
            entries = [files["rx"][f] for f in row["rx"]]
            if entries[0]["capture"]!=entries[1]["capture"] or len(entries)!=2:
                raise ValueError("双路未对齐")
            raw = [samples(v) for v in entries]
            z,timing = dechirp(raw,row,plan["start"],plan["stop"])
            h,stats = recover(z,row["geo"]["span_hz"]/2+1,plan["start"])
            with dest.open("wb") as f:
                np.save(f,h,allow_pickle=False)
            write_json(out,dict(stamp=row["stamp"],receivers=row["rx"],geo=row["geo"],timing=timing,
                                 stats=describe(h),checks=stats,sha256=digest(dest)))
            print(ident,stats["skill"],stats["closure"],flush=True)
            del h,z,raw
        except Exception as exc:
            failures[ident] = repr(exc)
            print(ident,repr(exc),flush=True)
    if failures:
        n = len(list(ARCHIVE.glob("failures*.json")))
        write_json(ARCHIVE/f"failures{n}.json",failures)
        raise RuntimeError("缺少预定数据，需核查提取记录")
