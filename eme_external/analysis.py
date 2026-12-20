"""事先规定的主比较、切换后窗口和自身时段变化。"""
import numpy as np

from eme_frequency.confirmation import paired
from eme_moments.experiment import load_rate, windows


def recovery(freq, sessions, scale):
    times = []
    censored = np.zeros(freq.shape[1:3],int)
    count = 0
    for i,meta in enumerate(sessions):
        events = meta["path"]["events"]
        if not events:
            continue
        current = []
        for sample in events:
            start = sample//1024+1
            seq = freq[i,...,start:start+16*scale]
            if seq.shape[-1]!=16*scale:
                raise ValueError("切换观察期不足")
            values = seq.reshape(*seq.shape[:-1],16,scale).mean(-1)
            ok = np.lib.stride_tricks.sliding_window_view(values<=1.5,3,axis=-1).all(-1)
            wait = np.where(ok.any(-1),ok.argmax(-1),14)
            current.append(wait)
            censored += wait==14
            count += 1
        times.append(np.mean(current,axis=0))
    return np.stack(times),censored,count


def verify(plan,rate,data):
    names = list(plan["arms"])
    base = data[:,:,names.index("geometry")]
    for i,(name,kw) in enumerate(plan["arms"].items()):
        d = data[:,:,i]
        if not np.all(d["beta"]==kw.get("strength",.5)):
            raise ValueError("历史强度不符")
        if name in ("local","online","light"):
            if np.any(d["ref_only"][:,:,0]) or np.any(d["arm_only"][:,:,0]):
                raise ValueError("首次决策不符")
        if name in ("online","light","post","scaled_old"):
            if not np.allclose(d["hz"],base["hz"],atol=1e-9,rtol=1e-9):
                raise ValueError("频率估计有意外改变")
        if rate!=10 and name in ("scaled_old","raw_equal"):
            j = names.index("geometry" if name=="scaled_old" else "raw")
            if not np.array_equal(d,data[:,:,j]):
                raise ValueError("同配置结果不一致")


def analyze(plan,folder,rate):
    data,hz,sessions = load_rate(plan,folder,rate)
    verify(plan,rate,data)
    names = list(plan["arms"])
    scale = rate//10
    e = data["errors"]/768.
    mae = abs(data["hz"]-hz[:,None,None])
    ev = windows(rate,e,sessions)
    wait,miss,n = recovery(mae,sessions,scale)
    alpha = plan["alpha"]/(len(plan["rates"])*len(plan["hypotheses"]))
    primary = {}
    for a,b in plan["hypotheses"]:
        i,j = names.index(a),names.index(b)
        delta = (data["errors"][:,:,i].astype(np.int64)-data["errors"][:,:,j]).mean(-1)/768.
        primary[f"{a}-{b}"] = dict(**paired(delta.mean(1),alpha),snr=delta.mean(0).tolist())
    stats = {}
    for i,name in enumerate(names):
        t = e[:,:,i,:]
        by = []
        for j,db in enumerate(plan["snrs"]):
            x = t[:,j]
            by.append(dict(snr=db,ber=float(x.mean()),mae=float(mae[:,j,i].mean()),
                           first=float(x[:,:scale].mean()),last=float(x[:,-scale:].mean()),
                           eighths=x.reshape(len(x),8,-1).mean((0,2)).tolist(),
                           changes=ev[:,j,i].mean(0).tolist(),
                           wait=float(wait[:,j,i].mean()),censored=int(miss[j,i]),events=n))
        stats[name] = dict(bits=768*t.size,errors=int(data["errors"][:,:,i].sum()),
                           ber=float(t.mean()),snr=by,changes=ev[:,:,i].mean((0,1)).tolist(),
                           first=float(t[:,:,:scale].mean()),last=float(t[:,:,-scale:].mean()),
                           wait=float(wait[:,:,i].mean()),
                           by_q={str(q):float(t[[s["scene"][2]==q for s in sessions]].mean())
                                 for q in plan["q"]})
    return dict(rate=rate,alpha=alpha,primary=primary,arms=stats)
