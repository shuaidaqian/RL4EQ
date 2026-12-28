"""校准、参考形状与单元内条件分布分别比较，两批共用一个多重检验族。"""
import numpy as np

from eme_recovery.analysis import sign_tests
from eme_transition.train import digest
from eme_validation.analysis import holm


def validate(d):
    w,h,n,r = (d[k] for k in ("wrong","hz","noise","residual"))
    if (w.shape!=(4,2,8,96,96) or w.dtype!=np.uint8 or h.shape!=w.shape[:-1]
            or n.shape!=(4,) or r.shape!=w.shape[:3] or n.min()<=0
            or not all(np.isfinite(v).all() for v in [n,r,h]) or r.min()<0 or r.max()>1.05e-5):
        raise ValueError("回放判决或诊断不合格")
    return np.unpackbits(w,axis=-1).sum(-1,dtype=np.int64)


def evaluate(p,e,dates):
    effects = {}
    for label,(a,b) in p["comparisons"].items():
        i,j = (p["arms"].index(k) for k in (a,b))
        effects[label] = (e[:,:,:,i]-e[:,:,:,j]).mean((1,2,3))/768
    return dict(bits_per_arm=int(len(e)*4*2*96*768),tests=sign_tests(effects,dates),
                ber=(e.mean((0,1,2,4))/768).tolist(),by_snr=(e.mean((0,2,4))/768).tolist(),
                by_window=(e.mean((0,1,4))/768).tolist(),
                by_date={k:(e[dates==k].mean((0,1,2,4))/768).tolist() for k in sorted(set(dates))})


def combined(p,data,dates):
    if data.shape!=(76,4,2,8,96) or len(dates)!=76:
        raise ValueError("复核组大小不符")
    cohorts = {"A":evaluate(p,data[:21],dates[:21]),"B":evaluate(p,data[21:],dates[21:])}
    items = [r for group in cohorts.values() for r in group["tests"].values()]
    for r,v in zip(items,holm([r["p"] for r in items]),strict=True):
        r["holm"] = float(v)
        r["supported"] = bool(v<.05 and r["difference"]>0 and min(r["by_date"].values())>0)
    replicated = [k for k in p["comparisons"] if all(g["tests"][k]["supported"] for g in cohorts.values())]
    return dict(cohorts=cohorts,replicated=replicated)


def summarize(folder,p,rows):
    archive,data = {},[]
    for name in rows:
        path = folder/(name+".npz")
        with np.load(path,allow_pickle=False) as f:
            e = validate(f)
            archive[name] = dict(sha256=digest(path),noise=f["noise"].tolist(),
                                 errors=e.sum((1,3)).tolist())
        data.append(e)
    return dict(rows=archive,**combined(p,np.stack(data),np.array([k[:8] for k in rows])))
