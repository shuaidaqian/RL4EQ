"""从逐位异或掩码复算相同评分时刻和同一运行首尾的差别。"""
import numpy as np

from eme_recovery.analysis import sign_tests
from eme_transition.train import digest

COUNTS = np.array([i.bit_count() for i in range(256)],np.uint8)


def validate(pack,plan):
    if plan["ages"]!=[64,24,5] or plan["arms"]!=["joint","anchor","fresh"]:
        raise ValueError("帧龄或对照次序错误")
    wrong,hz = pack["wrong"],pack["hz"]
    shape = (4,plan["windows"],3,93)
    if (wrong.shape!=shape+(96,) or wrong.dtype!=np.uint8 or hz.shape!=shape
            or pack["noise"].shape!=(4,) or not np.all(pack["noise"]>0)
            or pack["residual"].shape!=(4,plan["windows"],3,3)
            or np.any(pack["residual"]>1.05e-5) or np.any(pack["residual"]<0)
            or not all(np.isfinite(pack[k]).all() for k in ("hz","noise","residual"))):
        raise ValueError("缺段、缺档或诊断无效")
    for t in [0,64,88]:
        for v in (wrong,hz):
            for j in (1,2):
                if not np.array_equal(v[:,:,0,t],v[:,:,j,t]):
                    raise ValueError("起始帧没有对齐")
            if not np.array_equal(v[:,:,0,t+1],v[:,:,1,t+1]):
                raise ValueError("冻结前两帧没有对齐")
    return COUNTS[wrong].sum(-1,dtype=np.int16)


def views(e):
    """输入为轨迹、信噪比、块、方法、拼接后的时间。"""
    if e.ndim!=5 or e.shape[-2:]!=(3,93):
        raise ValueError("需要三种方法和三个历史长度")
    return {k:e[...,i:i+k] for k,i in [(64,0),(24,64),(5,88)]}


def compare(e,plan):
    seq = views(e)
    # 块内先作精确整数差。末五帧三种启动方式均对应同一波形，不重复累计。
    def total(k,n):
        return seq[k][...,-n:].sum((2,4),dtype=np.int64)
    def benefit(k,n):
        a = total(k,n)
        return a[...,1]-a[...,0]
    nbits = 768*e.shape[2]
    late = total(64,5)
    early = seq[64][...,:5].sum((2,4),dtype=np.int64)
    outcomes = {
        "own":(total(5,5)[...,0]-late[...,0],5),
        "growth":(benefit(64,3)-benefit(5,3),3),
        "late":(benefit(64,5),5),
        "channel":(late[...,2]-late[...,0],5),
        "natural":(early[...,0]-late[...,0],5),
    }
    return {f"{k}_{db}": d[:,i]/(length*nbits)
            for k,(d,length) in outcomes.items() for i,db in enumerate(plan["snrs"])}


def descriptive(e):
    v = views(e)
    windows = [(1,1),(2,2),(3,5),(6,10),(11,20),(21,40),(41,59),(60,64)]
    def avg(x):
        return (x.mean((0,2,4))/768).tolist()
    return dict(all_frames=avg(v[64]),
                matched5={str(k):avg(x[...,-5:]) for k,x in v.items()},
                matched3={str(k):avg(x[...,-3:]) for k,x in v.items()},
                natural={f"{i}-{j}":avg(v[64][...,i-1:j]) for i,j in windows},
                by_age=(v[64].mean((0,2))/768).tolist())


def summarize(folder,rows,plan):
    archive = {}
    series = []
    for stamp in rows:
        f = folder/(stamp+".npz")
        with np.load(f,allow_pickle=False) as p:
            record = {k:p[k] for k in p.files}
        e = validate(record,plan)
        series.append(e)
        archive[stamp] = dict(sha256=digest(f),noise=record["noise"].tolist(),
                              errors=e[...,:64].sum((1,3)).tolist(),
                              residual=float(record["residual"].max()))
    e = np.stack(series)
    labels = np.array([k[:8] for k in archive])
    if len(labels)!=21 or len(set(labels))!=5:
        raise ValueError("主方案要求 21 条、5 日")
    return dict(rows=archive,tests=sign_tests(compare(e,plan),labels),
                by_day={d:descriptive(e[labels==d]) for d in sorted(set(labels))},
                bits_per_arm=int(len(e)*4*plan["windows"]*64*768),**descriptive(e))
