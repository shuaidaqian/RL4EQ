"""万帧长流分段统计。主窗只使用每条记录的后五千帧。"""
from math import comb

import numpy as np

from eme_learned.calibrate import index
from eme_moments.experiment import validate,digest
from eme_validation.analysis import holm


def settings(plan, noise, baseline, retrained):
    if baseline["centers"]!=retrained["centers"]:
        raise ValueError("估噪查表中心不一致")
    slot = index(noise,baseline["centers"])
    main = baseline["discount"]["shared"][slot]
    result = []
    for arm in plan["arms"]:
        if arm.startswith("tuned_"):
            key = "track" if arm=="tuned_joint" else arm[6:]
            result.append(retrained["discount"][key][slot])
        else:
            result.append(.5 if arm=="old" else main)
    return result


def checks(a, estimates, hashes, plan, baseline, retrained):
    if (a.shape!=(4,10,10000) or estimates.shape!=(4,) or hashes.shape!=(4,10)
            or any(len(s)!=64 for s in hashes.flat) or plan["arms"][-1]!="two"):
        raise ValueError("结果缺帧或不完整")
    validate(a[:,:-1])
    fast = a[:,-1]
    if (not all(np.isfinite(fast[k]).all() for k in a.dtype.names)
            or np.any((fast["residual"]<0)|(fast["residual"]>1.051e-2))
            or any(np.any((fast[k]<0)|(fast[k]>1)) for k in ("reset","q2","beta"))):
        raise ValueError("轻量组状态或残差无效")
    for k in ("errors","ref_only","arm_only"):
        if np.any((a[k]<0)|(a[k]>768)):
            raise ValueError("逐帧计数越界")
    if (not np.array_equal(a["errors"]-a["errors"][:,:1],a["arm_only"]-a["ref_only"])
            or np.any((a["first"]<0)|(a["first"]>192)|(a["first"]>a["errors"]))
            or np.any(a["ref_only"]>a["errors"][:,:1]) or np.any(a["arm_only"]>a["errors"])):
        raise ValueError("误码或逐位配对不一致")
    if not np.array_equal(a[:,0,:100],a[:,3,:100]):
        raise ValueError("首个周期的历史不同")
    for i,n in enumerate(estimates):
        beta = settings(plan,n,baseline,retrained)
        if not np.all(a["beta"][i]==np.array(beta)[:,None]):
            raise ValueError("历史折扣未按估噪选择")
        for j,k in [(0,4),(1,5)]:
            if beta[j]==beta[k] and (hashes[i,j]!=hashes[i,k] or not np.array_equal(a[i,j],a[i,k])):
                raise ValueError("同参数重复运行结果不同")


def compare(errors, plan, eligible):
    # 每段先合并四档，再按严格正差计方向。
    n = len(errors)
    if n!=7 or errors.shape!=(7,4,10) or len(plan["comparisons"])!=6:
        raise ValueError("未完成七个固定时段")
    rows = {}
    for label,(left,right) in plan["comparisons"].items():
        paired = errors[:,:,left]-errors[:,:,right]
        d = paired.sum(1)
        k = int((d>0).sum())
        p = sum(comb(n,j) for j in range(k,n+1))/2**n
        rows[label] = dict(per_track=d.tolist(),wins=k,ties=int((d==0).sum()),raw=p,
                           by_snr=(paired.mean(0)/(5000*768)).tolist(),
                           difference=float(d.mean()/(4*5000*768)),decrease=int(d.sum()))
    for r,v in zip(rows.values(),holm([r["raw"] for r in rows.values()]),strict=True):
        r["holm"] = float(v)
        r["supported"] = bool(eligible and v<.05 and r["difference"]>0)
    return rows


def seams(plan):
    offset = plan["first"]+plan["acquisition"]*1024
    return [((t-plan["start"])*50000-offset)//1024 for t in (60,120,180)]


def summarize(folder,rows,plan,baseline,retrained):
    errors,info = [],{}
    for name in rows:
        f = folder/(name+".npz")
        with np.load(f,allow_pickle=False) as record:
            a,n,h = record["data"],record["noise"],record["decisions"]
        checks(a,n,h,plan,baseline,retrained)
        errors.append(a["errors"])
        info[name] = dict(sha256=digest(f),noise=n.tolist(),beta=a["beta"][:,:,0].tolist(),
                errors=a["errors"].sum(-1).tolist(),late=a["errors"][...,5000:].sum(-1).tolist(),
                max_residual=a["residual"].max((0,2)).tolist(),
                fast_disagreed=(a["ref_only"][:,-1]+a["arm_only"][:,-1]).sum(1).tolist())
    e = np.stack(errors)
    late = e[...,5000:]
    eligible = all(r["skill"]>0 for r in rows.values())
    restart = e.reshape(*e.shape[:-1],100,100)[...,1:,:]
    windows = [(0,1),(0,5),(5,10),(10,20),(20,40),(40,50),(50,100)]
    gain = {f"{l+1}-{h}":(restart[:,:,[0,3],:,l:h].mean((0,3,4))/768).tolist()
            for l,h in windows}
    boundary = {str(i):dict(before=(e[...,i-50:i].mean((0,3))/768).tolist(),
                            mixing=(e[...,i].mean(0)/768).tolist(),
                            after=(e[...,i+1:i+51].mean((0,3))/768).tolist()) for i in seams(plan)}
    return dict(rows=info,bits=int(7*4*10000*768),eligible=eligible,
        ber=(e.mean((0,1,3))/768).tolist(),by_snr=(e.mean((0,3))/768).tolist(),
        thousand=(e.reshape(*e.shape[:-1],10,1000).mean((0,4))/768).tolist(),
        late_ber=(late.mean((0,1,3))/768).tolist(),late_by_snr=(late.mean((0,3))/768).tolist(),
        tests=compare(late.sum(-1),plan,eligible),restart=gain,boundary=boundary)
