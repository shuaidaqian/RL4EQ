"""只用训练分区的整数误码选规则，独立检查共享表与接收器实际使用的参数。"""
from dataclasses import replace
from functools import lru_cache
from itertools import product

import numpy as np

from eme_holdout.controls import weights
from eme_learned.calibrate import index
from eme_transfer.run import BUNDLE
from eme_transition.receiver import DTYPE
from eme_transition.train import validate
from lunar_transition import Offline


def grid(p):
    return list(product(p["alphas"],p["betas"]))


def choose(cells,options,mode):
    """返回四档索引。单参数分档时另一参数也通过训练选择，不能拿弱常数垫底。"""
    def order(b):
        return abs(b-.5),b
    def best(loss,ids):
        return min(ids,key=lambda j:(loss[j],*order(options[j][1]),options[j][0]))
    if mode=="fixed":
        return [best(cells.sum(0),range(len(options)))]*4
    if mode=="both":
        return [best(loss,range(len(options))) for loss in cells]
    if mode not in ("alpha","beta"):
        raise ValueError("未知的分档方式")
    same = 1 if mode=="alpha" else 0
    choices = []
    for val in sorted({item[same] for item in options}):
        ids = [j for j,row in enumerate(options) if row[same]==val]
        selected = [best(loss,ids) for loss in cells]
        total = sum(loss[j] for loss,j in zip(cells,selected,strict=True))
        choices.append((total,order(val) if same else (val,),selected))
    return min(choices)[2]


def fit(p,counts,noise,centers):
    opts = grid(p)
    counts = counts.reshape(*noise.shape,len(p["priors"]),len(opts))
    slots = index(noise,centers)
    n = p["fit"]
    inputs = [counts[:n][slots[:n]==s] for s in range(4)]
    if min(map(len,inputs))<1:
        raise ValueError("训练时某档没有观测")
    cells = np.stack([v.sum(0) for v in inputs])
    policy = {}
    for j,key in enumerate(p["priors"]):
        policy[key] = {}
        for rule in p["rules"]:
            ids = (choose(cells.sum(1),opts,"both") if rule=="shared" else
                   choose(cells[:,j],opts,rule))
            selected = np.take_along_axis(counts[...,j,:],np.array(ids)[slots][...,None],axis=-1)[...,0]
            policy[key][rule] = dict(alpha=[opts[i][0] for i in ids],beta=[opts[i][1] for i in ids],
                                      losses=selected.tolist())
    return dict(rules=policy,centers=list(centers),slots=slots.tolist(),cells=cells.tolist())


def training(p):
    return [((kind,(a,)*4),(b,)*4) for kind in p["priors"] for a,b in grid(p)]


def evaluation(p,policy):
    offline = Offline.load(BUNDLE)
    if list(offline.centers)!=policy["centers"]:
        raise ValueError("估噪中心不符")
    result = []
    for kind,mode in p["arms"]:
        if mode=="published":
            a,b = offline.alpha,offline.discount
        elif mode in ("half","unit"):
            a,b = (0.,)*4,(.5 if mode=="half" else 1.,)*4
        else:
            r = policy["rules"][kind][mode]
            a,b = tuple(r["alpha"]),tuple(r["beta"])
        result.append(((kind,a),b))
    return result


@lru_cache(maxsize=6)
def model(kind,span):
    config = Offline.load(BUNDLE)
    if kind=="ring":
        config = replace(config,mass=weights("sphere"))
    elif kind!="measured":
        raise ValueError("未指定的频谱先验")
    return config.project(span)


def work(kind,span,rule,noise,discount,waves,pilots):
    if waves.shape!=(len(waves),1024) or pilots.shape!=(len(waves),224):
        raise ValueError("接收输入形状异常")
    prior,alphas = kind
    config = replace(model(prior,span),alpha=alphas,discount=discount)
    if tuple(rule["centers"])!=config.centers:
        raise ValueError("捕获估噪中心不符")
    j = index(noise,config.centers)
    device = config.receiver(noise)
    bits = np.empty((len(waves),96),np.uint8)
    log = np.zeros(len(waves),DTYPE)
    for i,(y,p) in enumerate(zip(waves,pilots,strict=True)):
        z,d = device.step(y,p)
        if (z.shape!=(768,) or not np.isfinite(z).all() or not 0<=d["residual"]<=1.05e-5
                or d["alpha"]!=alphas[j] or d["strength"]!=discount[j]):
            raise ArithmeticError("校正参数错误或计算未收敛")
        bits[i] = np.packbits(z>0)
        for k in ("hz","q2","residual"):
            log[k][i] = d[k]
        log["beta"][i],log["reset"][i] = d["strength"],d["reset_probability"]
    return bits,log


def check(a,arms,noise,centers,frames):
    validate(a)
    if a.shape!=(len(noise),len(arms),frames):
        raise ValueError("分档数、版本或帧数不符")
    for row,n in zip(a,noise,strict=True):
        slot = index(n,centers)
        seen = {}
        for arr,((prior,alpha),beta) in zip(row,arms,strict=True):
            k = (prior,alpha[slot],beta[slot])
            if not np.all(arr["beta"]==k[-1]) or not np.array_equal(seen.setdefault(k,arr),arr):
                raise ValueError("同一实际参数没有产生相同的逐帧结果")
