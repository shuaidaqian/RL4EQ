"""长流接收端。工作进程仅加载复波形和更新导频。"""
from functools import lru_cache
from hashlib import sha256
import numpy as np

from eme_holdout.controls import prepare
from eme_transition.receiver import Transition, DTYPE, build
from lunar_cpu.receiver import CPU
from lunar_transition import Offline
from eme_transfer.run import BUNDLE


@lru_cache(maxsize=4)
def deployed(span):
    return Offline.load(BUNDLE).project(span)


def receiver(arm, span, rule, noise, beta, budget):
    if arm=="two":
        return CPU(deployed(span),noise,**budget)
    if arm in ("old","tuned_edge"):
        device = build("track",span,rule,noise,None)
        device.refiner.strength = beta
        return device
    if arm in ("main","reset","periodic","tuned_joint"):
        return build("track",span,rule,noise,beta)
    if arm=="tuned_product":
        return build("product",span,rule,noise,beta)
    if arm in ("tuned_sphere","tuned_measured_sphere"):
        return Transition(*prepare(arm[6:],span),rule,noise,beta)
    raise ValueError("未知接收机")


def decode(arm, span, rule, noise, beta, budget, signal, pilots):
    y = np.load(signal,mmap_mode="r",allow_pickle=False)
    p = np.load(pilots,mmap_mode="r",allow_pickle=False)
    if y.shape!=(len(y),1024) or p.shape!=(len(y),224) or not len(y):
        raise ValueError("波形和可知导频不一致")
    d = receiver(arm,span,rule,noise,beta,budget)
    stats = np.zeros(len(y),DTYPE)
    bits = np.empty((len(y),96),np.uint8)
    limit = 1.05*(budget["tol"] if arm=="two" else 1.e-5)
    for i,(wave,known) in enumerate(zip(y,p,strict=True)):
        initial = i==0 or arm=="reset" or (arm=="periodic" and i%100==0)
        if initial:
            d.reset()
        try:
            z,info = d.step(wave,known)
            if (z.shape!=(768,) or not np.isfinite(z).all() or not 0<=info["residual"]<=limit
                    or info["strength"]!=beta or info["history"]!= (not initial)):
                raise ArithmeticError("输出、历史或残差检查失败")
        except Exception as exc:
            raise ArithmeticError(f"{arm} 在第 {i+1} 帧失败，{exc}") from exc
        bits[i] = np.packbits(z>0)
        for k in ("hz","q2","residual"):
            stats[k][i] = info[k]
        stats["beta"][i],stats["reset"][i] = beta,info["reset_probability"]
    return bits,stats


def tally(outputs, truth, arms):
    if len(outputs)!=len(arms):
        raise ValueError("组数不完整")
    reference = None
    group = []
    hashes = []
    for arm,(packed,d) in zip(arms,outputs,strict=True):
        count = 100 if arm=="periodic" else 1
        if (arm in ("old","periodic","reset","tuned_edge","tuned_joint")
                and not np.array_equal(packed[:count],outputs[0][0][:count])):
            raise ValueError("相同状态和同一先验下判决不同")
        hashes.append(sha256(packed.tobytes()).hexdigest())
        e = np.unpackbits(packed,axis=-1).astype(bool)!=truth
        if reference is None:
            reference = e
        d["errors"] = e.sum(1)
        d["first"] = e[:,:192].sum(1)
        d["ref_only"] = (reference & ~e).sum(1)
        d["arm_only"] = (e & ~reference).sum(1)
        group.append(d)
    return np.stack(group),hashes
