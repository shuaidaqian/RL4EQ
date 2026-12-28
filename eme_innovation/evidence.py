"""同一批当前导频下，比较预测式和独立式两个高斯近似。"""
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp,softmax

from eme_predict.pilot import whitened_scores
from measured_eme.receiver import A,N


@dataclass(frozen=True)
class Comparison:
    known: np.ndarray
    log_odds: float
    stay: np.ndarray
    redraw: np.ndarray


def combine(old,fresh,prior):
    """两个假设都允许公共频率保持或重选，分别对频率边缘化。"""
    if (old.shape!=fresh.shape or old.shape!=prior.shape or np.any(prior<=0)
            or not all(np.isfinite(a).all() for a in (old,fresh,prior))):
        raise ValueError("先验或对数似然无效")
    logp = np.log(prior)
    a,b = old+logp,fresh+logp
    return float(logsumexp(b)-logsumexp(a)),softmax(a),softmax(b)


def evidence(pred,rx,pilots):
    m = pred.model
    if (rx.shape!=(N,) or not np.isfinite(rx).all() or pilots.shape!=(A,)
            or not np.isin(pilots,[-1,1]).all() or pred.refiner.edge is None or m.weight is None):
        raise ValueError("需要已有历史及本帧 1024 个样本与 224 个更新符号")
    pilots = np.require(pilots.real,dtype=float,requirements=("C","A"))
    known = np.zeros(N+1)
    known[m.positions] = pilots
    rot = rx[m.positions,None]*pred.original.time
    c,v,mu = pred.parameters(known,pilots,pred.refiner.edge)
    stale = whitened_scores(c,v,rot,pred.spectrum,mu)
    flat = pred.channels(known[pred.index],pred.obs,pilots)
    fresh = whitened_scores(flat,pred.variance,rot,pred.spectrum,np.zeros_like(mu))
    base = softmax(np.broadcast_to(m.logprior,stale.shape))
    prior = (1.-m.hazard)*m.weight+m.hazard*base
    return Comparison(known[:N],*combine(stale,fresh,prior))
