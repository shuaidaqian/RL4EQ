"""对当前四簇接收机的等价计算。只对可见抽头构造导频后验。"""
from dataclasses import dataclass
import json

import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular

from eme_fair.priors import fit_table, PROTOCOL
from measured_eme.blocks import Layout
from measured_eme.calibrate import reset_update
from measured_eme.observations import DATA
from measured_eme.predictive import kernel
from measured_eme.receiver import GRID, HZ, N, A


def prior_bank(rate, name):
    spec = json.loads(PROTOCOL.read_text(encoding="utf8"))["fit"]
    if rate not in (10,20,40,50):
        raise ValueError("不支持该符号率")
    file, key = {10:("maps","train"),50:("september50","obs2")}.get(rate,("fast",f"train_{rate}"))
    with np.load(DATA/(file+".npz")) as maps:
        raw = [maps[f"{key}_q{q}"] for q in (1,2)]
    if name=="joint":
        return np.asarray(raw)
    return np.asarray([fit_table(w,rate,spec)[0][name] for w in raw])


@dataclass
class Posterior:
    known: np.ndarray
    visible: np.ndarray
    taps: np.ndarray
    error: np.ndarray
    weight: np.ndarray
    hz: float


class PilotModel:
    def __init__(self,rate,noise,priors,*,layout=None,hazard=.02):
        self.rate,self.noise,self.w = rate,noise,np.array(priors)
        self.length = round(11.6*rate)+1
        if (not 0<noise<np.inf or self.w.ndim!=3 or self.w.shape[1:]!=(self.length,len(HZ))
              or self.w.min()<0 or not np.allclose(self.w.sum(axis=(1,2)),1.) or not 0<hazard<=1):
            raise ValueError("先验或估计噪声不符合输入约定")
        self.layout = layout or Layout.clusters(4)
        self.positions = self.layout.pilots
        self.groups = max(4,len(self.layout.starts))
        self.size = A//self.groups
        t = self.positions.reshape(self.groups,-1).mean(1)
        if len(np.unique(self.positions))!=A or np.any((self.positions<0)|(self.positions>=N)):
            raise ValueError("布局无效")
        lag = self.positions[:,None]-np.arange(self.length)
        hit = np.isin(lag,self.positions)
        self.visible = np.flatnonzero(hit.any(axis=0))
        self.hidden = np.flatnonzero(~hit.any(axis=0))
        self.index = np.where(hit,lag,0)[:,self.visible]
        self.mask = hit[:,self.visible]
        self.spectra = []
        for w in self.w:
            w = w[self.visible]
            obs = kernel(w,10/rate,0.,t[:,None]-t)
            pred = kernel(w,10/rate,0.,GRID[:,None]-t)
            miss = np.maximum(0.,1-self.mask @ w.sum(1))
            self.spectra.append((obs,pred,miss))
        self.freq = np.arange(-16,17)*rate*1000/N/10
        phase = (2j*np.pi/(1000*rate))*self.freq
        self.rotate = np.exp(-self.positions[:,None]*phase)
        self.restore = np.exp(GRID[:,None]*phase)
        self.logprior = -.5*(self.freq/(1000*rate/1536))**2
        self.weight = None
        self.hazard = hazard

    def _likelihood(self, x, y, obs, missing):
        g,n = self.groups,self.size
        c = np.empty((g,n,g,n),complex)
        for i in range(g):
            for j in range(i+1):
                v = (x[i]*obs[i,j]) @ x[j].T
                c[i,:,j,:] = v
                if i!=j:
                    c[j,:,i,:] = v.conj().T
        c = c.reshape(A,A)
        c.flat[::A+1] += self.noise + missing
        lower = cholesky(c, lower=True)
        white = solve_triangular(lower,y,lower=True)
        score = -np.sum(abs(white)**2,axis=0)-2*np.log(lower.diagonal().real).sum()
        return score,lower

    def _estimate(self, x, y, lower, pred, prob):
        active = np.flatnonzero(prob>0.)
        g,n = self.groups,self.size
        alpha = cho_solve((lower,True),y[:,active]).reshape(g,n,-1)
        u = x.transpose(0,2,1) @ alpha
        mean = np.einsum("tgl,glf->tlf",pred,u)
        mean *= self.restore[:,None,active]
        inv = cho_solve((lower,True),np.eye(A)).reshape(g,n,g,n)
        same = np.empty((g,g,len(self.visible)),complex)
        for i in range(g):
            for j in range(i+1):
                diag = (x[i]*(inv[i,:,j,:] @ x[j])).sum(axis=0)
                same[i,j],same[j,i] = diag,diag.conj()
        reduction = np.einsum("til,ijl,tjl->t",pred,same,pred.conj()).real
        if reduction.max()>1.+1e-7:
            raise ArithmeticError("导频后验迹为负")
        p = prob[active]
        energy = (p.sum()*np.maximum(1.-reduction,0.) +
                  np.einsum("tlf,f->t",abs(mean)**2,p))
        return mean @ p,energy

    def update(self, rx, pilot):
        rx,pilot = np.asarray(rx),np.asarray(pilot)
        if rx.shape!=(N,) or not np.isfinite(rx).all() or pilot.shape!=(A,) or not np.isin(pilot,[-1,1]).all():
            raise ValueError("需要 1024 个复样本和 224 个已知双极性符号")
        known = np.zeros(N)
        known[self.positions] = pilot
        x = (known[self.index]*self.mask).reshape(self.groups,self.size,-1)
        y = rx[self.positions,None]*self.rotate
        scores,factors = zip(*(self._likelihood(x,y,c,miss) for c,_,miss in self.spectra))
        w = reset_update(self.weight,self.logprior,np.stack(scores),self.hazard)
        # 小于此项的概率只影响当前均值的数值求积，历史保存完整后验。
        prob = np.where(w<1e-14,0.,w)
        prob /= prob.sum()
        taps = np.zeros((len(GRID),len(self.visible)),complex)
        second = np.zeros(len(GRID))
        for (_,pred,_),lower,p in zip(self.spectra,factors,prob):
            if p.sum():
                a,b = self._estimate(x,y,lower,pred,p)
                taps += a
                second += b
        error = second-np.sum(abs(taps)**2,axis=1)
        if not np.isfinite(error).all() or error.min()<-1e-7:
            raise ArithmeticError("后验总误差异常")
        self.weight = w
        return Posterior(known,self.visible,taps,error.clip(min=0),w,float(w.sum(0) @ self.freq))
