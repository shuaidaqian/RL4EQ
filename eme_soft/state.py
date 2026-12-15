"""从时延条件协方差取得公共时间基，在整帧上按符号置信度估计复抽头。"""
from dataclasses import dataclass

import numpy as np
from scipy.fft import fft, ifft, next_fast_len
from scipy.sparse.linalg import LinearOperator, cg

from measured_eme.receiver import GRID, HZ, N, interpolate


def solve(normal, b, *, real=False):
    count = [0]
    def increment(_):
        count[0] += 1
    mat = LinearOperator((len(b),len(b)),matvec=normal,dtype=float if real else complex)
    x,info = cg(mat,b,rtol=1e-5,maxiter=128,callback=increment)
    rel = float(np.linalg.norm(normal(x)-b)/max(1e-15,np.linalg.norm(b)))
    if info or not np.isfinite(x).all() or rel>1.05e-5:
        raise ArithmeticError(f"共轭梯度未收敛 {info}, {rel}")
    return x,dict(it=count[0],residual=rel)


@dataclass
class Channel:
    basis: np.ndarray
    coefficients: np.ndarray
    error: np.ndarray
    diagnostics: dict

    def wave(self):
        return self.basis @ self.coefficients.T


class Regression:
    """复线性映射 h→Σ_m U_nm (μ*h_m)_n 及其共轭转置。"""
    def __init__(self, basis, mu, length, history=None):
        self.n,self.rank = basis.shape
        self.length = length
        self.basis = basis
        self.size = next_fast_len(self.n+length-1)
        seq = np.zeros(self.size)
        seq[:self.n] = mu
        if history is not None:
            if history.shape!=(length-1,) or not np.isfinite(history).all() or np.any(abs(history)>1.):
                raise ValueError("前帧符号均值不合法")
            seq[-len(history):] = history
        self.x = fft(seq)[:,None]
        self.energy = fft(abs(seq)**2)[:,None,None]

    def forward(self,h):
        y = ifft(fft(h,self.size,axis=0)*self.x,axis=0)[:self.n]
        return (self.basis*y).sum(axis=1)

    def adjoint(self,y):
        z = self.basis.conj()*y[:,None]
        return ifft(fft(z,self.size,axis=0)*self.x.conj(),axis=0)[:self.length]

    def diagonal(self,inv):
        """每个时延的 r×r 对角块。把 μ² 的线性互相关作为 FFT 乘积计算。"""
        matrix = self.basis[:,:,None].conj()*self.basis[:,None,:]*inv[:,None,None]
        return ifft(fft(matrix,self.size,axis=0)*self.energy.conj(),axis=0)[:self.length]


def htrans(a):
    return a.conj().swapaxes(-1,-2)


class Smoother:
    def __init__(self, model, rank=4):
        self.model = model
        self.rank = rank
        # 每一种 q 均等进入基函数设计，投影后仍保留各时延自己的协方差。
        t = 2j*np.pi*GRID[:,None]/(model.rate*1000)
        phase = np.exp(t*HZ)
        total = model.w.mean(0).sum(0)
        _,u = np.linalg.eigh((phase*total)@phase.conj().T)
        u = u[:,-rank:]
        self.basis = np.ascontiguousarray(interpolate(u))
        phi = u.conj().T@phase
        self.covs = np.einsum("gf,hf,qlf->qlgh",phi,phi.conj(),model.w,optimize=True)
        self.marginal = model.w.sum(-1)

    def estimate(self, rx, mu, post, *, history=None):
        """始终以离线条件统计重新拟合。迭代的上一轮复后验不作为本次独立先验。"""
        if mu.shape!=(N,) or not np.isfinite(mu).all() or np.any(abs(mu)>1):
            raise ValueError("符号均值无效")
        model = self.model
        prob = post.weight.sum(1)
        p = prob @ self.marginal
        cov = np.einsum("q,qlij->lij",prob,self.covs)
        eig,vec = np.linalg.eigh(cov)
        root = vec*np.sqrt(eig.clip(min=0))[:,None,:]
        # 公共频率先取当前导频后验的中心值。后续回归使用去公共频移坐标。
        phase = np.exp(2j*np.pi*post.hz*np.arange(N)/(1000*model.rate))
        y = rx*phase.conj()
        reg = Regression(self.basis,mu,model.length,history)
        # 未知符号和上一帧尾的先验不确定度。线性卷积左端自然补零。
        energy = (np.convolve(abs(mu)**2,p)[:N] if history is None
                  else np.convolve(np.r_[history,mu]**2,p,mode="valid"))
        v = model.noise+np.maximum(0.,1.-energy)
        inv = 1./v
        diag = reg.diagonal(inv)
        # 块对角预条件，白化后按时延独立求小矩阵。
        eye = np.broadcast_to(np.eye(self.rank),root.shape)
        factor = np.linalg.cholesky(htrans(root)@diag@root+eye)
        transform = np.linalg.solve(htrans(factor),eye)
        coef = root@transform
        penalty = htrans(transform)@transform

        def project(z):
            return np.einsum("lmg,lm->lg",coef.conj(),reg.adjoint(z))

        def expand(b):
            return np.einsum("lmg,lg->lm",coef,b)

        def normal(u):
            b = u.reshape(-1,self.rank)
            out = project(inv*reg.forward(expand(b)))
            return (out+np.einsum("lmg,lg->lm",penalty,b)).ravel()

        rhs = project(inv*y).ravel()
        u,diagout = solve(normal,rhs)
        # 近似忽略不同时延系数间的后验相关，未投影的平均功率保留为剩余误差。
        posterior = (coef@htrans(coef)).sum(axis=0)
        var = np.sum((self.basis@posterior)*self.basis.conj(),axis=1).real
        omitted = max(0.,float(1.-np.sum(eig)/len(GRID)))
        diagout["omitted"] = omitted
        return Channel(self.basis*phase[:,None],expand(u.reshape(-1,self.rank)),
                       var.clip(min=0)+omitted,diagout)


class Convolution:
    """固定系数与时变公共基函数下的输入波形映射。"""
    def __init__(self, channel):
        self.basis = channel.basis
        self.length,self.rank = channel.coefficients.shape
        self.n = len(channel.basis)
        self.size = next_fast_len(self.n+self.length-1)
        self.h = fft(channel.coefficients,self.size,axis=0)
        self.hc = self.h.conj()

    def forward(self,x,history=None):
        seq = np.zeros(self.size,dtype=x.dtype)
        seq[:self.n] = x
        if history is not None:
            seq[-len(history):] = history
        filtered = ifft(fft(seq)[:,None]*self.h,axis=0)[:self.n]
        return (self.basis*filtered).sum(axis=1)

    def adjoint(self,y):
        z = fft(y[:,None]*self.basis.conj(),self.size,axis=0)
        return ifft((z*self.hc).sum(1))[:self.n]

    @staticmethod
    def previous_power(channel):
        # 上一帧未知尾巴只影响最初的 L−1 个观测。按倒序累计系数外积。
        h = channel.coefficients
        cum = np.cumsum((h[:,:,None]*h[:,None,:].conj())[::-1],axis=0)[::-1]
        k = len(h)-1
        u = channel.basis[:k]
        v = np.einsum("ng,ngh,nh->n",u,cum[1:],u.conj()).real
        return np.pad(v.clip(min=0),(0,len(channel.basis)-k))


def detect(channel,rx,known,noise, *, include_pilot_rows=True, history=None):
    conv = Convolution(channel)
    if history is None:
        v = noise+channel.error+conv.previous_power(channel)
    else:
        # 负下标对应的符号来自前帧的已知导频或软估计。其不确定部分仍计入干扰。
        g = channel.coefficients
        e = np.zeros(conv.size)
        e[-len(history):] = 1.-history**2
        h = g[:,:,None]*g[:,None,:].conj()
        c = ifft(fft(e)[:,None,None]*fft(h,conv.size,axis=0),axis=0)[:conv.n]
        tail = np.einsum("ng,ngh,nh->n",channel.basis,c,channel.basis.conj()).real
        v = noise+channel.error+tail.clip(min=0)
    inv = 1./v
    valid = known==0
    if not include_pilot_rows:
        inv[~valid] = 0
    y = rx-conv.forward(known,history)
    def normal(x):
        u = np.zeros(len(y))
        u[valid] = x
        return conv.adjoint(conv.forward(u)*inv).real[valid] + .5*x
    rhs = conv.adjoint(y*inv).real[valid]
    z,stats = solve(normal,rhs,real=True)
    out = np.zeros(len(y))
    out[valid] = z
    return out,stats


def symbols(known, data, z, *, method="soft"):
    """验收位置保持未知。以线性估计二阶矩近似平均增益，限制过度自信。"""
    mu = known.copy()
    if method=="hard":
        mu[data] = np.sign(z[data])
    elif method=="soft":
        variance = np.clip(1-np.mean(z[data]**2),.12,1.)
        mu[data] = np.tanh(z[data]/variance)
    else:
        raise ValueError("未知符号映射")
    return mu
