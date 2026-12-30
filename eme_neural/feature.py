"""离线与部署共用的相位等变特征和前向推断。"""
import numpy as np
from .data import check

# 第 7 列及以后只描述相邻抽头，单抽头消融在训练与部署时均删除。
SELF = 7
DIM = 13
IDX = np.arange(581)


def make(mu, var, prior, noise, age):
    """末维为 581，允许任意批量前缀。只依赖本帧已生成的信道后验与上下文。"""
    check(mu.shape == var.shape == prior.shape and mu.shape[-1]==581
          and np.min(var)>=0 and np.min(prior)>0, "时延信息不合法")
    prior = np.maximum(prior, 1.e-15)
    scale = np.sqrt(prior)
    gate = np.sqrt((var/prior).clip(1.e-7,1.))
    z = mu/scale
    prev, nex = np.roll(z,1,-1), np.roll(z,-1,-1)
    prev[...,0], nex[...,-1] = 0., 0.
    g, h = z.conj()*prev, z.conj()*nex
    tx = np.stack(np.broadcast_arrays(
        np.log1p(abs(z)**2)-.5, gate-.5, np.log(gate)+1, (np.log(prior)+9)/4,
        np.log1p(IDX)/3-1, (np.log(np.maximum(noise,1.e-7))+1.5)/2,
        np.log1p(np.minimum(age,96))/2-1, np.log1p(abs(prev)**2)-.5,
        np.log1p(abs(nex)**2)-.5, g.real, g.imag, h.real, h.imag), axis=-1)
    return tx.clip(-5.,5.).astype(np.float32), np.stack([prev,z,nex],axis=-1), scale, gate


def forward(x,w):
    # 每组按初始化独立计算，平均复权重等同于平均复输出。
    h = np.broadcast_to(x, (len(w["w0"]),)+x.shape)
    for i in range(len(w)//2):
        h = h @ w["w"+str(i)].transpose(0,2,1)+w["b"+str(i)][:,None,:]
        if i < len(w)//2-1:
            h = h / (1.+np.exp(-np.clip(h,-60.,60.)))
    return h.mean(0)


def apply(data, arm, w):
    x, z, scale, gate = data
    if arm=="S":
        x = x.copy()
        x[:,SELF:] = 0.
        z = z.copy()
        z[:,::2] = 0.
    y = forward(x,w)
    q = np.sum((y[:,:3]+1j*y[:,3:])*z,axis=1)
    return scale*(q if arm.startswith("B") else z[:,1]+gate*q)


def project(b, row, target):
    # 仅替换时间均值。把修正量沿约束的最小系数范数方向映射回两个基系数。
    d = target - b @ row
    direction = row.conj() / float(np.vdot(row,row).real)
    return b + d[:,None]*direction[None,:]
