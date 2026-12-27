"""从已冻结的时延条件谱启动单个会话，不访问探测波形或训练程序。"""
from pathlib import Path

import numpy as np

from lunar_cpu.receiver import CPU
from lunar_switching.stream import receiver
from lunar_transition.model import Offline
from measured_eme.blocks import Layout


def default_weights():
    local = Path(__file__).with_name("receiver.npz")
    if local.is_file():
        return local
    return Path(__file__).resolve().parents[1]/"docs/results/eme_transition_train01/receiver.npz"


class Stream:
    """一个实例对应一个同步会话。每帧提交一次 1024 个复样本与 224 个导频。"""
    def __init__(self, span_hz, noise, *, tracking="joint", budget="reference", weights=None):
        if tracking not in ("joint","switching") or budget not in ("reference","native","two"):
            raise ValueError("未定义的跟踪方式或迭代预算")
        if not (np.ndim(span_hz)==0 and np.isrealobj(span_hz) and 0<float(span_hz)<np.inf
                and np.ndim(noise)==0 and np.isrealobj(noise) and 0<float(noise)<np.inf):
            raise ValueError("几何全宽和归一化线性噪声功率都应为正有限标量")
        setup = Offline.load(default_weights() if weights is None else weights).project(float(span_hz))
        noise = float(noise)
        if tracking=="switching":
            self._rx = receiver(setup,noise,version=budget)
        elif budget=="reference":
            self._rx = setup.receiver(noise)
        elif budget=="native":
            self._rx = CPU(setup,noise)
        else:
            self._rx = CPU(setup,noise,steps=2,rounds=2,tol=.01,spectral=True)
        self._frames = 0

    @staticmethod
    def positions():
        """按零起始索引，分别返回已知导频和输出数据位置。保留位不参与反馈。"""
        layout = Layout.clusters(4)
        return layout.pilots.copy(),np.flatnonzero(layout.data)

    @property
    def frames(self):
        return self._frames

    def reset(self):
        """只清空跨帧状态。新几何或噪声配置需重新创建会话。"""
        self._rx.reset()
        self._frames = 0

    def step(self, samples, pilots):
        """返回软值和诊断，正值判作 +1。输入检查在状态更新之前完成。"""
        y,p = np.asarray(samples),np.asarray(pilots)
        if y.shape!=(1024,) or y.dtype.kind!="c" or not np.isfinite(y).all():
            raise ValueError("每帧应有 1024 个有限复数样本")
        if p.shape!=(224,) or p.dtype.kind not in "ifu" or not np.all((p==1)|(p==-1)):
            raise ValueError("每帧导频应恰有 224 个实数 −1 或 +1")
        z,info = self._rx.step(np.ascontiguousarray(y,dtype=complex),np.ascontiguousarray(p,dtype=float))
        self._frames += 1
        return z,info
