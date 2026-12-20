"""面向每次独立发射的在线状态。加载离线文件后不再读取训练数据。"""

from eme_compact.receiver import CompactReceiver, Frequency
from eme_native.receiver import NativeReceiver, ClusterFrequency, Kernel
from eme_soft.online import Setting
from .model import Fitted
from .wide import KernelSix


class Receiver(CompactReceiver):
    def __init__(self, fitted: Fitted, noise, *, native=False, strength=.5):
        """noise 为前端同尺度复噪声方差。原生路径需已编译并设置 FFTW3。"""
        if native and fitted.rank not in (2,4,6):
            raise ValueError("原生版本仅支持二、四、六维时间基，请使用默认 Python 实现")
        super().__init__(fitted.rate,noise,Setting(rank=fitted.rank),
                         strength=strength,priors=fitted.prior)
        m,s = self.model,self.refiner
        m.spectra = [(o,p,v) for o,p,(_,_,v) in zip(fitted.obs,fitted.pred,m.spectra,strict=True)]
        self.frequency = ClusterFrequency(m) if native else Frequency(m)
        s.basis,s.covs = fitted.basis,fitted.cov
        s.end = 2*s.basis[-1]-s.basis[-2]
        self.span_hz = fitted.span_hz
        self.native = native
        if native:
            self.gram = s.basis.conj()[:,:,None]*s.basis[:,None,:]
            self.kernel = KernelSix(m.length) if fitted.rank==6 else Kernel(m.length,fitted.rank)

    def _estimate(self, rx, pilot):
        if self.native:
            return NativeReceiver._estimate(self,rx,pilot)
        return super()._estimate(rx,pilot)

    def step(self, rx, pilot):
        """输入 1024 同步复样本和 224 更新导频，返回按时间排列的 768 个软值与诊断。"""
        z,stats = super().step(rx,pilot)
        stats.update(strength=self.refiner.strength,rank=self.config.rank,span_hz=self.span_hz)
        return z,stats
