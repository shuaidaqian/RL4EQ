"""从接收端历史统计导出离线参数。文件中不含任何发射参考或测试波形。"""
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np

from measured_eme.receiver import GRID,N


@dataclass(frozen=True)
class Fitted:
    rate: int
    span_hz: float
    prior: np.ndarray
    obs: np.ndarray
    pred: np.ndarray
    basis: np.ndarray
    cov: np.ndarray

    @property
    def rank(self):
        return self.basis.shape[-1]

    def __post_init__(self):
        if type(self.rate) is not int or self.rate not in (10,20,40,50) or not 0 < self.span_hz < np.inf:
            raise ValueError("符号率或几何频率跨度无效")
        length, rank = round(11.6*self.rate)+1,self.rank
        if not 1<=rank<=len(GRID):
            raise ValueError("时间维数越界")
        count = sum(min(abs(i-j*256) for j in range(4))<=55 for i in range(length))
        shapes = {"prior":(2,length,65),"obs":(2,4,4,count),
                  "pred":(2,len(GRID),4,count),"basis":(N,rank),"cov":(2,length,rank,rank)}
        for field,shape in shapes.items():
            arr = getattr(self,field)
            dtype = np.float64 if field=="prior" else np.complex128
            if arr.shape!=shape or arr.dtype!=dtype or not np.isfinite(arr).all():
                raise ValueError(f"离线参数异常 {field}")
            arr.flags.writeable = False
        if self.prior.min()<0 or not np.allclose(self.prior.sum((1,2)),1.,rtol=1e-10):
            raise ValueError("先验权重未归一化")
        if (not np.allclose(self.cov,self.cov.conj().swapaxes(-1,-2),atol=1e-10)
                or np.linalg.eigvalsh(self.cov).min() < -1e-10):
            raise ValueError("时变协方差无效")
        knots = np.vstack((self.basis[::64],2*self.basis[-1]-self.basis[-2]))
        if not np.allclose(knots.conj().T @ knots,np.eye(rank),atol=1e-10):
            raise ValueError("时间基不正交")

    def save(self,path):
        """以新文件保存，避免误写已有实验。"""
        path = Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        info = dict(version=1,rate=self.rate,span_hz=self.span_hz,
                    train=["obs2"] if self.rate==50 else ["obs0","obs1","obs2"])
        with path.open("xb") as f:
            np.savez_compressed(f,metadata=json.dumps(info),prior=self.prior,obs=self.obs,
                                pred=self.pred,basis=self.basis,cov=self.cov)

    @classmethod
    def load(cls,path):
        """只加载数值数组和版本化元数据。"""
        with np.load(path,allow_pickle=False) as model:
            meta = json.loads(model["metadata"].item())
            if meta["version"]!=1:
                raise ValueError("不支持该离线文件版本")
            return cls(meta["rate"],meta["span_hz"],model["prior"],model["obs"],
                       model["pred"],model["basis"],model["cov"])


def fit(rate,span_hz):
    """从历史测量学习经验贝叶斯参数，span_hz 是目标接收配置的盘缘全宽。"""
    from eme_geometry.receiver import build
    if type(rate) is not int:
        raise ValueError("rate 使用整数千符号/秒")
    # 构造阶段不解码。噪声占位值不参与导出的表、变换或时间基。
    temp = build(rate,1.,target_hz=float(span_hz),native=False)
    obs,pred,_ = zip(*temp.model.spectra,strict=True)
    return Fitted(rate,float(span_hz),temp.model.w,np.stack(obs),np.stack(pred),
                  temp.refiner.basis,temp.refiner.covs)
