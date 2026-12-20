"""封装观测条件对应的所有离线统计。每次发射创建独立的在线状态。"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from eme_predict.receiver import Receiver
from lunar_eq import Fitted
from measured_eme.receiver import GRID


@dataclass(frozen=True)
class Model:
    fitted: Fitted
    moments: np.ndarray

    def __post_init__(self):
        x = self.moments
        base = self.fitted
        if (x.dtype != np.complex128 or x.shape != (*base.prior.shape[:2], 2*len(GRID)-1)
                or not np.isfinite(x).all()):
            raise ValueError("时滞表维数、类型或数值不符")
        if not np.allclose(x, x[:, :, ::-1].conj(), rtol=1e-11, atol=1e-13):
            raise ValueError("正负时滞的共轭对称关系不符")
        if not np.allclose(x[:, :, len(GRID)-1], base.prior.sum(2), rtol=1e-11, atol=1e-13):
            raise ValueError("时滞零点与时延边缘冲突")
        # 检查从同一份时滞表恢复的投影，防止误配不同观测时刻。
        knots = np.vstack((base.basis[::64], 2*base.basis[-1]-base.basis[-2]))
        indices = np.arange(len(GRID))
        lag = indices[:, None] - indices + len(GRID)-1
        restored = knots.conj().T @ x[:, :, lag] @ knots
        if not np.allclose(restored, base.cov, rtol=1e-10, atol=2e-12):
            raise ValueError("时滞表与时间基协方差不匹配")
        x.flags.writeable = False

    def save(self, path):
        """只写入新文件，不保存任何接收波形、判决、噪声或会话状态。"""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        b = self.fitted
        with p.open("xb") as f:
            np.savez_compressed(f, format="lunar_stream_v1", rate=b.rate, span_hz=b.span_hz,
                                prior=b.prior, obs=b.obs, pred=b.pred, basis=b.basis,
                                cov=b.cov, moments=self.moments)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if str(data["format"].item()) != "lunar_stream_v1":
                raise ValueError("此入口仅加载含完整频率矩的模型")
            # npz 默认展平跨轴视图。恢复训练侧分块次序，以保持递推时浮点求和顺序。
            def pilot_table(name):
                table = np.ascontiguousarray(data[name].transpose(0, 3, 1, 2))
                return table.transpose(0, 2, 3, 1)

            cov = np.ascontiguousarray(data["cov"].transpose(2, 3, 0, 1)).transpose(2, 3, 0, 1)
            fitted = Fitted(data["rate"].item(), data["span_hz"].item(), data["prior"],
                            pilot_table("obs"), pilot_table("pred"), data["basis"], cov)
            return cls(fitted, data["moments"])

    def receiver(self, noise, *, method, native=False):
        """四种预定方法只改变频率预测与矩传播，端点回归均半强度。"""
        if method not in ("point", "post", "predict", "combine"):
            raise ValueError("method 必须是 point、post、predict 或 combine")
        beta = .5 if method in ("predict", "combine") else 0.
        table = self.moments if method in ("post", "combine") else None
        return Receiver(self.fitted, noise, native=native, beta=beta, moments=table)


def fit(rate, span_hz):
    """从历史训练图拟合。加载文件与在线 step 都无需重新训练。"""
    from eme_geometry.law import learn
    from eme_predict.receiver import lag_table
    from lunar_eq import fit as baseline

    fitted = baseline(rate, span_hz)
    return Model(fitted, lag_table(learn(rate, fitted.span_hz)))
