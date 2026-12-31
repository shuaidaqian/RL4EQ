"""相同的当帧读出，改变允许进入下一帧的信道与频率证据。"""
import numpy as np

from eme_abc.common import check
from eme_age.receiver import predict_without_observation
from eme_neural.receiver import Stream
from eme_transfercheck.receive import parameters


class Anchor:
    """保留第一帧的观测，后续只将输入本帧之前的预测传给下一帧。"""
    def __init__(self, span, noise, arms):
        self.stream = Stream(span, noise, ("A",))
        self.stream.params = parameters(tuple(arms))

    def step(self, wave, pilots):
        s = self.stream
        state = predict_without_observation(s.rx) if s.age else None
        result = s.step(wave, pilots)
        if state is not None:
            # 当前均衡仍使用当前后验。仅覆盖跨帧传播的三项，保留本路软尾。
            s.rx.model.weight, s.rx.message, s.rx.refiner.edge = state
        return result


def receive(span, noise, arms, wave, pilots, progress=""):
    n = len(wave)
    check(wave.shape == (n, 1024) and pilots.shape == (n, 224) and n > 0,
          "只允许输入连续接收帧和更新导频")
    s = Anchor(span, noise, arms)
    bits = np.empty((len(arms), n, 96), np.uint8)
    hz = np.empty(n)
    residual = 0.
    for i, (y, p) in enumerate(zip(wave, pilots, strict=True)):
        z, _, hz[i], r = s.step(y, p)
        bits[:, i] = np.packbits(z > 0, axis=-1)
        residual = max(r, residual)
        if progress and (i+1) % 1000 == 0:
            print(progress, i+1, flush=True)
    return bits, hz, residual
