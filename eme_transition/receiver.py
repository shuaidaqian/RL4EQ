"""保持冻结的检测、频率更新与软尾，在回归中传递两个时间系数。"""
import numpy as np
from scipy.fft import fft, ifft

from eme_bridge.receiver import Edge, marginal
from eme_learned.calibrate import index
from eme_moments.experiment import DTYPE
from eme_native.receiver import posterior_blocks
from eme_reliability.readout import Readout, refine
from eme_soft.state import symbols
from eme_validation.receiver import online, training
from measured_eme.receiver import GRID, N
from .gaussian import Joint, Message, conditional as predict, moments


class Transition(Readout):
    def __init__(self, model, table, rule, noise, discount=.5):
        if not 0 <= discount <= 1:
            raise ValueError("折扣不在允许范围内")
        alpha = rule["alpha"][index(noise, rule["centers"])]
        super().__init__(model.fitted, noise, model.moments, alpha=alpha, strength=discount,
                         beta=.5, rounds=rule["rounds"], damping=rule["damping"])
        self.joint = Joint(self.refiner.basis, table, self.model.freq)
        self.message = self.pending = None

    def reset(self):
        super().reset()
        self.message = self.pending = None

    def step(self, rx, pilot):
        self.pending = None
        try:
            result = super().step(rx, pilot)
            self.message = self.pending
            return result
        finally:
            self.pending = None

    def _estimate(self, rx, pilot):
        self.kernel.round = 0
        self.outputs = None
        try:
            z, info = self._regression(rx, pilot)
            self.outputs, stats = refine(self.kernel.inner, self.kernel.record, self.layout.data,
                                         self.probe, self.rounds, self.damping)
            info.update(stats, alpha=self.kernel.alpha)
            info["residual"] = max(info["ep_residual"], info["residual"])
        finally:
            self.kernel.record = None
        return z, info

    def _regression(self, rx, pilot):
        # 与 eme_native.receiver 的回归循环保持相同。仅替换进入回归的条件矩和成功后的消息。
        p = self.frequency.update(rx, pilot)
        s, k = self.refiner, self.kernel
        prob = p.weight.sum(1)
        marginal_power = prob @ s.marginal
        cov = np.einsum("q,qlij->lij", prob, s.covs)
        if self.message is None:
            center, conditional = np.zeros(cov.shape[:2], complex), cov
        else:
            prev, cross = self.joint.pair(p.weight, p.hz, self.message.hz)
            center, conditional = predict(cov, prev, cross, self.message, s.strength)
        omega = 2j*np.pi*p.hz/(1000*self.model.rate)
        phase = np.exp(omega*np.arange(N))
        demod = rx*phase.conj()
        omitted = max(0., float(1.-np.trace(cov, axis1=1, axis2=2).real.sum()/len(GRID)))
        # 检测也放在去公共频移坐标内。每轮使用同一份左边界。
        known = np.zeros(k.size)
        known[:N] = p.known
        power = np.zeros(k.size)
        if self.previous is not None:
            known[1-k.length:] = self.previous
        power[1-k.length:] = 1.-known[1-k.length:]**2
        tail = fft(power)
        mu = known.copy()
        stats = dict(hz=p.hz, q2=float(prob[-1]), residual=0.,
                     history=self.previous is not None, iterations=[])
        for step in range(1+self.config.steps):
            if step:
                mu[:N] = symbols(p.known, self.layout.data, z, method=self.config.method)
            energy = np.convolve(np.concatenate((mu[1-k.length:], mu[:N]))**2,
                                 marginal_power, mode="valid")
            inv = 1./(self.model.noise + np.maximum(0., 1.-energy))
            spec = fft(self.gram*inv[:, None, None], k.size, axis=0)
            diag = ifft(spec*fft(mu*mu).conj()[:, None, None], axis=0)[:k.length]
            post = posterior_blocks(conditional, diag)
            b, d = k.regress(s.basis, mu, demod, inv, center, diag, post)
            var = np.sum((s.basis @ post.sum(axis=0))*s.basis.conj(), axis=1).real
            # 末 L−1 个前帧符号通过零填充的负下标参与当前观测。
            h = b[:, :, None]*b[:, None, :].conj()
            c = ifft(fft(h, k.size, axis=0)*tail[:, None, None], axis=0)[:N]
            v = np.einsum("ng,ngh,nh->n", s.basis, c, s.basis.conj()).real
            inv = 1./(self.model.noise+omitted+var.clip(min=0)+v.clip(min=0))
            z, e = k.detect(s.basis, b, demod, inv, known)
            stats["residual"] = max(stats["residual"], d["residual"], e["residual"])
            stats["iterations"].append((d["it"], e["it"]))
        s.pending = Edge(np.exp(omega*N)*(b @ s.end), marginal(post, s.end), marginal(cov, s.end))
        stats["initial_iterations"] = stats["iterations"][0][1]
        self.pending = Message(b, post, cov, p.hz)
        return z, stats


def build(kind, span, rule, noise, discount):
    model = training(kind, span)
    if discount is None:
        return online(model, rule, noise)
    return Transition(model, moments(kind, span), rule, noise, discount)


def receive(kind, span, rule, noise, discount, waves, pilots, clear=False):
    """工作进程仅接收已同步波形和更新用导频，不能由这里取得发送数据。"""
    if waves.shape != (len(waves), N) or pilots.shape != (len(waves), 224):
        raise ValueError("波形或更新导频尺寸不符")
    device = build(kind, span, rule, noise, discount)
    stats = np.zeros(len(waves), DTYPE)
    decisions = np.empty((len(waves), 96), np.uint8)
    for i, (wave, pilot) in enumerate(zip(waves, pilots, strict=True)):
        if clear:
            device.reset()
        z, info = device.step(wave, pilot)
        if z.shape != (768,) or not np.isfinite(z).all() or info["residual"] > 1.05e-5:
            raise ArithmeticError("接收机未收敛或输出不合法")
        decisions[i] = np.packbits(z > 0)
        for name in ("hz", "q2", "residual"):
            stats[name][i] = info[name]
        stats["beta"][i], stats["reset"][i] = info["strength"], info["reset_probability"]
    return decisions, stats
