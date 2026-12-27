"""加载冻结的离线表，在线只传入同步观察和更新导频。"""
from eme_change.receiver import Change, Switching
from lunar_cpu.receiver import CPU


class _SwitchCPU(CPU):
    def __init__(self, projected, noise, **budget):
        super().__init__(projected, noise, **budget)
        self.joint = Switching(self.refiner.basis, projected.adjacent, self.model.freq,
                               self.frequency.base, self.model.hazard, "independent")

    def step(self, rx, pilot):
        prev = self.model.weight
        self.joint.prior = None if prev is None else prev.copy()
        try:
            return super().step(rx, pilot)
        finally:
            self.joint.prior = None


def receiver(projected, noise, *, version="reference"):
    """新会话。reference 为研究配置，native 使用完整合并版，two 为两步近似。"""
    if version=="reference":
        rule, discount = projected.parameters(noise)
        return Change(projected.model, projected.adjacent, rule, noise, discount, "independent")
    if version=="native":
        return _SwitchCPU(projected, noise)
    if version=="two":
        return _SwitchCPU(projected, noise, steps=2, rounds=2, tol=.01, spectral=True)
    raise ValueError("未知均衡预算")
