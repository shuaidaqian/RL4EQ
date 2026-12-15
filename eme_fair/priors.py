"""离线先验只依赖训练统计和符号率，坐标均用毫秒及赫兹。"""
from itertools import product
import json

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, log_softmax, rel_entr, softmax

from measured_eme.blocks import Layout, statistics
from measured_eme.observations import DATA, ROOT
from measured_eme.receiver import HZ

PROTOCOL = ROOT / "docs/protocols/eme_fair_dev01.json"


def training(rate):
    """直接读取已分箱的三图等权平均。高速率归档中仅保留平均表。"""
    if rate not in (10, 20, 40):
        raise ValueError("不支持此符号率")
    with np.load(DATA / ("maps.npz" if rate == 10 else "fast.npz")) as maps:
        return [maps[f"train_q{q}" if rate == 10 else f"train_{rate}_q{q}"] for q in (1, 2)]


def moment_fit(mass, x, bounds, power):
    """在有限离散支撑上解指数族的矩方程。指数用一阶矩，高斯用二阶矩。"""
    sufficient = x**power
    target = mass @ sufficient

    def distribution(scale):
        return softmax(-sufficient / (power * scale**power))

    def error(scale):
        return distribution(scale) @ sufficient - target

    left, right = bounds
    if error(left) >= 0:
        scale = left
    elif error(right) <= 0:
        scale = right
    else:
        scale = brentq(error, left, right, xtol=1e-12)
    return distribution(scale), float(scale)


def objective(params, delay, mass):
    """双指数交叉熵及对 log τ₁、log τ₂、logit α 的解析梯度。"""
    scales = np.exp(params[:2])
    log_density = log_softmax(-delay[None, :] / scales[:, None], axis=1)
    alpha = expit(params[2])
    a, b = log_density + np.log([alpha, 1-alpha])[:, None]
    log_mix = np.logaddexp(a, b)
    # 每列是一个时延箱，先验输入质量总和为一。
    responsibility = np.exp(np.stack((a, b)) - log_mix)
    centers = np.exp(log_density) @ delay
    grad_tau = -(responsibility * (delay - centers[:, None])) @ mass / scales
    grad_alpha = alpha - responsibility[0] @ mass
    return -mass @ log_mix, np.r_[grad_tau, grad_alpha]


def double_fit(mass, delay, single_tau, spec):
    bounds = [tuple(np.log(spec["tau_ms"]))] * 2 + [tuple(spec["logit_bounds"])]
    # 退化解可确保模型族至少包含最佳单指数。
    initial = np.array([np.log(single_tau), np.log(single_tau), 0.])
    best = (objective(initial, delay, mass)[0], initial)
    converged = 0
    for small, large in product(spec["starts_short_ms"], spec["starts_long_ms"]):
        res = minimize(objective, np.array([np.log(small), np.log(large), 0.]),
                       args=(delay, mass), jac=True, bounds=bounds, method="L-BFGS-B",
                       options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 500})
        if res.success and np.isfinite(res.fun):
            converged += 1
            if res.fun < best[0]:
                best = (res.fun, res.x)
    if not converged:
        raise ArithmeticError("双指数各起点均未收敛")
    t1, t2 = np.exp(best[1][:2])
    alpha = expit(best[1][2])
    if t1 > t2:
        t1, t2, alpha = t2, t1, 1-alpha
    mixture = alpha*softmax(-delay/t1) + (1-alpha)*softmax(-delay/t2)
    return mixture, dict(short_ms=float(t1), long_ms=float(t2),
                         short_mass=float(alpha), converged=converged)


def coverage(rate):
    """每个时延在当前帧导频时刻能看到多少个已知输入。"""
    places = Layout.clusters(4).pilots
    length = round(11.6*rate) + 1
    diff = places[:, None] - places[None, :]
    counts = np.bincount(diff[diff >= 0], minlength=length)[:length]
    visible = np.flatnonzero(counts)
    intervals = np.split(visible, np.flatnonzero(np.diff(visible) > 1) + 1)
    return counts, dict(taps=length, visible_taps=len(visible),
                        visible_closed=[[int(g[0]), int(g[-1])] for g in intervals],
                        occurrences=counts.tolist())


def discrepancy(empirical, model):
    return dict(kl_nats=float(rel_entr(empirical, model).sum().clip(min=0.)),
                total_variation=float(np.sum(abs(empirical-model)) / 2))


def fit_table(w, rate, spec):
    counts, _ = coverage(rate)
    if (w.shape != (len(counts), len(HZ)) or not np.isfinite(w).all()
            or w.min() < 0 or not np.isclose(w.sum(), 1., atol=1e-12, rtol=0.)):
        raise ValueError("输入表必须是与速率相符的非负归一化联合权重")
    p, g = w.sum(1), w.sum(0)
    delay = np.arange(len(p)) / rate
    single, tau = moment_fit(p, delay, spec["tau_ms"], 1)
    double, mix = double_fit(p, delay, tau, spec)
    gauss, sigma = moment_fit(g, HZ, spec["sigma_hz"], 2)
    pdp = dict(single=single, double=double, marginal=p)
    spectra = dict(fixed=softmax(-.5*(HZ/2)**2), gauss=gauss, empirical=g)
    banks = {"hand": statistics(w, "exp"), "joint": w}
    for a, b in product(pdp, spectra):
        name = "product" if a == "marginal" and b == "empirical" else f"{a}_{b}"
        banks[name] = np.outer(pdp[a], spectra[b])
    report = dict(single_ms=tau, double=mix, sigma_hz=sigma,
                  delay={name: dict(**discrepancy(p, f), invisible_mass=float(f[counts == 0].sum()))
                         for name, f in pdp.items()},
                  spectrum={name: discrepancy(g, f) for name, f in spectra.items()},
                  mutual_information_nats=discrepancy(w, banks["product"])["kl_nats"])
    return banks, report


def fit_priors(rate, plan=None):
    """按同一协议生成两种强度解释下的全部候选，不访问实测接收文件。"""
    if plan is None:
        plan = json.loads(PROTOCOL.read_text(encoding="utf8"))
    candidates = {name: [] for name in plan["models"]}
    record = {}
    for q, w in zip((1, 2), training(rate), strict=True):
        bank, record[f"q{q}"] = fit_table(w, rate, plan["fit"])
        if bank.keys() != candidates.keys():
            raise ValueError("待评估的方法与协议不符")
        for name in candidates:
            candidates[name].append(bank[name])
    return candidates, dict(coverage=coverage(rate)[1], fits=record)
