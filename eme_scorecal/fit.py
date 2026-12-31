"""对已交卷的训练日软值做凸优化。原始轨迹、评估软值和评估标签均不进入本模块。"""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from eme_calibrated_prior.receiver import front
from .common import CACHE, FIT, LOCK, OUT, PLAN, check, code_hash, digest, read, write
from .receiver import basis


def objective(x, scaled, design):
    """训练样本已乘上真实正负号。按会话先求四个节点的插值，避免复制逐位设计矩阵。"""
    w = x.reshape(len(scaled), design.shape[1])
    co = w @ design.T
    margin = np.einsum("ij,ijk->jk", co, scaled)
    cost = np.logaddexp(0., -margin).mean()
    slope = -expit(-margin)
    grad = np.einsum("jk,ijk->ij", slope, scaled) @ design / slope.size
    return cost, grad.ravel()


def solve(signed, design):
    check(signed.ndim == 3 and len(signed) in (1, 2) and signed.shape[1] == len(design)
          and design.shape[1] == 4 and np.allclose(design.sum(1), 1.) and
          (design >= 0.).all() and np.isfinite(signed).all(), "离线校准维度异常")
    scale = np.sqrt(np.mean(signed**2, axis=(1, 2)))
    check((scale > 0.).all(), "训练软值全为零")
    scaled = signed/scale[:, None, None]
    # 初始时每路平均分配原检测器的两倍软值。正缩放不改变单路硬判决。
    x0 = np.repeat(2.*scale/len(signed), 4)
    opts = dict(maxiter=1200, ftol=1.e-15, gtol=1.e-10, maxls=80, maxcor=20)
    res = minimize(objective, x0, args=(scaled, design), jac=True, bounds=[(0., None)]*len(x0),
                   method="L-BFGS-B", options=opts)
    f, g = objective(res.x, scaled, design)
    kkt = float(np.max(np.abs(res.x-np.maximum(0., res.x-g))))
    weights = res.x.reshape(len(signed), 4)/scale[:, None]
    check(np.isfinite(f) and np.isfinite(weights).all() and np.min(weights) >= 0.
          and np.min(weights.sum(0)) > 0. and kkt <= 1.e-6 and
          f <= objective(x0, scaled, design)[0]+1.e-10, "凸优化没有达到投影梯度要求")
    return dict(weights=weights.tolist(), nll=float(f), projected_gradient=kkt,
                iterations=int(res.nit), converged=bool(res.success))


def one_method(name):
    p = read(PLAN)
    s = read(OUT/"training.json")
    keys = list(s["rows"])
    check(keys == [r["id"] for r in read(LOCK)["items"]["training"]] and len(keys) == 33,
          "训练日校准清单异常")
    names = ["A"] if name == "A" else ["A", name]
    n, m = p["cal_frames"]*768, len(p["primary"])
    values = np.empty((len(names), len(keys)*m, n), float)
    noise = []
    for j, key in enumerate(keys):
        folder = CACHE/"training"/key
        meta = s["rows"][key]
        for i, k in enumerate(names):
            f = folder/(k+".npy")
            check(digest(f) == meta["hashes"][k], "离线软值摘要错误")
            values[i, j*m:(j+1)*m] = np.load(f, allow_pickle=False)
        noise.extend(meta["noise"])
    design = basis(np.asarray(noise), front().centers)
    single = solve(values[-1:], design)
    pair = None if name == "A" else solve(values, design)
    return name, single, pair


def fit(workers):
    result = dict(centers=list(front().centers), training=code_hash(OUT/"training.json"),
                  protocol=code_hash(LOCK), single={}, pair={})
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for name, s, pair in pool.map(one_method, read(PLAN)["base"]):
            result["single"][name] = s
            if pair is not None:
                result["pair"][name] = pair
            print(name, "投影梯度", s["projected_gradient"], flush=True)
    for k, pair in result["pair"].items():
        check(pair["nll"] <= min(result["single"][z]["nll"] for z in ("A", k))+1.e-8,
              "嵌套模型的训练目标异常")
    write(FIT, result)
