"""从冻结的实测统计生成接收波形。按会话分组，真实时变状态只在评分端可见。"""
from dataclasses import asdict
from hashlib import sha256

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from eme_moments.experiment import read, decode, validate
from eme_sep16.experiment import schedule
from eme_stress.wave import N, draw_path, phase, scatter
from measured_eme.blocks import Layout
from measured_eme.rates import acquisition_noise
from .receiver import receiver
from .source import OBSERVATION, GEOMETRY


def generate(seed, scene):
    rate, site, q, motion = scene
    scale = rate//10
    with np.load(OBSERVATION/"profiles.npz",allow_pickle=False) as f:
        w = f[f"{site}_{rate}_q{q}"]
    rng = np.random.default_rng(seed)
    path,hz = schedule(draw_path(rng,motion),scale)
    freq = np.arange(-32,33)*.5+rng.uniform(-.25,.25,w.shape)

    def circular(shape):
        return (rng.standard_normal(shape)+1j*rng.standard_normal(shape))/np.sqrt(2.)

    a = circular(w.shape)*np.sqrt(w)
    tx = rng.choice([-1.,1.],len(hz)+len(w)-1)
    history = sliding_window_view(tx,len(w))[:,::-1]
    clean = scatter(history,a,freq/scale,block=128 if scale==1 else 32)*phase(hz/scale)
    return (tx[len(w)-1:].reshape(-1,N),clean.reshape(-1,N),circular(len(hz)).reshape(-1,N),
            hz.reshape(-1,N)[scale:].mean(1),path)


def decide(plan,rate,estimate,rx,pilots):
    width = read(GEOMETRY)["summary"]["target"]["width"]
    rank = plan["ranks"][str(rate)]
    results = {}
    for name,kw in plan["arms"].items():
        if rate!=10 and name in ("scaled_old","raw_equal"):
            alias = "geometry" if name=="scaled_old" else "raw"
            z,d = results[alias]
            results[name] = z,d.copy()
        else:
            model = receiver(rate,estimate,width,rank,kw)
            z,d = decode(model,rx,pilots)
            d["beta"] = model.refiner.strength
            results[name] = z,d
    return results


def evaluate(plan,rate,estimate,x,y):
    layout = Layout.clusters(4)
    decisions = decide(plan,rate,estimate,y,x[:,layout.pilots].copy())
    truth = x[:,layout.data]>0
    baseline = decisions["geometry"][0]!=truth
    for z,d in decisions.values():
        wrong = z!=truth
        d["errors"] = wrong.sum(1)
        d["first"] = wrong[:,:192].sum(1)
        d["ref_only"] = (baseline & ~wrong).sum(1)
        d["arm_only"] = (wrong & ~baseline).sum(1)
    out = np.stack([d for z,d in decisions.values()])
    validate(out)
    return out


def one(plan,seed,scene):
    rate = scene[0]
    scale = rate//10
    x,clean,noise,hz,path = generate(seed,scene)
    rows,calibration = [],[]
    for db in plan["snrs"]:
        y = clean+10**(-db/20.)*noise
        n = 512*scale
        estimate = acquisition_noise(x.ravel()[:n],y.ravel()[:n],116*scale+1)
        calibration.append(dict(snr=db,estimate=estimate,rx_hash=sha256(y.tobytes()).hexdigest()))
        rows.append(evaluate(plan,rate,estimate,x[scale:],y[scale:]))
    info = dict(seed=seed,scene=scene,path=asdict(path),calibration=calibration,
                signal_power=float(np.mean(abs(clean[scale:])**2)))
    return np.stack(rows),hz,info
