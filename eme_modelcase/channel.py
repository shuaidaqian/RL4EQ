"""研究点一的时延功率表与研究点二的可控散射过程。"""
from dataclasses import replace
import numpy as np

from eme_chirp.replay import propagate,DENSITY
from eme_holdout.controls import C,RADIUS,TAPS,rings,weights
from eme_transfer.run import BUNDLE
from eme_transition.train import ROOT,read
from lunar_transition import Offline

ORIGINAL = ROOT/"docs/results/continual_v2_physical_mapping_20261119/audit.json"


def distribution():
    data = read(ORIGINAL)["first_point"]
    delay = np.asarray(data["delay_seconds"],float)
    level = np.asarray(data["average_path_gains_db"],float)
    samples = delay*50000
    taps = np.rint(samples).astype(int)+1
    if (level.shape!=(100,) or not np.array_equal(taps,1+5*np.arange(100))
            or not np.allclose(samples,taps-1,rtol=0,atol=1e-9)
            or not np.isfinite(level).all()):
        raise ValueError("既有时延功率输入发生变化")
    power = 10.**(level/10.)
    return delay,taps,power/power.sum()


def design(p):
    learned = Offline.load(BUNDLE)
    _,taps,power = distribution()
    background = weights("sphere")
    pdp = np.zeros(TAPS)
    pdp[taps] = power
    mix = (1-p["epsilon"])*pdp+p["epsilon"]*background.sum(1)
    cond = learned.mass/learned.mass.sum(1,keepdims=True)
    return dict(measured=learned,exponential=replace(learned,mass=background),
                model=replace(learned,mass=mix[:,None]*rings()),
                conditional=replace(learned,mass=mix[:,None]*cond))


def oscillators(delay,span,angles):
    u = delay*C/(2*RADIUS)
    return .5*span*np.sqrt(u*(2-u))[:,None]*np.cos(angles)


def synthesize(span,nodes,rays,rng):
    delay,taps,power = distribution()
    # 每个非中心环带独立抽取分层方位与初始相位。首径单独给出随机常相位。
    phase0 = 2*np.pi*rng.random()
    shape = (len(taps)-1,rays)
    angles = (2*np.pi/rays)*(np.arange(rays)+rng.random(shape))
    initial = np.exp(2j*np.pi*rng.random(shape))
    freq = oscillators(delay[1:],span,angles)
    step = np.exp(2j*np.pi*freq/DENSITY)
    result = np.zeros((nodes,TAPS),complex)
    result[:,taps[0]] = np.sqrt(power[0])*np.exp(1j*phase0)
    phase = initial.copy()
    scale = np.sqrt(power[1:]/rays)
    for i in range(nodes):
        result[i,taps[1:]] = scale*phase.sum(1)
        phase *= step
    return result


def generate(p,seed,span):
    a,b,c = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    n = (p["frames"]+p["acquisition"])*1024
    h = synthesize(span,p["nodes"],p["rays"],a)
    rms = float(np.sqrt(np.mean(np.sum(np.abs(h)**2,axis=1))))
    if p["rate"]!=50000 or not 0<rms<np.inf:
        raise ValueError("不匹配的符号速率或无效能量")
    x = b.choice([-1.,1.],size=n+TAPS-1)
    unit = (c.standard_normal(n)+1j*c.standard_normal(n))/np.sqrt(2.)
    y = propagate(h/rms,p["first"],x)
    return dict(tx=x[TAPS-1:],signal=y,noise=unit),rms
