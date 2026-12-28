"""在同一条实测轨迹的卷积输出上配对加入不同人工变化，噪声完全相同。"""
import numpy as np

from eme_chirp.replay import propagate
from eme_transition.train import LAYOUT,acquisition_noise
from eme_transfer.run import BUNDLE
from .receiver import receive


def delayed(plan,h,tx):
    """同一输入、另一时刻的轨迹。首 580 个符号在未评分捕获区，补齐左边界。"""
    if h.shape!=(2400,581) or not np.isfinite(h).all() or plan["acquisition"]*1024<580:
        raise ValueError("路径维数、数值或捕获长度错误")
    scale = np.sqrt((abs(h)**2).sum(1).mean())
    if not scale>0:
        raise ValueError("信道功率无效")
    return propagate(h/scale,plan["first"]+plan["lag"],np.pad(tx,(580,0)))


def variants(p,j,a,b):
    """切换从所在帧的指定符号开始，各次独立运行到块末。"""
    if a.shape!=b.shape or a.shape!=(p["length"],1024):
        raise ValueError("波形或辅助卷积长度不符")
    pos = p["onset"]*1024+p["offsets"][j]
    k = np.arange(a.size)-pos
    t = np.maximum(0,k)
    s = p["signs"][j]
    x = a.ravel()
    slope = x*np.exp(2j*np.pi*p["slope"]*s*t/50000)
    jump = x*np.exp(1j*np.pi*p["jump_pi"]*s*(k>=0))
    gain = x*np.where((k>=0)&(k<p["hold"]*1024),p["attenuation"],1.)
    angle = np.pi/2*np.minimum(t/1023,1.)
    path = np.where(k>=1023,b.ravel(),np.cos(angle)*x+np.sin(angle)*b.ravel())
    result = np.stack([x,slope,jump,gain,path]).reshape(-1,*a.shape)
    if not np.all(result.reshape(5,-1)[:,:pos]==x[:pos]):
        raise ArithmeticError("变化前输入不同")
    return result


def stimulus(plan,tx,clean,second,unit):
    start = plan["acquisition"]*1024
    dims = (len(plan["offsets"]),plan["length"],1024)
    n = int(np.prod(dims))+start
    if any(x.shape!=(n,) or not np.isfinite(x).all() for x in (tx,clean,second,unit)):
        raise ValueError("刺激长度或数值异常")
    a,b,c = (v[start:].reshape(dims) for v in (clean,second,unit))
    inputs = np.stack([variants(plan,i,x,y) for i,(x,y) in enumerate(zip(a,b,strict=True))])
    for db in plan["snrs"]:
        factor = 10**(-db/20.)
        noise = acquisition_noise(tx[:2560],clean[:2560]+factor*unit[:2560],581)
        yield noise,inputs+c[:,None]*factor


def replay(pool,p,span,tx,clean,second,unit):
    width = p["length"]
    x = tx[p["acquisition"]*1024:].reshape(-1,width,1024)
    pilots = x[:,:,LAYOUT.pilots].copy()
    records,noise = [],[]
    for n,waves in stimulus(p,tx,clean,second,unit):
        noise.append(n)
        jobs = [pool.submit(receive,BUNDLE,span,n,arm,y,pilots[j])
                for j,block in enumerate(waves) for y in block for arm in p["arms"]]
        records.extend(job.result() for job in jobs)
    # 评分位仅在所有条目交卷后读取，绝不进入接收任务。
    ref = np.packbits(x[:,:,LAYOUT.data]>0,axis=-1)
    bits,diag = (np.stack(z) for z in zip(*records,strict=True))
    shape = (len(noise),len(x),len(p["cases"]),len(p["arms"]),width)
    wrong = bits.reshape(*shape,96)^ref[None,:,None,None]
    return dict(noise=np.array(noise),wrong=wrong,diag=diag.reshape(shape))
