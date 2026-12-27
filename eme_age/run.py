"""按轨迹封存、判决和复核相同波形不同接收帧龄试验。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np

from eme_transfer.run import BUNDLE
from eme_transition import benchmark as dev
from eme_transition.train import (ROOT, LAYOUT, acquisition_noise, bank, digest, read,
                                  verify_git, write_json)
from .analysis import summarize, validate
from .receiver import receive

PLAN = ROOT/"docs/protocols/eme_age01.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT/"docs/results"/PLAN.stem
STORE = ROOT/"artifacts"/PLAN.stem


def manifest():
    if dev.manifest()!=read(dev.LOCK):
        raise ValueError("当前接收器与登记版本不同")
    files = [PLAN,dev.LOCK,BUNDLE,dev.POLICY,ROOT/"lunar_transition/model.py",
             ROOT/"eme_recovery/analysis.py",ROOT/"eme_validation/analysis.py",
             ROOT/"eme_direct/run.py",ROOT/"eme_transition/train.py",
             ROOT/"eme_bridge/receiver.py",ROOT/"eme_moments/receiver.py",
             ROOT/"eme_native/frequency.py",ROOT/"eme_predict/pilot.py",
             ROOT/"measured_eme/calibrate.py",ROOT/"eme_soft/online.py",
             *[ROOT/"eme_age"/name for name in ("__init__.py","run.py","analysis.py","receiver.py")]]
    return {f.relative_to(ROOT).as_posix():digest(f) if f==BUNDLE else
            sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for f in files}


def submit(pool,p,span,noise,signals,known):
    """向工作进程仅发送所需区间的合法接收信息。"""
    if signals.shape!=(p["windows"],64,1024) or known.shape!=(p["windows"],64,224):
        raise ValueError("每组应有 64 帧和对应的更新导频")
    jobs = {}
    for i,length in enumerate(p["ages"]):
        for j in range(len(signals)):
            for k,arm in enumerate(p["arms"]):
                jobs[j,k,i] = pool.submit(receive,BUNDLE,span,noise,arm,
                                          signals[j,-length:].copy(),known[j,-length:].copy())
    bits = np.empty((len(signals),3,93,96),np.uint8)
    hz = np.empty(bits.shape[:-1])
    residual = np.empty((len(signals),3,3))
    offsets = np.cumsum([0,*p["ages"]])
    for (j,k,i),task in jobs.items():
        select = slice(offsets[i],offsets[i+1])
        bits[j,k,select],hz[j,k,select],residual[j,k,i] = task.result()
    return bits,hz,residual


def score_waveforms(pool,p,span,tx,clean,unit):
    start = p["acquisition"]*1024
    n = start+p["frames"]*1024
    if tx.shape!=(n,) or clean.shape!=(n,) or unit.shape!=(n,) or p["frames"]!=64*p["windows"]:
        raise ValueError("总长度不符")
    dims = (p["windows"],64,1024)
    x = tx[start:].reshape(dims)
    known = x[:,:,LAYOUT.pilots].copy()
    all_output,estimates = [],[]
    for db in p["snrs"]:
        y = clean+unit*10**(-db/20.)
        noise = acquisition_noise(tx[:2560],y[:2560],581)
        estimates.append(noise)
        all_output.append(submit(pool,p,span,noise,y[start:].reshape(dims),known))
    # 所有信噪比和历史长度都判决完成后才访问数据位。
    tx_data = np.packbits(x[:,:,LAYOUT.data]>0,axis=-1)
    reference = np.concatenate([tx_data[:,-length:] for length in p["ages"]],axis=1)
    bits,hz,residual = (np.stack(items) for items in zip(*all_output,strict=True))
    result = dict(wrong=bits^reference[None,:,None],hz=hz,residual=residual,noise=np.array(estimates))
    validate(result,p)
    return result


def collect(pool,p,folder,store,rows):
    for name,item in rows.items():
        path = store/(name+".npz")
        if digest(path)!=item["sha256"]:
            raise ValueError("输入摘要错误")
        dest = folder/path.name
        if dest.exists():
            with np.load(dest,allow_pickle=False) as f:
                validate({k:f[k] for k in f.files},p)
            continue
        with np.load(path,allow_pickle=False) as f:
            result = score_waveforms(pool,p,item["span"],f["tx"],f["signal"],f["noise"])
        temp = dest.with_suffix(".pending")
        with temp.open("wb") as handle:
            np.savez_compressed(handle,**result)
        temp.rename(dest)
        print(name,"完成",flush=True)


def run(mode):
    p,inputs = read(PLAN),manifest()
    if mode=="seal":
        write_json(LOCK,inputs)
        return
    if read(LOCK)!=inputs:
        raise ValueError("方案或源码有变")
    verify_git([*inputs,LOCK.relative_to(ROOT).as_posix()])
    sources = dev.sources(p)
    if mode=="bank":
        bank(p,inputs,OUT,STORE,sources)
        return
    saved = read(OUT/"bank.json")
    rows = saved["rows"]
    if saved["inputs"]!=inputs or list(rows)!=[v[0] for v in sources]:
        raise ValueError("登记轨迹不同")
    for (k,_,h,span),seed in zip(sources,p["seeds"],strict=True):
        if (rows[k]["source"],rows[k]["seed"],rows[k]["span"])!=(h,seed,span):
            raise ValueError("来源、种子或观测几何不同")
    if mode=="score":
        with ProcessPoolExecutor(4) as pool:
            collect(pool,p,OUT,STORE,rows)
    stats = summarize(OUT,rows,p)
    if manifest()!=inputs:
        raise ValueError("执行期间版本发生变化")
    if mode=="audit":
        if read(OUT/"summary.json")!=stats:
            raise ValueError("不能重建归档")
    else:
        write_json(OUT/"summary.json",stats)
    print([k for k,v in stats["tests"].items() if v["supported"]])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["seal","bank","score","audit"])
    run(parser.parse_args().mode)
