"""100 径受控实验。训练好的先验固定，仿真真值不传递给接收工作进程。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np

from eme_age import run as age
from eme_age.analysis import COUNTS
from eme_age.receiver import receive
from eme_recovery.analysis import sign_tests
from eme_transition.train import (ROOT,LAYOUT,acquisition_noise,read,digest,verify_git,
                                  git_head,write_json,reserve_seeds,finish)
from .channel import ORIGINAL,design,generate

PLAN = ROOT/"docs/protocols/eme_modelcase01.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT/"docs/results"/PLAN.stem
STORE = ROOT/"artifacts"/PLAN.stem


def manifest():
    if age.manifest()!=read(age.LOCK):
        raise ValueError("历史对照的接收模型已改变")
    paths = [PLAN,ORIGINAL,age.LOCK,ROOT/"eme_holdout/controls.py",ROOT/"eme_chirp/replay.py",
             *sorted((ROOT/"eme_modelcase").glob("*.py"))]
    return {f.relative_to(ROOT).as_posix():sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for f in paths}


def bank(p,inputs):
    if STORE.exists() or OUT.exists():
        raise FileExistsError("输入已存在")
    name = p["experiment"]
    record = reserve_seeds(ROOT,experiment=name,seeds=p["seeds"],purpose=p["purpose"],
                           details=dict(inputs=inputs,commit=git_head()))
    try:
        STORE.mkdir()
        OUT.mkdir()
        models = {}
        for key,v in design(p).items():
            path = OUT/(key+".npz")
            v.save(path)
            models[key] = digest(path)
        rows = {}
        for i,seed in enumerate(p["seeds"]):
            span = p["spans"][i%len(p["spans"])]
            stimulus,rms = generate(p,seed,span)
            label = f"case{i+1:02d}"
            path = STORE/(label+".npz")
            with path.open("xb") as f:
                np.savez(f,**stimulus)
            rows[label] = dict(seed=seed,span=span,raw_rms=rms,sha256=digest(path))
        write_json(OUT/"bank.json",dict(inputs=inputs,commit=git_head(),models=models,rows=rows))
    except BaseException as e:
        finish(record,name,"failed",repr(e))
        raise
    finish(record,name,"completed","控制实验的载荷、噪声及时间过程已登记。")


def validate(p,bits,hz,residual,noise):
    dims = (len(p["snrs"]),len(p["arms"]),p["frames"])
    if (bits.shape!=dims+(96,) or bits.dtype!=np.uint8 or hz.shape!=dims
            or residual.shape!=dims[:2] or noise.shape!=(4,) or not np.all(noise>0)
            or not all(np.isfinite(v).all() for v in (hz,residual,noise))
            or residual.max()>1.05e-5 or residual.min()<0):
        raise ValueError("控制实验记录无效")
    if not (np.array_equal(bits[:,0,:2],bits[:,1,:2]) and np.array_equal(bits[:,0,0],bits[:,2,0])):
        raise ValueError("共同前缀不一致")


def collect(pool,p,name,row):
    path = STORE/(name+".npz")
    if digest(path)!=row["sha256"]:
        raise ValueError("刺激库摘要错误")
    dest = OUT/path.name
    if dest.exists():
        return
    with np.load(path,allow_pickle=False) as f:
        tx,y,z = f["tx"],f["signal"],f["noise"]
    start = 1024*p["acquisition"]
    x = tx[start:].reshape(p["frames"],1024)
    known = x[:,LAYOUT.pilots].copy()
    jobs,noise = [],[]
    for db in p["snrs"]:
        wave = y+z*10**(-db/20.)
        n = acquisition_noise(tx[:2560],wave[:2560],581)
        noise.append(n)
        frames = wave[start:].reshape(x.shape)
        jobs.extend(pool.submit(receive,OUT/(model+".npz"),row["span"],n,arm,frames,known)
                    for model,arm in p["arms"])
    b,h,r = zip(*(j.result() for j in jobs),strict=True)
    dims = (4,len(p["arms"]),p["frames"])
    bits = np.stack(b).reshape(*dims,96)
    hz = np.array(h).reshape(dims)
    residual = np.array(r).reshape(dims[:2])
    noise = np.asarray(noise)
    validate(p,bits,hz,residual,noise)
    # 四档全部完成后才取数据位。
    wrong = bits^np.packbits(x[:,LAYOUT.data]>0,axis=1)
    temp = dest.with_suffix(".pending")
    with temp.open("wb") as file:
        np.savez_compressed(file,wrong=wrong,hz=hz,residual=residual,noise=noise)
    temp.rename(dest)
    print(name,"完成",flush=True)


def summarize(p,rows):
    archive,errors = {},[]
    for name in rows:
        path = OUT/(name+".npz")
        with np.load(path,allow_pickle=False) as f:
            wrong,hz,residual,noise = (f[k] for k in ("wrong","hz","residual","noise"))
        validate(p,wrong,hz,residual,noise)
        e = COUNTS[wrong].sum(-1,dtype=np.int16)
        archive[name] = dict(sha256=digest(path),noise=noise.tolist(),errors=e.sum(-1).tolist())
        errors.append(e)
    e = np.stack(errors)
    labels = np.array([str(r["span"]) for r in rows.values()])
    effects = {k:(e[:,:,i]-e[:,:,j]).mean((1,2))/768 for k,(i,j) in p["comparisons"].items()}
    tests = sign_tests(effects,labels)
    for r in tests.values():
        r["by_span"] = r.pop("by_date")
    return dict(rows=archive,tests=tests,bits_per_arm=int(len(rows)*4*p["frames"]*768),
                ber=(e.mean((0,1,3))/768).tolist(),
                by_snr=(e.mean((0,3))/768).tolist(),
                first=(e[...,:5].mean((0,3))/768).tolist(),
                late=(e[...,-256:].mean((0,3))/768).tolist(),
                by_span={str(h):(e[labels==str(h)].mean((0,3))/768).tolist() for h in p["spans"]})


def run(mode):
    p,inputs = read(PLAN),manifest()
    if mode=="seal":
        write_json(LOCK,inputs)
        return
    if read(LOCK)!=inputs:
        raise ValueError("控制方案有变")
    verify_git([*inputs,*read(age.LOCK),LOCK.relative_to(ROOT).as_posix()])
    if mode=="bank":
        bank(p,inputs)
        return
    saved = read(OUT/"bank.json")
    rows = saved["rows"]
    if (saved["inputs"]!=inputs or [r["seed"] for r in rows.values()]!=p["seeds"]
            or [r["span"] for r in rows.values()]!=p["spans"]*6):
        raise ValueError("已登记的输入发生变化")
    for key,v in design(p).items():
        path = OUT/(key+".npz")
        if digest(path)!=saved["models"][key]:
            raise ValueError("接收权重有变")
        model = type(v).load(path)
        for k in vars(v):
            if not np.array_equal(getattr(v,k),getattr(model,k)):
                raise ValueError("无法重建先验")
    if mode=="score":
        with ProcessPoolExecutor(4) as pool:
            for k,r in rows.items():
                collect(pool,p,k,r)
    result = summarize(p,rows)
    if inputs!=manifest():
        raise ValueError("计算期间版本改变")
    if mode=="audit":
        if result!=read(OUT/"summary.json"):
            raise ValueError("控制试验逐位复核失败")
    else:
        write_json(OUT/"summary.json",result)
    print(result["ber"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("seal","bank","score","audit"))
    run(parser.parse_args().mode)
