"""按速率和会话进行相同观测下的配对比较，所有方法提交决策后才评分。"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from eme_bridge.replay import git_head, write_json
from eme_feedback.experiment import seal
from eme_native.build import LIBRARY
from eme_native.kernel import libraries
from eme_sep16.experiment import assignments, generate, ROOT, digest
from eme_stress.run import finish
from eme_tail.replay import development
from evaluation.seed_registry import reserve_seeds
from measured_eme.blocks import Layout
from measured_eme.rates import acquisition_noise

DTYPE = np.dtype([
    ("errors","<i2"), ("ref_only","<i2"), ("arm_only","<i2"), ("first","<i2"),
    ("q2","<f4"), ("hz","<f8"), ("beta","<f4"), ("reset","<f4"), ("residual","<f4")
])


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def inputs(protocol, extra=()):
    codes = seal(protocol)
    for folder in ("eme_moments",*extra):
        for p in (ROOT/folder).glob("*.py"):
            codes[p.relative_to(ROOT).as_posix()] = sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    return dict(sorted(codes.items()))


def decode(receiver, rx, pilots):
    decisions = np.empty((len(rx),768), bool)
    d = np.zeros(len(rx),DTYPE)
    for i, (y, k) in enumerate(zip(rx,pilots,strict=True)):
        z, info = receiver.step(y,k)
        if z.shape != (768,) or not np.isfinite(z).all() or info["residual"]>1.05e-5:
            raise ArithmeticError("无效均衡输出")
        decisions[i] = z>0
        for key in ("hz","q2","residual"):
            d[key][i] = info[key]
        d["beta"][i] = info.get("strength",0.)
        d["reset"][i] = info.get("reset_probability",0.)
    return decisions,d


def evaluate(factory, rate, arms, estimate, x, y):
    layout = Layout.clusters(4)
    pilot = x[:,layout.pilots].copy()
    first = np.flatnonzero(layout.data)<256
    results = [decode(factory(rate,estimate,opts),y,pilot) for opts in arms.values()]
    truth = x[:,layout.data]>0
    baseline = results[0][0]!=truth
    for z,d in results:
        wrong = z!=truth
        d["errors"] = wrong.sum(1)
        d["first"] = wrong[:,first].sum(1)
        d["ref_only"] = (baseline & ~wrong).sum(1)
        d["arm_only"] = (wrong & ~baseline).sum(1)
    return np.stack([d for _,d in results])


def one(factory, plan, seed, scene):
    rate = scene[0]
    scale = rate//10
    x, clean, noise, hz, path = generate(seed,scene)
    data, calibration = [], []
    for snr in plan["snrs"]:
        y = clean+10**(-snr/20.)*noise
        n = 512*scale
        estimate = acquisition_noise(x.ravel()[:n],y.ravel()[:n],116*scale+1)
        calibration.append(dict(snr=snr, estimate=estimate, rx_hash=sha256(y.tobytes()).hexdigest()))
        data.append(evaluate(factory, rate,plan["arms"],estimate,x[scale:],y[scale:]))
    return np.stack(data), hz, dict(seed=seed,scene=scene,path=asdict(path),calibration=calibration)


def validate(data):
    e = data["errors"]
    if (data.dtype!=DTYPE or not all(np.isfinite(data[k]).all() for k in DTYPE.names)
            or np.any(e<0) or np.any(e>768) or np.any(data["first"]>192) or np.any(data["first"]<0)
            or np.any(data["first"]>e) or np.any(data["ref_only"]<0) or np.any(data["arm_only"]<0)
            or np.any(data["residual"]>1.051e-5) or np.any(data["residual"]<0)
            or any(np.any((data[k]<0)|(data[k]>1)) for k in ("q2","beta","reset"))
            or not np.array_equal(e-e[..., :1, :], data["arm_only"]-data["ref_only"])):
        raise ValueError("逐帧配对校验失败")


def execute_real(factory, plan, folder, run):
    run = dict(run,plan={k:v for k,v in plan.items() if k!="seeds"})
    write_json(folder/"run.json",run)
    real = []
    for name,rate,noise,stream in development(plan["real"]):
        x,y = (np.stack(v) for v in zip(*list(stream),strict=True))
        data = evaluate(factory,rate,plan["arms"],noise,x,y)
        validate(data)
        target = folder/f"{name}.npz"
        np.savez_compressed(target,data=data)
        errors = data["errors"].sum(1).tolist()
        real.append(dict(name=name,rate=rate,bits=len(x)*768,sha256=digest(target),errors=errors))
        print(name,errors,flush=True)
    write_json(folder/"audit.json",real)


def execute_sim(factory, plan, folder, run, workers):
    jobs = assignments(plan)
    for rate in plan["rates"]:
        batch = [job for job in jobs if job[1][0]==rate]
        output = folder/f"r{rate}"
        output.mkdir()
        results = [None]*len(batch)
        store = ROOT/"artifacts"/plan["experiment"]
        store.mkdir(exist_ok=True,parents=True)
        with ProcessPoolExecutor(workers) as pool:
            tasks = {pool.submit(one,factory,plan,*job):i for i,job in enumerate(batch)}
            for n,task in enumerate(as_completed(tasks),1):
                i = tasks[task]
                result = task.result()
                if result[2]["seed"]!=batch[i][0]:
                    raise ValueError("会话编号不符")
                validate(result[0])
                results[i] = result
                np.savez_compressed(store/f"{batch[i][0]}.npz",data=result[0],
                                    offsets=result[1],info=json.dumps(result[2]))
                print(rate,n,len(batch),batch[i][0],flush=True)
        arrays, offsets, info = zip(*results,strict=True)
        path = output/"frames.npz"
        np.savez_compressed(path,data=np.stack(arrays),offsets=np.stack(offsets))
        write_json(output/"audit.json",dict(sha256=digest(path),sessions=info))


def run_protocol(protocol, mode, factory, analyze, workers=3, extra=()):
    plan = read(protocol)
    lock = protocol.with_suffix(".lock.json")
    codes = inputs(protocol,extra)
    if mode=="seal":
        write_json(lock,codes)
        return
    if codes!=read(lock) or mode not in ("real","sim") or workers<1:
        raise ValueError("冻结输入、模式或进程数有误")
    paths = [*codes,lock.relative_to(ROOT).as_posix()]
    subprocess.run(["git","ls-files","--error-unmatch","--",*paths],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
    subprocess.run(["git","diff","--exit-code","HEAD","--",*paths],cwd=ROOT,check=True)
    name = plan["experiment"]
    folder = ROOT/"docs/results"/name/mode
    if folder.exists():
        raise FileExistsError(folder)
    fft = Path(libraries()[0]._name)
    run = dict(commit=git_head(),plan=plan,inputs=codes,
               binaries={p.name:digest(p) for p in (LIBRARY,fft)},
               workers=1 if mode=="real" else workers,cpu=platform.processor())
    if mode=="real":
        folder.mkdir(parents=True)
        execute_real(factory,plan,folder,run)
        if codes!=inputs(protocol,extra):
            raise RuntimeError("回放期间输入被修改")
        return
    reg = reserve_seeds(ROOT,experiment=name,seeds=plan["seeds"],purpose=plan["purpose"],
                        details=dict(commit=run["commit"],protocol=protocol.name,lock=digest(lock)))
    try:
        folder.mkdir(parents=True)
        write_json(folder/"run.json",run)
        execute_sim(factory,plan,folder,run,workers)
        if codes!=inputs(protocol,extra):
            raise RuntimeError("运行时输入被修改")
        write_json(folder/"summary.json",analyze(plan,folder))
    except BaseException as exc:
        finish(reg,name,"failed",str(exc) or type(exc).__name__)
        raise
    finish(reg,name,"completed","两速率独立随机场已完成逐帧配对与审计。")


def load_rate(plan, folder, rate):
    base = folder/f"r{rate}"
    audit = read(base/"audit.json")
    jobs = [job for job in assignments(plan) if job[1][0]==rate]
    path = base/"frames.npz"
    if audit["sha256"] != digest(path):
        raise ValueError("逐帧归档摘要不符")
    with np.load(path,allow_pickle=False) as fp:
        data,hz = fp["data"],fp["offsets"]
    shape = (len(jobs),len(plan["snrs"]),len(plan["arms"]),128*(rate//10))
    if data.shape != shape or hz.shape != (shape[0],shape[-1]) or not np.isfinite(hz).all():
        raise ValueError("结果维数或频移参考不符")
    validate(data)
    hashes = set()
    for (seed,scene), item in zip(jobs,audit["sessions"],strict=True):
        if seed!=item["seed"] or scene!=tuple(item["scene"]):
            raise ValueError("会话分层与设计不一致")
        for cal,db in zip(item["calibration"],plan["snrs"],strict=True):
            key = cal["rx_hash"]
            if key in hashes or cal["snr"]!=db or not 0 < cal["estimate"] < np.inf:
                raise ValueError("波形摘要或估噪重复或无效")
            hashes.add(key)
    return data,hz,audit["sessions"]


def windows(rate, series, sessions):
    # series 的首轴是会话，末轴是帧。先在场内对多次切换等权平均。
    scale = rate//10
    events = []
    for i,run in enumerate(sessions):
        positions = run["path"]["events"]
        if len(positions) != {"fixed":0,"ramp":0,"step":1,"repeat":3}[run["scene"][-1]]:
            raise ValueError("事件数量与轨迹不符")
        if not positions:
            continue
        inside = []
        for sample in positions:
            a = sample//1024+1
            b,c = a+3*scale,a+11*scale
            if c>series.shape[-1]:
                raise ValueError("切换后的观察期不足")
            inside.append(np.stack([series[i,...,a:b].mean(-1),series[i,...,b:c].mean(-1)],axis=-1))
        events.append(np.mean(inside,axis=0))
    return np.stack(events)
