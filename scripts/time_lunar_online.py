"""对流接口进行独立计时，逐轮保留全部帧耗时并核对既有判决。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/"docs/protocols/eme_online_time01.json"
OUT = ROOT/"docs/results"/PLAN.stem
LONG = ROOT/"docs/results/eme_long01"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def release(p):
    return ROOT/"releases"/(p["release"]+".json")


def inputs(p):
    from eme_transition.train import verify_git, digest
    paths = [PLAN, release(p), release(p).with_suffix(".zip"), Path(__file__).resolve(),
             LONG/"bank.json", LONG/(p["long_stream"]["name"]+".npz"),
             ROOT/"docs/protocols/eme_long01.json", ROOT/"eme_stream/benchmark.py",
             ROOT/"docs/results/eme_transition_train01/receiver.npz"]
    for module in ("lunar_online","lunar_switching","lunar_cpu","lunar_transition","lunar_fast"):
        for suffix in ("*.py","*.cpp"):
            paths.extend(sorted((ROOT/module).glob(suffix)))
    verify_git([v.relative_to(ROOT).as_posix() for v in paths])
    return {v.relative_to(ROOT).as_posix(): digest(v) if v.suffix in (".npz",".zip")
            else sha256(v.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for v in paths}


def long_input(p):
    from eme_long.run import STORE, LAYOUT, acquisition_noise, digest
    spec = p["long_stream"]
    name = spec["name"]
    meta = read(LONG/"bank.json")["rows"][name]
    d = read(ROOT/"docs/protocols/eme_long01.json")
    k = d["snrs"].index(spec["snr"])
    if d["arms"][spec["arm"]]!=spec["mode"] or d["frames"]!=spec["frames"]:
        raise ValueError("万帧对照编号不符")
    path = STORE/(name+".npz")
    if digest(path)!=meta["sha256"]:
        raise ValueError("刺激库摘要不同")
    with np.load(path,allow_pickle=False) as f:
        tx = f["tx"]
        y = f["signal"]+f["noise"]*10**(-spec["snr"]/20.)
    n = acquisition_noise(tx[:2560],y[:2560],581)
    with np.load(LONG/path.name,allow_pickle=False) as result:
        if result["noise"][k]!=n:
            raise ValueError("捕获噪声不符")
    start = d["acquisition"]*1024
    waves = y[start:].reshape(-1,1024)
    pilots = tx[start:].reshape(-1,1024)[:,LAYOUT.pilots]
    return meta["span"],n,waves,np.ascontiguousarray(pilots)


def jobs(p):
    rec = read(release(p))
    if p["frames"]!=rec["frames"] or p["recording"]!=rec["session"]:
        raise ValueError("实录输入不符")
    for i,order in enumerate(p["order"]):
        for key in order:
            yield f"r{i+1}_{key}",key,p["frames"],rec["decisions"][key]
    s = p["long_stream"]
    index = read(ROOT/"docs/protocols/eme_long01.json")["snrs"].index(s["snr"])
    with np.load(LONG/(s["name"]+".npz"),allow_pickle=False) as f:
        ref = str(f["decisions"][index,s["arm"]])
    yield "long",s["mode"],s["frames"],ref


def metrics(times,p):
    from eme_stream.benchmark import summarize,queue
    if p["frame"]!=1024:
        raise ValueError("帧长度变化")
    m = summarize(times,p["rate_ksym_s"])
    lag = queue(times,m["period"])
    m["queue_p99"] = float(np.percentile(lag,99))
    m["missed_two"] = int((lag>2*m["period"]).sum())
    m["missed_three"] = int((lag>3*m["period"]).sum())
    return m


def summarize_archive(p,folder):
    results = {}
    used = {k:[] for k in [*p["settings"],"long"]}
    for stem,mode,n,ref in jobs(p):
        with np.load(folder/(stem+".npz"),allow_pickle=False) as f:
            t = f["ms"]
            if str(f["decisions"])!=ref or t.shape!=(n,):
                raise ValueError("判决或帧数不符")
        results[stem] = metrics(t,p)
        used["long" if stem=="long" else mode].append(t)
    pooled = {}
    for k,values in used.items():
        t = np.concatenate(values)
        part = [results[x] for x in results if x=="long" and k=="long" or x.startswith("r") and x.split("_",1)[1]==k]
        # 每条输入独立起算积压，不将上一次实验的尾部带入下一轮。
        pooled[k] = dict(frames=len(t),mean=float(t.mean()),p50=float(np.percentile(t,50)),
                         p95=float(np.percentile(t,95)),p99=float(np.percentile(t,99)),
                         maximum=float(t.max()),peak_delay=max(r["peak_delay"] for r in part),
                         **{h:sum(r[h] for r in part) for h in ("over","missed","missed_two","missed_three")})
    return dict(runs=results,pooled=pooled)


def measure(p):
    from eme_transition.train import digest,git_head,write_json
    from lunar_online import Stream
    from lunar_cpu.measure import environment,LIBRARY,recording,replay,decisions
    env = environment()
    env["binaries"][LIBRARY.name] = digest(LIBRARY)
    manifest = inputs(p)
    meta = read(release(p))
    if digest(release(p).with_suffix(".zip"))!=meta["package"]:
        raise ValueError("发布版本不符")
    _,y,pilots,hashes,_ = recording(p["recording"])
    if hashes!=meta["input"]:
        raise ValueError("录波摘要或估噪不同")
    span,n = meta["span"],hashes["noise"]
    OUT.mkdir()
    write_json(OUT/"run.json",dict(environment=env,inputs=manifest,commit=git_head(),plan=p))
    for stem,mode,count,ref in jobs(p):
        if stem=="long":
            span,n,y,pilots = long_input(p)
        tracking,budget = p["settings"][mode]
        device = Stream(span,n,tracking=tracking,budget=budget)
        replay(device,y[:p["warmup"]],pilots[:p["warmup"]])
        device.reset()
        z,_,_,t = replay(device,y,pilots)
        h = decisions(z)
        if h!=ref or device.frames!=count:
            raise ValueError(f"{stem} 判决或帧数不符")
        np.savez_compressed(OUT/(stem+".npz"),ms=t,decisions=h)
        print(stem,round(t.mean(),4),metrics(t,p)["missed"],flush=True)
    if inputs(p)!=manifest:
        raise ValueError("实验期间输入版本有变")
    write_json(OUT/"summary.json",summarize_archive(p,OUT))


def audit(p,folder=OUT):
    run = read(folder/"run.json")
    if run["plan"]!=p or run["inputs"]!=inputs(p):
        raise ValueError("本次计算与冻结输入不符")
    if read(folder/"summary.json")!=summarize_archive(p,folder):
        raise ValueError("时间归档汇总错误")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("measure","audit"))
    args = cli.parse_args()
    (measure if args.mode=="measure" else audit)(read(PLAN))
