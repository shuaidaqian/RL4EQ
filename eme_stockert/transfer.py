"""按已冻结方法单次回放保留的三次 Stockert 发射。接收工作进程不读取评分标签。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from .archive import load, ROOT, filehash
from .front import Front
from .acquire import source, RATE, FRAME, HEADER, SPS
from eme_soft.online import Setting, StreamingReceiver
from measured_eme.blocks import Layout

PLAN = ROOT/"docs/protocols/eme_stockert_transfer01.json"
LOCK = PLAN.with_suffix(".lock.json")


def snapshot():
    keys = [PLAN,ROOT/"docs/protocols/eme_stockert_split01.json",ROOT/"docs/protocols/eme_fair_dev01.json",
            *(ROOT/"data/eme/camras").glob("*.json"),ROOT/"data/eme/camras/september50.npz"]
    for folder in ("eme_stockert","eme_fair","eme_tail","eme_soft","measured_eme"):
        keys.extend(sorted((ROOT/folder).glob("*.py")))
    def code(p):
        return filehash(p) if p.suffix==".npz" else sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    return {p.relative_to(ROOT).as_posix():code(p) for p in sorted(keys)}


def encode(p,obj):
    with p.open("x",encoding="utf8",newline="\n") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")


def decode(name,config,noise,y,pilots):
    """工作进程只接收同步复样本、已知符号、估噪和公开统计。"""
    receiver = StreamingReceiver(50,noise,Setting(**config))
    decisions,stats = [],[]
    for frame,pilot in zip(y,pilots,strict=True):
        z,d = receiver.step(frame,pilot)
        decisions.append(np.packbits(z>0))
        stats.append(d)
    return name,np.stack(decisions),stats


def performance(rows):
    result = []
    for name in dict.fromkeys(r["arm"] for r in rows):
        group = [r for r in rows if r["arm"]==name]
        if [r["frame"] for r in group]!=list(range(len(group))):
            raise ValueError("记录顺序异常")
        errors = np.array([r["errors"] for r in group])
        bits = sum(r["bits"] for r in group)
        k = min(len(group),50)
        rolling = np.convolve(errors,np.ones(k,dtype=int),mode="valid")
        windows = []
        index = np.arange(len(group))*FRAME//(5*RATE)
        for segment in np.unique(index):
            part = errors[index==segment]
            windows.append(dict(start_frame=int(np.flatnonzero(index==segment)[0]),frames=len(part),
                                errors=int(part.sum()),ber=float(part.mean()/768)))
        delta = np.array([r["arm_only"]-r["online_only"] for r in group])
        result.append(dict(arm=name,frames=len(group),errors=int(errors.sum()),bits=bits,
                           ber=float(errors.sum()/bits),first_frame=int(errors[0]),saved=int(delta.sum()),
                           wins=int((delta>0).sum()),losses=int((delta<0).sum()),
                           arm_only=sum(r["arm_only"] for r in group),
                           online_only=sum(r["online_only"] for r in group),
                           worst_start=int(np.argmax(rolling)),worst_ber=float(rolling.max()/k/768),
                           max_residual=max(r["residual"] for r in group),windows=windows))
    return result


def one(session,plan,frames,folder,pool):
    front = Front(session)
    if front.frames!=frames:
        raise ValueError("实际帧数与已知发射参考长度不一致")
    layout = Layout.clusters(4)
    y = np.zeros((frames,FRAME),complex)
    known = np.zeros((frames,len(layout.pilots)))
    # 按时间处理接收前端。采样插值只使用有界邻域。缓存用于保证多臂逐样本配对。
    for i in range(frames):
        a = HEADER+i*FRAME
        y[i] = (front.block(a,FRAME)@front.weights["both"])/front.scale["both"]
        # 发射参考每个符号有 5 个相同的纯虚数样本。
        known[i] = front.tx[SPS*(a+layout.pilots),1].astype(float)/32767.
    if not np.isin(known,[-1.,1.]).all():
        raise ValueError("已知导频不符合约定")
    trace = dict(session=session["id"],frontend=front.stats,noise=front.noise["both"],
                 receive_hash=sha256(y.tobytes()).hexdigest(),pilot_hash=sha256(known.tobytes()).hexdigest())
    out = folder/session["id"]
    out.mkdir()
    encode(out/"capture.json",trace)
    jobs = [pool.submit(decode,name,kw,front.noise["both"],y,known) for name,kw in plan["arms"].items()]
    all_decisions = {}
    for job in jobs:
        name,bits,stats = job.result()
        all_decisions[name] = (np.unpackbits(bits,axis=1).astype(bool),stats)
        print(session["id"],name,"解码完成",flush=True)
    # 所有解码完成后读参考数据位。只归档统计，不发布未知位和逐位判决。
    rows = []
    with (out/"frames.jsonl").open("x",encoding="utf8",newline="\n") as f:
        for i in range(frames):
            a = HEADER+i*FRAME
            x = source(front.tx,a,a+FRAME)
            if not np.array_equal(x[layout.pilots],known[i]):
                raise ValueError("发射参考格式核对失败")
            truth = x[layout.data]>0
            ref = all_decisions["online"][0][i]!=truth
            for name,(z,d) in all_decisions.items():
                wrong = z[i]!=truth
                row = dict(session=session["id"],frame=i,arm=name,bits=len(truth),
                           errors=int(wrong.sum()),first=int(wrong[:192].sum()),
                           online_only=int((ref&~wrong).sum()),arm_only=int((wrong&~ref).sum()),**d[i])
                rows.append(row)
                f.write(json.dumps(row,allow_nan=False)+"\n")
    summary = dict(session=session["id"],row_count=len(rows),results=performance(rows))
    encode(out/"summary.json",summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal",action="store_true")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text(encoding="utf8"))
    split = json.loads((ROOT/"docs/protocols/eme_stockert_split01.json").read_text(encoding="utf8"))
    if (plan["sessions"]!=split["reserved_long"]+split["reserved_short"] or
            asdict(Setting())!=plan["default"] or [plan["training_source"]]!=split["train_only"]):
        raise ValueError("方案与冻结设置不一致")
    if args.seal:
        encode(LOCK,snapshot())
        return
    if args.output is None:
        raise ValueError("需要全新输出目录")
    locked = json.loads(LOCK.read_text(encoding="utf8"))
    if snapshot()!=locked:
        raise ValueError("代码、协议或先验已改变。复现请检出冻结提交")
    git = lambda *args: subprocess.check_output(["git",*args],cwd=ROOT).decode().strip()
    git("ls-files","--error-unmatch",LOCK.relative_to(ROOT).as_posix())
    if git("diff","HEAD","--",LOCK.relative_to(ROOT).as_posix()):
        raise ValueError("冻结清单尚未提交")
    sessions = {s["id"]:s for s in load()}
    args.output.mkdir(parents=True)
    encode(args.output/"run.json",dict(commit=git("rev-parse","HEAD"),lock=filehash(LOCK),protocol=plan))
    with ProcessPoolExecutor(3) as pool:
        output = [one(sessions[k],plan,f,args.output,pool)
                  for k,f in zip(plan["sessions"],plan["expected_frames"],strict=True)]
    if snapshot()!=locked:
        raise ValueError("运行中源码变化")
    encode(args.output/"summary.json",dict(status="completed",purpose=plan["purpose"],sessions=output))


if __name__=="__main__":
    main()
