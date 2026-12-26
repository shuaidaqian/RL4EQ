"""同夜跨速率真实 BPSK 回溯。前端捕获、判决和评分严格按顺序执行。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np

from eme_geometry.law import width
from eme_repeat.capture import PLAN as REPEAT, segment, probe
from eme_zenodo.archive import CATALOG, SPLIT, STORE, items
from eme_zenodo.front import DATA, N, capture, transmitter, labels, observe, downsample, matched
from eme_transition.train import ROOT, LAYOUT, digest, git_head, paired, read, validate, verify_git, write_json
from eme_transition import benchmark as dev
from .receiver import RANK, decode

PLAN = ROOT/"docs/protocols/eme_transfer01.json"
LOCK = PLAN.with_suffix(".lock.json")
BUNDLE = ROOT/"docs/results/eme_transition_train01/receiver.npz"
OUT = ROOT/"docs/results"/PLAN.stem
HIST = ROOT/"docs/results/eme_zenodo_capture02/preflight.json"
FOLLOW = ROOT/"docs/results/eme_repeat_capture01/preflight.json"
REF = DATA/"sources.json"


def manifest():
    if dev.manifest() != read(dev.LOCK):
        raise ValueError("参考程序已变")
    paths = [PLAN, BUNDLE, HIST, FOLLOW, REF, SPLIT, REPEAT, CATALOG, dev.LOCK,
             ROOT/"data/eme/horizons/summary.json", ROOT/"eme_repeat/capture.py",
             ROOT/"lunar_eq/wide.py", ROOT/"measured_eme/recording.py",
             ROOT/"measured_eme/precursor.py", ROOT/"lunar_transition/model.py"]
    for package in ("eme_zenodo", "eme_transfer"):
        paths.extend(sorted((ROOT/package).glob("*.py")))
    def hashfile(path):
        body = path.read_bytes()
        return sha256(body if path.suffix == ".npz" else body.replace(b"\r\n", b"\n")).hexdigest()
    return {p.relative_to(ROOT).as_posix(): hashfile(p) for p in paths}


def inventory():
    files = list(items())
    for session in read(SPLIT)["previous_development"]:
        name = f"camras-txrx-2021_12_16_{session}.sigmf-data"
        row = next(row for row in read(REF)["zenodo"] if row["name"]==name)
        tx = next(r["tx"] for r in read(CATALOG)["sessions"] if r["file"] == name[:-4]+"meta")
        rate = int(tx.split("-")[-1].split("k")[0])
        files.append(dict(session=session, name=name, tx=tx, rate=rate,
                          bytes=(STORE/name).stat().st_size, checksum=row["digest"]))
    if len(set(o["session"] for o in files)) != 17 or len(files) != 17:
        raise ValueError("首段清单不完整")
    return sorted(files, key=lambda v: v["session"])


def old_capture(session, offset):
    if not offset:
        return next((x for x in read(HIST)["results"] if x["session"] == session), None)
    return next(x for x in read(FOLLOW)["rows"] if (x["session"], x["offset"])==(session, offset))


def frontend(item, offset, raw, tx, size):
    header = labels(tx, size, np.arange(N))
    data = segment(raw, offset) if offset else raw
    expected = old_capture(item["session"], offset)
    try:
        if not offset:
            info = capture(data, item["rate"], header, len(tx)//size)
        else:
            info = probe(read(REPEAT), data, item["rate"], header, len(tx)//size)
            if info["status"] != "captured":
                raise ValueError(info["status"])
    except (ArithmeticError, ValueError) as exc:
        if expected is not None and expected["status"] != "failed":
            raise ArithmeticError("与历史捕获状态不符") from exc
        return dict(status="failed", reason=str(exc)), None
    if expected is not None:
        if expected["status"] != "captured":
            raise ValueError("原失败时段异常地通过了捕获")
        check = expected if offset else expected["capture"]
        for k, value in info.items():
            if isinstance(value, (float, np.floating)):
                if not np.isclose(check[k], value, rtol=1.e-10, atol=1.e-12):
                    raise ValueError("头部估计无法重现")
            elif check[k] != value:
                raise ValueError("头部位置无法重现")
    if info["last_search"] > info["header_stop"]:
        raise ValueError("搜索超过已知头部")
    start, k, n = info["origin"], info["k"], N*(1+info["frames"])
    base = downsample(data, start, start+k*n)
    y = matched(base, k, 0, info["common_hz"], n)[N:].reshape(-1,N)/info["rms"]
    return dict(info, status="captured", receive_hash=sha256(y.tobytes()).hexdigest()), y


def decode_and_score(pool, arms, rate, span, info, y, tx, size):
    ix = np.arange(N, N*(1+len(y))).reshape(-1,N)
    pilots = labels(tx, size, ix[:, LAYOUT.pilots])
    jobs = [pool.submit(decode, BUNDLE, k, method, rate, info["noise"], span, y, pilots)
            for k, method in arms]
    results = [j.result() for j in jobs]
    # 独立进程返回所有判决后才取评分位置。
    truth = labels(tx, size, ix[:, LAYOUT.data])
    return paired(results, [k for k, _ in arms], truth), sha256(pilots.tobytes()).hexdigest()


def run(inputs):
    plan = read(PLAN)
    if any(RANK[int(r)] != v for r,v in plan["rank"].items()):
        raise ValueError("时间维数与配置不一致")
    span = width(plan["span"])
    OUT.mkdir(exist_ok=True)
    if not (OUT/"run.json").exists():
        write_json(OUT/"run.json", dict(inputs=inputs, span=span, arms=plan["arms"], commit=git_head()))
    if read(OUT/"run.json")["inputs"] != inputs:
        raise ValueError("计算中版本改变")
    rows = {}
    with ProcessPoolExecutor(2) as pool:
        for item in inventory():
            session = item["session"]
            raw = observe(item)
            tx, size = transmitter(item)
            for offset in [0, *read(REPEAT)["slots"].get(session, [])]:
                name = f"{session}_{offset:02d}"
                entry = dict(session=session, rate=item["rate"], offset=offset, checksum=item["checksum"])
                dest = OUT/(name+".npz")
                info, y = frontend(item, offset, raw, tx, size)
                row = dict(**entry, **info)
                if y is not None:
                    if not dest.exists():
                        logs, pilot_hash = decode_and_score(pool, plan["arms"], item["rate"], span,
                                                            info, y, tx, size)
                        with dest.open("xb") as f:
                            np.savez_compressed(f, data=logs, pilot_hash=pilot_hash,
                                                receive_hash=info["receive_hash"])
                    with np.load(dest, allow_pickle=False) as f:
                        logs = f["data"]
                        validate(logs)
                        if (logs.shape != (len(plan["arms"]), info["frames"]) or
                                f["receive_hash"].item() != info["receive_hash"]):
                            raise ValueError("会话不匹配")
                        row.update(sha256=digest(dest), pilot_hash=f["pilot_hash"].item(),
                                   errors=logs["errors"].sum(1).tolist())
                rows[name] = row
                print(name, row.get("errors", row["status"]), flush=True)
    if inputs != manifest() or len(rows)!=31:
        raise ValueError("接收机版本发生变化或候选时段缺失")
    write_json(OUT/"summary.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("seal", "run"))
    current = manifest()
    if parser.parse_args().mode == "seal":
        write_json(LOCK, current)
    else:
        if current != read(LOCK):
            raise ValueError("未通过锁定检查")
        verify_git([*current, LOCK.relative_to(ROOT).as_posix()])
        run(current)
