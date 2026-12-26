"""按固定来源顺序提取、登记、回放与复核同日新增探测。"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256

from eme_chirp.extract import key
from eme_chirp.source import verify_reference
from eme_tracks.prepare import process, names
from eme_transition import benchmark as dev
from eme_transition.train import bank, evaluate, verify_git, git_head
from .catalog import ROOT, CAT, SKY, OUTPUT, INDEX, OLD, SPLIT, read, write_json, used, digest
from .controls import worker
from .analysis import summarize

PLAN = ROOT/"docs/protocols/eme_holdout01.json"
LOCK = PLAN.with_suffix(".lock.json")
FOLDER = ROOT/"docs/results/eme_holdout_tracks01"
OUT = ROOT/"docs/results"/PLAN.stem
LOCAL = ROOT/"artifacts"/FOLDER.name
STORE = ROOT/"artifacts"/PLAN.stem


def manifest():
    if dev.manifest() != read(dev.LOCK):
        raise ValueError("五日接收机或训练输入未通过锁定校验")
    paths = [CAT, SKY, OUTPUT, INDEX, OLD, SPLIT, PLAN, dev.LOCK, dev.POLICY, dev.RULE,
             ROOT/"eme_validation/analysis.py", ROOT/"eme_stockert/archive.py",
             ROOT/"eme_tracks/prepare.py", *sorted((ROOT/"eme_holdout").glob("*.py"))]
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in paths}


def selection():
    cat = read(CAT)
    items = cat["records"]
    if set(items).intersection(used()) or cat["previous"] != sorted(used()):
        raise ValueError("与旧训练或研发记录重叠")
    if any(names(stamp) != row["rx"] for stamp,row in items.items()):
        raise ValueError("收发配对不符")
    if dict(Counter(key(s)[:8] for s in items)) != read(PLAN)["dates"]:
        raise ValueError("日期组数量不完整")
    return sorted(items.items())


def extract_one(stamp, geo):
    row = process(stamp, LOCAL, True)
    if row["geo"] != geo:
        raise ValueError("星历输入变化")
    return row


def prepare(inputs):
    FOLDER.mkdir(exist_ok=True)
    LOCAL.mkdir(exist_ok=True)
    if not (FOLDER/"run.json").exists():
        write_json(FOLDER/"run.json", dict(commit=git_head(), tx=verify_reference(True), inputs=inputs))
    if read(FOLDER/"run.json")["inputs"] != inputs:
        raise ValueError("提取程序版本变化")
    failures = {}
    with ProcessPoolExecutor(2) as pool:
        tasks = {}
        for stamp, item in selection():
            dest = FOLDER/(key(stamp)+".json")
            if dest.exists():
                continue
            tasks[pool.submit(extract_one, stamp, item["geometry"])] = stamp
        for task in as_completed(tasks):
            stamp = tasks[task]
            try:
                row = task.result()
            except Exception as exc:
                failures[stamp] = repr(exc)
                print(stamp, repr(exc), flush=True)
                continue
            write_json(FOLDER/(key(stamp)+".json"), row)
            print(stamp, round(row["checks"]["gaps"]["skill"], 4), flush=True)
    if failures:
        n = len(list(FOLDER.glob("failures*.json")))
        write_json(FOLDER/f"failures{n}.json", failures)
        raise RuntimeError("保留全部预定时段，先排查未完成的提取")
    if manifest() != inputs:
        raise ValueError("运行中程序发生变动")
    sources(inputs)


def sources(inputs):
    if read(FOLDER/"run.json")["inputs"] != inputs:
        raise ValueError("存档与锁定输入不一致")
    result = []
    for stamp, item in selection():
        name = key(stamp)
        log = read(FOLDER/(name+".json"))
        if (log["stamp"] != stamp or log["geo"] != item["geometry"] or
                [v["name"] for v in log["files"]] != item["rx"] or
                log["closure"]["relative_rms"] > 1e-5):
            raise ValueError("提取结果与来源不符")
        result.append((name, LOCAL/(name+".npy"), log["trajectory_sha256"], log["geo"]["span_hz"]))
    return result


def run(mode):
    inputs = manifest()
    plan = read(PLAN)
    if mode == "seal":
        selection()
        write_json(LOCK, inputs)
        return
    if inputs != read(LOCK):
        raise ValueError("协议摘要不符")
    verify_git([*inputs, LOCK.relative_to(ROOT).as_posix()])
    if mode == "prepare":
        prepare(inputs)
        return
    records = sources(inputs)
    if mode == "bank":
        bank(plan, inputs, OUT, STORE, records)
        return
    archive = read(OUT/"bank.json")
    if archive["inputs"] != inputs or list(archive["rows"]) != [r[0] for r in records]:
        raise ValueError("刺激来源顺序异常")
    for name, _, source, span in records:
        if archive["rows"][name]["source"] != source or archive["rows"][name]["span"] != span:
            raise ValueError("刺激来源摘要改变")
    policy = {k: read(dev.POLICY)["policy"][k] for k in ("centers","discount")}
    if mode == "score":
        arms = [(k, (a, policy)) for k,a in plan["arms"]]
        with ProcessPoolExecutor(4) as pool:
            for name, row in archive["rows"].items():
                dest = OUT/(name+".npz")
                if not dest.exists():
                    evaluate(pool, plan, row, STORE/dest.name, dest, worker, arms)
    summary = summarize(OUT, plan, policy)
    if manifest() != inputs:
        raise ValueError("运行期版本改变")
    if mode == "score":
        write_json(OUT/"summary.json", summary)
    elif read(OUT/"summary.json") != summary:
        raise ValueError("逐帧重算结果与汇总不符")
    print(summary["ber"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("seal", "prepare", "bank", "score", "audit"))
    run(parser.parse_args().mode)
