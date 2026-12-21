"""单线程、顺序回放同一长实录。仅计 step，另报整帧周期内的完成情况。"""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eme_stream.benchmark import environment, replay, summarize
from eme_stream.replay import Front, PLAN, checked, load
from eme_validation.receiver import online, training
from eme_validation.run import RULE, check, digest, git_head, read, verify_git, write_json


def main(output):
    code = Path(__file__).resolve()
    verify_git([code.relative_to(ROOT).as_posix()])
    check()
    env = environment()
    run = read(ROOT / "docs/results/eme_calibrated_real01/run.json")
    name = "11_30_02"
    session, = [s for s in load() if s["id"] == name]
    y, pilots, meta = checked(Front(session), name, read(PLAN))
    rule = read(RULE)
    output.mkdir(parents=True)
    write_json(output / "run.json", dict(commit=git_head(), script=digest(code), session=name,
               input=meta, environment=env, rule=rule, span=run["span"], warmup=8))
    arms = ["maps", "without_ep", "calibrated"]
    hashes, rows = {}, {}
    for i in range(3):
        for arm in arms[i:]+arms[:i]:
            setup = dict(rule)
            if arm == "without_ep":
                setup["rounds"] = 0
            params = training("maps" if arm == "maps" else "track", run["span"])
            config = "base" if arm == "maps" else "fit"
            dev = online(params, setup, meta["noise"], correction=config)
            replay(dev, y[:8], pilots[:8])
            dev.reset()
            trial = replay(dev, y, pilots)
            if hashes.setdefault(arm, trial["decisions"]) != trial["decisions"]:
                raise ArithmeticError("重复计时的接收判决不同")
            metrics = summarize(trial["times"], 50)
            rows.setdefault(arm, []).append(metrics)
            write_json(output / f"{arm}_{i}.json", trial)
            print(i, arm, metrics["mean"], metrics["missed"], flush=True)
    write_json(output / "summary.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/results/eme_latency01")
    main(parser.parse_args().output)
