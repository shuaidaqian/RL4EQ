"""固定开发回放，禁止使用 Stockert 留出组。"""
import argparse
import json
from pathlib import Path

import numpy as np

from eme_bridge.receiver import build
from eme_bridge.replay import decode, git_head, manifest, results, score, write_json
from eme_tail.replay import development
from measured_eme.observations import ROOT
from .receiver import GuardedReceiver


def receiver(rate, noise, kw):
    if not kw.get("guard"):
        return build(rate, noise, kw)
    return GuardedReceiver(rate, noise, **{k: v for k, v in kw.items() if k!="guard"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    output = parser.parse_args().output
    protocol = ROOT/"docs/protocols/eme_guard_dev01.json"
    plan = json.loads(protocol.read_text(encoding="utf8"))
    codes = manifest(protocol, "eme_guard")
    output.mkdir(parents=True)
    write_json(output/"run.json", dict(commit=git_head(), protocol=plan, hashes=codes))
    rows = []
    with (output/"frames.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for name, rate, noise, stream in development(plan):
            bank = {k: receiver(rate, noise, kw) for k, kw in plan["arms"].items()}
            layout = bank["online"].layout
            first = np.flatnonzero(layout.data)<256
            for i, (x, y) in enumerate(stream):
                dec = decode(bank, y, x[layout.pilots])
                for stat in score(dec, x[layout.data]>0, first):
                    row = dict(session=name, rate=rate, frame=i, **stat)
                    f.write(json.dumps(row, allow_nan=False)+"\n")
                    rows.append(row)
            f.flush()
            print(name, len(rows), flush=True)
    if manifest(protocol, "eme_guard")!=codes:
        raise RuntimeError("运行时输入变更")
    write_json(output/"summary.json", dict(status="completed", purpose="development", results=results(rows)))


if __name__=="__main__":
    main()
