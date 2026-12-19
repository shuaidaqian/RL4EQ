"""预测调权实测回放与跨版本来源校验。"""
import json
from pathlib import Path

import numpy as np

from eme_feedback.experiment import digest, summarize


def test_feedback_real():
    root = Path(__file__).resolve().parents[1]
    base = root/"docs/results/eme_feedback_dev01"
    out = base/"real"
    run = json.loads((out/"run.json").read_text(encoding="utf8"))
    plan = run["plan"]
    protocol = root/"docs/protocols/eme_feedback_dev01.json"
    assert plan == json.loads(protocol.read_text(encoding="utf8"))
    assert run["inputs"] == json.loads(protocol.with_suffix(".lock.json").read_text(encoding="utf8"))
    assert json.loads((base/"sim/status.json").read_text(encoding="utf8"))["generated"] == 0
    old = out.parent.parent/"eme_compact_dev01/frames.jsonl"
    reference = {}
    for line in old.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        reference.setdefault((row["session"], row["arm"]), []).append(row["errors"])
    sessions = json.loads((out/"real.json").read_text(encoding="utf8"))
    assert set(sessions) == set(plan["real"]["sessions"]) | {"zenodo_10", "zenodo_20", "zenodo_40"}
    for session, result in sessions.items():
        path = out/f"{session}.npz"
        assert digest(path) == result["sha256"]
        with np.load(path, allow_pickle=False) as f:
            data = f["data"]
        width = result["rate"]//10
        assert summarize(data,plan["arms"],width) == result["summary"]
        for i, arm in enumerate(plan["arms"]):
            if arm in {"online","local","light","half","full"}:
                assert list(data[i]["errors"]) == reference[session,arm]
            if arm.startswith("predict"):
                np.testing.assert_array_equal(data[i]["hz"], data[0]["hz"])
                np.testing.assert_array_equal(data[i]["q2"], data[0]["q2"])
                assert data[i]["errors"][0] == data[0]["errors"][0]
