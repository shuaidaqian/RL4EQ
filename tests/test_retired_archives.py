"""复核历史工具分离和负结果留档，无须重训或重新抽取刺激。"""
import ast
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT/"docs/archive/retired_20261227.json"


def test_preserved_helper_sources():
    record = json.loads(REFERENCE.read_text(encoding="utf8"))
    body = (ROOT/"training/receiver_utils.py").read_text(encoding="utf8")
    funcs = {n.name:ast.get_source_segment(body,n) for n in ast.parse(body).body if isinstance(n,ast.FunctionDef)}
    assert len(record["preserved"])==8
    for key,row in record["preserved"].items():
        assert hashlib.sha256(funcs[key].encode()).hexdigest()==row["sha256"]


def test_shared_helpers_importable():
    from training import receiver_utils
    from training.pilot_transfer import _adapt_receiver_view
    from evaluation.pilot_transfer import _build_equalizer,should_accept_reward_guard
    assert _adapt_receiver_view is receiver_utils._adapt_receiver_view
    assert _build_equalizer is receiver_utils._build_equalizer
    assert should_accept_reward_guard is receiver_utils.should_accept_reward_guard


def test_retired_evidence_is_reconstructible():
    from scripts.summarize_eme_prior import MODELS, RESULTS, joint, stats
    for name,(arms,data) in zip(MODELS,joint(),strict=True):
        saved = json.loads((RESULTS/name/"paired.json").read_text(encoding="utf8"))
        assert stats(arms,data)==saved
        if name==MODELS[1]:
            for source in ("real","old"):
                assert len(data[source])==6
                for x in data[source].values():
                    e = np.moveaxis(x["errors"].astype(np.int64),-2,0)
                    assert e[arms.index("pulse")].sum()>e[arms.index("track")].sum()
