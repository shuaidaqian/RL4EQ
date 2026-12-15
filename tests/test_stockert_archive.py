"""用存档清单核对公开 BPSK 元数据和日期隔离。"""
import json
from pathlib import Path

import pytest

from eme_stockert.archive import INDEX, MANIFEST, DATA, ROOT, candidates, data, local


def test_public_catalog_and_split():
    catalog = json.loads(INDEX.read_text(encoding="utf8"))
    assert sum(g["files"] for g in catalog["days"].values()) == 304
    assert all(row["description"] for g in catalog["days"].values() for row in g["records"])
    manifest = json.loads(MANIFEST.read_text(encoding="utf8"))
    assert manifest["sessions"] == list(candidates())
    assert len(manifest["files"]) == 40
    for row in catalog["days"]["2025-06-21"]["records"]:
        if "same_time" in row:
            assert row["sha256"] == manifest["files"][row["file"]]["sha256"]
    for session in manifest["sessions"]:
        for meta in [session["ref"],session["monitor"],*session["rx"]]:
            assert len(manifest["files"][meta]["sha256"]) == 64
            assert manifest["files"][data(meta)]["bytes"] % 4 == 0
    plan = json.loads((ROOT/"docs/protocols/eme_stockert_split01.json").read_text(encoding="utf8"))
    ids = plan["development"]+plan["reserved_short"]+plan["reserved_long"]
    assert sorted(ids) == sorted(r["id"] for r in candidates())
    assert len(set(ids)) == 6
    sources = json.loads((DATA/"sources.json").read_text(encoding="utf8"))["camras"]
    assert [s["id"] for s in sources if s["role"]=="train" and "2025_06_21" not in s["name"]] == plan["train_only"]


def test_catalog_rejects_path_escape():
    with pytest.raises(ValueError):
        local("2025-06-21/../foo.sigmf-meta")
    with pytest.raises(ValueError):
        data("example.bin")
    assert isinstance(local(next(candidates())["ref"]), Path)
