"""审核已发布的 PR 源码及独立进程留存的原始实录判决摘要，不需要外部原始文件。"""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts.package_lunar_pr import contents


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/"releases/lunar_pr_20261229.zip"
RES = ROOT/"docs/results"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def test_pr_package():
    meta = read(ARCHIVE.with_suffix(".json"))
    assert sha256(ARCHIVE.read_bytes()).hexdigest()==meta["package"]
    expected = contents()
    with ZipFile(ARCHIVE) as z:
        assert sorted(z.namelist())==sorted(expected)
        assert not any(name.endswith((".npy",".wav",".dll",".so",".sigmf-data")) for name in z.namelist())
        hashes = json.loads(z.read("manifest.json"))["files"]
        assert sorted(z.namelist())==sorted([*hashes,"manifest.json"])
        for k,digest in hashes.items():
            assert z.read(k)==expected[k] and sha256(z.read(k)).hexdigest()==digest
        assert z.read("lunar_pr/PR.npz")== (RES/"eme_projection_fit01/PR.npz").read_bytes()
        assert not any("train" in k or "archive" in k for k in z.namelist())
    assert set(meta["smoke"])=={"joint","switch","evidence"}


def test_pr_recordings():
    expected = read(RES/"eme_transition_real01/summary.json")
    span = read(RES/"eme_transition_real01/run.json")["span"]
    records = read(ARCHIVE.with_suffix(".json"))["records"]
    assert {r["session"] for r in records}==set(expected) and len(records)==6
    assert sum(r["bits"] for r in records)==1512192
    for r in records:
        k = r["session"]
        assert all(expected[k][name]==value for name,value in r["input"].items())
        assert r["span"]==span and expected[k]["frames"]==r["frames"]==r["bits"]//768
        with np.load(RES/"eme_integrated_change_real01"/(k+".npz"),allow_pickle=False) as f:
            assert r["decisions"]==dict(zip(("joint","switch","evidence"),f["decisions"][0],strict=True))
        with np.load(RES/"eme_projection_real01"/(k+".npz"),allow_pickle=False) as f:
            assert r["decisions"]["joint"]==f["decisions"][3]
