"""只读检查已发布的接收包和独立长录波复核摘要。"""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT/"releases/lunar_online_20261227.zip"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def test_archive_fingerprints_and_labels():
    r = read(ZIP.with_suffix(".json"))
    assert sha256(ZIP.read_bytes()).hexdigest()==r["package"]
    with ZipFile(ZIP) as z:
        meta = json.loads(z.read("manifest.json"))
        assert sorted(z.namelist())==sorted([*meta["files"],"manifest.json"])
        for name,expected in meta["files"].items():
            assert sha256(z.read(name)).hexdigest()==expected
        assert z.read("lunar_online/receiver.npz")==(
            ROOT/"docs/results/eme_transition_train01/receiver.npz").read_bytes()
        assert all(not x.endswith((".npy",".sigmf-data",".wav",".dll",".so")) for x in z.namelist())
    assert r["frames"]==1459 and r["bits"]==1120512
    results = ROOT/"docs/results"
    name = r["session"]
    natural = read(results/"eme_transition_real01/summary.json")[name]
    assert all(natural[k]==v for k,v in r["input"].items())
    arms = read(ROOT/"docs/protocols/eme_switch_real01.json")["arms"]
    with np.load(results/"eme_switch_real01"/(name+".npz"),allow_pickle=False) as f:
        expected = dict(zip(arms,f["decisions"][0],strict=True))
    expected["native"] = read(results/"eme_cpu_dev01"/(name+".json"))["results"]["native"]["decisions"]
    expected.pop("old")
    assert expected==r["decisions"]
