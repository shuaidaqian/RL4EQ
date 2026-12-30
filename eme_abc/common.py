"""数据入口仅指向本工作树的结果和显式指定的只读原始缓存。"""
from pathlib import Path
import hashlib
import json
import os
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs/protocols/eme_abc01.json"
OUT = ROOT / "docs/results/eme_abc01"
CACHE = ROOT / "artifacts/eme_abc01"
ARCHIVE = Path(os.environ.get("EME_ORIGINAL", ROOT)) / "artifacts"
PR = ROOT / "docs/results/eme_projection_fit01/PR.npz"
REGISTRY = ROOT / "docs/protocols/continual_v2_seed_registry.json"


def check(valid, msg):
    if not valid:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hash(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def head():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if path.exists():
        check(read(path) == obj, f"拒绝覆盖 {path}")
        return
    tmp = path.with_suffix(".part")
    tmp.write_text(data, encoding="utf-8", newline="\n")
    tmp.replace(path)


def save(path, **arrays):
    path.parent.mkdir(exist_ok=True, parents=True)
    check(not path.exists(), f"拒绝覆盖 {path}")
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def inputs():
    from eme_modelcase.channel import ORIGINAL
    files = [PLAN, ORIGINAL, ROOT / "docs/results/eme_tracks_train01/summary.json",
             *[ROOT / k for k in ("eme_modelcase/channel.py", "eme_chirp/replay.py",
                                  "eme_projection/prior.py", "eme_holdout/controls.py",
                                  "eme_abc/common.py", "eme_abc/features.py", "eme_abc/prepare.py")]]
    out = {f.relative_to(ROOT).as_posix(): code_hash(f) for f in files}
    out[str(PR.relative_to(ROOT).as_posix())] = digest(PR)
    return out
