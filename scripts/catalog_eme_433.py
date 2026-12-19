"""用公开 SigMF 元数据复核 Dwingeloo 的 433.8 MHz 实验。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.catalog_zenodo_eme import fetch
from eme_bridge.replay import write_json

CACHE = ROOT/"artifacts/zenodo433"
RECORD = "https://zenodo.org/api/records/5832579"


def metadata(entry):
    name = entry["key"]
    loc = CACHE/name
    if loc.name != name:
        raise ValueError("无效元数据文件名")
    if not loc.exists():
        loc.write_bytes(fetch(entry["links"]["self"],entry["checksum"]))
    raw = loc.read_bytes()
    if "md5:"+md5(raw).hexdigest() != entry["checksum"] or len(raw)!=entry["size"]:
        raise ValueError("文件校验失败")
    g = json.loads(raw)["global"]
    return dict(name=name,checksum=entry["checksum"],description=g.get("core:description"),
                tx=g.get("camras:tx_file"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    target = parser.parse_args().output
    CACHE.mkdir(exist_ok=True,parents=True)
    catalog = CACHE/"record.json"
    if not catalog.exists():
        catalog.write_bytes(fetch(RECORD))
    items = [q for q in json.loads(catalog.read_text(encoding="utf8"))["files"]
             if q["key"].endswith(".sigmf-meta")]
    with ThreadPoolExecutor(2) as pool:
        rows = sorted(pool.map(metadata,items),key=lambda x:x["name"])
    write_json(target,dict(source=RECORD,entries=rows))


if __name__ == "__main__":
    main()
