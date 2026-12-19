"""核对 Zenodo 5918529 各次实测和发射文件的对应关系，仅下载公开元数据。"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
from http.client import HTTPException
from pathlib import Path
import argparse
import json
import time
from urllib.request import urlopen
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/"artifacts/zenodo"
RECORD = "https://zenodo.org/api/records/5918529"


def fetch(url, expected=None):
    for i in range(4):
        try:
            with urlopen(url, timeout=28) as f:
                raw = f.read()
            if expected is not None and "md5:"+md5(raw).hexdigest()!=expected:
                raise ValueError("摘要不一致")
            return raw
        except (OSError, ValueError, HTTPException) as exc:
            if i==3:
                raise
            retry = exc.headers.get("Retry-After", "0") if isinstance(exc, HTTPError) else "0"
            time.sleep(max(2**i, int(retry) if retry.isdigit() else 0))


def check(item):
    name = item["key"]
    if Path(name).name!=name:
        raise ValueError("文件名不符合约定")
    local = CACHE/name
    if not local.exists():
        raw = fetch(item["links"]["self"], item["checksum"])
        local.write_bytes(raw)
    raw = local.read_bytes()
    if "md5:"+md5(raw).hexdigest()!=item["checksum"] or len(raw)!=item["size"]:
        raise ValueError("校验失败 "+name)
    fields = json.loads(raw)["global"]
    print(name, fields.get("camras:tx_file"), flush=True)
    return dict(file=name, checksum=item["checksum"], tx=fields.get("camras:tx_file"),
                sample_rate=fields.get("core:sample_rate"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    CACHE.mkdir(exist_ok=True, parents=True)
    record = CACHE/"record.json"
    if not record.exists():
        record.write_bytes(fetch(RECORD))
    items = json.loads(record.read_text(encoding="utf8"))["files"]
    relevant = [x for x in items if x["key"].startswith("camras-txrx-") and x["key"].endswith(".sigmf-meta")]
    with ThreadPoolExecutor(2) as pool:
        rows = sorted(pool.map(check, relevant), key=lambda s: s["file"])
    with target.open("x", encoding="utf8", newline="\n") as f:
        json.dump(dict(source=RECORD, sessions=rows), f, indent=2, ensure_ascii=False)
        f.write("\n")


if __name__=="__main__":
    main()
