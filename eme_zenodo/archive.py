"""只按登记的 URL 下载公开波形。续传检查字节范围并核对发布方文件摘要。"""
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from measured_eme.observations import ROOT, CACHE, digest

SPLIT = ROOT/"docs/protocols/eme_zenodo_split02.json"
CATALOG = ROOT/"docs/results/eme_zenodo_catalog01/sessions.json"
STORE = CACHE/"zenodo"


def items():
    d = json.loads(SPLIT.read_text(encoding="utf8"))
    catalog = {r["file"]:r for r in json.loads(CATALOG.read_text(encoding="utf8"))["sessions"]}
    for item in d["heldout"]:
        name = item["name"]
        if (not re.fullmatch(r"camras-txrx-2021_12_16_\d\d_\d\d_\d\d\.sigmf-data", name)
                or name[23:31]!=item["session"] or item["session"] in d["previous_development"]
                or item["url"]!="https://zenodo.org/api/records/5918529/files/"+name+"/content"
                or item["tx"]!=catalog[name[:-4]+"meta"]["tx"]):
            raise ValueError("波形来源与登记清单不一致")
        yield item


def checked(item):
    path = STORE/item["name"]
    if path.stat().st_size!=item["bytes"] or "md5:"+digest(path, "md5")!=item["checksum"]:
        raise ValueError(f"记录校验失败 {path}")
    return path


def part(url, at, stop, total):
    req = Request(url, headers={"Range": f"bytes={at}-{stop}", "Accept-Encoding": "identity"})
    with urlopen(req, timeout=90) as response:
        if response.status==206 and response.headers.get("Content-Range")==f"bytes {at}-{stop}/{total}":
            block = response.read()
            if len(block)==stop-at+1:
                return block
        elif response.status==200 and at==0:
            block = response.read(total+1)
            if len(block)==total:
                return block
    raise OSError("分段范围不一致")


def acquire(item):
    path = STORE/item["name"]
    if not path.is_file():
        temp = path.with_suffix(".sigmf-data.part")
        size = item["bytes"]
        while (at:=temp.stat().st_size if temp.is_file() else 0)<size:
            stop = min(at+16*1024*1024, size)-1
            for attempt in range(6):
                try:
                    block = part(item["url"], at, stop, size)
                    break
                except (OSError, HTTPException) as exc:
                    if attempt==5:
                        raise
                    retry = exc.headers.get("Retry-After", "") if isinstance(exc, HTTPError) else ""
                    time.sleep(max(2**attempt, int(retry) if retry.isdigit() else 0))
            with temp.open("ab") as out:
                out.write(block)
        if temp.stat().st_size!=size or "md5:"+digest(temp, "md5")!=item["checksum"]:
            raise ValueError(f"临时文件摘要不一致 {temp}")
        temp.rename(path)
    verified = checked(item)
    print(item["session"], verified.stat().st_size, flush=True)
    return verified


if __name__=="__main__":
    STORE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        paths = list(pool.map(acquire, items()))
    print(len(paths), sum(p.stat().st_size for p in paths))
