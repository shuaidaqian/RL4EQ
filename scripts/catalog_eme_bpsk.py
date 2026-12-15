"""从 CAMRAS 公开目录按发射说明寻找可配对的 BPSK 测量，只读元数据。"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
from threading import local
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "artifacts/camras_catalog"
BASE = "https://data.camras.nl/lunar-radar/"
DATES = ("2025-06-21", "2025-09-10", "2025-09-16")
THREAD = local()


def fetch(name):
    path = CACHE / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not hasattr(THREAD, "session"):
            THREAD.session = requests.Session()
        for attempt in range(4):
            try:
                url = BASE + name.removesuffix("index.html")
                reply = THREAD.session.get(url, timeout=25)
                reply.raise_for_status()
                if name.endswith(".sigmf-meta") and b"core:" not in reply.content:
                    raise ValueError("元数据格式不符")
                path.write_bytes(reply.content)
                time.sleep(.22)
                break
            except (requests.RequestException, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    return path.read_bytes()


def headers(name):
    raw = fetch(name)
    # 部分站点的非标准附加字段不易按严格 JSON 读取。只提取描述，不解释这些字段。
    desc = re.findall(rb'"core:description"\s*:\s*"([^"]*)"',raw)
    return dict(file=name,sha256=sha256(raw).hexdigest(),
                description=desc[0].decode("utf8") if len(desc)==1 else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    summary = dict(source=BASE,days={})
    with ThreadPoolExecutor(2) as workers:
        for day in DATES:
            page = fetch(day+"/index.html")
            names = re.findall(r'href="([A-Za-z0-9_.-]+\.sigmf-meta)"',page.decode())
            tx = [n for n in names if n.startswith("dwingeloo_")]
            if not tx or len({*tx})!=len(tx):
                raise ValueError("索引为空或文件名重复")
            rows = []
            for i,h in enumerate(workers.map(headers,[day+"/"+n for n in tx]),1):
                if "bpsk" in str(h["description"]).lower():
                    stamp = re.search(r'\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}',h["file"])[0]
                    h["same_time"] = [day+"/"+n for n in names if stamp in n and n not in tx]
                    print(h,flush=True)
                rows.append(h)
                if i%30==0:
                    print(day,i,len(tx),flush=True)
            counts = Counter(str(r["description"]) for r in rows)
            summary["days"][day] = dict(index_sha256=sha256(page).hexdigest(),files=len(tx),
                                        waveform_counts=counts,records=rows)
            print(day,counts,flush=True)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open("x",encoding="utf8") as f:
        json.dump(summary,f,ensure_ascii=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
