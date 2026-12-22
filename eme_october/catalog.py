"""仅查 CAMRAS 2026 年两日公开目录及发送站描述，不读取接收波形。"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
from time import sleep
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://data.camras.nl/moon_radar_2026/"
DIR = ROOT / "data/eme/october"
CACHE = ROOT / "artifacts/eme_october"
CAT = DIR / "catalog.json"


def fetch(rel):
    if not re.fullmatch(r"[a-zA-Z0-9_./-]+", rel) or ".." in rel:
        raise ValueError("文件名异常")
    p = CACHE / rel
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        for i in range(4):
            try:
                with urlopen(BASE+rel, timeout=100) as response:
                    data = response.read()
                p.write_bytes(data)
                break
            except OSError:
                if i == 3:
                    raise
                sleep(i+1)
    return p


def links(folder):
    with urlopen(BASE+folder, timeout=30) as f:
        return [folder+s for s in re.findall(r'href="([\w.-]+\.sigmf-meta)"', f.read().decode())]


def entry(args):
    name, files = args
    body = fetch(name).read_bytes()
    st = re.search("2026_10_.._.._.._..", name)[0]
    info = json.loads(body)
    return dict(name=name, stamp=st, sha256=sha256(body).hexdigest(),
                description=info["global"].get("core:description"),
                receivers=[v for v in files if st in v and v != name])


if __name__ == "__main__":
    jobs = []
    for folder in ("2026-10-11/", "2026-10-24_eme/"):
        files = links(folder)
        jobs.extend((name, files) for name in files if "/dwingeloo_" in name)
    with ThreadPoolExecutor(3) as pool:
        records = list(pool.map(entry, jobs))
    CAT.write_text(json.dumps(dict(base=BASE, references=links("tx_signals_eme/"), records=records),
                              ensure_ascii=False, indent=2)+"\n", encoding="utf8", newline="\n")
    print(len(records))
