"""下载并核对 CAMRAS 月面 BPSK 实测与对应发射参考。只将文件清单写入仓库。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
from shutil import copyfileobj
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/"artifacts/stockert"
DATA = ROOT/"data/eme/camras"
BASE = "https://data.camras.nl/lunar-radar/"
INDEX = DATA/"bpsk_catalog.json"
MANIFEST = DATA/"stockert.json"


def filehash(path, method="sha256"):
    with path.open("rb") as f:
        return hashlib.file_digest(f, method).hexdigest()


def candidates():
    days = json.loads(INDEX.read_text(encoding="utf8"))["days"]
    for day in days.values():
        for r in day["records"]:
            ref = str(r["description"]).split(";")[0]
            if not ref.startswith("bpsk-"):
                continue
            if not re.fullmatch(r'bpsk-[\d.-]+\.sigmf-meta',ref):
                raise ValueError("发射参考文件名格式异常")
            rx = sorted(n for n in r["same_time"] if "stockert" in n)
            if len(rx)!=2 or ".chan0." not in rx[0] or ".chan1." not in rx[1]:
                raise ValueError("未找到同一时刻的两路接收元数据")
            stamp = re.search(r'\d{4}_\d{2}_\d{2}_(\d{2}_\d{2}_\d{2})',r["file"])[1]
            yield dict(id=stamp,ref="tx_signals/"+ref,monitor=r["file"],rx=rx)


def local(path):
    if not re.fullmatch(r"(?:tx_signals|2025-\d\d-\d\d)/[A-Za-z0-9_.-]+\.sigmf-(?:meta|data)",path):
        raise ValueError(f"清单路径无效 {path}")
    return ARCHIVE/path


def acquire(name,download,expected=None):
    path = local(name)
    if not path.exists() and download:
        path.parent.mkdir(exist_ok=True,parents=True)
        temporary = path.with_suffix(path.suffix+".part")
        for attempt in range(4):
            try:
                with urlopen(BASE+name, timeout=100) as response, temporary.open("wb") as f:
                    copyfileobj(response, f, length=256*1024)
                    size = int(response.headers.get("Content-Length", f.tell()))
                if temporary.stat().st_size!=size:
                    raise OSError("传输长度不一致")
                if expected is not None and filehash(temporary)!=expected["sha256"]:
                    raise ValueError(f"来源摘要不符 {name}")
                if name.endswith("-meta"):
                    json.loads(temporary.read_bytes())
                temporary.replace(path)
                break
            except (OSError,ValueError):
                if attempt==3:
                    raise
                time.sleep(2**attempt)
    info = dict(sha256=filehash(path),bytes=path.stat().st_size)
    if expected and expected!=info:
        raise ValueError(f"文件校验失败 {path}")
    return info


def data(name):
    if not name.endswith("-meta"):
        raise ValueError(name)
    return name[:-4]+"data"


def load(download=False,init=False):
    sessions = list(candidates())
    expected = {}
    if init:
        if MANIFEST.exists():
            raise FileExistsError(MANIFEST)
    else:
        existing = json.loads(MANIFEST.read_text(encoding="utf8"))
        expected = existing["files"]
        if sessions!=existing["sessions"]:
            raise ValueError("元数据清单与存档不一致")
    meta = sorted({m for s in sessions for m in [s["monitor"],s["ref"],*s["rx"]]})
    names = meta+[data(m) for m in meta]
    if not init and set(expected)!=set(names):
        raise ValueError("文件列表不完整")
    with ThreadPoolExecutor(2) as pool:
        results = pool.map(lambda n:acquire(n,download,expected.get(n)),names)
        checksums = dict(zip(names,results,strict=True))
    for name in meta:
        m = json.loads(local(name).read_bytes())["global"]
        samples = local(data(name))
        if m["core:datatype"]!="ci16_le" or m["core:sample_rate"]!=250000 or samples.stat().st_size%4:
            raise ValueError(name)
        if "core:sha512" in m and filehash(samples,"sha512")!=m["core:sha512"]:
            raise ValueError(f"来源 SHA512 不匹配 {samples}")
    for session in sessions:
        description = Path(session["ref"]).name
        for m in (session["monitor"], *session["rx"]):
            record = json.loads(local(m).read_bytes())
            if (record["global"]["core:description"].split(";")[0]!=description
                    or record["captures"][0]["core:frequency"]!=1299500000):
                raise ValueError(f"记录描述与发射参考不符 {m}")
    if init:
        result = dict(base=BASE,sessions=sessions,files=checksums)
        with MANIFEST.open("x",encoding="utf8") as f:
            json.dump(result,f,indent=2,ensure_ascii=False)
            f.write("\n")
    return sessions


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download",action="store_true")
    parser.add_argument("--init",action="store_true")
    args = parser.parse_args()
    print([s["id"] for s in load(args.download,args.init)])
