"""分开保存接收机可用的台站几何和只供生成器使用的外部实测统计。"""
import argparse
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from eme_bridge.replay import write_json
from eme_geometry.horizons import PLAN as SITES, collect, summary
from eme_moments.experiment import ROOT, read,digest
from eme_sep16.extract import transform


PLAN = ROOT/"docs/protocols/eme_external01.json"
GEOMETRY = ROOT/"data/eme/horizons_sep11/ephemerides.json"
OBSERVATION = ROOT/"data/eme/sep11_late"


def derive():
    spec = read(SITES)
    spec["ranges"] = [["2025-09-11 08:00","2025-09-11 08:18",["dwingeloo","stockert"]]]
    spec["groups"] = {"target":["2025-09-11 08:09","stockert",1299.5]}
    spec["scope"] = "仅以观测元数据中已知的台站、日期和中心频率预先配置接收端。"
    tables = collect(spec)
    return dict(spec=spec,**tables,summary=summary(spec,tables["table"]))


def download(source, path):
    size = source["bytes"]
    part = path.with_suffix(".fits.part")
    start = part.stat().st_size if part.is_file() else 0
    while start<size:
        end = min(size,start+4194304)-1
        req = Request(source["url"],headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"})
        with urlopen(req,timeout=100) as f:
            if f.status==200 and start==0:
                data = f.read(size+1)
                if len(data)!=size:
                    raise IOError("完整文件大小不符")
            elif f.status==206 and f.headers.get("Content-Range")==f"bytes {start}-{end}/{size}":
                data = f.read(end-start+2)
                if len(data)!=end-start+1:
                    raise IOError("区块长度不符")
            else:
                raise IOError("下载范围不符")
        with part.open("ab") as out:
            out.write(data)
        start += len(data)
    if part.stat().st_size!=size:
        raise ValueError("下载文件长度异常")
    part.rename(path)


def extract(plan, output):
    source = plan["source"]
    folder = ROOT/"artifacts/camras"
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/source["url"].rsplit("/",1)[1]
    if not path.exists():
        download(source,path)
    if path.stat().st_size!=source["bytes"]:
        raise ValueError("FITS 大小不符")
    if (OBSERVATION/"summary.json").is_file() and digest(path)!=read(OBSERVATION/"summary.json")["raw_sha256"]:
        raise ValueError("FITS 内容与已归档来源不符")
    spec = dict(date=source["date"],rates=plan["rates"],q=plan["q"])
    arrays,report = transform(path,"stockert",spec)
    if report["shape"] != source["shape"]:
        raise ValueError("FITS 尺寸不符")
    output.mkdir(parents=True)
    target = output/"profiles.npz"
    with target.open("xb") as handle:
        np.savez_compressed(handle,**arrays)
    write_json(output/"summary.json",dict(source=source,raw_sha256=digest(path),
                                         profiles_sha256=digest(target),observation=report))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry",action="store_true")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    if args.geometry:
        write_json(args.output or GEOMETRY,derive())
    else:
        extract(read(PLAN),args.output or OBSERVATION)
