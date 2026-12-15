"""校验双站 FITS 并按既有分箱规则生成外部评测用统计表。"""
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from measured_eme.observations import CACHE, ROOT, digest, profile

SPEC = ROOT/"docs/protocols/eme_sep16_sources01.json"
SEAL = ROOT/"data/eme/sep16/sources.json"


def obtain(url, path, expected):
    """分段校验范围，文件级 SHA256 通过后再放入本地原始数据目录。"""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        total = expected["bytes"]
        step = 4194304
        temp = path.with_suffix(".fits.download")
        with temp.open("wb") as f:
            for a in range(0, total, step):
                b = min(a+step, total)-1
                query = Request(url, headers={"Range": f"bytes={a}-{b}", "Accept-Encoding": "identity"})
                with urlopen(query, timeout=90) as response:
                    payload = response.read()
                    if (response.status!=206 or len(payload)!=b-a+1
                            or response.headers.get("Content-Range")!=f"bytes {a}-{b}/{total}"):
                        raise IOError("字节范围校验失败")
                    f.write(payload)
        if digest(temp)!=expected["sha256"]:
            raise ValueError("下载文件校验失败")
        temp.rename(path)
    if digest(path)!=expected["sha256"]:
        raise ValueError(f"原文件校验失败 {path}")


def align(values, header):
    d = header["CRVAL2"] + (np.arange(len(values))+1-header["CRPIX2"])*header["CDELT2"]
    row = values.mean(1, dtype=float)
    high = int(row.argmax())
    shift = (0 if -11<d[high]<-9 else int(np.argmin(abs(d+10.4)))-high)
    stats = dict(global_peak_ms=float(d[high]), peak_over_median=float(row[high]/np.median(row)),
                 row_shift=shift)
    return np.roll(values, shift, axis=0) if shift else values, stats


def transform(path, site, spec):
    from astropy.io import fits
    a, h = fits.getdata(path, header=True)
    expected = "STOCKERT" if site=="stockert" else "ATA"
    if (h["DATE-OBS"], h["TXSITE"], h["RXSITE"])!=(spec["date"], "DWINGELOO", expected):
        raise ValueError("输入时间或站点不匹配")
    if not np.isfinite(a).all() or a.min()<0:
        raise ValueError("强度矩阵异常")
    a, stats = align(a, h)
    report = dict(**stats, tx=h["TXSITE"], rx=h["RXSITE"], date=h["DATE-OBS"],
                  bunit=h.get("BUNIT"), shape=list(a.shape), maps={})
    out = {}
    for rate in spec["rates"]:
        for q in spec["q"]:
            key = f"{site}_{rate}_q{q}"
            w, origin, center = profile(a, h, q, rate)
            out[key] = w
            d = w.sum(1)
            report["maps"][key] = dict(reference_ms=origin, reference_hz=center,
                weight_after_1ms=float(d[rate+1:].sum()), delay90_ms=float(np.searchsorted(d.cumsum(), .9)/rate),
                rms_hz=float(np.sqrt(w.sum(0) @ (np.arange(-32, 33)/2)**2)))
    return out, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    spec = json.loads(SPEC.read_text(encoding="utf8"))
    seal = json.loads(SEAL.read_text(encoding="utf8"))
    maps, reports = {}, {}
    for site, name in spec["files"].items():
        path = CACHE/"camras"/name
        expected = seal[site]
        if args.download:
            obtain(spec["source"]+name, path, expected)
        if path.stat().st_size!=expected["bytes"] or digest(path)!=expected["sha256"]:
            raise ValueError(f"原始数据校验失败 {site}")
        result, reports[site] = transform(path, site, spec)
        maps.update(result)
        print(site, reports[site]["global_peak_ms"], reports[site]["peak_over_median"], flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output/"profiles.npz"
    with target.open("xb") as f:
        np.savez_compressed(f, **maps)
    with (args.output/"summary.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(dict(profiles_sha256=digest(target), observations=reports), f, ensure_ascii=False,
                  indent=2, allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
