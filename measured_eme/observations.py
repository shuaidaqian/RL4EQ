"""公开月面回波资料的下载、校验和离线统计学习。"""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from shutil import copyfileobj

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/eme/camras"
CACHE = ROOT / "artifacts"


def digest(path, algorithm="sha256"):
    with path.open("rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def files(kind, download=False):
    manifest = json.loads((DATA / "sources.json").read_text(encoding="utf8"))
    for entry in manifest[kind]:
        path = CACHE / kind / entry["name"]
        alg, expected = entry["digest"].split(":")
        if not path.exists() and download:
            path.parent.mkdir(exist_ok=True, parents=True)
            part = path.with_suffix(path.suffix + ".part")
            with urlopen(entry["url"], timeout=150) as stream, part.open("wb") as target:
                copyfileobj(stream, target)
            if digest(part, alg) != expected:
                raise ValueError(f"下载校验失败 {part}")
            part.replace(path)
        if digest(path, alg) != expected:
            raise ValueError(f"本地校验失败 {path}")
        yield entry, path


def profile(values, header, exponent, rate=10):
    """对测量强度取两种权重，按符号间隔和 0.5 Hz 分箱，先积累后扣底。"""
    if (header["CTYPE2"], header["CUNIT2"], header["CTYPE1"], header["CUNIT1"]) != (
            "DELAY", "ms", "DOPPLER", "Hz"):
        raise ValueError("FITS 坐标异常")
    def axis(i):
        return header[f"CRVAL{i}"] + (np.arange(header[f"NAXIS{i}"]) + 1
                                      - header[f"CRPIX{i}"]) * header[f"CDELT{i}"]
    d, f = axis(2), axis(1)
    if values.shape != (len(d), len(f)) or not np.isfinite(values).all() or values.min() < 0:
        raise ValueError("观测矩阵异常")
    # 此批 Stockert 文件的月面前沿在约 -10.4 ms。避开正延时处的重复峰。
    mask = (d > -11) & (d < -9)
    origin = d[mask][values[mask].mean(axis=1).argmax()]
    background = (d > 3) & (d < 9)
    floor = np.mean(values[background].astype(float)**exponent, axis=0)
    length = round(11.6*rate)+1
    taps = np.rint((d - origin) * rate).astype(int)
    rows = (taps >= 0) & (taps < length)
    excess = values[rows].astype(float)**exponent - floor
    # 采用峰附近的中心频率，隔离残余公共频移。
    center = f[np.argmax(excess[taps[rows] == 0].mean(axis=0))]
    freq = np.rint((f - center) * 2).astype(int) + 32
    if freq.min() < 0 or freq.max() > 64:
        raise ValueError("频域支撑不足")
    groups = taps[rows, None] * 65 + freq[None, :]
    weighted = np.bincount(groups.ravel(), weights=excess.ravel(), minlength=length*65)
    joint = weighted.reshape(length, 65).clip(min=0)
    if joint.sum() <= 0:
        raise ValueError("没有可用回波")
    return joint / joint.sum(), float(origin), float(center)


def extract(download=False):
    from astropy.io import fits
    maps, report = {}, []
    for entry, path in files("camras", download):
        a, h = fits.getdata(path, header=True)
        if (h["TXSITE"], h["RXSITE"]) != ("DWINGELOO", "STOCKERT"):
            raise ValueError("收发站点与协议不符")
        for q in (1, 2):
            w, d, f = profile(a, h, q)
            key = entry["id"] + f"_q{q}"
            maps[key] = w
            p = w.sum(axis=1)
            report.append(dict(key=key, role=entry["role"], date=h["DATE-OBS"],
                               reference_ms=d, reference_hz=f, bunit=h.get("BUNIT"),
                               delay90_ms=int(np.searchsorted(p.cumsum(), .9)) / 10,
                               weight_after_1ms=float(p[11:].sum()),
                               rms_hz=float(np.sqrt(w.sum(0) @ (np.arange(-32, 33)/2)**2))))
    for q in (1, 2):
        # 等权经验分布，估计样本仅取训练日期。
        train = [maps[r["key"]] for r in report if r["role"] == "train"
                 and r["key"].endswith(f"_q{q}")]
        maps[f"train_q{q}"] = np.mean(train, axis=0)
    np.savez_compressed(DATA / "maps.npz", **maps)
    (DATA / "summary.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["camras", "zenodo"])
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.kind == "camras":
        extract(args.download)
    else:
        list(files("zenodo", args.download))
