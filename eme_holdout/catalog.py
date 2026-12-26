"""从早期留存的 CAMRAS 目录快照列举剩余同规格观测。不读取任何新接收样本。"""
from datetime import datetime
import re

from eme_chirp.geometry import configuration, OUTPUT
from eme_chirp.source import TX
from eme_stockert.archive import INDEX, data
from eme_tracks.prepare import SKY, names, ROOT, digest, read, write_json

CAT = ROOT/"data/eme/remaining/selection.json"
OLD = ROOT/"docs/protocols/eme_chirp_sources01.json"
SPLIT = ROOT/"docs/protocols/eme_tracks01.json"


def used():
    early, later = read(OLD), read(SPLIT)
    return set(early["development"]+early["evaluation"]+later["training"]+later["evaluation"])


def select():
    records, omitted = {}, {}
    catalog = read(INDEX)
    for folder, day in catalog["days"].items():
        page = ROOT/"artifacts/camras_catalog"/folder/"index.html"
        if digest(page) != day["index_sha256"]:
            raise ValueError("目录快照已变化")
        sizes = {line.split('href="')[1].split('"')[0]: line.split('<td align="right">')[-1].split('<')[0].strip()
                 for line in page.read_text(encoding="utf8").splitlines() if 'href="stockert' in line}
        sky = read(SKY if folder == "2025-09-10" else OUTPUT)["table"]
        for row in day["records"]:
            if str(row["description"]).split(";")[0] != TX.split("/")[-1]:
                continue
            tag = re.search(r"\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}", row["file"])[0]
            stamp = datetime.strptime(tag, "%Y_%m_%d_%H_%M_%S").isoformat()
            if stamp in used():
                continue
            if stamp in records or stamp in omitted:
                raise ValueError("时间标记重复")
            rx = names(stamp)
            labels = [sizes.get(data(f).split("/")[-1]) for f in rx]
            item = dict(monitor=row["file"], metadata=row["sha256"], rx=rx, size_labels=labels)
            # 目录为舍入后的 MiB。排除明显不足 33 秒者，实际下载后再检查精确长度。
            if any(v is None or not v.endswith("M") or float(v[:-1]) < 31 for v in labels):
                omitted[stamp] = item
            else:
                records[stamp] = dict(**item, geometry=configuration(sky, stamp))
    return dict(base=catalog["source"], tx=TX, records=dict(sorted(records.items())),
                omitted=omitted, previous=sorted(used()))


if __name__ == "__main__":
    write_json(CAT, select())
