"""沿用两个台站与月球的几何定义，按本次实际标称载频换算。"""
from datetime import datetime

from eme_chirp.geometry import configuration, receive, PLAN, FC
from eme_moments.experiment import read, write_json
from .catalog import DIR, CAT

CARRIER = 1299650000
SKY = DIR / "geometry.json"


def selection():
    rows = []
    for row in read(CAT)["records"]:
        rx = [p for p in row["receivers"] if "/stockert_" in p]
        if len(rx) == 2 and "fzc50000" in str(row["description"]):
            stamp = datetime.strptime(row["stamp"], "%Y_%m_%d_%H_%M_%S").isoformat()
            rows.append(dict(stamp=stamp, rx=sorted(rx), tx="tx_signals_eme/"+row["description"].split(";")[0]))
    if len(rows) != 9:
        raise ValueError("预定双站记录不完整")
    return rows


if __name__ == "__main__":
    requests = []
    table = {"dwingeloo": {}, "stockert": {}}
    for a,b in (("2026-10-11 09:45","2026-10-11 09:54"),("2026-10-24 18:00","2026-10-24 20:12")):
        for site in table:
            rows, log = receive(read(PLAN),site,a,b)
            table[site].update(rows)
            requests.append(log)
    chosen = selection()
    for row in chosen:
        g = configuration(table,row["stamp"])
        for k in ("hz","slope_hz_s","span_hz"):
            g[k] *= CARRIER/FC
        row["geo"] = g
    write_json(SKY, dict(requests=requests,table=table,chosen=chosen))
    print([round(r["geo"]["span_hz"],2) for r in chosen])
