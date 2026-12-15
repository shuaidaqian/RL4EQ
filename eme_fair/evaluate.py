"""将预先拟合的 11 组先验注入同一个 OnlineReceiver 做实测开发回放。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from measured_eme import observations
from measured_eme.blocks import Layout
from measured_eme.calibrate import CalibratedReceiver
from measured_eme.observations import DATA, ROOT, digest, files
from measured_eme.online import OnlineReceiver
from measured_eme.onset import aligned
from .priors import PROTOCOL, fit_priors


class ComparisonReceiver(OnlineReceiver):
    """只覆盖初始化，逐帧处理、标签接口和判决与当前实现相同。"""

    def __init__(self, rate, noise, priors):
        self.layout = Layout.clusters(4)
        self.model = CalibratedReceiver(self.layout, priors, "joint", noise, rate)


def score(rate, reference, wave, noise, banks):
    layout = Layout.clusters(4)
    models = {name: ComparisonReceiver(rate, noise, priors) for name, priors in banks.items()}
    rows = []
    for i, (x, y) in enumerate(zip(reference, wave, strict=True)):
        pilot = x[layout.pilots]
        decoded = {key: model.step(y, pilot) for key, model in models.items()}
        # 到此所有接收机均已完成本帧更新，再读取同一组评分位。
        labels = x[layout.data] > 0
        joint = (decoded["joint"][0] > 0) != labels
        for name, (z, diag) in decoded.items():
            errors = (z > 0) != labels
            rows.append(dict(rate=rate, frame=i, arm=name, bits=len(z), errors=int(errors.sum()),
                             joint_only_wrong=int((joint & ~errors).sum()),
                             arm_only_wrong=int((~joint & errors).sum()),
                             q2_mass=diag["q_mass"][1], hz=diag["hz"], residual=diag["residual"]))
    return rows


def summarize(rows, plan):
    result = []
    for rate in plan["rates"]:
        for name in plan["models"]:
            sub = [r for r in rows if r["rate"] == rate and r["arm"] == name]
            loss = sum(r["errors"] for r in sub)
            bits = sum(r["bits"] for r in sub)
            result.append(dict(rate=rate, arm=name, frames=len(sub), errors=loss, bits=bits,
                               ber=loss/bits, q2_mean=float(np.mean([r["q2_mass"] for r in sub])),
                               joint_only_wrong=sum(r["joint_only_wrong"] for r in sub),
                               arm_only_wrong=sum(r["arm_only_wrong"] for r in sub),
                               max_residual=max(r["residual"] for r in sub)))
    return result


def hashes():
    # 对文本统一按 LF 计算摘要，便于跨系统复核。
    source = Path(observations.__file__).parent
    files_used = [source / f"{m}.py" for m in
                  ("blocks", "calibrate", "observations", "online", "onset", "precursor",
                   "predictive", "rate_maps", "rates", "receiver", "recording")]
    text = [PROTOCOL, DATA/"sources.json", *files_used, *sorted(Path(__file__).parent.glob("*.py"))]
    return {**{p.relative_to(ROOT).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
               for p in text},
            **{p.relative_to(ROOT).as_posix(): digest(p) for p in (DATA/"maps.npz", DATA/"fast.npz")}}


def save_json(path, item):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(item, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def run(output):
    if output.exists():
        raise FileExistsError(output)
    plan = json.loads(PROTOCOL.read_text(encoding="utf8"))
    manifest = json.loads((DATA/"sources.json").read_text(encoding="utf8"))
    train = [v["id"] for v in manifest["camras"] if v["role"] == "train"]
    if (train != plan["train"] or plan["clusters"] != 4 or plan["hazard"] != .02
            or plan["weights"] != [1, 2] or plan["purpose"] != "development"):
        raise ValueError("协议与训练或在线实现不兼容")
    inputs = hashes()
    # 先建立三档全部候选并写入拟合记录，再访问开发录音。
    fits = {rate: fit_priors(rate, plan) for rate in plan["rates"]}
    output.mkdir(parents=True)
    save_json(output / "fits.json", {rate: info for rate, (_, info) in fits.items()})
    paths = {entry["name"]: path for entry, path in files("zenodo")}
    rows, sync = [], {}
    for rate, (banks, _) in fits.items():
        hit, ref, samples = aligned(paths, rate, remove_sidelobe=True)
        sync[rate] = {k: hit[k] for k in ("aligned_sample", "shift", "cfo_hz", "noise", "rms", "frames")}
        rows.extend(score(rate, ref, samples["early"], hit["noise"], banks))
        print(rate, len(rows), flush=True)
    if hashes() != inputs:
        raise RuntimeError("实验进行中输入有变更，请核对版本")
    with (output / "frames.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    save_json(output / "summary.json", dict(
        status="completed", purpose="development", protocol=plan, sync=sync, row_count=len(rows),
        hashes_sha256_lf=inputs,
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
        results=summarize(rows, plan)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
