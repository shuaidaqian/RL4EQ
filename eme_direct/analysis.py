"""两次虚拟载荷先在实测轨迹内汇总，六段轨迹只作分组描述。"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from eme_chirp.extract import key
from eme_moments.experiment import DTYPE, digest, read, validate


def verify(plan, data):
    count = plan["repeats"]
    dims = (count, len(plan["snrs"]), 2, len(plan["arms"]), plan["frames"])
    if data.shape != dims or data.dtype != DTYPE:
        raise ValueError("逐帧归档维度错误")
    validate(data)
    for i, (name, kw) in enumerate(plan["arms"].items()):
        arm = data[..., i, :]
        if not np.all(arm["beta"] == kw.get("strength", .5)):
            raise ValueError("历史参数错误")
        if name in ("post", "local", "online"):
            if arm["arm_only"][..., 0].any() or arm["ref_only"][..., 0].any():
                raise ValueError("首帧状态边界不符")
        if name in ("post", "online"):
            ref = data[..., list(plan["arms"]).index("point"), :]
            np.testing.assert_allclose(arm["hz"], ref["hz"], rtol=1e-10, atol=1e-10)
    t = plan["event_frame"]
    if not np.array_equal(data[:, :, 0, :, :t], data[:, :, 1, :, :t]):
        raise ValueError("人工变化与自然条件的共同前缀不一致")


def recovery(plan, data):
    j = plan["event_frame"]+1
    dz = data["hz"][:, :, 1]-data["hz"][:, :, 0]
    error = np.abs(dz - np.asarray(plan["delta_hz"])[:, None, None, None])
    freq = error[..., j:j+80].reshape(*error.shape[:-1], 16, 5).mean(-1)
    low = sliding_window_view(freq <= 1.5, 3, axis=-1).all(-1)
    return np.where(low.any(-1), low.argmax(-1), 14), freq


def details(plan, data):
    wait, freq = recovery(plan, data)
    a = plan["event_frame"]+1
    out = {}
    for i, name in enumerate(plan["arms"]):
        d = data[..., i, :]
        stats = {}
        for j, condition in enumerate(plan["conditions"]):
            x = d[:, :, j, :]
            e = x["errors"]/768.
            # 仅分窗，不制造独立样本。最差窗在每次、每档上单独找，再平均。
            max_ber = sliding_window_view(e, 50, axis=-1).mean(-1).max(-1)
            stats[condition] = dict(
                bits=int(e.size*768), errors=int(x["errors"].sum()),
                ref_only=int(x["ref_only"].sum()), arm_only=int(x["arm_only"].sum()),
                ber=float(e.mean()), first=float(e[..., :5].mean()), last=float(e[..., -80:].mean()),
                by_snr=e.mean((0, 2)).tolist(), by_repeat=e.mean((1, 2)).tolist(),
                eighths=e.reshape(*e.shape[:2], 8, -1).mean((0, 1, 3)).tolist(),
                worst50=float(max_ber.mean()), before=float(e[..., a-16:a-1].mean()),
                after=float(e[..., a:a+15].mean()), later=float(e[..., a+15:a+55].mean()),
                windows=e[..., a:a+80].reshape(*e.shape[:2], 16, 5).mean((0, 1, 3)).tolist())
        out[name] = dict(**stats, wait=float(wait[..., i].mean()),
                         censored=int((wait[..., i] == 14).sum()), hz_response=freq[:, :, i].mean((0, 1)).tolist())
    return out


def analyze(plan, folder):
    audit = read(folder / "audit.json")
    groups = []
    records = {}
    seeds, waveforms = [], set()
    for stamp, row in audit.items():
        path = folder / (key(stamp)+".npz")
        if digest(path) != row["sha256"]:
            raise ValueError("归档发生变化")
        with np.load(path, allow_pickle=False) as f:
            d = f["data"]
        verify(plan, d)
        groups.append(d)
        records[stamp] = details(plan, d)
        for item in row["trials"]:
            seeds.append(item["seed"])
            if not item["common_prefix"]:
                raise ValueError("前缀未核对")
            for result, db in zip(item["snrs"], plan["snrs"], strict=True):
                if result["snr"] != db or not 0 < result["noise"] < np.inf:
                    raise ValueError("信噪比或估噪无效")
                values = set(result["hashes"])
                if len(values) != 2 or waveforms & values:
                    raise ValueError("波形指纹重复")
                waveforms.update(values)
    if seeds != plan["seeds"] or len(groups)*plan["repeats"] != len(seeds):
        raise ValueError("场次与随机种子登记不符")
    by_day = {}
    for day in sorted({s[:10] for s in audit}):
        x = np.concatenate([d for stamp, d in zip(audit, groups, strict=True) if stamp[:10] == day])
        by_day[day] = dict(zip(plan["arms"], (x["errors"][:, :, 0].mean((0, 1, 3))/768.).tolist(),
                               strict=True))
    # 各轨迹次数相同，整体数值与各段平均一致。频率响应按重复编号分别减去相应人工量。
    combined = np.concatenate(groups)
    full = details(dict(plan, delta_hz=plan["delta_hz"]*len(groups)), combined)
    return dict(records=records, by_day=by_day, total=full)
