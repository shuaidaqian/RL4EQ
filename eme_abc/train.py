"""在模拟时变轨迹上预训练，随后在单独实测日的已知探测信道上校准。"""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np
import torch
from torch import nn
from torch.nn.functional import log_softmax

from eme_modelcase.channel import distribution
from eme_projection.prior import totals
from lunar_transition import Offline
from .common import (ROOT, PLAN, OUT, CACHE, PR, check, digest, inputs, read, save,
                     write, code_hash, head)
from .features import predict
from .prepare import sessions


def dataset(plan):
    reg = read(OUT/"training.json")
    check(reg["inputs"] == inputs(), "训练协议或实现已改变")
    features, targets = [], []
    for _, k, seed, *_ in sessions(plan):
        path = CACHE/"clips"/f"{seed}.npz"
        check(digest(path) == reg["files"][str(seed)], "训练样本有变")
        with np.load(path, allow_pickle=False) as f:
            check(tuple(f["identity"][:2]) == (seed, k), "训练片段顺序错误")
            features.append(f["features"])
            targets.append(f["target"])
    x, y = np.stack(features), np.stack(targets)
    check(x.shape == (reg["count"], 4, 100, 13) and y.min() > 0
          and np.allclose(y.sum(1), 1), "特征与监督目标无效")
    return x.reshape(-1, 100, 13), np.repeat(y, 4, axis=0)


def model(arm, width):
    if arm == "L":
        return nn.Sequential(nn.Linear(13, 1, bias=False))
    return nn.Sequential(nn.Linear(13, width), nn.SiLU(), nn.Linear(width, width),
                         nn.SiLU(), nn.Linear(width, 1, bias=False))


def export(net):
    w = {}
    for i, mod in enumerate(m for m in net if isinstance(m, nn.Linear)):
        w[f"w{i}"] = mod.weight.detach().cpu().numpy().copy()
        w[f"b{i}"] = (np.zeros(mod.out_features, np.float32) if mod.bias is None
                      else mod.bias.detach().cpu().numpy().copy())
    return w


def stage(net, z, target, ref, epochs, batch, order):
    # 百格归一化功率分布的交叉熵，所有训练样本等权。两个阶段独立初始化优化器。
    linear = len(net) == 1
    lr = .025 if linear else .003
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.1*lr)
    offset = torch.log(ref)
    trace = []
    for _ in range(epochs):
        losses = []
        for idx in torch.randperm(len(z), generator=order).split(batch):
            idx = idx.to(z.device)
            pred = log_softmax(net(z[idx]).squeeze(-1)+offset, dim=-1)
            loss = -(target[idx]*pred).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach()*len(idx))
        trace.append(float(torch.stack(losses).sum().cpu())/len(z))
        schedule.step()
    return trace


def train():
    p = read(PLAN)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    source, y = dataset(p)
    x, y = (torch.as_tensor(a, dtype=torch.float32, device=device) for a in (source, y))
    split = 4*p["simulations"]
    base = totals(Offline.load(PR).mass)[:100]
    base /= base.sum()
    prior = distribution()[2]
    trace, files = {}, {}
    key = dict(input=digest(OUT/"training.json"), code=code_hash(ROOT/"eme_abc/train.py"),
               torch=str(torch.__version__), device=device, numpy=str(np.__version__))
    if (OUT/"fit.lock.json").is_file():
        check(read(OUT/"fit.lock.json")["settings"] == key, "非同一训练版本")
    else:
        write(OUT/"fit.lock.json", dict(commit=head(), settings=key))
    for arm in p["arms"][1:]:
        exports = []
        pre = []
        trace[arm] = []
        phys = not arm.startswith("B")
        sim, measured = (prior, base) if phys else (np.ones(100)/100,)*2
        tensors = [torch.tensor(t, dtype=torch.float32, device=device) for t in (sim, measured)]
        for seed in p["initializations"]:
            torch.manual_seed(seed)
            net = model(arm, p["width"]).to(device)
            # 相同初始化、相同洗牌顺序。对 B0 与 C0 仅省去仿真阶段。
            orders = [torch.Generator().manual_seed(seed*10+i) for i in (0, 1)]
            logs = {}
            if not arm.endswith("0"):
                logs["sim"] = stage(net, x[:split], y[:split], tensors[0], p["pre_epochs"],
                                    p["batch"], orders[0])
                pre.append(export(net))
            logs["measured"] = stage(net, x[split:], y[split:], tensors[1], p["cal_epochs"],
                                     p["batch"], orders[1])
            w = export(net)
            with torch.no_grad():
                native = torch.softmax(net(x[-32:]).squeeze(-1)+tensors[1].log(), dim=-1)
            approx = predict(source[-32:], {k:v[None] for k,v in w.items()}, measured)
            err = float(np.max(np.abs(native.cpu().numpy()-approx)))
            check(err < 2.e-6, "部署前向与训练端不一致")
            exports.append(w)
            trace[arm].append(dict(loss=logs, export_max_abs=err))
            print(arm, seed, round(logs["measured"][-1], 6), flush=True)
        for tag, group in [(arm, exports), (arm+"_sim", pre)]:
            if not group:
                continue
            path = OUT/(tag+".npz")
            data = {k:np.stack([r[k] for r in group]) for k in group[0]}
            if not path.exists():
                save(path, **data)
            with np.load(path, allow_pickle=False) as f:
                check(all(np.array_equal(f[k], v) for k, v in data.items()), "训练重建差异")
            files[tag] = digest(path)
    write(OUT/"fit.json", dict(settings=key, files=files, trace=trace))


if __name__ == "__main__":
    train()
