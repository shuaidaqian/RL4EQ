"""受约束与直接神经读出，同源预训练，同一实测日校准，无外部测试集选型。"""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import gc

import numpy as np
import torch
from torch import nn

from .data import OUT, ROOT, CACHE, PLAN, check, code_hash, digest, head, read, save, write
from .feature import DIM, SELF, apply, make

FIT = PLAN.with_name("eme_abc02_fit.json")


def pack(f):
    m = f["mean"]
    shape = m.shape
    n, a = f["noise"][:,None,None], np.arange(1,shape[1]+1)[None,:,None]
    x,z,s,g = make(m, f["var"], f["prior"], n, a)
    y = f["target"]
    wt = np.broadcast_to((1.+10.*n)**(-.5), shape)
    v = np.concatenate((x,z.real,z.imag,s[...,None],g[...,None],y.real[...,None],
                        y.imag[...,None],wt[...,None]),axis=-1)
    return v.reshape(-1,DIM+11).astype(np.float32)


def inputs(sim,device):
    d = read(OUT/"training.json")
    files = [(k, row) for k,row in d["rows"].items() if k.startswith("sim")==sim]
    step = 4*read(PLAN)["train_frames"]*581
    check(len(files)==(32 if sim else 33), "训练来源数错误")
    a = torch.empty((step*len(files), DIM+11), dtype=torch.float32, device=device)
    for j,(k,row) in enumerate(files):
        f = CACHE/"training"/(k+".npz")
        check(digest(f)==row["sha"], "输入版本不符")
        with np.load(f, allow_pickle=False) as g:
            data = pack(g)
        check(data.shape==(step,DIM+11) and np.isfinite(data).all(), "特征不合法")
        a[j*step:(j+1)*step].copy_(torch.from_numpy(data))
    return a


def net(arm,width):
    if arm=="L":
        return nn.Sequential(nn.Linear(DIM,6))
    return nn.Sequential(nn.Linear(DIM,width),nn.SiLU(),nn.Linear(width,width),
                         nn.SiLU(),nn.Linear(width,6))


def estimate(model,arm,a):
    x, zr, zi = a[:,:DIM], a[:,DIM:DIM+3], a[:,DIM+3:DIM+6]
    s,g = a[:,-5], a[:,-4]
    if arm=="S":
        x = x.clone()
        x[:,SELF:]=0.
        zr,zi=zr.clone(),zi.clone()
        zr[:,::2]=0.
        zi[:,::2]=0.
    r,i = model(x).chunk(2,1)
    u = (zr*r-zi*i).sum(-1)
    v = (zr*i+zi*r).sum(-1)
    if not arm.startswith("B"):
        u,v = zr[:,1]+g*u, zi[:,1]+g*v
    return s*u,s*v


def update(model,arm,sim,data,cfg,seed):
    lr = cfg["lr_linear"] if arm=="L" else cfg["lr_sim" if sim else "lr_cal"]
    opt = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=cfg["decay"])
    epochs = cfg["pre_epochs" if sim else "cal_epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=lr*.1)
    rng = torch.Generator(device="cpu").manual_seed(seed*10+int(sim))
    history = []
    for _ in range(epochs):
        items = []
        order = torch.randperm(len(data),generator=rng, dtype=torch.int32).to(data.device)
        for idx in order.split(cfg["batch"]):
            batch = torch.index_select(data,0,idx)
            r,i = estimate(model,arm,batch)
            sq = (batch[:,-3]-r)**2 + (batch[:,-2]-i)**2
            loss = (sq*batch[:,-1]).mean()*1000.
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            items.append(loss.detach()*len(batch))
        scheduler.step()
        history.append(float(torch.stack(items).sum().cpu())/len(data))
        check(np.isfinite(history[-1]), "损失非有限")
    return history


def export(models):
    arrays = {}
    for i,layer in enumerate(k for k,m in enumerate(models[0]) if isinstance(m,nn.Linear)):
        for pre,attr in (("w","weight"),("b","bias")):
            arrays[pre+str(i)] = np.stack([getattr(m[layer],attr).detach().cpu().numpy()
                                            for m in models])
    return arrays


def load(models, params):
    for j,model in enumerate(models):
        for i,m in enumerate(m for m in model if isinstance(m,nn.Linear)):
            with torch.no_grad():
                m.weight.copy_(torch.from_numpy(params[f"w{i}"][j]))
                m.bias.copy_(torch.from_numpy(params[f"b{i}"][j]))


def verify(models, arm, data, weights):
    a = data[:581]
    with torch.no_grad():
        ans = np.mean([r.cpu().numpy()+1j*i.cpu().numpy()
                       for r,i in [estimate(m,arm,a) for m in models]],axis=0)
    u = a.cpu().numpy()
    z = u[:,DIM:DIM+3] + 1j*u[:,DIM+3:DIM+6]
    result = apply((u[:,:DIM], z, u[:,-5], u[:,-4]), arm, weights)
    error = float(np.max(abs(ans-result)))
    check(error<2.e-6, "训练与部署计算不一致")
    return error


def run():
    p,cfg = read(PLAN),read(FIT)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    settings = {k.name:code_hash(k) for k in [PLAN, FIT, ROOT/"eme_neural/feature.py",
                                                ROOT/"eme_neural/fit.py", OUT/"training.json"]}
    settings.update(device=dev,torch=str(torch.__version__))
    lock = OUT/"fit.lock.json"
    if lock.exists():
        check(read(lock)["settings"]==settings, "训练配置改变")
    else:
        write(lock,dict(commit=head(),settings=settings))
    files = {}
    for sim in (True, False):
        data = inputs(sim,dev)
        for arm in p["arms"][1:]:
            if sim and arm.endswith("0"):
                continue
            name = arm+"_sim" if sim else arm
            path, info = OUT/f"{name}.npz", OUT/f"{name}.json"
            if info.exists():
                check(digest(path)==read(info)["hash"],"已完成的权重变更")
                files[name]=digest(path)
                continue
            models=[]
            for seed in p["starts"]:
                torch.manual_seed(seed)
                models.append(net(arm,cfg["width"]).to(dev))
            if not sim and not arm.endswith("0"):
                with np.load(OUT/f"{arm}_sim.npz", allow_pickle=False) as params:
                    load(models, dict(params))
            logs = [update(model,arm,sim,data,cfg,seed)
                    for model,seed in zip(models,p["starts"],strict=True)]
            pars = export(models)
            err = verify(models,arm,data,pars)
            if not path.exists():
                save(path,**pars)
            with np.load(path,allow_pickle=False) as f:
                check(all(np.array_equal(pars[k],f[k]) for k in pars), "权重重建不一致")
            files[name] = digest(path)
            write(info,dict(hash=files[name],loss=logs,forward_error=err))
            print(name,[round(x[-1],6) for x in logs],flush=True)
        del data
        gc.collect()
        if dev=="cuda":
            torch.cuda.empty_cache()
    write(OUT/"fit.json",dict(files=files,settings=settings))


if __name__=="__main__":
    run()
