"""在完全相同的训练监督上对齐每一步优化，直接求解所有仿射参数。"""
import gc
import numpy as np

from eme_neural.fit import FIT, DIM, torch, inputs, pack, net, update, verify, export
from eme_neural.feature import apply
from .common import (ROOT, PLAN, STUDY, OUT, SECOND, FIRST_CACHE, check, read, write, digest,
                     save, head, hashes)


def design(a):
    """行顺序为左、中、右，各 13 特征和截距。复标量系数不施加共轭。"""
    a=np.asarray(a,np.float64)
    s,g=a[:,-5],a[:,-4]
    z=a[:,DIM:DIM+3]+1j*a[:,DIM+3:DIM+6]
    x=np.column_stack((a[:,:DIM],np.ones(len(a))))
    u=(s*g)[:,None]*z
    f=(u[:,:,None]*x[:,None,:]).reshape(len(a),-1)
    target=a[:,-3]+1j*a[:,-2]-s*z[:,1]
    return f,target,a[:,-1]


def params(coef):
    q=coef.reshape(3,DIM+1)
    w=np.concatenate([q.real,q.imag],axis=0)
    return {"w0":w[None,:,:-1].copy(),"b0":w[None,:,-1].copy()}


def solve():
    # 只在训练端读取校准目标。逐块积累复数正规矩阵，内存与时段数无关。
    n=3*(DIM+1)
    gram=np.zeros((n,n),complex)
    rhs=np.zeros(n,complex)
    loss=0.
    count=0
    for k,row in read(SECOND/"training.json")["rows"].items():
        if k.startswith("sim"):
            continue
        path=FIRST_CACHE/"training"/(k+".npz")
        check(digest(path)==row["sha"],"训练来源有变")
        with np.load(path,allow_pickle=False) as d:
            a=pack(d)
        for i in range(0,len(a),16384):
            f,v,wt=design(a[i:i+16384])
            gram+=f.conj().T@(wt[:,None]*f)
            rhs+=f.conj().T@(wt*v)
            loss+=np.vdot(v,wt*v).real
            count+=len(v)
    check(count==33*96*4*581, "校准样本不全")
    coef,_,rank,sv=np.linalg.lstsq(gram,rhs,rcond=1.e-10)
    normal=float(np.linalg.norm(gram@coef-rhs)/np.linalg.norm(rhs))
    after=loss-2*np.vdot(coef,rhs).real+np.vdot(coef,gram@coef).real
    check(0<after<=loss and normal<1.e-5 and rank>0, "仿射解无效")
    p=params(coef)
    u=a[:581].astype(float)
    f,_,_=design(u)
    z=u[:,DIM:DIM+3]+1j*u[:,DIM+3:DIM+6]
    got=apply((u[:,:DIM],z,u[:,-5],u[:,-4]),"F",p)
    err=float(max(abs(got-(u[:,-5]*z[:,1]+f@coef))))
    check(err<1.e-10,"离线仿射解与部署不一致")
    stats=dict(rows=count,rank=int(rank),singular=sv.tolist(),normal=normal,forward_error=err,
               initial_loss=float(loss/count),fitted_loss=float(after/count))
    return p,stats


def slim(data):
    check(len(data)%33==0,"前阶段训练行数无法对齐")
    return data.reshape(-1,33,data.shape[-1])[:,:32].reshape(-1,data.shape[-1])


def fit_all():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    dev="cuda" if torch.cuda.is_available() else "cpu"
    p,cfg=read(STUDY),read(FIT)
    source=read(SECOND/"fit.json")["settings"]
    files=[PLAN,STUDY,FIT,SECOND/"fit.json",SECOND/"training.json",
           ROOT/"eme_neural/fit.py", ROOT/"eme_neural/feature.py",
           ROOT/"eme_transfercheck/fit.py",ROOT/"eme_transfercheck/common.py"]
    hs=hashes(files)
    for path in (STUDY,FIT,SECOND/"training.json",ROOT/"eme_neural/fit.py",
                 ROOT/"eme_neural/feature.py"):
        check(hs[path.relative_to(ROOT).as_posix()]==source[path.name],"第二轮参数改变")
    check((dev,str(torch.__version__))==(source["device"],source["torch"]),"训练设备改变")
    lock=OUT/"fit.lock.json"
    if lock.exists():
        check(read(lock)["files"]==hs,"补充训练实现变更")
    else:
        write(lock,dict(commit=head(),files=hs))
    files={}
    if not (OUT/"F.json").exists():
        pars,record=solve()
        archive("F",pars,record)
        print("仿射秩",record["rank"],"相对残差",record["normal"],flush=True)
    data=inputs(False,dev)
    early=slim(data)
    check(len(early)==p["n_sim"]*p["train_frames"]*4*581,"前阶段数量不等")
    for name in ("BR","CR"):
        if (OUT/(name+".json")).exists():
            continue
        arm=name[0]
        models=[]
        logs=[]
        for seed in p["starts"]:
            torch.manual_seed(seed)
            m=net(arm,cfg["width"]).to(dev)
            pre=update(m,arm,True,early,cfg,seed)
            cal=update(m,arm,False,data,cfg,seed)
            models.append(m)
            logs.append([pre,cal])
        w=export(models)
        err=verify(models,name,data,w)
        archive(name,w,dict(loss=logs,forward_error=err,
                           rows=[len(early),len(data)],steps=[int((len(d)+cfg["batch"]-1)//
                           cfg["batch"]*cfg[k]) for d,k in ((early,"pre_epochs"),(data,"cal_epochs"))]))
        print(name,err,flush=True)
    del early,data
    gc.collect()
    for name in ("BR","CR","F"):
        h=digest(OUT/f"{name}.npz")
        check(h==read(OUT/f"{name}.json")["hash"],"权重摘要有变")
        files[name]=h
    write(OUT/"fit.json",dict(files=files,lock=hs))


def archive(name,pars,record):
    dest=OUT/(name+".npz")
    if not dest.exists():
        save(dest,**pars)
    with np.load(dest,allow_pickle=False) as d:
        check(all(np.array_equal(d[k],v) for k,v in pars.items()),"重训练不一致")
    write(OUT/(name+".json"),dict(hash=digest(dest),**record))


if __name__=="__main__":
    fit_all()
