"""以第二轮同一网络、初始化、优化器和重排规则完成迁移与有限标签校准。"""
import gc
import numpy as np

from eme_neural.fit import (DIM,FIT,export,inputs,load,net,pack,torch,update,verify)
from eme_transfercheck.fit import design,params
from .common import (CACHE, MODULE, ORIGINAL_PLAN, OUT, PLAN, ROOT, SECOND, THIRD, TRAIN, check,
                     digest, hashes, head, read, save, write)
from .teacher import manifest as teacher_manifest


def manifest():
    check(read(OUT/"training.json")["manifest"]==teacher_manifest(),"训练来源发生变化")
    files=[PLAN,ORIGINAL_PLAN,FIT,OUT/"training.json",SECOND/"training.json",SECOND/"fit.json",
           THIRD/"fit.json",ROOT/"eme_neural/feature.py",ROOT/"eme_neural/fit.py",
           ROOT/"eme_transfercheck/fit.py",MODULE/"fit.py"]
    info=hashes(files)
    old=read(SECOND/"fit.json")["settings"]
    for p in (ORIGINAL_PLAN,FIT,ROOT/"eme_neural/feature.py",ROOT/"eme_neural/fit.py",
              SECOND/"training.json"):
        check(info[p.relative_to(ROOT).as_posix()]==old[p.name],"原训练设置不符")
    return info


def block(path,sha):
    check(digest(path)==sha,"训练文件校验未通过")
    with np.load(path,allow_pickle=False) as f:
        a=pack(f)
    check(a.shape==(4*96*581,DIM+11) and np.isfinite(a).all(),"样例行数或数值无效")
    return a


def simulation(kind,dev):
    rows=read(OUT/"training.json")["rows"]
    keys=sorted(k for k in rows if k.startswith(kind))
    check(len(keys)==32 and [rows[k]["sim"] for k in keys]==
          list(range(read(PLAN)["sim_seed"],read(PLAN)["sim_seed"]+32)),"仿真顺序不一致")
    step=4*96*581
    data=torch.empty((len(keys)*step,DIM+11),device=dev,dtype=torch.float32)
    for i,k in enumerate(keys):
        a=block(CACHE/"training"/(k+".npz"),rows[k]["sha"])
        data[i*step:(i+1)*step].copy_(torch.from_numpy(a))
    return data


def single():
    all_rows=read(SECOND/"training.json")["rows"]
    k=read(PLAN)["calibration"]
    check(k==min(q for q in all_rows if not q.startswith("sim")),"少量校准来源有变")
    return block(TRAIN/"training"/(k+".npz"),all_rows[k]["sha"])


def save_model(name,arrays,record):
    path=OUT/(name+".npz")
    if not path.exists():
        save(path,**arrays)
    with np.load(path,allow_pickle=False) as z:
        check(set(z.files)==set(arrays) and all(np.array_equal(z[k],v) for k,v in arrays.items()),
              "复建权重不一致")
    write(OUT/(name+".json"),dict(hash=digest(path),**record))


def analytic(a):
    gram=np.zeros((42,42),complex)
    rhs=np.zeros(42,complex)
    for i in range(0,len(a),16384):
        f,v,wt=design(a[i:i+16384])
        gram+=f.conj().T@(wt[:,None]*f)
        rhs+=f.conj().T@(wt*v)
    coef,_,rank,_=np.linalg.lstsq(gram,rhs,rcond=1.e-10)
    gap=float(np.linalg.norm(gram@coef-rhs)/np.linalg.norm(rhs))
    check(gap<1.e-5 and rank>0,"单窗仿射解未通过检查")
    save_model("F1",params(coef),dict(rows=len(a),rank=int(rank),residual=gap))


def weights(name):
    root=SECOND if name=="C_sim" else OUT
    path=root/(name+".npz")
    check(read(root/(name+".json"))["hash"]==digest(path),"预训练权重改变")
    with np.load(path,allow_pickle=False) as d:
        return dict(d)


def stage(name,data,pre=False,initial=None):
    if (OUT/(name+".json")).exists():
        weights(name)
        return
    p,cfg=read(ORIGINAL_PLAN),read(FIT)
    key="B" if name.startswith("B") else "C"
    models=[]
    for seed in p["starts"]:
        torch.manual_seed(seed)
        models.append(net(key,cfg["width"]).to(data.device))
    if initial:
        load(models,weights(initial))
    curves=[update(m,key,pre,data,cfg,seed) for m,seed in zip(models,p["starts"],strict=True)]
    w=export(models)
    error=verify(models,key,data,w)
    steps=(len(data)+cfg["batch"]-1)//cfg["batch"]*cfg["pre_epochs" if pre else "cal_epochs"]
    save_model(name,w,dict(start=initial,rows=len(data),steps=steps,loss=curves,forward_error=error))
    print(name,steps,error,flush=True)


def cleanup(dev):
    gc.collect()
    if dev=="cuda":
        torch.cuda.empty_cache()


def fit():
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    dev="cuda" if torch.cuda.is_available() else "cpu"
    old=read(SECOND/"fit.json")["settings"]
    check((dev,str(torch.__version__))==(old["device"],old["torch"]),"计算设备不同")
    hs=manifest()
    lock=OUT/"fit.lock.json"
    if lock.exists():
        check(hs==read(lock)["files"],"本轮训练输入有变")
    else:
        write(lock,dict(files=hs,commit=head()))
    for kind,names in (("D",["CD_sim"]),("M",["BM_sim","CM_sim"])):
        data=simulation(kind,dev)
        for name in names:
            stage(name,data,True)
        del data
        cleanup(dev)
    full=inputs(False,dev)
    for name in ("BM","CM","CD"):
        stage(name,full,False,name+"_sim")
    del full
    cleanup(dev)
    a=single()
    analytic(a)
    few=torch.from_numpy(a).to(dev)
    stage("CR1_sim",few.repeat(32,1),True)
    for key,start in (("C1","C_sim"),("CM1","CM_sim"),("CD1","CD_sim"),
                      ("C01",None),("CR1","CR1_sim")):
        stage(key,few,False,start)
    files={}
    for k in read(PLAN)["arms"][8:]+["CD_sim","BM_sim","CM_sim","CR1_sim"]:
        weights(k)
        files[k]=digest(OUT/(k+".npz"))
    write(OUT/"fit.json",dict(files=files,inputs=hs,calibration=read(PLAN)["calibration"]))


if __name__=="__main__":
    fit()
