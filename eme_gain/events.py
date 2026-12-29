"""连续流内的一组可逆受控变化。以下操作全部在接收机外完成。"""
import numpy as np


def schedule(plan,record):
    n = plan["frames"]
    rows = []
    for j in range(plan["events"]):
        slot = (j+record)%4
        k = plan["first_event"]+j*plan["interval"]
        offset = plan["offsets"][(j//4+record)%4]
        sign = (-1)**(j//16+record)
        if k+32>n or not 0<=offset<1024:
            raise ValueError("时间窗无效")
        rows.append(dict(frame=k,offset=offset,sign=sign,kind=plan["types"][slot]))
    if len(rows)!=32 or any(b["frame"]-a["frame"]<32 for a,b in zip(rows,rows[1:])):
        raise ValueError("事件不足或窗口重叠")
    return rows


def apply(clean,aux,plan,record):
    """只在事件的八帧时间内修改原始无噪卷积，逐样点保持窗口外的输入。"""
    if (clean.shape!=aux.shape or clean.shape!=(plan["frames"],1024)
            or not np.isfinite(clean).all() or not np.isfinite(aux).all()
            or clean.dtype.kind!="c" or aux.dtype.kind!="c"):
        raise ValueError("波形长度或数值不符")
    base = clean.ravel()
    path = aux.ravel()
    changed = base.copy()
    size = plan["duration"]*1024
    t = np.arange(size)
    ramp = np.minimum(np.minimum(t,size-1-t)/1023,1.)*np.pi/2
    for r in schedule(plan,record):
        j = r["frame"]*1024+r["offset"]
        target = slice(j,j+size)
        a = base[target]
        if r["kind"]=="slope":
            y = a*np.exp(2j*np.pi*r["sign"]*t/size)
        elif r["kind"]=="jump":
            y = a*np.exp(1j*np.pi*r["sign"]*plan["phase_pi"])
        elif r["kind"]=="attenuation":
            y = a*plan["voltage"]
        elif r["kind"]=="path":
            b = path[target]
            y = np.where(ramp==np.pi/2,b,np.cos(ramp)*a+np.sin(ramp)*b)
        else:
            raise ValueError("未知事件")
        changed[target] = y
    wave = changed.reshape(clean.shape)
    for r in schedule(plan,record):
        x = r["frame"]
        if not np.array_equal(wave[x+9:x+32],clean[x+9:x+32]):
            raise ValueError("恢复段不相同")
    return wave
