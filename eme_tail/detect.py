"""实 BPSK 块检测。对不可见迟到导频项构造低秩时间协方差。"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, cg

from measured_eme.receiver import GRID, N, HZ, interpolate


class Detector:
    def __init__(self, model):
        self.model = model
        valid = np.ones(N,bool)
        valid[model.positions] = False
        self.rows = np.flatnonzero(valid)
        lag = self.rows[:,None] - model.visible
        self.tail = lag<0
        self.index = lag.clip(min=0)
        self.data = (~self.tail) & valid[self.index]
        self.cols = (valid.cumsum()-1)[self.index[self.data]]
        self.indptr = np.r_[0,self.data.sum(1).cumsum()]
        hidden = self.rows[:,None]-model.hidden
        i,j = np.nonzero((hidden>=0) & ~valid[hidden.clip(min=0)])
        self.late = i,j,hidden[i,j]
        self.marginal = model.w[:,model.hidden].sum(axis=-1)

    def form(self, rx, posterior):
        rows = self.rows
        h = interpolate(posterior.taps)[rows]
        y = rx[rows]-np.sum(h*np.where(self.tail,0.,posterior.known[self.index]),axis=1)
        v = self.model.noise + np.interp(rows,GRID,posterior.error) + (abs(h)**2*self.tail).sum(1)
        mat = csr_matrix((h[self.data],self.cols,self.indptr),shape=(len(rows),len(rows)))
        return y,v,mat

    def components(self, posterior, nodes=3):
        """每一迟径独立。节点间线性插值后归一化，保持每个时刻的边缘功率。"""
        if not len(self.model.hidden) or nodes<1:
            raise ValueError("没有迟径或时间基数错误")
        w = posterior.weight
        p = w.sum(1) @ self.marginal
        times = np.linspace(0,N,nodes)
        clock = 2j*np.pi/(self.model.rate*1000)
        delays = (times[:,None]-times)*clock
        phase = np.exp(delays[...,None]*self.model.freq)
        freq = np.exp(delays[...,None]*HZ)
        # 累积 q 和 f 的非分离后验。公共频率中心在插值后恢复。
        rotate = np.exp(-delays*posterior.hz)
        sub = self.model.w[:,self.model.hidden]
        k = np.einsum("ijq,ijlq->lij",(phase@w.T)*rotate[:,:,None],
                      np.moveaxis(freq @ sub.transpose(0,2,1)[:,None],0,-1))
        lower = np.linalg.cholesky(k + 1e-12*np.eye(nodes))
        i,j,symbols = self.late
        at = self.rows[i]
        loc = at*((nodes-1)/N)
        left = loc.astype(int)
        a = (loc-left)[:,None]
        val = (1-a)*lower[j,left] + a*lower[j,np.minimum(left+1,nodes-1)]
        scale = np.sqrt(p[j]/np.maximum(1e-24,np.sum(abs(val)**2,axis=1)))
        val *= (scale*posterior.known[symbols]*np.exp(clock*at*posterior.hz))[:,None]
        col = j[:,None]*nodes+np.arange(nodes)
        ptr = np.r_[0,np.bincount(i,minlength=len(self.rows)).cumsum()]*nodes
        matrix = csr_matrix((val.ravel(),col.ravel(),ptr),
                            shape=(len(self.rows),nodes*len(p)))
        power = np.bincount(i,weights=p[j],minlength=len(self.rows))
        return matrix,power

    def solve(self, system, posterior, nodes=0):
        y,v,mat = system
        count = len(y)
        design = None
        if nodes:
            design,power = self.components(posterior,nodes)
            v = v-power
        if v.min() < self.model.noise-1e-7:
            raise ArithmeticError("已知迟径功率被重复扣除")
        z,res,it = joint_solve(y,v,mat,design)
        out = np.zeros(N)
        out[self.rows] = z[:count]
        return out,res,it


def joint_solve(y,v,mat,design=None):
    """联合正规方程，复迟径系数的实部与虚部各为单位实信号先验方差的一半。"""
    n = mat.shape[1]
    a = mat.conj().T
    if design is not None:
        b = design.conj().T
        m = design.shape[1]

    def project(z):
        if design is None:
            return (a@z).real
        c = b@z
        return np.concatenate(((a@z).real,c.real,c.imag))

    def normal(u):
        hx = mat@u[:n]
        if design is not None:
            hx += design @ (u[n:n+m]+1j*u[n+m:])
        q = project(hx/v)
        q[:n] += .5*u[:n]
        q[n:] += u[n:]
        return q

    rhs = project(y/v)
    iterations = [0]
    def increment(_):
        iterations[0] += 1
    op = LinearOperator((len(rhs),len(rhs)),matvec=normal,dtype=float)
    z,info = cg(op,rhs,rtol=1e-5,maxiter=96,callback=increment)
    residual = float(np.linalg.norm(normal(z)-rhs)/max(np.linalg.norm(rhs),1e-15))
    if info!=0 or not np.isfinite(z).all() or residual>1.1e-5:
        raise ArithmeticError(f"线性均衡未收敛 {info}, {residual}")
    return z,residual,iterations[0]
