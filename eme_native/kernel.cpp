// 固定 1024 个符号。零填充到 F >= 1024+L−1，保留线性卷积的前 1024 行。
// 只传入同步波形、已知符号/软均值和先验量，不接触数据标签。
#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

#ifdef _WIN32
#define EME extern "C" __declspec(dllexport)
#else
#define EME extern "C" __attribute__((visibility("default")))
#endif

namespace {
constexpr int N = 1024;
using C = std::complex<double>;
using Vec = std::vector<C>;
using Real = std::vector<double>;
using Execute = void (*)(void*, C*, C*);

struct Plan {
    int size, length, rank, limit;
    double tol;
    void *forward, *inverse;
    Execute execute;
    void fft(Vec& a) const { execute(forward, a.data(), a.data()); }
    void ifft(Vec& a) const { execute(inverse, a.data(), a.data()); }
};

inline double dot(double a, double b) { return a*b; }
inline double dot(C a, C b) { return a.real()*b.real() + a.imag()*b.imag(); }

template<class T>
double inner(const T& a, const T& b) {
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) s += dot(a[i], b[i]);
    return s;
}

// 使用 <u,v>_P = Re(u* P v)。P 可为单位阵或分时延块预条件阵。
// 解的是对偶坐标，输出时再乘 P。显式复算相对残差，超限不得提交状态。
template<class T, class Pre, class Apply>
int solve(const Plan& p, const T& b, T& x, Pre pre, Apply apply, double* residual) {
    T r(b), d(b), z(b.size()), q(b.size());
    pre(r, z);
    double init = inner(r,z), rr = init;
    if (init == 0) { *residual = 0; return 0; }
    if (!(init > 0)) return -1;
    int it = 0;
    for (; it < p.limit && rr > init*p.tol*p.tol; ++it) {
        pre(d,z);
        apply(d,z,q);
        double denom = inner(z,q);
        if (!(denom > 0)) return -2;
        double alpha = rr/denom;
        for (size_t j = 0; j < x.size(); ++j) {
            x[j] += alpha*d[j];
            r[j] -= alpha*q[j];
        }
        pre(r,z);
        double next = inner(r,z);
        if (!(next >= 0)) return -3;
        for (size_t j = 0; j < d.size(); ++j) d[j] = r[j]+(next/rr)*d[j];
        rr = next;
    }
    pre(x,z);
    apply(x,z,q);
    x.swap(z);
    for (size_t j = 0; j < q.size(); ++j) q[j] -= b[j];
    pre(q,z);
    *residual = std::sqrt(inner(q,z)/init);
    return *residual <= 1.05*p.tol ? it : -4;
}

template<int R>
void blocks(const C* a, int length, const Vec& b, Vec& out) {
    for (int l = 0; l < length; ++l) {
        for (int i = 0; i < R; ++i) {
            C s(0);
            for (int j = 0; j < R; ++j) s += *a++ * b[l*R+j];
            out[l*R+i] = s;
        }
    }
}

// X 的各时间模式共享同一份软符号频谱。对偶正规算子为 I+(X*WX-D)P。
template<int R>
int regression(const Plan& p, const C* basis, const double* mu, const C* y, const double* w,
               const C* prior, const C* diag, const C* post, C* out, double* residual) {
    const int F = p.size, L = p.length;
    Vec m(mu,mu+F), a(F), v(N), b(L*R), x(L*R), t(L*R);
    p.fft(m);
    for (auto& z : m) z /= F;
    auto forward = [&](const C* h) {
        std::fill(v.begin(),v.end(),C{});
        for (int i = 0; i < R; ++i) {
            for (int l = 0; l < L; ++l) a[l] = h[l*R+i];
            std::fill(a.begin()+L,a.end(),C{});
            p.fft(a);
            for (int k = 0; k < F; ++k) a[k] *= m[k];
            p.ifft(a);
            for (int n = 0; n < N; ++n) v[n] += basis[i*N+n]*a[n];
        }
    };
    auto adjoint = [&](Vec& g) {
        for (int i = 0; i < R; ++i) {
            for (int n = 0; n < N; ++n) a[n] = std::conj(basis[i*N+n])*v[n];
            std::fill(a.begin()+N,a.end(),C{});
            p.fft(a);
            for (int k = 0; k < F; ++k) a[k] *= std::conj(m[k]);
            p.ifft(a);
            for (int l = 0; l < L; ++l) g[l*R+i] = a[l];
        }
    };
    forward(prior);
    for (int n = 0; n < N; ++n) v[n] = (y[n]-v[n])*w[n];
    adjoint(b);
    auto pre = [&](const Vec& a0, Vec& z) { blocks<R>(post,L,a0,z); };
    auto apply = [&](const Vec& d, const Vec& z, Vec& q) {
        forward(z.data());
        for (int n = 0; n < N; ++n) v[n] *= w[n];
        adjoint(q);
        blocks<R>(diag,L,z,t);
        for (int i = 0; i < L*R; ++i) q[i] += d[i]-t[i];
    };
    int it = solve(p,b,x,pre,apply,residual);
    for (int i = 0; i < L*R; ++i) out[i] = prior[i]+x[i];
    return it;
}

// 以实 BPSK 为未知量的线性最小均方检测。先扣除已知导频和前帧符号均值。
int detection(const Plan& p, const C* basis, const C* h, const C* y, const double* w,
              const double* known, double* out, double* residual) {
    const int F = p.size, L = p.length, R = p.rank;
    Vec spec(F*R), a(F), u(F), v(N);
    Real b(N), x(N);
    for (int i = 0; i < R; ++i) {
        for (int l = 0; l < L; ++l) a[l] = h[l*R+i];
        std::fill(a.begin()+L,a.end(),C{});
        p.fft(a);
        for (int k = 0; k < F; ++k) spec[i*F+k] = a[k] / double(F);
    }
    auto forward = [&](const double* z, int count) {
        for (int n = 0; n < count; ++n) u[n] = z[n];
        std::fill(u.begin()+count,u.end(),C{});
        p.fft(u);
        std::fill(v.begin(),v.end(),C{});
        for (int i = 0; i < R; ++i) {
            for (int k = 0; k < F; ++k) a[k] = spec[i*F+k]*u[k];
            p.ifft(a);
            for (int n = 0; n < N; ++n) v[n] += basis[i*N+n]*a[n];
        }
    };
    auto adjoint = [&](Real& z) {
        std::fill(u.begin(),u.end(),C{});
        for (int i = 0; i < R; ++i) {
            for (int n = 0; n < N; ++n) a[n] = std::conj(basis[i*N+n])*v[n];
            std::fill(a.begin()+N,a.end(),C{});
            p.fft(a);
            for (int k = 0; k < F; ++k) u[k] += std::conj(spec[i*F+k])*a[k];
        }
        p.ifft(u);
        for (int n = 0; n < N; ++n) z[n] = known[n] == 0 ? u[n].real() : 0;
    };
    forward(known,F);
    for (int n = 0; n < N; ++n) v[n] = (y[n]-v[n])*w[n];
    adjoint(b);
    auto pre = [](const Real& d, Real& z) { z = d; };
    auto apply = [&](const Real& d, const Real&, Real& q) {
        forward(d.data(),N);
        for (int n = 0; n < N; ++n) v[n] *= w[n];
        adjoint(q);
        for (int n = 0; n < N; ++n) q[n] += .5*d[n];
    };
    int it = solve(p,b,x,pre,apply,residual);
    std::copy(x.begin(),x.end(),out);
    return it;
}
} // namespace

EME int eme_regress(const Plan* p, const C* basis, const double* mu, const C* y,
                    const double* w, const C* prior, const C* diag, const C* post,
                    C* out, double* residual) noexcept {
    try {
        if (p->rank == 2) return regression<2>(*p,basis,mu,y,w,prior,diag,post,out,residual);
        if (p->rank == 4) return regression<4>(*p,basis,mu,y,w,prior,diag,post,out,residual);
        return -5;
    } catch (...) { return -6; }
}

EME int eme_detect(const Plan* p, const C* basis, const C* h, const C* y,
                   const double* w, const double* known, double* out, double* residual) noexcept {
    try {
        return detection(*p,basis,h,y,w,known,out,residual);
    } catch (...) { return -6; }
}

// 四个簇相隔 256 符号，每簇 56 个已知量。时延 d=256a+s 对应两个簇
// 同时平移 s，只有交叠的方块有贡献。按列填充协方差，供下三角分解。
EME void eme_pilot(int length, int count, const double* pilot,
                   const C* obs, C* out) noexcept {
    constexpr int G=4, B=56, A=G*B, S=256;
    std::fill(out,out+count*A*A,C{});
    for (int q = 0; q < count; ++q) {
        for (int i = 0; i < G; ++i) {
            for (int j = 0; j <= i; ++j) {
                const C* weight = obs+((q*G+i)*G+j)*length;
                C* block = out+q*A*A+j*B*A+i*B;
                for (int a = 0; a <= j; ++a) {
                    for (int s = std::max(1-B,-a*S); s < std::min(B,length-a*S); ++s) {
                        const int begin = std::max(0,s), end = std::min(B,B+s);
                        const C z = weight[a*S+s];
                        for (int c = begin; c < end; ++c) {
                            const C v = z*pilot[(j-a)*B+c-s];
                            C* column = block+c*A;
                            for (int r = begin; r < end; ++r) {
                                column[r] += v*pilot[(i-a)*B+r-s];
                            }
                        }
                    }
                }
            }
        }
    }
}
