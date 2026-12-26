// 复用冻结的线性卷积和共轭梯度算法。独立编译，不替换历史接收机的动态库。
#include "../eme_native/kernel.cpp"

namespace {
constexpr int L = 581;
constexpr int D = 2;

// 压缩厄米二阶矩，b 是第一行的非对角元素。
struct H2 {
    double a, d;
    C b;
    H2 operator+(const H2& v) const { return {a+v.a, d+v.d, b+v.b}; }
    H2 scaled(double u) const { return {a*u,d*u,b*u}; }
    C operator()(int k) const { return k==0 ? C(a) : (k==1 ? b : C(d)); }
    void set(int k,C v) { if (k==0) a=v.real(); else if (k==1) b=v; else d=v.real(); }
    static H2 from(const C* m) {
        return {m[0].real(),m[3].real(),(m[1]+std::conj(m[2]))*.5};
    }
    void write(C* m) const { m[0]=a; m[1]=b; m[2]=std::conj(b); m[3]=d; }
    // 计算 (I + C G)^(-1) C，保持对称且不求先验的逆。
    H2 post(const H2& g) const {
        double det = a*d-std::norm(b);
        double den = 1.+a*g.a+d*g.d+2.*dot(b,g.b)+det*(g.a*g.d-std::norm(g.b));
        return H2{a+det*g.d,d+det*g.a,b-det*g.b}.scaled(1./den);
    }
    double at(C u, C v) const {
        return a*std::norm(u)+d*std::norm(v)+2.*std::real(u*b*std::conj(v));
    }
};

struct Buffer {
    Vec m, omitted, temp, gram, spec, power, history;
    std::vector<H2> diag, penalty, tail, hh;
    Buffer(int f) : m(f), omitted(f), temp(f), gram(4*L), spec(f), power(f), history(f),
                    diag(L), penalty(L), tail(N), hh(L) {}
};

int step(const Plan& p, const C* basis, const C* y, const double* known, const double* pdp,
         const C* mean, const C* cov, double noise, double trunc, double alpha, int steps,
         C* channel, C* post, double* inv, double* z, int* counts, double* residual) {
    if (p.length!=L || p.rank!=D || p.size<N+L-1 || steps<1 || steps>3) return -10;
    const int f=p.size;
    const C* u=basis;
    const C* v=basis+N;
    Vec prior(2*L), corrected(4*L);
    Buffer w(f);
    Real mu(known,known+f);
    auto& tmp=w.temp;
    *residual = 0.;
    for (int l=0;l<L;++l) w.power[l]=pdp[l]/double(f);
    for (int j=f-L+1;j<f;++j) w.history[j]=(1.-mu[j]*mu[j])/double(f);
    p.fft(w.power);
    p.fft(w.history);
    for (int r=0;r<=steps;++r) {
        bool correct = r && alpha>0.;
        if (r) {
            double norm=0.;
            for (int i=0;i<N;++i) if (i%256>=64) norm+=z[i]*z[i];
            double scale=1./std::clamp(1.-norm/768.,.12,1.);
            for (int i=0;i<N;++i) if (i%256>=64) {
                mu[i]=std::tanh(z[i]*scale);
                if (correct) w.omitted[i]=alpha*std::max(0.,1.-mu[i]*mu[i]);
            }
        }
        for (int i=0;i<f;++i) w.m[i]=mu[i]*mu[i];
        p.fft(w.m);
        for (int i=0;i<f;++i) tmp[i]=w.power[i]*w.m[i];
        p.ifft(tmp);
        for (int i=0;i<N;++i) inv[i]=1./(noise+std::max(0.,1.-tmp[i].real()));
        if (correct) {
            // 时域方差向量随迭代重建。不能将上次变换的结果作为保留位置的方差。
            for (int i=0;i<N;++i) if (i%256<64) w.omitted[i]=0.;
            std::fill(w.omitted.begin()+N, w.omitted.end(), C{});
            p.fft(w.omitted);
        }
        for (int j=0;j<3;++j) {
            for (int i=0;i<N;++i) {
                C g = j==1 ? std::conj(u[i])*v[i] : C(std::norm(j==0 ? u[i]:v[i]));
                w.spec[i]=g*(inv[i]/f);
            }
            std::fill(w.spec.begin()+N, w.spec.end(), C{});
            p.fft(w.spec);
            for (int i=0;i<f;++i) tmp[i]=w.spec[i]*std::conj(w.m[i]);
            p.ifft(tmp);
            for (int l=0;l<L;++l) w.diag[l].set(j,tmp[l]);
            if (correct) {
                for (int i=0;i<f;++i) tmp[i]=w.spec[i]*std::conj(w.omitted[i]);
                p.ifft(tmp);
                for (int l=0;l<L;++l) w.penalty[l].set(j,tmp[l]);
            }
        }
        H2 ptotal{};
        for (int l=0;l<L;++l) {
            H2 a=H2::from(cov+4*l), g=w.diag[l];
            H2 v0=a.post(g);
            g.write(w.gram.data()+4*l);
            v0.write(post+4*l);
            ptotal=ptotal+v0;
            C m=mean[2*l], n=mean[2*l+1];
            if (correct) {
                H2 d=w.penalty[l];
                H2 h=a.post(d);
                C first=d.a*m+d.b*n, second=std::conj(d.b)*m+d.d*n;
                m-=h.a*first+h.b*second;
                n-=std::conj(h.b)*first+h.d*second;
                a.post(g+d).write(corrected.data()+4*l);
            }
            prior[2*l]=m; prior[2*l+1]=n;
        }
        double err=0.;
        int it=regression<2>(p,basis,mu.data(),y,inv,prior.data(),w.gram.data(),
                             correct?corrected.data():post,channel,&err);
        if (it<0) return it;
        counts[2*r]=it;
        *residual=std::max(*residual,err);
        for (int l=0;l<L;++l) {
            C h=channel[2*l], k=channel[2*l+1];
            w.hh[l]={std::norm(h),std::norm(k),h*std::conj(k)};
        }
        for (int j=0;j<3;++j) {
            for (int l=0;l<L;++l) tmp[l]=w.hh[l](j);
            std::fill(tmp.begin()+L,tmp.end(),C{});
            p.fft(tmp);
            for (int i=0;i<f;++i) tmp[i]*=w.history[i];
            p.ifft(tmp);
            for (int i=0;i<N;++i) w.tail[i].set(j,tmp[i]);
        }
        for (int i=0;i<N;++i)
            inv[i]=1./(noise+trunc+std::max(0.,ptotal.at(u[i],v[i]))+
                       std::max(0.,w.tail[i].at(u[i],v[i])));
        it=detection(p,basis,channel,y,inv,known,z,&err);
        if (it<0) return it;
        counts[2*r+1]=it;
        *residual=std::max(*residual,err);
    }
    return 0;
}
} // namespace

EME int pair_step(const Plan* p, const C* basis, const C* y, const double* known, const double* power,
                  const C* mean, const C* cov, double noise, double omitted, double alpha, int steps,
                  C* channel, C* post, double* inv, double* z, int* counts, double* residual) noexcept {
    try {
        return step(*p,basis,y,known,power,mean,cov,noise,omitted,alpha,steps,
                    channel,post,inv,z,counts,residual);
    } catch (...) { return -6; }
}

// 导频为已知实双极性符号。两个兼容槽仅保留一次似然，矩阵以列主序写入。
#if defined(__AVX2__)
#include <immintrin.h>
#endif

EME void pair_pilot(int length, int count, const double* pilot, const C* obs, C* out) noexcept {
#if defined(__AVX2__)
    constexpr int B=56, A=224, S=256;
    if (count!=1 || length!=L) {
        eme_pilot(length,count,pilot,obs,out);
        return;
    }
    std::fill(out,out+A*A,C{});
    alignas(32) double signs[2*A];
    for (int i=0;i<A;++i) signs[2*i]=signs[2*i+1]=pilot[i];
    auto zero=_mm256_setzero_pd();
    auto sign=_mm256_castsi256_pd(_mm256_slli_epi64(_mm256_set1_epi64x(1),63));
    for (int i=0;i<4;++i) for (int j=0;j<=i;++j) {
        C* block=out+j*B*A+i*B;
        const C* coef=obs+(4*i+j)*L;
        for (int a=0;a<=j;++a) {
            for (int s=std::max(1-B,-a*S);s<std::min(B,L-a*S);++s) {
                const int begin=std::max(0,s), end=std::min(B,B+s);
                const C z=coef[a*S+s];
                auto base=_mm256_setr_pd(z.real(),z.imag(),z.real(),z.imag());
                for (int c=begin;c<end;++c) {
                    const double mc=pilot[(j-a)*B+c-s];
                    auto scale=mc>0. ? base : _mm256_sub_pd(zero,base);
                    C* col=block+c*A;
                    double* dest=reinterpret_cast<double*>(col);
                    int r=begin;
                    for (;r+1<end;r+=2) {
                        auto mm=_mm256_loadu_pd(signs+2*((i-a)*B+r-s));
                        auto v=_mm256_xor_pd(scale,_mm256_and_pd(mm,sign));
                        _mm256_storeu_pd(dest+2*r,_mm256_add_pd(_mm256_loadu_pd(dest+2*r),v));
                    }
                    if (r<end) col[r]+=z*(mc*pilot[(i-a)*B+r-s]);
                }
            }
        }
    }
#else
    eme_pilot(length,count,pilot,obs,out);
#endif
}

namespace {
struct Matrix {
    C x,y,z,w;
    static Matrix from(const C* t) { return {t[0],t[1],t[2],t[3]}; }
    Matrix adj() const { return {std::conj(x),std::conj(z),std::conj(y),std::conj(w)}; }
    Matrix operator+(const Matrix& b) const { return {x+b.x,y+b.y,z+b.z,w+b.w}; }
    Matrix operator-(const Matrix& b) const { return {x-b.x,y-b.y,z-b.z,w-b.w}; }
    Matrix operator*(const Matrix& b) const {
        return {x*b.x+y*b.z,x*b.y+y*b.w,z*b.x+w*b.z,z*b.y+w*b.w};
    }
    Matrix scale(double v) const { return {x*v,y*v,z*v,w*v}; }
    Matrix inverse() const {
        const C den=1./(x*w-y*z);
        return {den*w,-den*y,-den*z,den*x};
    }
    Matrix sym() const { return (*this+adj()).scale(.5); }
    void save(C* p) const { p[0]=x; p[1]=y; p[2]=z; p[3]=w; }
};
} // namespace

EME void pair_predict(const C* current, const C* previous, const C* cross, const C* mean,
                      const C* variance, const C* base, double beta, C* out, C* cov) noexcept {
    for (int k=0;k<L;++k) {
        const Matrix p=Matrix::from(base+4*k).sym(), v=Matrix::from(variance+4*k).sym();
        const double r=std::max(1.e-12,p.x.real()+p.w.real())*1.e-10;
        const Matrix small={r,0.,0.,r};
        const Matrix d=(p-v)*(p+small).inverse();
        const Matrix a=v+small+(d*Matrix::from(previous+4*k)).scale(beta);
        const Matrix h=Matrix::from(cross+4*k);
        const Matrix gain=(h*a.inverse()).scale(beta);
        out[2*k]=gain.x*mean[2*k]+gain.y*mean[2*k+1];
        out[2*k+1]=gain.z*mean[2*k]+gain.w*mean[2*k+1];
        (Matrix::from(current+4*k)-gain*d*h.adj()).sym().save(cov+4*k);
    }
}
