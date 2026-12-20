// 在原复数求解模板上增加六维实例。原归档库保留不变。
#include "../eme_native/kernel.cpp"

EME int eme_regress_six(const Plan* p, const C* basis, const double* mu, const C* y,
                        const double* w, const C* prior, const C* diag, const C* post,
                        C* out, double* residual) noexcept {
    try {
        if (p->rank!=6) return -5;
        return regression<6>(*p,basis,mu,y,w,prior,diag,post,out,residual);
    } catch (...) { return -6; }
}
