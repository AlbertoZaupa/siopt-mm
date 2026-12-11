#include <auxiliary.h>
#include <common_solver.h>
#include <math.h>
#include <simd.h>


static inline VecT vrsqrt(VecT x) {
    VecT y  = vsqrt(x); 
    return vdiv(vdup(1.0), y);
}

static inline f64 rsqrt(f64 x) {
    return 1.0 / sqrt(x);
}


void vec_sqrt(f64* dst, f64* src, u32 n) {
    VecT* dst_cast = (VecT*) dst;
    VecT* src_cast = (VecT*) src;

    u32 i=0;
    for (; i<(n/W); i+=1) vstore(dst_cast + i, vsqrt(vload(src_cast + i)));
    if (W*i != n) for (u32 j=W*i; j<n; ++j) dst[j] = sqrt(src[j]);
}

void vec_div(f64* dst, f64* src, f64* s, u32 n) {
    VecT* dst_cast = (VecT*) dst;
    VecT* src_cast = (VecT*) src;
    VecT* s_cast = (VecT*) s;

    u32 i=0;
    for (; i<(n/W); ++i) vstore(dst_cast + i, vdiv(
        vload(src_cast + i), vload(s_cast + i)
    ));
    if (W*i != n) for (u32 j=W*i; j<n; ++j) dst[j] = src[j] / s[j];
}

void vec_mul(f64* dst, f64* src, f64* s, u32 n) {
    VecT* dst_cast = (VecT*) dst;
    VecT* src_cast = (VecT*) src;
    VecT* s_cast = (VecT*) s;

    u32 i=0;
    for (; i<(n/W); ++i) vstore(dst_cast + i, vmul(
        vload(src_cast + i), vload(s_cast + i)
    ));
    if (W*i != n) for (u32 j=W*i; j<n; ++j) dst[j] = src[j] * s[j];
}

void scale_sub(f64* dst, f64* s, f64* z, f64* y, u32 n) {
    VecT* dst_cast = (VecT*) dst;
    VecT* s_cast = (VecT*) s;
    VecT* z_cast = (VecT*) z;
    VecT* y_cast = (VecT*) y;

    u32 i=0;
    for (; i<(n/W); ++i) vstore(dst_cast + i, vfma(
        vneg(vload(y_cast + i)), vload(s_cast + i), vload(z_cast + i)
    ));
    if (W*i != n) for (u32 j=i*W; j<n; ++j) dst[j] = (-y[j]) + s[j]*z[j];
}

void invscale_add_clamp(f64* dst, f64* Gw, f64* y, f64* s, 
                                          f64* l, f64* u, u32 n) {
    VecT* dst_cast = (VecT*) dst;
    VecT* Gw_cast = (VecT*) Gw;
    VecT* s_cast = (VecT*) s;
    VecT* y_cast = (VecT*) y;
    VecT* l_cast = (VecT*) l;
    VecT* u_cast = (VecT*) u;

    u32 i=0;
    for (; i<(n/W); ++i) {
        VecT tmp = vdiv(vload(y_cast + i), vload(s_cast + i));
        tmp = vadd(tmp, vload(Gw_cast + i));
        tmp = vmax(tmp, vload(l_cast + i));
        tmp = vmin(tmp, vload(u_cast + i));
        vstore(dst_cast + i, tmp);
    }
    if (i*W != n) for (u32 j=i*W; j<n; ++j) {
        dst[j] = Gw[j] + (y[j] / s[j]);
        dst[j] = dst[j] > l[j] ? dst[j] : l[j];
        dst[j] = dst[j] < u[j] ? dst[j] : u[j];
    }
}

void rho_z_minus_zp(f64* dst, f64* rho, f64* z, f64* zp, u32 n) {
    VecT* dst_cast = (VecT*) dst;
    VecT* rho_cast = (VecT*) rho;
    VecT* z_cast = (VecT*) z;
    VecT* zp_cast = (VecT*) zp;

    u32 i=0;
    for (; i<(n/W); ++i) {
        VecT tmp = vsub(vload(z_cast + i), vload(zp_cast + i));
        tmp = vmul(tmp, vload(rho_cast + i));
        vstore(dst_cast + i, tmp);
    }
    if (i*W != n) for (u32 j=W*i; j<n; ++j) dst[j] = rho[j]*(z[j] - zp[j]);
}

void sub(f64* dst, f64* a, f64* b, u32 n) {
    VecT* dst_cast = (VecT*) dst;
    VecT* a_cast = (VecT*) a;
    VecT* b_cast = (VecT*) b;

    u32 i=0;
    for (; i<(n/W); ++i) vstore(dst_cast + i, vsub(
        vload(a_cast + i), vload(b_cast + i)
    ));
    if (i*W != n) for (u32 j=i*W; j<n; ++j) dst[j] = a[j] - b[j];
}

# define ETA 1e-9
# define rho_min 1e-6
# define rho_max 1e6
# define EQ_TOL 1e-4

void rho_update_sra(
    f64* rho, f64* rho_sqrt, f64* Gw, f64* z, 
    f64* z_prev, f64* y, f64* a, f64* b, 
    f64 pr, f64 dr, u32 n) {
    f64 dy_norm = 0.0;
    f64 dz_norm = 0.0;

    for (u32 i=0; i<n; ++i) {
        if (b[i] - a[i] <= EQ_TOL) continue;

        f64 dy_i = rho[i] * (Gw[i] - z[i]);
        f64 dz_i = z[i] - z_prev[i];
        dy_norm += dy_i * dy_i;
        dz_norm += dz_i * dz_i;
    }

    dy_norm = sqrt(dy_norm);
    dz_norm = sqrt(dz_norm);

    for (u32 i=0; i<n; ++i) {
        u32 is_eq = b[i] - a[i] <= EQ_TOL;
        f64 rho_new = rho[i];

        if (dy_norm > ETA && dz_norm > ETA) {
            rho_new = is_eq ? rho_max : dy_norm / dz_norm;
        } else if (dy_norm < ETA && dz_norm > ETA) {
            rho_new = is_eq ? rho_max : 0.5 * rho[i];
        } else if (dz_norm < ETA && dy_norm > ETA) {
            rho_new = is_eq ? rho_max : 2.0 * rho[i];
        }

        rho_new = rho_new > rho_max ? rho_max : rho_new;
        rho_new = rho_new < rho_min ? rho_min : rho_new;
        rho[i] = rho_new;
        rho_sqrt[i] = sqrt(rho_new);
    }
}

void rho_update_balancing(
    f64* rho, f64* rho_sqrt, f64* Gw, f64* z, 
    f64* z_prev, f64* y, f64* a, f64* b, 
    f64 pr, f64 dr, u32 n
) {
    VecT* rho_cast = (VecT*) rho; 
    VecT* rhosqrt_cast = (VecT*) rho_sqrt; 
    VecT* Gw_cast = (VecT*) Gw; 
    VecT* z_cast = (VecT*) z; 
    VecT* zp_cast = (VecT*) z_prev;
    VecT tmp1, tmp2, tmp3, clamp1, clamp2, clamp3;
    clamp1 = vdup(ETA);
    clamp2 = vdup(rho_min);
    clamp3 = vdup(rho_max);

    u32 i=0;
    for (; i<(n/W); ++i) {
        // tmp3 = rho
        tmp3 = vload(rho_cast+i);
        // Gw - z
        tmp1 = vsub(vload(Gw_cast + i), vload(z_cast + i));
        // z - z_prev
        tmp2 = vsub(vload(z_cast + i), vload(zp_cast + i));
        // rho * (z - z_prev)
        tmp2 = vmul(tmp2, tmp3);
        // |Gw - z|
        tmp1 = vabs(tmp1);
        // |rho*(z - z_prev)|
        tmp2 = vabs(tmp2);
        // max(|Gw - z|, 1e-9)
        tmp1 = vmax(tmp1, clamp1);
        // max(|rho*(z-z_prev)|, 1e-9)
        tmp2 = vmax(tmp2, clamp1);
        // sqrt(max(|Gw - z|, 1e-9)) 
        tmp1 = vsqrt(tmp1);
        // 1 / sqrt(max(|rho*(z-z_prev)|, 1e-9))
        tmp2 = vrsqrt(tmp2);
        // sqrt(max(|Gw - z|, 1e-9)) / max(|rho*(z-z_prev)|, 1e-9)
        tmp1 = vmul(tmp1, tmp2);
        // rho_hat = rho * sqrt(max(|Gw - z|, 1e-9)) / max(|rho*(z-z_prev)|, 1e-9)
        tmp1 = vmul(tmp1, tmp3);
        // rho_hat = clamp(rho_hat, 1e-6, 1e6)
        tmp1 = vmax(tmp1, clamp2);
        tmp1 = vmin(tmp1, clamp3);
        // rho = sqrt(rho) * sqrt(rho_hat)
        tmp1 = vsqrt(tmp1);
        tmp2 = vsqrt(tmp3);
        tmp3 = vmul(tmp1, tmp2);
        vstore(rho_cast + i, tmp3);
        vstore(rhosqrt_cast + i, vsqrt(tmp3));
    }

    if (W*i != n) for (u32 j=W*i; j<n; ++j) {
        f64 tmp1 = Gw[j];
        f64 tmp2 = z[j];
        tmp1 -= tmp2;
        tmp2 -= z_prev[j];
        tmp2 *= rho[j];
        tmp1 = tmp1 > 0 ? tmp1 : -tmp1;
        tmp2 = tmp2 > 0 ? tmp2 : -tmp2;
        tmp1 = tmp1 > ETA ? tmp1 : ETA;
        tmp2 = tmp2 > ETA ? tmp2 : ETA;
        tmp1 = sqrt(tmp1);
        tmp2 = rsqrt(tmp2);
        tmp1 *= rho[j];
        tmp1 *= tmp2;
        tmp1 = tmp1 > rho_max ? rho_max : tmp1;
        tmp1 = tmp1 < rho_min ? rho_min : tmp1;
        tmp1 = sqrt(tmp1);
        tmp2 = sqrt(rho[j]);
        tmp1 *= tmp2;
        rho[j] = tmp1;
        rho_sqrt[j] = sqrt(tmp1);
    }
}

#define MU 10.0
#define MU_SQRT sqrt(MU)
void rho_update_simple(
    f64* rho, f64* rho_sqrt, f64* Gw, f64* z, 
    f64* z_prev, f64* y, f64* a, f64*b,
    f64 pr, f64 dr, u32 n
) {
    u32 flag;
    f64 tmp;
    for (u32 i=0; i<n; ++i) {
        flag = z[i] == a[i] || z[i] == b[i];
        rho[i] = flag ? MU * rho[i] : 1 / MU * rho[i];
        rho[i] = rho[i] > rho_max ? rho_max : rho[i];
        rho[i] = rho[i] < rho_min ? rho_min : rho[i];
        rho_sqrt[i] = sqrt(rho[i]);
    }
}

#define TOL_OUTER 1e-9
#define TOL_INNER 1e-4
#define SCALE 1e-3
void rho_update_complementarity_ratio(
    f64* rho, f64* rho_sqrt, f64* Gw, f64* z, 
    f64* z_prev, f64* y, f64* a, f64* b,
    f64 pr, f64 dr, u32 n
) {
    f64 res = pr > dr ? pr : dr;
    f64 inner = MIN(TOL_INNER, SCALE * res);
    f64 eta_s = MAX(TOL_OUTER, inner);
    VecT eta = vdup(eta_s);
    VecT clamp_lower = vdup(rho_min);
    VecT clamp_upper = vdup(rho_max);

    for (u32 i=0; i<(n/W)*W; i+=W) {
        VecT ai = vload(a + i);
        VecT bi = vload(b + i);
        VecT yi = vload(y + i);
        VecT zi = vload(z + i);
        VecT rhoi = vload(rho + i);

        VecT den = vmax(vdup(0.0), vmin(vsub(zi, ai), vsub(bi, zi)));
        den = vadd(den, eta);
        VecT num = vadd(vabs(yi), eta);
        num = vdiv(num, den);
        num = vmin(clamp_upper, num);
        num = vmax(clamp_lower, num);
        num = vmul(rhoi, num);
        num = vsqrt(num);
        vstore(rho + i, num);
        vstore(rho_sqrt + i, vsqrt(num));
    }

    for (u32 i=(n/W)*W; i<n; ++i) {
        f64 ai = *(a + i);
        f64 bi = *(b + i);
        f64 zi = *(z + i);
        f64 yi = *(y + i);
        f64 rhoi = *(rho + i);

        f64 den = eta_s + MAX(0.0, MIN(zi - ai, bi - zi));
        f64 num = ABS(yi) + eta_s;
        num = MIN(rho_max, num/den);
        num = MAX(rho_min, num);
        num = sqrt(rhoi * num);
        *(rho + i) = num;
        *(rho_sqrt + i) = sqrt(num); 
    }
}

#define maxabs(x, y) { \
    x = y > x ? y : x;  \
    x = -y > x ? -y : x; \
}
#define vmaxabs(x, y) { \
    x = vmax(x, y);    \
    x = vmax(x, vneg(y)); \
}
f64 inf_norm(f64* v, u32 n) {
    f64 res = 0;
    if (n < 4*W) {
        for (u32 i=0; i<n; ++i) maxabs(res, v[i]);
    } else {
        VecT* v_cast = (VecT*) v;
        VecT tmp1 = {};
        VecT tmp2 = {};
        VecT tmp3 = {};
        VecT tmp4 = {};
        u32 n_bar = (n/4/W)*4*W;
        for (u32 i=0; i<(n_bar/W); i+=4) {
            vmaxabs(tmp1, vload(v_cast + i));
            vmaxabs(tmp2, vload(v_cast +i+1));
            vmaxabs(tmp3, vload(v_cast+i+2));
            vmaxabs(tmp4, vload(v_cast+i+3));
        }
        tmp1 = vmax(tmp1, tmp2);
        tmp3 = vmax(tmp3, tmp4);
        tmp1 = vmax(tmp1, tmp3);

        #ifdef __AVX2__
        __m128d lo = _mm256_castpd256_pd128(tmp1);
        __m128d hi = _mm256_extractf128_pd(tmp1, 1);
        __m128d m = _mm_max_pd(lo, hi);
        __m128d swapped = _mm_unpackhi_pd(m, m);
        res = _mm_cvtsd_f64(_mm_max_sd(m, swapped));
        #elif defined(__ARM_NEON)
        res = vgetq_lane_f64(tmp1, 0) > vgetq_lane_f64(tmp1, 1) ?
             vgetq_lane_f64(tmp1, 0) : vgetq_lane_f64(tmp1, 1);
        #endif

        // Tail
        for (u32 i=n_bar; i<n; ++i) maxabs(res, v[i]);
    }
    return res;
}
