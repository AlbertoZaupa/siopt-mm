#ifndef SIMD_H
#define SIMD_H

#include <common_solver.h>

#if defined(__AVX2__)
#include <immintrin.h>
typedef __m256d VecT;
#define W 4
#define vload(p) _mm256_loadu_pd((const f64*) (p))
#define vstore(p, a) _mm256_storeu_pd((f64*) (p), (a))
#define vsqrt _mm256_sqrt_pd
#define vdiv _mm256_div_pd
#define vdup _mm256_set1_pd
#define vmul _mm256_mul_pd
#define vfma(a, b, c) _mm256_fmadd_pd(c, b, a)
#define vneg(a)  _mm256_xor_pd(a, _mm256_set1_pd(-0.0))
#define vadd _mm256_add_pd
#define vmax _mm256_max_pd
#define vmin _mm256_min_pd
#define vsub _mm256_sub_pd
#define vabs(a) _mm256_andnot_pd(_mm256_set1_pd(-0.0), a)
#elif defined(__ARM_NEON) 
#include <arm_neon.h>
typedef float64x2_t VecT;
#define W 2
#define vload(p) vld1q_f64((f64*) (p))
#define vstore(p, a) vst1q_f64((f64*) (p), (a))
#define vsqrt vsqrtq_f64
#define vdiv vdivq_f64
#define vdup vdupq_n_f64
#define vmul vmulq_f64
#define vfma(a, b, c) vfmaq_f64(a, b, c)
#define vneg vnegq_f64
#define vadd vaddq_f64
#define vmax vmaxq_f64
#define vmin vminq_f64
#define vsub vsubq_f64
#define vabs vabsq_f64
#endif

#endif