#ifndef AUXILIARY_H
#define AUXILIARY_H

#include <defs.h>
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define ABS(a) ((a) > 0 ? (a) : -(a))

f64 inf_norm(f64* v, u32 n);
void rho_z_minus_zp(f64* dst, f64* rho, f64* z, f64* zp, u32 n);
void vec_mul(f64* dst, f64* src, f64* s, u32 n);
void vec_div(f64* dst, f64* src, f64* s, u32 n);
void vec_sqrt(f64* dst, f64* src, u32 n);
void sub(f64* dst, f64* a, f64* b, u32 n);
void invscale_add_clamp(f64* dst, f64* Gw, f64* y, f64* s, 
                                          f64* l, f64* u, u32 n);
void scale_sub(f64* dst, f64* s, f64* z, f64* y, u32 n);

void rho_update_balancing(
    f64* rho, f64* rho_sqrt, f64* Gw, f64* z, 
    f64* z_prev, f64* y, f64* a, f64* b,
    f64 pr, f64 dr, u32 n
);
void rho_update_simple(
    f64* rho, f64* rho_sqrt, f64* Gw, f64* z, 
    f64* z_prev, f64* y, f64* a, f64* b,
    f64 pr, f64 dr, u32 n
);
void rho_update_sra(
    f64* rho, f64* rho_sqrt, f64* Gw, f64* z, 
    f64* z_prev, f64* y, f64* a, f64* b,
    f64 pr, f64 dr, u32 n
);
void rho_update_complementarity_ratio(
    f64* rho, f64* rho_sqrt, f64* Gw, f64* z, 
    f64* z_prev, f64* y, f64* a, f64* b,
    f64 pr, f64 dr, u32 n
);

#endif