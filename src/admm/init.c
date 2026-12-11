#include <solver.h>
#include <auxiliary.h>
#include <common_solver.h>
#include <math.h>
#include <stdlib.h>

#define EQCON_TOL 1e-4

static inline f64* align32(f64* ptr) {
    return (f64*) ((((u64) ptr + 31) / 32) * 32);
}

void qp_solver_init_admm(solver_ws* ws, f64* H, f64* g, f64* G, f64* a, f64* b,
                 f64* e, f64* d, u32 nw, u32 nc, u32 simple_rho_updates,
                 f64* w, f64* z, f64* y) 
{
    ws->nw = nw;
    ws->nc = nc;
    ws->update_rule = (rho_update_rule) (simple_rho_updates ? rho_update_simple : rho_update_balancing);
    u32 H_numel = get_mat_numel(nw, nw, TH);
    u32 Gt_numel = get_mat_numel(nw, nc, TH);
    u32 nf64 =    4*nw + // w, g, w_out, e
                  10*nc + // z, y, y_out, d, Gw, z_prev, rho, sqrtrho, a, b 
                  2*H_numel + // H, L
                  Gt_numel + // Gt
                  (nw > nc ? nw : nc) + // zero
                  (Gt_numel > nc + 2*nw ? Gt_numel : nc + 2*nw) + // tmp
                  8 + 18*4; // 64B base alignment + 32B padding per subsequent buffer
    ws->mem = malloc(nf64*sizeof(f64));
    d_zero((f64*) ws->mem, nf64);

    // Allocate temporary memory for G row major => panel major conversion
    f64* G_pm = (f64*) malloc(get_mat_numel(nc, nw, TH)*sizeof(f64));

    ws->w = (f64*) ((((u64) ws->mem + 63) / 64) * 64);
    ws->w_out = align32(ws->w + nw);
    ws->e = align32(ws->w_out + nw);
    ws->z = align32(ws->e + nw);
    ws->y = align32(ws->z + nc);
    ws->y_out = align32(ws->y + nc);
    ws->d = align32(ws->y_out + nc);
    ws->z_prev = align32(ws->d + nc);
    ws->Gw = align32(ws->z_prev + nc);
    ws->rho = align32(ws->Gw + nc);
    ws->sqrtrho = align32(ws->rho + nc);
    ws->a = align32(ws->sqrtrho + nc);
    ws->b = align32(ws->a + nc);
    ws->g = align32(ws->b + nc);
    ws->H = align32(ws->g + nw);
    ws->L = align32(ws->H + H_numel);
    ws->zero = align32(ws->L + H_numel);
    ws->Gt = align32(ws->zero + (nw > nc ? nw : nc));
    ws->tmp = align32(ws->Gt + Gt_numel);

    row_major_to_tiled(H, ws->H, nw, nw, TH);
    row_major_to_tiled(G, G_pm, nc, nw, TH);
    d_transpose_th8(ws->Gt, G_pm, nc, nw);
    d_memcpy(ws->g, g, nw);
    d_scalar_multiply(ws->g, -1.0, nw);
    d_memcpy(ws->a, a, nc);
    d_memcpy(ws->b, b, nc);
    d_memcpy(ws->e, e, nw);
    d_memcpy(ws->d, d, nc);
    for (u32 i=0; i<nc; ++i) {
        u32 is_eq = b[i] - a[i] <= EQCON_TOL;
        ws->rho[i] = is_eq ? 1e6 : 0.1;
        ws->sqrtrho[i] = is_eq ? 1e3 : sqrt(0.1);
    }
    d_right_diag_multiply_th8(ws->tmp, ws->Gt, ws->sqrtrho, nw, nc);
    d_syrk_nt_8x4_th8(ws->L, ws->H, ws->tmp, nw, nc);
    d_cholesky_th8(ws->L, ws->L, nw);
    if (w) d_memcpy(ws->w, w, nw);
    if (z) d_memcpy(ws->z, z, nc);
    if (y) d_memcpy(ws->y, y, nc);

    free(G_pm);
}

void reg_qp_solver_init_admm(solver_ws* ws, f64* H, f64* g, f64* G, f64* a, f64* b,
                 f64* e, f64* d, f64 sigma, u32 nw, u32 nc, u32 simple_rho_updates,
                 f64* w, f64* z, f64* y) 
{
    ws->nw = nw;
    ws->nc = nc;
    ws->sigma = sigma;
    ws->update_rule = (rho_update_rule) (simple_rho_updates ? rho_update_simple : rho_update_balancing);
    u32 H_numel = get_mat_numel(nw, nw, TH);
    u32 Gt_numel = get_mat_numel(nw, nc, TH);
    u32 nf64 =    4*nw + // w, g, w_out, e
                  10*nc + // z, y, y_out, d, Gw, z_prev, rho, sqrtrho, a, b 
                  2*H_numel + // H, L
                  Gt_numel + // Gt
                  (nw > nc ? nw : nc) + // zero
                  (Gt_numel > nc + 2*nw ? Gt_numel : nc + 2*nw) + // tmp
                  8 + 18*4; // 64B base alignment + 32B padding per subsequent buffer
    ws->mem = malloc(nf64*sizeof(f64));
    d_zero((f64*) ws->mem, nf64);

    // Allocate temporary memory for G row major => panel major conversion
    // and for identity materialization.
    u32 G_numel = get_mat_numel(nc, nw, TH);
    u32 I_numel = get_mat_numel(nw, nw, TH);
    u32 tmpfloats = G_numel > I_numel ? G_numel : I_numel;
    f64* tmpmem = (f64*) malloc(tmpfloats*sizeof(f64));

    ws->w = (f64*) ((((u64) ws->mem + 63) / 64) * 64);
    ws->w_out = align32(ws->w + nw);
    ws->e = align32(ws->w_out + nw);
    ws->z = align32(ws->e + nw);
    ws->y = align32(ws->z + nc);
    ws->y_out = align32(ws->y + nc);
    ws->d = align32(ws->y_out + nc);
    ws->z_prev = align32(ws->d + nc);
    ws->Gw = align32(ws->z_prev + nc);
    ws->rho = align32(ws->Gw + nc);
    ws->sqrtrho = align32(ws->rho + nc);
    ws->a = align32(ws->sqrtrho + nc);
    ws->b = align32(ws->a + nc);
    ws->g = align32(ws->b + nc);
    ws->H = align32(ws->g + nw);
    ws->L = align32(ws->H + H_numel);
    ws->zero = align32(ws->L + H_numel);
    ws->Gt = align32(ws->zero + (nw > nc ? nw : nc));
    ws->tmp = align32(ws->Gt + Gt_numel);

    row_major_to_tiled(H, ws->H, nw, nw, TH);
    d_materialize_identity_th8(tmpmem, nw);
    d_scalar_multiply(tmpmem, sigma, I_numel);
    d_add(ws->H, tmpmem, I_numel);

    row_major_to_tiled(G, tmpmem, nc, nw, TH);
    d_transpose_th8(ws->Gt, tmpmem, nc, nw);
    d_memcpy(ws->g, g, nw);
    d_scalar_multiply(ws->g, -1.0, nw);
    d_memcpy(ws->a, a, nc);
    d_memcpy(ws->b, b, nc);
    d_memcpy(ws->e, e, nw);
    d_memcpy(ws->d, d, nc);
    for (u32 i=0; i<nc; ++i) {
        ws->rho[i] = 0.1;
        ws->sqrtrho[i] = sqrt(0.1);
    }
    d_right_diag_multiply_th8(ws->tmp, ws->Gt, ws->sqrtrho, nw, nc);
    d_syrk_nt_8x4_th8(ws->L, ws->H, ws->tmp, nw, nc);
    d_cholesky_th8(ws->L, ws->L, nw);
    if (w) d_memcpy(ws->w, w, nw);
    if (z) d_memcpy(ws->z, z, nc);
    if (y) d_memcpy(ws->y, y, nc);

    free(tmpmem);
}

void solver_free(solver_ws* ws) {
    free(ws->mem);
}

void avi_solver_init_admm(solver_ws* ws, f64* H, f64* g, f64* G, f64* a, f64* b,
                 f64* e, f64* d, u32 nw, u32 nc, u32 simple_rho_updates,
                 f64* w, f64* z, f64* y) 
{
    ws->nw = nw;
    ws->nc = nc;
    ws->update_rule = (rho_update_rule) (simple_rho_updates ? rho_update_simple : rho_update_balancing);
    u32 H_numel = get_mat_numel(nw, nw, TH);
    u32 Gt_numel = get_mat_numel(nw, nc, TH);
    u32 nf64 =    4*nw + // w, g, w_out, e
                  10*nc + // z, y, y_out, d, Gw, z_prev, rho, sqrtrho, a, b 
                  3*H_numel + // H, L, U
                  Gt_numel + // Gt
                  (H_numel > nc ? H_numel : nc) + // zero
                  (Gt_numel > nc + 2*nw ? Gt_numel : nc + 2*nw) + // tmp
                  8 + 19*4; // 64B base alignment + 32B padding per subsequent buffer
    ws->mem = malloc(nf64*sizeof(f64));
    d_zero((f64*) ws->mem, nf64);

    // Allocate temporary memory for G row major => panel major conversion
    f64* G_pm = (f64*) malloc(get_mat_numel(nc, nw, TH)*sizeof(f64));

    ws->w = (f64*) ((((u64) ws->mem + 63) / 64) * 64);
    ws->w_out = align32(ws->w + nw);
    ws->e = align32(ws->w_out + nw);
    ws->z = align32(ws->e + nw);
    ws->y = align32(ws->z + nc);
    ws->y_out = align32(ws->y + nc);
    ws->d = align32(ws->y_out + nc);
    ws->z_prev = align32(ws->d + nc);
    ws->Gw = align32(ws->z_prev + nc);
    ws->rho = align32(ws->Gw + nc);
    ws->sqrtrho = align32(ws->rho + nc);
    ws->a = align32(ws->sqrtrho + nc);
    ws->b = align32(ws->a + nc);
    ws->g = align32(ws->b + nc);
    ws->H = align32(ws->g + nw);
    ws->L = align32(ws->H + H_numel);
    ws->U = align32(ws->L + H_numel);
    ws->zero = align32(ws->U + H_numel);
    ws->Gt = align32(ws->zero + (H_numel > nc ? H_numel : nc));
    ws->tmp = align32(ws->Gt + Gt_numel);

    row_major_to_tiled(H, ws->H, nw, nw, TH);
    row_major_to_tiled(G, G_pm, nc, nw, TH);
    d_transpose_th8(ws->Gt, G_pm, nc, nw);
    d_memcpy(ws->g, g, nw);
    d_scalar_multiply(ws->g, -1.0, nw);
    d_memcpy(ws->a, a, nc);
    d_memcpy(ws->b, b, nc);
    d_memcpy(ws->e, e, nw);
    d_memcpy(ws->d, d, nc);
    for (u32 i=0; i<nc; ++i) {
        ws->rho[i] = 0.1;
        ws->sqrtrho[i] = sqrt(0.1);
    }
    d_right_diag_multiply_th8(ws->tmp, ws->Gt, ws->sqrtrho, nw, nc);
    d_syrk_nt_8x4_th8(ws->L, ws->zero, ws->tmp, nw, nc);
    d_add(ws->L, ws->H, H_numel); 
    d_lu_spd_th8(ws->L, ws->U, ws->L, nw);
    if (w) d_memcpy(ws->w, w, nw);
    if (z) d_memcpy(ws->z, z, nc);
    if (y) d_memcpy(ws->y, y, nc);

    free(G_pm);
}

void reg_avi_solver_init_admm(solver_ws* ws, f64* H, f64* g, f64* G, f64* a, f64* b,
                 f64* e, f64* d, f64 sigma, u32 nw, u32 nc, u32 simple_rho_updates,
                 f64* w, f64* z, f64* y) 
{
    ws->nw = nw;
    ws->nc = nc;
    ws->sigma = sigma;
    ws->update_rule = (rho_update_rule) (simple_rho_updates ? rho_update_simple : rho_update_balancing);
    u32 H_numel = get_mat_numel(nw, nw, TH);
    u32 Gt_numel = get_mat_numel(nw, nc, TH);
    u32 nf64 =    4*nw + // w, g, w_out, e
                  10*nc + // z, y, y_out, d, Gw, z_prev, rho, sqrtrho, a, b 
                  3*H_numel + // H, L, U
                  Gt_numel + // Gt
                  (H_numel > nc ? H_numel : nc) + // zero
                  (Gt_numel > nc + 2*nw ? Gt_numel : nc + 2*nw) + // tmp
                  8 + 19*4; // 64B base alignment + 32B padding per subsequent buffer
    ws->mem = malloc(nf64*sizeof(f64));
    d_zero((f64*) ws->mem, nf64);

    // Allocate temporary memory for G row major => panel major conversion
    // and for identity materialization
    u32 G_numel = get_mat_numel(nc, nw, TH);
    u32 I_numel = get_mat_numel(nw, nw, TH);
    u32 tmpfloats = G_numel > I_numel ? G_numel : I_numel;
    f64* tmpmem = (f64*) malloc(tmpfloats*sizeof(f64));

    ws->w = (f64*) ((((u64) ws->mem + 63) / 64) * 64);
    ws->w_out = align32(ws->w + nw);
    ws->e = align32(ws->w_out + nw);
    ws->z = align32(ws->e + nw);
    ws->y = align32(ws->z + nc);
    ws->y_out = align32(ws->y + nc);
    ws->d = align32(ws->y_out + nc);
    ws->z_prev = align32(ws->d + nc);
    ws->Gw = align32(ws->z_prev + nc);
    ws->rho = align32(ws->Gw + nc);
    ws->sqrtrho = align32(ws->rho + nc);
    ws->a = align32(ws->sqrtrho + nc);
    ws->b = align32(ws->a + nc);
    ws->g = align32(ws->b + nc);
    ws->H = align32(ws->g + nw);
    ws->L = align32(ws->H + H_numel);
    ws->U = align32(ws->L + H_numel);
    ws->zero = align32(ws->U + H_numel);
    ws->Gt = align32(ws->zero + (H_numel > nc ? H_numel : nc));
    ws->tmp = align32(ws->Gt + Gt_numel);

    row_major_to_tiled(H, ws->H, nw, nw, TH);
    d_materialize_identity_th8(tmpmem, nw);
    d_scalar_multiply(tmpmem, sigma, I_numel);
    d_add(ws->H, tmpmem, I_numel);

    row_major_to_tiled(G, tmpmem, nc, nw, TH);
    d_transpose_th8(ws->Gt, tmpmem, nc, nw);
    d_memcpy(ws->g, g, nw);
    d_scalar_multiply(ws->g, -1.0, nw);
    d_memcpy(ws->a, a, nc);
    d_memcpy(ws->b, b, nc);
    d_memcpy(ws->e, e, nw);
    d_memcpy(ws->d, d, nc);
    for (u32 i=0; i<nc; ++i) {
        ws->rho[i] = 0.1;
        ws->sqrtrho[i] = sqrt(0.1);
    }
    d_right_diag_multiply_th8(ws->tmp, ws->Gt, ws->sqrtrho, nw, nc);
    d_syrk_nt_8x4_th8(ws->L, ws->zero, ws->tmp, nw, nc);
    d_add(ws->L, ws->H, H_numel); 
    d_lu_spd_th8(ws->L, ws->U, ws->L, nw);
    if (w) d_memcpy(ws->w, w, nw);
    if (z) d_memcpy(ws->z, z, nc);
    if (y) d_memcpy(ws->y, y, nc);

    free(tmpmem);
}
