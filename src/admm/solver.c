#include <solver.h>
#include <auxiliary.h>
#include <common_solver.h>
#include <stdlib.h>


u32 solve_qp_admm(solver_ws* ws) {
    u32 nw = ws->nw;
    u32 nc = ws->nc;
    f64* w = ws->w;
    f64* z = ws->z;
    f64* y = ws->y;
    f64* Gw = ws->Gw;
    f64* d = ws->d;
    f64* e = ws->e;
    f64* z_prev = ws->z_prev;
    f64* rho = ws->rho;
    f64* sqrtrho = ws->sqrtrho;
    f64* g = ws->g;
    f64* tmp = ws->tmp;
    f64* zero = ws->zero;
    f64* H = ws->H;
    f64* Gt = ws->Gt;
    f64* L = ws->L;
    f64* a = ws->a;
    f64* b = ws->b;
    f64 pr, dr;
    u32 update, check;
    u32 H_numel = get_mat_numel(nw, nw, TH);
    u32 Gt_numel = get_mat_numel(nw, nc, TH);
    u32 iter = ws->max_iter;

    for (u32 k=1; k<=ws->max_iter; ++k) {
        update = (k % ws->update_freq) == 0;
        check = (k % ws->check_freq) == 0;
        if (update || check) d_memcpy(z_prev, z, nc);

        // Primal update
        scale_sub(tmp, rho, z, y, nc);
        d_fma_mv_n_th8_c4(tmp + nc, g, Gt, tmp, nw, nc);
        d_trsv_ln_th8(tmp + nc, tmp + nc + nw, L, nw);
        d_trsv_lt_th8(tmp + nc + nw, w, L, nw);
        d_fma_mv_t_th8(Gw, zero, Gt, w, nw, nc);

        // Splitting update
        invscale_add_clamp(z, Gw, y, rho, a, b, nc);

        // Dual update
        rho_z_minus_zp(tmp, rho, Gw, z, nc);
        d_add(y, tmp, nc);

        // Compute residuals
        if (check) {
            // Primal residual
            sub(tmp, Gw, z, nc);
            vec_div(tmp, tmp, d, nc);
            pr = inf_norm(tmp, nc);
            // Dual residual
            rho_z_minus_zp(tmp, rho, z, z_prev, nc);
            d_fma_mv_n_th8_c4(tmp + nc, zero, Gt, tmp, nw, nc);
            vec_div(tmp + nc, tmp + nc, e, nw);
            dr = inf_norm(tmp + nc, nw);

            if (pr <= ws->eps && dr <= ws->eps) {
                iter = k;
                break;
            }
        }

        // Update rho
        if (update) {
            // Check for convergence
            if (!check) {
                sub(tmp, Gw, z, nc);
                vec_div(tmp, tmp, d, nc);
                pr = inf_norm(tmp, nc);
                rho_z_minus_zp(tmp, rho, z, z_prev, nc);
                d_fma_mv_n_th8_c4(tmp + nc, zero, Gt, tmp, nw, nc);
                vec_div(tmp + nc, tmp + nc, e, nw);
                dr = inf_norm(tmp + nc, nw);
                if (pr <= ws->eps && dr <= ws->eps) {
                    iter = k;
                    break;
                }
            }
            // Compute rho_new
            ws->update_rule(rho, sqrtrho, Gw, z, z_prev, y, a, b, pr, dr, nc);
            
            // Compute H + G' rho_new G
            d_right_diag_multiply_th8(tmp, Gt, sqrtrho, nw, nc);
            d_syrk_nt_8x4_th8(L, H, tmp, nw, nc);

            // LU of H + G' rho_new G
            d_cholesky_th8(L, L, nw);
        }
    }

    ws->pr = pr;
    ws->dr = dr;
    // Compute w and y in original basis
    vec_mul(ws->w_out, ws->w, e, nw);
    vec_mul(ws->y_out, ws->y, d, nc);
    return iter;
}

u32 solve_qp_reg_admm(solver_ws* ws) {
    u32 nw = ws->nw;
    u32 nc = ws->nc;
    f64* w = ws->w;
    // The output buffer is available as scratch until the final unscaling.
    f64* w_prev = ws->w_out;
    f64* z = ws->z;
    f64* y = ws->y;
    f64* Gw = ws->Gw;
    f64* d = ws->d;
    f64* e = ws->e;
    f64* z_prev = ws->z_prev;
    f64* rho = ws->rho;
    f64* sqrtrho = ws->sqrtrho;
    f64* g = ws->g;
    f64* tmp = ws->tmp;
    f64* zero = ws->zero;
    f64* H = ws->H;
    f64* Gt = ws->Gt;
    f64* L = ws->L;
    f64* a = ws->a;
    f64* b = ws->b;
    f64 sigma = ws->sigma;
    f64 pr, dr;
    u32 update, check;
    u32 H_numel = get_mat_numel(nw, nw, TH);
    u32 Gt_numel = get_mat_numel(nw, nc, TH);
    u32 iter = ws->max_iter;

    for (u32 k=1; k<=ws->max_iter; ++k) {
        update = (k % ws->update_freq) == 0;
        check = (k % ws->check_freq) == 0;
        if (update || check) d_memcpy(z_prev, z, nc);
        if (update || check) d_memcpy(w_prev, w, nw);

        // Primal update
        scale_sub(tmp, rho, z, y, nc);
        d_fma_mv_n_th8_c4(tmp + nc, g, Gt, tmp, nw, nc);
        d_axpy(w, tmp + nc, ws->sigma, 1.0, nw);
        d_trsv_ln_th8(tmp + nc, tmp + nc + nw, L, nw);
        d_trsv_lt_th8(tmp + nc + nw, w, L, nw);
        d_fma_mv_t_th8(Gw, zero, Gt, w, nw, nc);

        // Splitting update
        invscale_add_clamp(z, Gw, y, rho, a, b, nc);

        // Dual update
        rho_z_minus_zp(tmp, rho, Gw, z, nc);
        d_add(y, tmp, nc);

        // Compute residuals
        if (check) {
            // Primal residual
            sub(tmp, Gw, z, nc);
            vec_div(tmp, tmp, d, nc);
            pr = inf_norm(tmp, nc);
            // Stationarity surrogate: G' rho (z - z_prev) + sigma (w - w_prev).
            rho_z_minus_zp(tmp, rho, z, z_prev, nc);
            d_fma_mv_n_th8_c4(tmp + nc, zero, Gt, tmp, nw, nc);
            sub(w_prev, w, w_prev, nw);
            d_axpy(w_prev, tmp + nc, ws->sigma, 1.0, nw);
            vec_div(tmp + nc, tmp + nc, e, nw);
            dr = inf_norm(tmp + nc, nw);

            if (pr <= ws->eps && dr <= ws->eps) {
                iter = k;
                break;
            }
        }

        // Update rho
        if (update) {
            // Check convergence 
            if (!check) {
                sub(tmp, Gw, z, nc);
                vec_div(tmp, tmp, d, nc);
                pr = inf_norm(tmp, nc);
                rho_z_minus_zp(tmp, rho, z, z_prev, nc);
                d_fma_mv_n_th8_c4(tmp + nc, zero, Gt, tmp, nw, nc);
                sub(w_prev, w, w_prev, nw);
                d_axpy(w_prev, tmp + nc, ws->sigma, 1.0, nw);
                vec_div(tmp + nc, tmp + nc, e, nw);
                dr = inf_norm(tmp + nc, nw);
                if (pr <= ws->eps && dr <= ws->eps) {
                    iter = k;
                    break;
                }
            }
            
            // Compute rho_new
            ws->update_rule(rho, sqrtrho, Gw, z, z_prev, y, a, b, pr, dr, nc);
            
            // Compute H + G' rho_new G
            d_right_diag_multiply_th8(tmp, Gt, sqrtrho, nw, nc);
            d_syrk_nt_8x4_th8(L, H, tmp, nw, nc);

            // LU of H + G' rho_new G
            d_cholesky_th8(L, L, nw);
        }
    }

    ws->pr = pr;
    ws->dr = dr;
    // Compute w and y in original basis
    vec_mul(ws->w_out, ws->w, e, nw);
    vec_mul(ws->y_out, ws->y, d, nc);
    return iter;
}

void solver_update_admm(solver_ws* ws, f64* g, f64* a, f64* b) {
    d_memcpy(ws->g, g, ws->nw);
    d_scalar_multiply(ws->g, -1, ws->nw);
    d_memcpy(ws->a, a, ws->nc);
    d_memcpy(ws->b, b, ws->nc);
}

u32 solve_avi_admm(solver_ws* ws) {
    u32 nw = ws->nw;
    u32 nc = ws->nc;
    f64* w = ws->w;
    f64* z = ws->z;
    f64* y = ws->y;
    f64* Gw = ws->Gw;
    f64* d = ws->d;
    f64* e = ws->e;
    f64* z_prev = ws->z_prev;
    f64* rho = ws->rho;
    f64* sqrtrho = ws->sqrtrho;
    f64* g = ws->g;
    f64* tmp = ws->tmp;
    f64* zero = ws->zero;
    f64* H = ws->H;
    f64* Gt = ws->Gt;
    f64* L = ws->L;
    f64* U = ws->U;
    f64* a = ws->a;
    f64* b = ws->b;
    f64 pr, dr;
    u32 update, check;
    u32 H_numel = get_mat_numel(nw, nw, TH);
    u32 Gt_numel = get_mat_numel(nw, nc, TH);
    u32 iter = ws->max_iter;

    for (u32 k=1; k<=ws->max_iter; ++k) {
        update = (k % ws->update_freq) == 0;
        check = (k % ws->check_freq) == 0;
        if (update || check) d_memcpy(z_prev, z, nc);

        // Primal update
        scale_sub(tmp, rho, z, y, nc);
        d_fma_mv_n_th8_c4(tmp + nc, g, Gt, tmp, nw, nc);
        d_trsv_ln_th8(tmp + nc, tmp + nc + nw, L, nw);
        d_trsv_lt_th8(tmp + nc + nw, w, U, nw);
        d_fma_mv_t_th8(Gw, zero, Gt, w, nw, nc);

        // Splitting update
        invscale_add_clamp(z, Gw, y, rho, a, b, nc);

        // Dual update
        rho_z_minus_zp(tmp, rho, Gw, z, nc);
        d_add(y, tmp, nc);

        // Compute residuals
        if (check) {
            // Primal residual
            sub(tmp, Gw, z, nc);
            vec_div(tmp, tmp, d, nc);
            pr = inf_norm(tmp, nc);
            // Dual residual
            rho_z_minus_zp(tmp, rho, z, z_prev, nc);
            d_fma_mv_n_th8_c4(tmp + nc, zero, Gt, tmp, nw, nc);
            vec_div(tmp + nc, tmp + nc, e, nw);
            dr = inf_norm(tmp + nc, nw);

            if (pr <= ws->eps && dr <= ws->eps) {
                iter = k;
                break;
            }
        }

        // Update rho
        if (update) {
            // Check convergence
            if (!check) {
                sub(tmp, Gw, z, nc);
                vec_div(tmp, tmp, d, nc);
                pr = inf_norm(tmp, nc);
                rho_z_minus_zp(tmp, rho, z, z_prev, nc);
                d_fma_mv_n_th8_c4(tmp + nc, zero, Gt, tmp, nw, nc);
                vec_div(tmp + nc, tmp + nc, e, nw);
                dr = inf_norm(tmp + nc, nw);
                if (pr <= ws->eps && dr <= ws->eps) {
                    iter = k;
                    break;
                }
            }

            // Compute rho_new
            ws->update_rule(rho, sqrtrho, Gw, z, z_prev, y, a, b, pr, dr, nc);
            
            // Compute H + G' rho_new G
            d_right_diag_multiply_th8(tmp, Gt, sqrtrho, nw, nc);
            d_syrk_nt_8x4_th8(L, zero, tmp, nw, nc);
            d_add(L, H, H_numel);

            // LU of H + G' rho_new G
            d_lu_spd_th8(L, U, L, nw);
        }
    }

    ws->pr = pr;
    ws->dr = dr;
    // Compute w and y in original basis
    vec_mul(ws->w_out, ws->w, e, nw);
    vec_mul(ws->y_out, ws->y, d, nc);
    return iter;
}

u32 solve_avi_reg_admm(solver_ws* ws) {
    u32 nw = ws->nw;
    u32 nc = ws->nc;
    f64* w = ws->w;
    // The output buffer is available as scratch until the final unscaling.
    f64* w_prev = ws->w_out;
    f64* z = ws->z;
    f64* y = ws->y;
    f64* Gw = ws->Gw;
    f64* d = ws->d;
    f64* e = ws->e;
    f64* z_prev = ws->z_prev;
    f64* rho = ws->rho;
    f64* sqrtrho = ws->sqrtrho;
    f64* g = ws->g;
    f64* tmp = ws->tmp;
    f64* zero = ws->zero;
    f64* H = ws->H;
    f64* Gt = ws->Gt;
    f64* L = ws->L;
    f64* U = ws->U;
    f64* a = ws->a;
    f64* b = ws->b;
    f64 sigma = ws->sigma;
    f64 pr, dr;
    u32 update, check;
    u32 H_numel = get_mat_numel(nw, nw, TH);
    u32 Gt_numel = get_mat_numel(nw, nc, TH);
    u32 iter = ws->max_iter;

    for (u32 k=1; k<=ws->max_iter; ++k) {
        update = (k % ws->update_freq) == 0;
        check = (k % ws->check_freq) == 0;
        if (update || check) d_memcpy(z_prev, z, nc);
        if (update || check) d_memcpy(w_prev, w, nw);

        // Primal update
        scale_sub(tmp, rho, z, y, nc);
        d_fma_mv_n_th8_c4(tmp + nc, g, Gt, tmp, nw, nc);
        d_axpy(w, tmp + nc, ws->sigma, 1.0, nw);
        d_trsv_ln_th8(tmp + nc, tmp + nc + nw, L, nw);
        d_trsv_lt_th8(tmp + nc + nw, w, U, nw);
        d_fma_mv_t_th8(Gw, zero, Gt, w, nw, nc);

        // Splitting update
        invscale_add_clamp(z, Gw, y, rho, a, b, nc);

        // Dual update
        rho_z_minus_zp(tmp, rho, Gw, z, nc);
        d_add(y, tmp, nc);

        // Compute residuals
        if (check) {
            // Primal residual
            sub(tmp, Gw, z, nc);
            vec_div(tmp, tmp, d, nc);
            pr = inf_norm(tmp, nc);
            // Stationarity surrogate: G' rho (z - z_prev) + sigma (w - w_prev).
            rho_z_minus_zp(tmp, rho, z, z_prev, nc);
            d_fma_mv_n_th8_c4(tmp + nc, zero, Gt, tmp, nw, nc);
            sub(w_prev, w, w_prev, nw);
            d_axpy(w_prev, tmp + nc, ws->sigma, 1.0, nw);
            vec_div(tmp + nc, tmp + nc, e, nw);
            dr = inf_norm(tmp + nc, nw);

            if (pr <= ws->eps && dr <= ws->eps) {
                iter = k;
                break;
            }
        }

        // Update rho
        if (update) {
            // Check convergence
            if (!check) {
                sub(tmp, Gw, z, nc);
                vec_div(tmp, tmp, d, nc);
                pr = inf_norm(tmp, nc);
                rho_z_minus_zp(tmp, rho, z, z_prev, nc);
                d_fma_mv_n_th8_c4(tmp + nc, zero, Gt, tmp, nw, nc);
                sub(w_prev, w, w_prev, nw);
                d_axpy(w_prev, tmp + nc, ws->sigma, 1.0, nw);
                vec_div(tmp + nc, tmp + nc, e, nw);
                dr = inf_norm(tmp + nc, nw);
                if (pr <= ws->eps && dr <= ws->eps) {
                    iter = k;
                    break;
                }
            }

            // Compute rho_new
            ws->update_rule(rho, sqrtrho, Gw, z, z_prev, y, a, b, pr, dr, nc);
            
            // Compute H + G' rho_new G
            d_right_diag_multiply_th8(tmp, Gt, sqrtrho, nw, nc);
            d_syrk_nt_8x4_th8(L, zero, tmp, nw, nc);
            d_add(L, H, H_numel);

            // LU of H + G' rho_new G
            d_lu_spd_th8(L, U, L, nw);
        }
    }

    ws->pr = pr;
    ws->dr = dr;
    // Compute w and y in original basis
    vec_mul(ws->w_out, ws->w, e, nw);
    vec_mul(ws->y_out, ws->y, d, nc);
    return iter;
}
