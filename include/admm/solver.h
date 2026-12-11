#ifndef SOLVER_H
#define SOLVER_H

#include "linalg/include/linalg.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TH 8

typedef void (*rho_update_rule)(f64*, f64*, f64*, f64*, f64*, f64*, f64*, f64*, f64, f64, u32);

typedef struct {
    u32 nw;
    u32 nc;
    f64 pr;
    f64 dr;
    void* mem;
    f64 sigma;
    f64* w;
    f64* w_out;
    f64* z;
    f64* y;
    f64* y_out;
    f64* Gw;
    f64* z_prev;
    f64* rho;
    f64* sqrtrho;
    f64* Gt;
    f64* H;
    f64* g;
    f64* a;
    f64* b;
    f64* L;
    f64* U;
    f64* zero;
    f64* tmp;
    f64* e;
    f64* d;
    u32 max_iter;
    u32 update_freq;
    u32 check_freq;
    f64 eps;
    rho_update_rule update_rule;
} solver_ws;


void qp_solver_init_admm(solver_ws* ws, f64* H, f64* g, f64* Gt, f64* a, f64* b, 
                 f64* e, f64* d, u32 nw, u32 nc, u32 simple_rho_updates,
                 f64* w, f64* z, f64* y);
void reg_qp_solver_init_admm(solver_ws* ws, f64* H, f64* g, f64* Gt, f64* a, f64* b, 
                 f64* e, f64* d, f64 sigma, u32 nw, u32 nc, u32 simple_rho_updates,
                 f64* w, f64* z, f64* y);
void avi_solver_init_admm(solver_ws* ws, f64* H, f64* g, f64* Gt, f64* a, f64* b, 
                 f64* e, f64* d, u32 nw, u32 nc, u32 simple_rho_updates,
                 f64* w, f64* z, f64* y);
void reg_avi_solver_init_admm(solver_ws* ws, f64* H, f64* g, f64* Gt, f64* a, f64* b, 
                 f64* e, f64* d, f64 sigma, u32 nw, u32 nc, u32 simple_rho_updates,
                 f64* w, f64* z, f64* y);
void solver_free(solver_ws* ws);
u32 solve_avi_admm(solver_ws* ws);
u32 solve_avi_reg_admm(solver_ws* ws);
u32 solve_qp_admm(solver_ws* ws);
u32 solve_qp_reg_admm(solver_ws* ws);
void solver_update_admm(solver_ws* ws, f64* g, f64* a, f64* b);



#ifdef __cplusplus
}
#endif

#endif
