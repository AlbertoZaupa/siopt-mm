#include "positive_definiteness.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <vector>
#include <optional>

extern "C" {
#include <admm/solver.h>
#include <admm/auxiliary.h>
}

namespace py = pybind11;

using Array = py::array_t<f64, py::array::c_style | py::array::forcecast>;

// RAII guard to mutate and restore FP state.
class FpModeGuard {
  public:
      FpModeGuard() {
  #if defined(__x86_64__) || defined(__i386__)
          saved_ = _mm_getcsr();
  #elif defined(__aarch64__)
          __asm__ volatile("mrs %0, fpcr" : "=r"(saved_));
  #endif
          enable_ftz_daz();
      }

      ~FpModeGuard() {
  #if defined(__x86_64__) || defined(__i386__)
          _mm_setcsr(saved_);
  #elif defined(__aarch64__)
          __asm__ volatile("msr fpcr, %0" :: "r"(saved_));
          __asm__ volatile("isb");
  #endif
      }

      FpModeGuard(const FpModeGuard&) = delete;
      FpModeGuard& operator=(const FpModeGuard&) = delete;

  private:
  #if defined(__x86_64__) || defined(__i386__)
      unsigned int saved_;
  #elif defined(__aarch64__)
      uint64_t saved_;
  #endif
  };

struct ProblemDims {
    u32 nw;
    u32 nc;
};

static ProblemDims get_problem_dims(const Array& H, const Array& G) {
    if (H.ndim() != 2 || H.shape(0) != H.shape(1)) {
        throw std::invalid_argument("H must have shape (nw, nw)");
    }
    if (G.ndim() != 2 || G.shape(1) != H.shape(0)) {
        throw std::invalid_argument("G must have shape (nc, nw)");
    }
    if (H.shape(0) > std::numeric_limits<u32>::max() ||
        G.shape(0) > std::numeric_limits<u32>::max()) {
        throw std::invalid_argument("problem dimensions exceed uint32_t");
    }

    return {static_cast<u32>(H.shape(0)), static_cast<u32>(G.shape(0))};
}

static void check_vector(const char* name, const Array& x, py::ssize_t n) {
    if (x.ndim() != 1 || x.shape(0) != n) {
        throw std::invalid_argument(std::string(name) + " must have shape (" +
                                    std::to_string(n) + ",)");
    }
}

static void check_matrix(const char* name, const Array& x, py::ssize_t rows,
                         py::ssize_t cols) {
    if (x.ndim() != 2 || x.shape(0) != rows || x.shape(1) != cols) {
        throw std::invalid_argument(std::string(name) + " must have shape (" +
                                    std::to_string(rows) + ", " +
                                    std::to_string(cols) + ")");
    }
}

static void check_avi_qp_data(const Array& H, const Array& g, const Array& G, 
            const Array& a, const Array& b, const Array& e, const Array& d, f64 sigma) 
{
    ProblemDims dims = get_problem_dims(H, G);
    u32 nw = dims.nw;
    u32 nc = dims.nc;

    if (!std::isfinite(sigma) || sigma < 0) {
        throw std::runtime_error("sigma (reg. constant) must be finite and non-negative.");
    }

    check_vector("g", g, nw);
    check_vector("e", e, nw);
    check_vector("a", a, nc);
    check_vector("b", b, nc);
    check_vector("d", d, nc);
    check_matrix("H", H, nw, nw);
    check_matrix("G", G, nc, nw);
}

// Called after shape validation, before selecting either solver variant.
static f64 validated_sigma(const Array& H, f64 sigma, bool avi) {
    const auto state = avisolver::check_positive_definiteness(H.data(), H.shape(0));
    if (state == avisolver::Definiteness::indefinite)
        throw std::invalid_argument(avi ? "H + H.T must be positive semidefinite"
                                        : "H must be positive semidefinite");
    return sigma == 0.0 && state == avisolver::Definiteness::semidefinite ? 1e-3 : sigma;
}

static Array ones_array(py::ssize_t n) {
    Array out(n);
    std::fill(out.mutable_data(), out.mutable_data() + n, 1.0);
    return out;
}

static Array array_or_ones(const char* name, const py::object& obj,
                           py::ssize_t n) {
    if (obj.is_none()) {
        return ones_array(n);
    }

    Array x = py::cast<Array>(obj);
    check_vector(name, x, n);
    return x;
}

// Keep converted arrays alive while their pointers are passed to the C API.
static std::optional<Array> optional_vector(const char* name,
                                          const py::object& obj, u32 n) {
    if (obj.is_none()) return std::nullopt;
    Array x = py::cast<Array>(obj);
    check_vector(name, x, n);
    return x;
}

struct WarmStart {
    std::optional<Array> w, z, y;

    WarmStart(const py::object& w_obj, const py::object& z_obj,
              const py::object& y_obj, u32 nw, u32 nc)
        : w(optional_vector("w", w_obj, nw)),
          z(optional_vector("z", z_obj, nc)),
          y(optional_vector("y", y_obj, nc)) {}

    f64* w_data() { return w ? const_cast<f64*>(w->data()) : nullptr; }
    f64* z_data() { return z ? const_cast<f64*>(z->data()) : nullptr; }
    f64* y_data() { return y ? const_cast<f64*>(y->data()) : nullptr; }
};

static rho_update_rule parse_update_rule(const std::string& update_rule) {
    if (update_rule == "rb") return rho_update_balancing;
    if (update_rule == "cr") return rho_update_complementarity_ratio;
    if (update_rule == "simple") return rho_update_simple;
    throw std::invalid_argument("update_rule must be 'rb', 'cr', or 'simple'");
}

static py::dict solve_avi_impl(const Array& H, const Array& g, const Array& G,
                               const Array& a, const Array& b,
                               const py::object& e_obj,
                               const py::object& d_obj, 
                               f64 sigma,
                               u32 max_iter, f64 eps,
                               u32 update_freq, u32 check_freq,
                               bool verbose,
                               const py::object& w_obj, const py::object& z_obj,
                               const py::object& y_obj,
                               const std::string& update_rule);

static py::dict solve_qp_impl(const Array& H, const Array& g, const Array& G,
                              const Array& a, const Array& b,
                              const py::object& e_obj,
                              const py::object& d_obj, 
                              f64 sigma,
                              u32 max_iter, f64 eps,
                              u32 update_freq, u32 check_freq,
                              bool verbose,
                               const py::object& w_obj, const py::object& z_obj,
                               const py::object& y_obj,
                               const std::string& update_rule);

static void set_options(solver_ws &ws, u32 max_iter, f64 eps,
                     u32 update_freq, u32 check_freq) 
{ 
    if (max_iter == 0) {
        throw std::invalid_argument("max_iter must be positive");
    }
    if (update_freq == 0) {
        throw std::invalid_argument("update_freq must be positive");
    }
    if (check_freq == 0) {
        throw std::invalid_argument("check_freq must be positive");
    }
    if (!(eps > 0.0)) {
        throw std::invalid_argument("eps must be positive");
    }
    ws.max_iter = max_iter;
    ws.eps = eps;
    ws.update_freq = update_freq;
    ws.check_freq = check_freq;
}

class Solver {
public:
    u32 (*solve_handle)(solver_ws*);
    Solver(const Solver&) = delete;
    Solver& operator=(const Solver&) = delete;

    virtual ~Solver() {
        if (initialized_) {
            solver_free(&ws_);
        }
    }

    py::dict solve() {
        FpModeGuard fp_guard;
        auto start = std::chrono::high_resolution_clock::now();
        const u32 iter = solve_handle(&ws_);
        auto end = std::chrono::high_resolution_clock::now();
        f64 solve_time = std::chrono::duration<f64, std::milli>(end - start).count() * 1e-3;

        py::array_t<f64> w(nw_);
        py::array_t<f64> y(nc_);
        d_memcpy(w.mutable_data(), ws_.w_out, nw_);
        d_memcpy(y.mutable_data(), ws_.y_out, nc_);

        py::dict out;
        out["iter"] = iter;
        out["w"] = w;
        out["y"] = y;
        out["solve_time"] = solve_time;
        return out;
    }
    
    void update(const Array &g, const Array &a, const Array &b) {
        check_vector("g", g, nw_);
        check_vector("a", a, nc_);
        check_vector("b", b, nc_);
        solver_update_admm(&ws_, const_cast<f64*>(g.data()), const_cast<f64*>(a.data()), 
                        const_cast<f64*>(b.data()));
    }

    void warm_start(const py::object& w, const py::object& z,
                    const py::object& y) {
        // Validate every supplied vector before changing any state.
        WarmStart start(w, z, y, nw_, nc_);
        if (start.w) d_memcpy(ws_.w, start.w_data(), nw_);
        if (start.z) d_memcpy(ws_.z, start.z_data(), nc_);
        if (start.y) d_memcpy(ws_.y, start.y_data(), nc_);
    }

    py::array_t<f64> w() const {
        py::array_t<f64> out(nw_);
        d_memcpy(out.mutable_data(), ws_.w_out, nw_);
        return out;
    }

    py::array_t<f64> y() const {
        py::array_t<f64> out(nc_);
        d_memcpy(out.mutable_data(), ws_.y_out, nc_);
        return out;
    }

protected:
    Solver(const Array& H, const Array& g, const Array& G, const Array& a,
           const Array& b, const Array& e, const Array& d, f64 sigma) {
        check_avi_qp_data(H, g, G, a, b, e, d, sigma);
        
        nw_ = static_cast<u32>(H.shape(0));
        nc_ = static_cast<u32>(G.shape(0));
    }

    void initialize_workspace(const Array& H, const Array& g, const Array& G, 
                              const Array& a, const Array& b, const Array& e, 
                              const Array& d, f64 sigma, u32 max_iter, f64 eps, 
                              u32 update_freq, u32 check_freq,
                              const std::string& update_rule) {
        const auto rule = parse_update_rule(update_rule);
        set_solve_handle(sigma);
        init_workspace(H, g, G, a, b, e, d, sigma);
        initialized_ = true;
        ws_.update_rule = rule;
        set_options(ws_, max_iter, eps, update_freq, check_freq);
    }

    virtual void init_workspace(const Array& H, const Array& g, const Array& G,
                                const Array& a, const Array& b, const Array& e,
                                const Array& d, f64 sigma) = 0;
    virtual void set_solve_handle(f64 sigma) = 0;

    solver_ws ws_{};
    bool initialized_ = false;
    u32 nw_ = 0;
    u32 nc_ = 0;
};


class AVISolver : public Solver {
public:
    AVISolver(const Array& H, const Array& g, const Array& G, const Array& a,
              const Array& b, const Array& e, const Array& d, f64 sigma,
              u32 max_iter, f64 eps, u32 update_freq, u32 check_freq,
              const std::string& update_rule)
        : Solver(H, g, G, a, b, e, d, sigma) {
        sigma = validated_sigma(H, sigma, true);
        initialize_workspace(H, g, G, a, b, e, d, sigma, max_iter, eps, update_freq,
                             check_freq, update_rule);
    }

private:
    void init_workspace(const Array& H, const Array& g, const Array& G,
                        const Array& a, const Array& b, const Array& e,
                        const Array& d, f64 sigma) override {
        if (sigma == 0.0) {
            avi_solver_init_admm(&ws_, const_cast<f64*>(H.data()),
                    const_cast<f64*>(g.data()), const_cast<f64*>(G.data()),
                    const_cast<f64*>(a.data()), const_cast<f64*>(b.data()),
                    const_cast<f64*>(e.data()), const_cast<f64*>(d.data()),
                    nw_, nc_, false, nullptr, nullptr, nullptr);
        } else {
            reg_avi_solver_init_admm(&ws_, const_cast<f64*>(H.data()),
                    const_cast<f64*>(g.data()), const_cast<f64*>(G.data()),
                    const_cast<f64*>(a.data()), const_cast<f64*>(b.data()),
                    const_cast<f64*>(e.data()), const_cast<f64*>(d.data()),
                    sigma, nw_, nc_, false, nullptr, nullptr, nullptr);
        }
    }

    void set_solve_handle(f64 sigma) override {
        if (sigma == 0.0) solve_handle = solve_avi_admm;
        else solve_handle = solve_avi_reg_admm;
    }
};


class QPSolver : public Solver {
public:
    QPSolver(const Array& H, const Array& g, const Array& G, const Array& a,
             const Array& b, const Array& e, const Array& d, f64 sigma,
             u32 max_iter, f64 eps, u32 update_freq, u32 check_freq,
             const std::string& update_rule)
        : Solver(H, g, G, a, b, e, d, sigma) {
        sigma = validated_sigma(H, sigma, false);
        initialize_workspace(H, g, G, a, b, e, d, sigma, max_iter, eps, update_freq,
                             check_freq, update_rule);
    }

private:
    void init_workspace(const Array& H, const Array& g, const Array& G,
                        const Array& a, const Array& b, const Array& e,
                        const Array& d, f64 sigma) override {
        if (sigma == 0.0) {
            qp_solver_init_admm(&ws_, const_cast<f64*>(H.data()),
                    const_cast<f64*>(g.data()), const_cast<f64*>(G.data()),
                    const_cast<f64*>(a.data()), const_cast<f64*>(b.data()),
                    const_cast<f64*>(e.data()), const_cast<f64*>(d.data()),
                    nw_, nc_, false, nullptr, nullptr, nullptr);
        } else {
            reg_qp_solver_init_admm(&ws_, const_cast<f64*>(H.data()),
                    const_cast<f64*>(g.data()), const_cast<f64*>(G.data()),
                    const_cast<f64*>(a.data()), const_cast<f64*>(b.data()),
                    const_cast<f64*>(e.data()), const_cast<f64*>(d.data()),
                    sigma, nw_, nc_, false, nullptr, nullptr, nullptr);
        }
    }

    void set_solve_handle(f64 sigma) override {
        if (sigma == 0.0) solve_handle = solve_qp_admm;
        else solve_handle = solve_qp_reg_admm;
    }
};

PYBIND11_MODULE(admm, m) {
    m.doc() = "Python bindings for the ADMM";

    py::class_<Solver>(m, "Solver")
        .def("solve", &Solver::solve)
        .def("update", &Solver::update)
        .def("warm_start", &Solver::warm_start,
             py::arg("w") = py::none(), py::arg("z") = py::none(),
             py::arg("y") = py::none(),
             "Set supplied ADMM state vectors; None leaves a vector unchanged.")
        .def_property_readonly("w", &Solver::w)
        .def_property_readonly("y", &Solver::y);

    py::class_<AVISolver, Solver>(m, "AVISolver")
        .def(py::init([](const Array& H, const Array& g, const Array& G,
                         const Array& a, const Array& b,
                         const py::object& e_obj, const py::object& d_obj,
                         f64 sigma, u32 max_iter, f64 eps, u32 update_freq,
                         u32 check_freq,
                         const std::string& update_rule) {
                 ProblemDims dims = get_problem_dims(H, G);
                 Array e = array_or_ones("e", e_obj, dims.nw);
                 Array d = array_or_ones("d", d_obj, dims.nc);
                 return new AVISolver(H, g, G, a, b, e, d, sigma, max_iter, eps,
                                      update_freq, check_freq, update_rule);
             }),
             py::arg("H"), py::arg("g"), py::arg("G"), py::arg("a"),
             py::arg("b"), py::arg("e") = py::none(),
             py::arg("d") = py::none(), py::arg("sigma") = 0.0,
             py::arg("max_iter") = 4000, py::arg("eps") = 1e-6,
             py::arg("update_freq") = 10, py::arg("check_freq") = 5,
             py::arg("update_rule") = "cr",
             "Rho update: 'rb' (residual balancing), 'cr' (complementarity ratio), or 'simple'.");
    
    py::class_<QPSolver, Solver>(m, "QPSolver")
        .def(py::init([](const Array& H, const Array& g, const Array& G,
                         const Array& a, const Array& b,
                         const py::object& e_obj, const py::object& d_obj,
                         f64 sigma, u32 max_iter, f64 eps, u32 update_freq,
                         u32 check_freq,
                         const std::string& update_rule) {
                 ProblemDims dims = get_problem_dims(H, G);
                 Array e = array_or_ones("e", e_obj, dims.nw);
                 Array d = array_or_ones("d", d_obj, dims.nc);
                 return new QPSolver(H, g, G, a, b, e, d, sigma, max_iter, eps,
                                     update_freq, check_freq, update_rule);
             }),
             py::arg("H"), py::arg("g"), py::arg("G"), py::arg("a"),
             py::arg("b"), py::arg("e") = py::none(),
             py::arg("d") = py::none(), py::arg("sigma") = 0.0,
             py::arg("max_iter") = 4000, py::arg("eps") = 1e-6,
             py::arg("update_freq") = 10, py::arg("check_freq") = 5,
             py::arg("update_rule") = "cr",
             "Rho update: 'rb' (residual balancing), 'cr' (complementarity ratio), or 'simple'.");

    m.def(
        "solve_avi",
        [](const Array& H, const Array& g, const Array& G, const Array& a,
           const Array& b, const py::object& e, const py::object& d,
           f64 sigma, u32 max_iter, f64 eps, u32 update_freq,
           u32 check_freq, bool verbose,
           const py::object& w, const py::object& z, const py::object& y,
           const std::string& update_rule) {
            return solve_avi_impl(H, g, G, a, b, e, d, sigma, max_iter, eps,
                                  update_freq, check_freq, verbose, w, z, y, update_rule);
        },
        py::arg("H"), py::arg("g"), py::arg("G"), py::arg("a"), py::arg("b"),
        py::arg("e") = py::none(), py::arg("d") = py::none(),
        py::arg("sigma") = 0.0, py::arg("max_iter") = 4000,
        py::arg("eps") = 1e-6, py::arg("update_freq") = 10,
        py::arg("check_freq") = 5, py::arg("verbose") = false,
        py::arg("w") = py::none(), py::arg("z") = py::none(),
        py::arg("y") = py::none(), py::arg("update_rule") = "cr",
        "Rho update: 'rb' (residual balancing), 'cr' (complementarity ratio), or 'simple'.");
    
    m.def(
        "solve_qp",
        [](const Array& H, const Array& g, const Array& G, const Array& a,
           const Array& b, const py::object& e, const py::object& d,
           f64 sigma, u32 max_iter, f64 eps, u32 update_freq,
           u32 check_freq, bool verbose,
           const py::object& w, const py::object& z, const py::object& y,
           const std::string& update_rule) {
            return solve_qp_impl(H, g, G, a, b, e, d, sigma, max_iter, eps,
                                 update_freq, check_freq, verbose, w, z, y, update_rule);
        },
        py::arg("H"), py::arg("g"), py::arg("G"), py::arg("a"), py::arg("b"),
        py::arg("e") = py::none(), py::arg("d") = py::none(),
        py::arg("sigma") = 0.0, py::arg("max_iter") = 4000,
        py::arg("eps") = 1e-6, py::arg("update_freq") = 10,
        py::arg("check_freq") = 5, py::arg("verbose") = false,
        py::arg("w") = py::none(), py::arg("z") = py::none(),
        py::arg("y") = py::none(), py::arg("update_rule") = "cr",
        "Rho update: 'rb' (residual balancing), 'cr' (complementarity ratio), or 'simple'.");
}

static py::dict solve_qp_impl(const Array& H, const Array& g, const Array& G,
                              const Array& a, const Array& b,
                              const py::object& e_obj,
                              const py::object& d_obj, 
                              f64 sigma,
                              u32 max_iter, f64 eps,
                              u32 update_freq, u32 check_freq,
                              bool verbose,
                               const py::object& w_obj, const py::object& z_obj,
                               const py::object& y_obj,
                               const std::string& update_rule) {
    const auto rule = parse_update_rule(update_rule);
    FpModeGuard fp_guard;
    ProblemDims dims = get_problem_dims(H, G);
    Array e = array_or_ones("e", e_obj, dims.nw);
    Array d = array_or_ones("d", d_obj, dims.nc);
    check_avi_qp_data(H, g, G, a, b, e, d, sigma);
    sigma = validated_sigma(H, sigma, false);

    WarmStart start_state(w_obj, z_obj, y_obj, dims.nw, dims.nc);
    solver_ws ws;
    if (sigma == 0.0) {
        qp_solver_init_admm(&ws, const_cast<f64*>(H.data()),
                const_cast<f64*>(g.data()), const_cast<f64*>(G.data()),
                const_cast<f64*>(a.data()), const_cast<f64*>(b.data()),
                const_cast<f64*>(e.data()), const_cast<f64*>(d.data()),
                dims.nw, dims.nc, false,
                start_state.w_data(), start_state.z_data(), start_state.y_data());
    } else {
        reg_qp_solver_init_admm(&ws, const_cast<f64*>(H.data()),
                const_cast<f64*>(g.data()), const_cast<f64*>(G.data()),
                const_cast<f64*>(a.data()), const_cast<f64*>(b.data()),
                const_cast<f64*>(e.data()), const_cast<f64*>(d.data()),
                sigma, dims.nw, dims.nc, false,
                start_state.w_data(), start_state.z_data(), start_state.y_data());
    }
    ws.update_rule = rule;
    set_options(ws, max_iter, eps, update_freq, check_freq);

    u32 iter;
    auto start = std::chrono::high_resolution_clock::now();
    iter = sigma == 0.0 ? solve_qp_admm(&ws) : solve_qp_reg_admm(&ws);
    auto end = std::chrono::high_resolution_clock::now();
    py::array_t<f64> w(dims.nw);
    py::array_t<f64> y(dims.nc);
    d_memcpy(w.mutable_data(), ws.w_out, dims.nw);
    d_memcpy(y.mutable_data(), ws.y_out, dims.nc);

    py::dict out;
    out["iter"] = iter;
    out["w"] = w;
    out["y"] = y;
    out["solve_time"] = std::chrono::duration<f64, std::milli>(end - start).count() * 1e-3;
    out["pr"] = ws.pr;
    out["dr"] = ws.dr;
    solver_free(&ws);
    return out;
}

static py::dict solve_avi_impl(const Array& H, const Array& g, const Array& G,
                               const Array& a, const Array& b,
                               const py::object& e_obj,
                               const py::object& d_obj, 
                               f64 sigma,
                               u32 max_iter, f64 eps,
                               u32 update_freq, u32 check_freq,
                               bool verbose,
                               const py::object& w_obj, const py::object& z_obj,
                               const py::object& y_obj,
                               const std::string& update_rule) {
    const auto rule = parse_update_rule(update_rule);
    FpModeGuard fp_guard;
    ProblemDims dims = get_problem_dims(H, G);
    Array e = array_or_ones("e", e_obj, dims.nw);
    Array d = array_or_ones("d", d_obj, dims.nc);
    check_avi_qp_data(H, g, G, a, b, e, d, sigma);
    sigma = validated_sigma(H, sigma, true);

    WarmStart start_state(w_obj, z_obj, y_obj, dims.nw, dims.nc);
    solver_ws ws;
    if (sigma == 0.0) {
        avi_solver_init_admm(&ws, const_cast<f64*>(H.data()),
                const_cast<f64*>(g.data()), const_cast<f64*>(G.data()),
                const_cast<f64*>(a.data()), const_cast<f64*>(b.data()),
                const_cast<f64*>(e.data()), const_cast<f64*>(d.data()),
                dims.nw, dims.nc, false,
                start_state.w_data(), start_state.z_data(), start_state.y_data());
    } else {
        reg_avi_solver_init_admm(&ws, const_cast<f64*>(H.data()),
                const_cast<f64*>(g.data()), const_cast<f64*>(G.data()),
                const_cast<f64*>(a.data()), const_cast<f64*>(b.data()),
                const_cast<f64*>(e.data()), const_cast<f64*>(d.data()),
                sigma, dims.nw, dims.nc, false,
                start_state.w_data(), start_state.z_data(), start_state.y_data());
    }
    ws.update_rule = rule;
    set_options(ws, max_iter, eps, update_freq, check_freq);

    u32 iter;
    auto start = std::chrono::high_resolution_clock::now();
    iter = sigma == 0.0 ? solve_avi_admm(&ws) : solve_avi_reg_admm(&ws);
    auto end = std::chrono::high_resolution_clock::now();
    py::array_t<f64> w(dims.nw);
    py::array_t<f64> y(dims.nc);
    d_memcpy(w.mutable_data(), ws.w_out, dims.nw);
    d_memcpy(y.mutable_data(), ws.y_out, dims.nc);

    py::dict out;
    out["iter"] = iter;
    out["w"] = w;
    out["y"] = y;
    out["pr"] = ws.pr;
    out["dr"] = ws.dr;
    out["solve_time"] = std::chrono::duration<f64, std::milli>(end - start).count() * 1e-3;
    solver_free(&ws);
    return out;
}
