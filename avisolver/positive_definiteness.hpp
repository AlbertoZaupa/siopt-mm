#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace avisolver {

enum class Definiteness { indefinite, semidefinite, definite };

// Classify the symmetric part of a row-major matrix by diagonally pivoted Cholesky.
inline Definiteness check_positive_definiteness(const double* h, std::size_t n) {
    if (n == 0) return Definiteness::definite;
    std::vector<double> a(n * n);
    double scale = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            const double value = 0.5 * h[i * n + j] + 0.5 * h[j * n + i];
            if (!std::isfinite(value)) return Definiteness::indefinite;
            a[i * n + j] = value;
            scale = std::max(scale, std::abs(value));
        }
    }
    if (scale == 0.0) return Definiteness::semidefinite;
    for (double& value : a) value /= scale;
    const double tol = 8.0 * std::numeric_limits<double>::epsilon() * n;

    for (std::size_t i = 0; i < n; ++i) {
        std::size_t p = i;
        for (std::size_t j = i + 1; j < n; ++j) {
            if (a[j * n + j] > a[p * n + p]) p = j;
        }
        if (a[p * n + p] <= tol) {
            // With the largest diagonal exhausted, a PSD remainder must be near zero.
            for (std::size_t j = i; j < n; ++j)
                for (std::size_t k = i; k <= j; ++k)
                    if (std::abs(a[j * n + k]) > tol) return Definiteness::indefinite;
            return Definiteness::semidefinite;
        }

        if (p != i) {
            // Swap both axes of the trailing matrix using only its stored lower triangle.
            std::swap(a[i * n + i], a[p * n + p]);
            for (std::size_t j = i + 1; j < p; ++j)
                std::swap(a[j * n + i], a[p * n + j]);
            for (std::size_t j = p + 1; j < n; ++j)
                std::swap(a[j * n + i], a[j * n + p]);
        }

        const double pivot = std::sqrt(a[i * n + i]);
        for (std::size_t j = i + 1; j < n; ++j) a[j * n + i] /= pivot;
        for (std::size_t j = i + 1; j < n; ++j)
            for (std::size_t k = i + 1; k <= j; ++k)
                a[j * n + k] -= a[j * n + i] * a[k * n + i];
    }
    return Definiteness::definite;
}

} // namespace avisolver
