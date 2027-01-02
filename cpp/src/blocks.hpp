// Helpers on n x n row-major blocks, shared by band.cpp and factor.cpp (internal, not installed).
//
// Every sum adds its terms in the order l = 0..n-1, as the archival BAND does; keep it, because the
// bit-for-bit agreement of Pivot::legacy with the archival results depends on it.
#ifndef BANDSOLVER_SRC_BLOCKS_HPP
#define BANDSOLVER_SRC_BLOCKS_HPP

#include <cmath>
#include <cstddef>

namespace bandsolver {

inline bool all_finite(const double* p, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i)
        if (!std::isfinite(p[i])) return false;
    return true;
}

// C += A B.
inline void gemm_add(int n, const double* A, const double* B, double* C) {
    for (int i = 0; i < n; ++i)
        for (int l = 0; l < n; ++l) {
            const double a = A[i * n + l];
            for (int k = 0; k < n; ++k) C[i * n + k] += a * B[l * n + k];
        }
}

// y += A x.
inline void gemv_add(int n, const double* A, const double* x, double* y) {
    for (int i = 0; i < n; ++i)
        for (int l = 0; l < n; ++l) y[i] += A[i * n + l] * x[l];
}

// y -= A x.
inline void gemv_sub(int n, const double* A, const double* x, double* y) {
    for (int i = 0; i < n; ++i)
        for (int l = 0; l < n; ++l) y[i] -= A[i * n + l] * x[l];
}

}  // namespace bandsolver

#endif
