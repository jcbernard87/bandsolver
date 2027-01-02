# Changelog

## 0.2.0 — 2027-01-02

### Added
- **`bandsolver.cell` (Python, optional):** what one-dimensional cell models share around their equations: a driver for protocols of constant-current, constant-voltage and rest steps with fixed or adaptive time steps, the protocol and input-file readers, restart files, output columns and profiles, and a separator + cathode mesh. `import bandsolver` does not load it. See [docs/api.md](docs/api.md#cell-models-bandsolvercell).

### Fixed
- **C residual callbacks that return −1** now stop the solve with `CALLBACK_ERROR`, like any other nonzero code. The value was read as "no residual callback", so the failure was ignored.
- **`integrate`, adaptive mode:** a singular or non-finite Jacobian at one step size now makes the step smaller instead of ending the run. If the run still has to stop, the message and status say which of the two it was.
- **`integrate` options** are all checked at the start. An invalid `rel_step` or `typical` was reported as an exception in a user callback; negative `dt0`, `dt_min`, `dt_max` or `reuse_alpha_change`, `dt_min > dt_max` and `max_steps < 1` were accepted.
- **Recorded residual norm:** it is NaN when the residual is not finite. NaN entries were skipped, so the norm looked small or zero.
- **Benchmarks:** the Jacobian counts of the "Jacobian reuse" rows were the Newton iteration counts.

### Changed
- **Legacy pivoting with Jacobian reuse is rejected.** The reused factorization always uses partial pivoting, so the option was silently ignored.
- **Python callbacks:** an array of the right size but the wrong shape (for example a transposed one) raises `ValueError`. Flat arrays are still accepted.
- **C interface (breaking): one function per operation.** Code that calls it must be adapted and recompiled:
  - `bandsolver_f_solve` takes a `bandsolver_solve_options *` (pivot and singular rule; `NULL` for the defaults) in place of the `pivot` argument. It replaces `bandsolver_f_solve_kernel` and `bandsolver_f_solve_ex`.
  - `bandsolver_f_newton` takes the residual callback (or `NULL`) after `fill`. It replaces `bandsolver_f_newton_ex`.
  - `bandsolver_newton_options` no longer has the field `kernel`.
- **The Fortran `kernel` option is gone (breaking in Fortran):** `band_solve(..., kernel=)`, `newton_options%kernel` and the `KERNEL_*` constants, and the optional argument `fast` of `block_solve`. The reference loops gave the same bits as the default ones and were only slower; they now live in the tests. In Python, `kernel=` is accepted with a `DeprecationWarning` and has no effect.
- **C++:** the overloads of `solve` became one function with the default `singular = Singular::relative`. Calls compile as before; code must be recompiled.
- The long solver and integrator routines are split into smaller ones. Results are unchanged, bit for bit, with GCC on Linux and Clang on macOS. In the Fortran core, blocks with n = 1 take about 10–25% longer (up to 15% for n = 2); blocks with n ≥ 5 take the same time.

## 0.1.3 — 2026-11-10

### Added
- **Notebook 6 · Surface pH during GITT:** H⁺ diffusion across a boundary layer with a switched surface flux, integrated with `bs.integrate` one pulse segment at a time and validated against the exact Fourier/superposition solution (second-order convergence, rtol convergence to the spatial floor, short- and long-time limits). Its validation results are asserted, so CI catches regressions.

### Changed
- **macOS wheels need macOS 15 or newer** (was 14 for arm64). GitHub retires its macOS 14 runners on 2 November 2026; on macOS 15 runners the bundled gfortran runtime (libgfortran, libquadmath) requires macOS 15. On macOS 14, install from the sdist (needs gfortran); released 0.1.2 wheels are unaffected.
- **Fortran core, small blocks:** the partial-pivot block solve uses explicit scalar loops instead of row sections and swap temporaries. For n = 1–3 the Fortran core was 1.3–2.2× slower than C++; called from Fortran it is now within 1.11–1.13×, and through the C ABI within 1.26–1.37×. Results are bit-identical (same operations in the same order; checked against the previous kernel on 960 random systems, and by the existing kernel and legacy tests). Larger blocks are unchanged.

## 0.1.2 — 2026-09-28

### Added (reproduction of archival results)
- **`singular` option for `solve`** (Fortran `band_solve(..., singular=)`, C `bandsolver_f_solve_ex`, C++ `solve(view, dc, pivot, Singular)`, Python `singular="relative"|"exact"`). The default `relative` keeps the n·ε·max|block| threshold. `exact` treats only an exactly zero pivot as singular, as the archival `MATINV` did. With `pivot="legacy"` it reproduces archival runs that pass through nearly singular blocks, which the relative rule stops. Existing signatures and the C structs are unchanged.
- Docs: bit-exact reproduction of an archival program needs bandsolver built without FMA contraction (`-ffp-contract=off`); the "0 ulp" validation claim now states the build condition it was measured under.

### Changed
- Layer 1 benchmark figures refreshed from the rerun made with the Fortran fast kernel: BAND is 1.6–3.9× faster than banded LAPACK (was quoted as up to 5.8×) and 2.3–8.8× faster than SuperLU (was up to 12×). Medians are unchanged within noise.

### Added
- **Adaptive DAE integrator** (`bs.integrate`, C++ `integrate()`): variable-step BDF of order 1–2 with local error control, an algebraic-variable mask and exact output times. Jacobians come from a user callback or from finite differences.
  - Switchable options: `adaptive`, `max_order`, `jacobian_reuse` (across steps).
  - New example: `examples/adaptive_integration.py`.
  - A Fortran port is planned.
  - **Benchmarked** (`docs/benchmarks.md`, notebook 5): with Jacobian reuse, fixed-step BDF2 is up to 3.6× faster than a hand-written full-Newton loop at identical accuracy, and has the cheapest time step of all the stacks tested. Turning reuse off costs 1.6–2.5×. Adaptive BDF1–2 matches IDA's cost per step but needs more steps at tight final-time tolerances (order ≤ 2).
- **Factor/solve split:** `factor()` / `Factorization` in C++, Fortran, the C ABI (opaque handle) and Python (`bs.factor`). A re-solve is 2–12× cheaper than a one-shot solve.
- **Jacobian reuse option** (modified Newton; off by default): `jacobian_reuse`, `reuse_max_iter`, `reuse_contraction`, and an optional residual-only callback (`bandsolver_f_newton_ex` in C; the `band_problem%residual` override in Fortran).
  - `newton_fd` with reuse spends one residual evaluation per reuse iteration.
  - Results report `jacobian_evaluations` and `factorizations`.
  - C ABI: fields are appended to `bandsolver_newton_options` / `bandsolver_newton_result`.
- **Fortran fast kernel** (`kernel` option, default `fast`): column-major loops in the partial-pivot path, bit-identical to the archival loop order (`reference`) with gfortran and equal to rounding with other compilers. Intel Fortran builds now use the precise FP model.
  - The Fortran core is now at parity with C++ for blocks n ≥ 5 when called from Fortran, and within 1.06–1.34× through the C ABI (previously 1.5–2.2×).
  - C ABI: `bandsolver_f_solve_kernel` was added, and **`bandsolver_newton_options` gains a trailing `kernel` field**. C callers that initialise it with `bandsolver_f_default_options` need no change.
- **Solver comparison (layers 1–2):**
  - `benchmarks/` holds pinned requirements, an environment recorder, the Python scripts and a native C++ timing harness (`-DBANDSOLVER_BUILD_BENCHMARKS=ON`).
  - `docs/benchmarks.md` has the results, method and caveats.
  - Notebook **5 · Benchmarks** summarises the saved results.
  - BAND vs LAPACK banded, SuperLU and dense solves; fixed-step BAND vs SUNDIALS IDA and SciPy BDF on the binary-electrolyte DAE.
- Notebook **4 · Finite differences vs finite volumes**: an electrode/separator diffusion problem with a porosity/diffusivity jump, solved with nodal FD, FD with interface flux matching, and FV. It compares conservation (FV to round-off; nodal FD +8 % salt) and spatial order (FV 2, FD-matched 1, nodal FD 0), shows FV on a graded mesh (38–49× lower error at equal node count), shows FD and FV are identical for smooth single-material problems, and gives a decision guide.

## 0.1.1 — 2026-09-27

### Added
- **Finite-difference Jacobians** (Appendix C's "AUTOBAND" idea). `fd_jacobian`, `newton_fd` and `check_jacobian` are available in C++, Fortran, the C ABI and Python (both backends).
  - A block Jacobian, including the X/Y endpoint blocks, costs 3n + 1 residual evaluations regardless of the grid size.
  - `check_jacobian` reports the worst mismatch per block with its node, row and column.
- **Tutorial notebooks** (`notebooks/`), each with LaTeX derivations, implementation and validation against analytic solutions:
  - getting started;
  - coupled transient Nernst–Planck transport in a binary electrolyte;
  - the Newman–Tobias porous-electrode current distribution with Butler–Volmer kinetics.
- **Prebuilt wheels** for CPython 3.9–3.15 on Linux (x86_64, aarch64), macOS (arm64, x86_64) and Windows (x86_64), with the Fortran runtime bundled.
- **CI** on the same five platforms, including Windows with Intel ifx and MSVC.
- `CITATION.cff`, Zenodo metadata, and `bandsolver.__version__`.

### Fixed
- `band_solve` (Fortran) now validates its arguments before writing its output array.

## 0.1.0 — 2026-09-26

- First public release. It provides the BAND block solver with partial and legacy pivoting, and a Newton driver, in Fortran 2008 (with a C ABI) and C++17, with Python bindings for both.
- The documentation covers the formulation, the API, validation and provenance.
