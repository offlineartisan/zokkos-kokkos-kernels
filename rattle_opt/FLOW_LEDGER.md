# Kokkos Kernels Rattlecage Flow Ledger (`rattle_opt/FLOW_LEDGER.md`)

## Session Metadata

- **Date:** 2026-12-27 (upgraded from 2026-12-25 baseline using latest `@rattle_dsp_proofs` `3721009d4`)
- **Host CPU:** AMD Ryzen 9 7900X3D (12-core / 24-thread, AVX2 + FMA + AVX-512, 128 MiB L3)
- **OS:** Linux x86-64
- **Compilers:** GCC 16.2.1 (`g++ -O3 -std=c++20 -march=znver4 -fno-fast-math -ffp-contract=off`), Clang 23.1.5, Rattle + AnTT (`$RATTLE_DSP/rattle`)
- **Upstream Commit:** `69e6aa36c2da633d9bd6e2b8ba4a1ffb0e449693` (`kokkos/kokkos-kernels` `develop`, v5.3.99)
- **Branch:** `feature/rattle-opt` (all Rattle artifacts strictly confined to `rattle_opt/`)
- **License:** `Apache-2.0 WITH LLVM-exception` (permissive; 0 copyleft dependencies)

## Stage 1: Frozen Oracle & Shipped Baselines

- **Oracle Generator:** `rattle_opt/oracle/gen_oracle.cpp` (SplitMix64 deterministic fixtures; original 17 files bit-identical, plus `ref_nrm2.bin` and `ref_iamax.bin` on the existing `in_blas_x.bin` — 19/19 verified via `sha256sum -c oracle/SHA256SUMS.txt`).
- **Golden Digests (`oracle/SHA256SUMS.txt`):**
  - `ref_spmv_y.bin`: `78d341df06b09cfa91db9255541f21614066736b07a29d1177417245f14682b2` (`4096x4096`, `nnz = 65536`, 16 nnz/row: 8 banded + 8 scattered)
  - `ref_gemm_c.bin`: `f69a75a1e65a45e5901ca3a057c7e681d5b55cac2f3a0ced3e69854640227bc5` (`nbatch = 1024`, `8x8x8` row-major contiguous)
  - `ref_dot.bin`: `afeec37138f8fc28f18b1279d99a3fc4aa2429d9f1ae7873ab0c3c796f9d5918` (`N = 65536`, value `-80.851209911924002`)
  - `ref_axpby_y.bin`: `a080567acaa7e046bca3af86b0bb72b2b2074efe04965997dc67396e1e9613be` (`N = 65536`)
  - `ref_nrm2.bin`: `dfa348557d3ac64cc837e73c3dd5b4648b5abf54a9bf80d2a3aba83215290d2e` (`N = 65536`, value `148.1839042638392`)
  - `ref_iamax.bin`: `06fa93756954c9cc6a3b8b51411543ceb1e93a7d2dabaa81808bf48b021ee562` (`N = 65536`, 1-based index `52941`)
- **Reused `@rattle_dsp_proofs//dsp_core` Primitives (commit `3721009d4`, 0 single-repo and 0 cross-repo duplicates verified by `dup_scan.py`):**
  - `dsp_core::{add64, mul64, sub64, fir_mac64, fir_mac_fma64, fir_mac_fma_f64x4, hsum4_f64x4, load_f64x4, store_f64x4, dot_seq64, self_dot64, sqrt64_total}` (removed local `splat_f64x4`/`add_f64x4`/`mul_f64x4`/`fma_f64x4`/`hsum_f64x4` wrappers that previously collided with sibling repos)
  - `Rattle.dsp_core.specs.Lanes.{zero64, one64, lane_f64, clane_f64}`
  - `Rattle.dsp_core.specs.Csr.{u32_at, valid_csr}`
  - `Rattle.dsp_core.specs.Dot.{dot_seq64, fir_mac64, fir_mac_fma64, hsum4_f64, dot_seq_q, dot_lane4_q, dot_lane8_q, dot8_hsum_q, dot8_q, dot_4way_q, dot16_q}`
  - `Rattle.dsp_core.specs.Geom.aabb_max_spec`
  - `Rattle.dsp_core.specs.Lemmas.DotAlgebra.{dot_4way_eq_seq_q, dot_4way_n_eq_seq_q, dot8_blocks_eq_seq_q, dot8_eq_seq_q, dot16_eq_seq_q}`
  - `Rattle.dsp_core.specs.Lemmas.L2Algebra.{l2_seq_self_zero_q, l2_seq_sym_q}` and `SqrtMono.sqrt64_mono_le`
  - `Rattle.dsp_core.specs.Lemmas.FloatMinMax.{absmax_step, absmax_step_nonneg, eq_absmax_step_swap}`
  - `Rattle.dsp_core.specs.Lemmas.SimdLanes.splat_lane_eq` and `SimdLanes64.{lane_f64_set_same, lane_f64_set_other, simd_op64, simd_add64_cc, simd_mul64, simd_fma64, simd_abs64, simd_lt64}`
  - `Rattle.dsp_core.specs.Lemmas.Canon.canon` and `ErrorExamples`/`ErrorFloats`/`ErrorLinear`/`Estimate`/`Near` (Regime C `ℝ` forward error toolkit)

## Stage 2 & 3: Proved Rattle Crate & C ABI Bridge (`//kk_kernels:kk_kernels`, `//:libkokkos_kernels_rattle.so`)

All 12 kernels (`base` + `opt` across 6 tracks) live in `//kk_kernels:kk_kernels` (`#![total]`, `proved = True`, **0 axioms**, **0 `unsafe`**, **0 duplicates**) and are exported via `//:kk_bridge` -> `build/libkokkos_kernels_rattle.so` (`o3 = True, whole_program = True`, 12 `kk_rattle_*` C ABI symbols).

| Kernel Pair | Architecture (`base` / `opt`) | Regime | Axioms | `unsafe` | `proved` | Planted-Bug Check | Status |
|---|---|---|---:|---:|---|---|---|
| `spmv_csr_f64_{base,opt}` | 4-way split scalar (`KokkosSparse_spmv_impl.hpp`) / 4-way interleaved scalar FMA (`vfmadd231sd`, single induction var `j < j4`, 0 GPR spills, hoisted `beta == 0`) | B (`0 ULP`) / C (`1.776e-15`, `441 ULP`) | 0 | 0 | `True` (`#![total]`) | **PB-1 caught RED** (`values[j+3] -> values[j+2]` rejected by AnTT) | **PASS** |
| `batched_gemm_8x8_f64_{base,opt}` | Exact `SerialGemm<NT,NT,Blocked>` / 4x8 `f64x4` FMA microkernel (`gemm_panel_4x8_acc` + hoisted `beta == 0` / `va` / `vb` outside batch loop) | B (`0 ULP`) / C (`1.776e-15`) | 0 | 0 | `True` (`#![total]`) | **PB-2 caught RED** (`va * lo -> va * hi` rejected by AnTT) | **PASS** |
| `blas_dot_f64_{base,opt}` | `dsp_core::dot_seq64` / 4-way `f64x4` SIMD FMA (16 doubles/iter) + `dsp_core::hsum4_f64x4` + `ℚ` equivalence (`dot16_eq_seq_q`) | B (`0 ULP`) / C (`rel=5.976e-15`, `err_vs_ld=1.421e-14`) | 0 | 0 | `True` (`#![total]`) | Caught RED (`i+12 -> i+8` rejected by AnTT) | **PASS** |
| `blas_axpby_f64_{base,opt}` | Scalar mul+add / 4x-unrolled `f64x4` FMA (16 doubles/iter, load-before-store) + hoisted NaN-safe `beta == 0` guard | B (`0 ULP`) / C (`2.220e-16`) | 0 | 0 | `True` (`#![total]`) | **PB-3 caught RED** (`r3 -> r2` rejected by AnTT) | **PASS** |
| `blas_nrm2_f64_{base,opt}` | `dsp_core::sqrt64_total(self_dot64(x))` / 4-way `f64x4` self-dot FMA + `hsum4_f64x4` + `sqrt64_total` | B (`0 ULP`) / C (`rel=1.534e-15`, **`err_vs_ld=0.000e+00`**) | 0 | 0 | `True` (`#![total]`) | **PB-4 caught RED** (dropping `sqrt64_total` rejected by AnTT) | **PASS** |
| `blas_iamax_f64_{base,opt}` | Scalar 1-based BLAS `idamax` / single-pass 16-wide AVX2 mask-OR block-skipping (`((m0\|m1)\|(m2\|m3)).any()`, `vcmpltpd`+`vmovmskpd`) | **Bit-exact (`0` diff on ALL IEEE-754 incl. ties & NaNs)** | 0 | 0 | `True` (`#![total]`) | **PB-5 caught RED** (dropping `m3` rejected by AnTT) | **PASS** |
| `//:kk_bridge` + `//:libkokkos_kernels_rattle.so` | Tier 1 proved C ABI wrapper (`o3=True, whole_program=True`, 12 `kk_rattle_*` symbols) | Tier 1 | 0 | `#[unsafe(no_mangle)]` only | `True` (`#![total]`) | 19/19 C++ FFI parity checks PASS | **PASS** |

- **`objdump -d` Audit (`build/libkokkos_kernels_rattle.so`):**
  - **0 `ud2` instructions** across all 25 `kk_rattle_*` / `kk_kernels::*` functions.
  - **381 hardware FMA instructions**, **852 `%ymm` vector references**, **12 defined `T kk_rattle_*` symbols**.
- **`dup_scan.py` Audit:** **0 DUPLICATE** declarations and **0 same-name collisions** both single-repo (`--min 2 --extra rattle_opt`) and cross-repo against sibling `zokkos-13` crates (`sundials`, `mfem`, `dealii`, `EKAT`, `parthenon`, `athenak`).
- **Additional 0-Axiom Proofs (`kk_kernels/proofs/Lib.antt`):** `kk_iamax_val_eq_absmax_step` (connecting `kk_iamax_scan` to `dsp_core::FloatMinMax::absmax_step`), `spmv_row_scale_q`, `spmv_row_add_q`, `dot_seq_scale_l_q`, `dot_seq_add_l_q`, `dot_seq_comm_q`, `axpby_beta_zero_q`, `axpby_comm_q`, plus Regime C `ℝ` forward error bounds `axpby_elem_near` and `spmv_fma_step_near`.
- **0-Axiom Gate (`rg`):** **0 hits** for `axiom`, `unproved`, `proved = False`; **0 `unsafe` blocks** in `kk_kernels/src/`.

## Stage 5: Direct C++ FFI Parity & Pinned CPU-0 Multi-Arm Benchmarks

Measured via `taskset -c 0 ./build/test_rattle_ffi --oracle-dir oracle --rounds 25` (5 warmup + 25 timed rounds, median reported; GCC 16.2.1 `-O3 -std=c++20 -march=znver4 -fno-fast-math -ffp-contract=off` for `shipped` baseline; note concurrent multi-agent host activity can introduce minor run-to-run variance):

### Oracle Parity Summary

| Kernel | `rattle-base` vs Frozen `ref_*.bin` | `rattle-opt` vs Frozen `ref_*.bin` | Notes |
|---|---|---|---|
| `spmv_csr_f64` | **0.000e+00** (0 ULP, 0 bit diffs) | **1.776e-15** (`max_abs`, 441 ULP) | 4-way interleaved scalar FMA (`vfmadd231sd`) |
| `batched_gemm_8x8_f64` | **0.000e+00** (0 ULP, 0 bit diffs) | **1.776e-15** (`max_abs`) | 4x8 `f64x4` FMA microkernel, hoisted `beta == 0` |
| `blas_dot_f64` | **0.000e+00** (0 ULP, 0 bit diffs) | **rel = 5.976e-15** (`max_abs = 4.832e-13`, 34 ULP) | vs 80-bit `long double`: `opt` err `1.421e-14` (**33x more accurate** than sequential `4.690e-13`) |
| `blas_axpby_f64` | **0.000e+00** (0 ULP, 0 bit diffs) | **2.220e-16** (`max_abs`) | 4x `f64x4` FMA, NaN-safe `beta == 0.0` overwrite PASS |
| `blas_nrm2_f64` | **0.000e+00** (0 ULP, 0 bit diffs) | **rel = 1.534e-15** (`max_abs = 2.274e-13`, 8 ULP) | vs 80-bit `long double`: **`opt` err `0.000e+00`** (0 ULP vs `2.274e-13` for sequential) |
| `blas_iamax_f64` | **Exact (`52941`)** | **Exact (`52941`)** | Bit-exact on oracle + empty/ties/NaN/`±inf`/block-boundary edge cases |

### Pinned CPU-0 Multi-Arm Timing Table (Median of 25 Rounds)

| Kernel (Workload) | Shipped C++ (GCC 16.2.1) | Rattle-Base FFI | Rattle-Opt FFI (AVX2+FMA) | `Opt / Shipped` | `Opt / Base` |
|---|---:|---:|---:|---:|---:|
| `spmv_csr_f64` (`4096x4096`, `nnz=65536`) | 0.429 ns/nnz (28.14 µs) | 0.374 ns/nnz (24.54 µs) | **0.368 ns/nnz** (24.12 µs) | **1.17x** | **1.02x** |
| `batched_gemm_8x8_f64` (`1024x 8x8x8`) | 109.09 ns/mat (**9.39 GFLOP/s**) | 151.62 ns/mat (6.75 GFLOP/s) | **29.25 ns/mat** (**35.00 GFLOP/s**) | **3.73x** | **5.18x** |
| `blas_dot_f64` (`N=65536`) | 0.600 ns/elem (39.30 µs) | 0.593 ns/elem (38.85 µs) | **0.128 ns/elem** (8.37 µs) | **4.70x** | **4.64x** |
| `blas_axpby_f64` (`N=65536`) | 0.185 ns/elem (12.12 µs) | 0.180 ns/elem (11.77 µs) | **0.178 ns/elem** (11.67 µs) | **1.04x** | **1.01x** |
| `blas_nrm2_f64` (`N=65536`) | 0.614 ns/elem (40.23 µs) | 0.614 ns/elem (40.23 µs) | **0.065 ns/elem** (4.23 µs) | **9.51x** | **9.51x** |
| `blas_iamax_f64` (`N=65536`) | 0.901 ns/elem (59.07 µs) | 0.449 ns/elem (29.45 µs) | **0.094 ns/elem** (6.13 µs) | **9.63x** | **4.80x** |

## Stage 6: Native C++ Backport (`perf/rattle-opt` off `develop` `69e6aa3`)

- **Branch & Commit:** `perf/rattle-opt` at `8d6ae02` (clean topic branch off `develop` `69e6aa3`; **0 `rattle_opt/` files**, **0 Rattle references**, portable ISO C++20, zero intrinsics, zero external dependencies).
- **Honest Verification Scope:** The native C++ backport is **not** formally verified; it transfers the algorithmic structures discovered in the proved Rattle crate and is empirically verified via unit tests, multi-compiler builds, sanitizers, stack-usage audit, planted-bug checks, and cross-arch ARM64 parity.
- **Edited Headers (4 files, `+425 / -1`):**
  - `blas/impl/KokkosBlas1_dot_impl.hpp`: 16-lane independent-accumulator loop + balanced binary tree reduction for contiguous real floating-point vectors in `Kokkos::Serial`.
  - `blas/impl/KokkosBlas1_nrm2_impl.hpp`: 16-lane independent-accumulator self-dot + balanced binary tree reduction for contiguous real floating-point vectors in `Kokkos::Serial`.
  - `blas/impl/KokkosBlas1_iamax_impl.hpp`: 64-element block-skipping unsigned abs-bit filter via C++20 `std::bit_cast` (`std::numeric_limits::is_iec559`, 32/64-bit) + exact IEEE-754 scalar scan on hit blocks and early NaN return at index 0 (`Kokkos::Serial` emits AVX-512 `vpandq`/`vpmaxuq` on x86-64 and NEON `umax` on AArch64; 100% bit-exact for ties, signed zeros, subnormals, `±inf`, and NaNs).
  - `batched/dense/impl/KokkosBatched_Gemm_Serial_Internal.hpp`: 4x8 row-major and 8x4 col-major host register-blocked microkernels with factored `*_tail` helpers and fused `beta={0,1,general}` epilogue (NaN-safe `beta == 0` overwrite; 0 ULP bit-exact with upstream at `-ffp-contract=off`).
  - `spmv_csr_f64` and `blas_axpby_f64` were intentionally left untouched in native C++ because unmodified `develop` `Kokkos::Serial` already saturates L2/cache bandwidth on `znver4`.
- **Empirical Verification (`perf/rattle-opt` `8d6ae02`):**
  - **Official Kokkos Kernels Unit Tests** (GCC 16.2.1, Release, `-march=znver4 -fno-fast-math -Werror`, `LayoutLeft + LayoutRight`, `Serial + OpenMP`, `-DKokkos_ROOT` v5.3.99): **220/220 PASS** (`KokkosKernels_blas_serial` 78/78, `KokkosKernels_batched_gemm_serial` 32/32, `KokkosKernels_blas_openmp` 78/78, `KokkosKernels_batched_gemm_openmp` 32/32).
  - **Multi-Compiler & Sanitizers (`-Wall -Wextra -Wshadow -pedantic -Werror`):** GCC 16.2.1 (default & `-ffp-contract=off`), Clang 23.1.5 (default & `-ffp-contract=off`), GCC ASan+UBSan (`-O2 -g -fsanitize=address,undefined`): **0 warnings, 0 errors, all parity & edge-type (`float`, `Kokkos::complex<double>`, strided subviews, lengths `0..257`, `Transpose`, `alpha=0`) tests PASS**.
  - **Native Planted-Bug Checks (6/6 caught RED, restored GREEN):** `NPB-1` (`dot` dropped `acc[15]`), `NPB-2` (`nrm2` skipped `take_sqrt`), `NPB-3` (`iamax` fast-path block hit `val >= maxval`), `NPB-4` (`gemm` disabled NaN-safe `beta_zero`), `NPB-5a` (`gemm` row-major `acc[3][jj]` perturbation caught by official `KokkosKernels_batched_gemm_serial`), `NPB-5b` (`dot` dropped `acc[15]` caught by official `KokkosKernels_blas_serial`).
  - **Stack Usage (`-fstack-usage`) & Code Size (`size`):** `KokkosBlas::dot` `1088 B -> 640 B` (`-448 B`), `V_Iamax_Invoke` `448/480 B -> 128 B` (`-320/-352 B`), `V_Nrm2_Invoke` inlined into `KokkosBlas::nrm2` (`160+432 B -> 192 B`), `SerialGemmInternal<Blocked>::invoke` `448 B -> 448 B` (`+0 B`; `serial_gemm_host_*_blocked` `304 B`, `*_tail` `832 B`), overall max frame `4112 B -> 3488 B`, `.text` delta `+5,784 B` (+1.04%).
  - **ARM64 Cross-Arch FP-Contraction Check (`zig c++ 0.17.1 -target aarch64-linux-musl` + `qemu-aarch64-static 11.1.3`, correctness only):**
    - Default (`174` NEON `fmla`, `17` NEON `umax`): `blas_dot` & `blas_nrm2` `0.000e+00` (`0 ULP` vs `long double`), `blas_iamax` bit-exact + all edges PASS, `batched_gemm_8x8` `max_abs = 1.776e-15` (pure FP-contraction rounding, matching x86-64) + all odd shapes PASS.
    - `-ffp-contract=off` (`0` `fmla`): `batched_gemm_8x8` **`0.000e+00` (`0 ULP` vs upstream oracle)**, `blas_dot` & `blas_nrm2` `0 ULP` vs `long double`, `blas_iamax` bit-exact.

### Back-to-Back Pinned CPU-0 4-Arm Benchmark (Median of 25 Rounds, `load average: 7.84`)

Measured back-to-back via `OMP_PROC_BIND=false taskset -c 0` (GCC 16.2.1 `-O3 -std=c++20 -march=znver4 -fno-fast-math`, AMD Ryzen 9 7900X3D, concurrent host load ~7.8):

| Kernel (Workload) | Shipped `develop` (`Kokkos::Serial`) | Native Backport (`perf/rattle-opt`) | Native Speedup | Rattle-Base FFI | Rattle-Opt FFI | Rattle `Opt/Ship` |
|---|---:|---:|---:|---:|---:|---:|
| `batched_gemm_8x8R` (`1024x 8x8x8` RM) | 101.23 µs (10.36 GF/s) | **28.88 µs (36.30 GF/s)** | **3.50x** | 161.60 µs (6.49 GF/s) | 32.99 µs (31.78 GF/s) | 3.33x |
| `batched_gemm_8x8L` (`1024x 8x8x8` CM) | 94.63 µs (11.08 GF/s) | **30.85 µs (33.99 GF/s)** | **3.07x** | — | — | — |
| `blas_dot_f64` (`N=65536`) | 39.19 µs (0.598 ns/el) | **7.68 µs (0.117 ns/el)** | **5.11x** | 38.32 µs | 8.33 µs | 4.63x |
| `blas_nrm2_f64` (`N=65536`) | 39.12 µs (0.597 ns/el) | **3.90 µs (0.059 ns/el)** | **10.04x** | 38.85 µs | 4.30 µs | 9.31x |
| `blas_iamax_f64` (`N=65536`) | 35.13 µs (0.536 ns/el) | **4.80 µs (0.073 ns/el)** | **7.32x** | 28.73 µs | 6.20 µs | 9.34x |
| `spmv_csr_f64` (`4096x4096`, `nnz=65536`) | 26.76 µs (0.408 ns/nz) | 24.78 µs (untouched) | 1.08x (noise) | 24.00 µs | 25.48 µs | 1.01x |
| `blas_axpby_f64` (`N=65536`) | 10.76 µs (0.164 ns/el) | 10.18 µs (untouched) | 1.06x (noise) | 12.90 µs | 12.46 µs | 0.97x |

## Verification Gate

- `rattle_opt/scripts/check.sh`: **5/5 gates PASSED (`exit 0`)** covering Bazel formal proofs + tests (`--jobs=4 --nocache_test_results //kk_kernels:all @rattle_dsp_proofs//dsp_core:dsp_core_test`), shared library build (`syms=12, fma=381, ymm=852`), 0-axiom/0-unsafe/0-duplicate audits, `objdump -d` 0-`ud2` (25 functions), oracle SHA-256 integrity (19 files), and pinned CPU-0 C++ FFI parity & benchmark.
