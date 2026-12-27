// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef KOKKOSBATCHED_GEMM_SERIAL_INTERNAL_HPP
#define KOKKOSBATCHED_GEMM_SERIAL_INTERNAL_HPP

/// \author Kyungjoo Kim (kyukim@sandia.gov)

#include <type_traits>
#include "KokkosBatched_Util.hpp"

#include "KokkosBlas1_set_impl.hpp"
#include "KokkosBlas1_serial_scal_impl.hpp"

#include "KokkosBatched_InnerGemmFixC_Serial_Impl.hpp"

namespace KokkosBatched {
namespace Impl {

///
/// Serial Internal Impl
/// ====================

template <typename ArgAlgo>
struct SerialGemmInternal {
  template <typename OpA, typename OpB, typename ScalarType, typename ValueType>
  KOKKOS_INLINE_FUNCTION static int invoke(OpA opA, OpB opB, const int m, const int n, const int k,
                                           const ScalarType alpha, const ValueType *KOKKOS_RESTRICT A, const int as0,
                                           const int as1, const ValueType *KOKKOS_RESTRICT B, const int bs0,
                                           const int bs1, const ScalarType beta,
                                           /**/ ValueType *KOKKOS_RESTRICT C, const int cs0, const int cs1);
};

template <>
template <typename OpA, typename OpB, typename ScalarType, typename ValueType>
KOKKOS_INLINE_FUNCTION int SerialGemmInternal<Algo::Gemm::Unblocked>::invoke(
    OpA opA, OpB opB, const int m, const int n, const int k, const ScalarType alpha, const ValueType *KOKKOS_RESTRICT A,
    const int as0, const int as1, const ValueType *KOKKOS_RESTRICT B, const int bs0, const int bs1,
    const ScalarType beta,
    /**/ ValueType *KOKKOS_RESTRICT C, const int cs0, const int cs1) {
  // C = beta C + alpha A B
  // C (m x n), A(m x k), B(k x n)

  const ScalarType one(1.0), zero(0.0);

  if (beta == zero)
    KokkosBlas::Impl::SerialSetInternal::invoke(m, n, zero, C, cs0, cs1);
  else if (beta != one)
    KokkosBlas::Impl::SerialScaleInternal::invoke(m, n, beta, C, cs0, cs1);

  if (alpha != zero) {
    ValueType *KOKKOS_RESTRICT pC = C;
    for (int p = 0; p < k; ++p) {
      const ValueType *KOKKOS_RESTRICT pA = A + p * as1, *KOKKOS_RESTRICT pB = B + p * bs0;
      for (int i = 0; i < m; ++i) {
        const ValueType tA(alpha * opA(pA[i * as0]));
#if defined(KOKKOS_ENABLE_PRAGMA_UNROLL)
#pragma unroll
#endif
        for (int j = 0; j < n; ++j) pC[i * cs0 + j * cs1] += tA * opB(pB[j * bs1]);
      }
    }
  }
  return 0;
}

template <typename ValueType>
inline void serial_gemm_update_elem(ValueType &c_ref, const ValueType alpha, const ValueType beta,
                                    const ValueType dot) {
  if (beta == ValueType(0)) {
    c_ref = alpha * dot;
  } else if (beta == ValueType(1)) {
    c_ref += alpha * dot;
  } else {
    c_ref = c_ref * beta + alpha * dot;
  }
}

template <typename ValueType>
inline void serial_gemm_host_rowmajor_tail(const int m, const int n, const int k, const int m4, const int n8,
                                           const ValueType alpha, const ValueType *KOKKOS_RESTRICT A, const int as0,
                                           const ValueType *KOKKOS_RESTRICT B, const int bs0, const ValueType beta,
                                           ValueType *KOKKOS_RESTRICT C, const int cs0) {
  for (int i = 0; i < m4; i += 4) {
    const ValueType *KOKKOS_RESTRICT a0 = A + (i + 0) * as0;
    const ValueType *KOKKOS_RESTRICT a1 = A + (i + 1) * as0;
    const ValueType *KOKKOS_RESTRICT a2 = A + (i + 2) * as0;
    const ValueType *KOKKOS_RESTRICT a3 = A + (i + 3) * as0;
    int j                               = n8;
    for (; j + 4 <= n; j += 4) {
      ValueType acc[4][4] = {};
      for (int p = 0; p < k; ++p) {
        const ValueType av0 = a0[p], av1 = a1[p], av2 = a2[p], av3 = a3[p];
        const ValueType *KOKKOS_RESTRICT bp = B + p * bs0 + j;
        for (int jj = 0; jj < 4; ++jj) {
          const ValueType bv = bp[jj];
          acc[0][jj] += av0 * bv;
          acc[1][jj] += av1 * bv;
          acc[2][jj] += av2 * bv;
          acc[3][jj] += av3 * bv;
        }
      }
      for (int ii = 0; ii < 4; ++ii) {
        ValueType *KOKKOS_RESTRICT cp = C + (i + ii) * cs0 + j;
        for (int jj = 0; jj < 4; ++jj) {
          serial_gemm_update_elem(cp[jj], alpha, beta, acc[ii][jj]);
        }
      }
    }
    for (; j < n; ++j) {
      ValueType s0(0), s1(0), s2(0), s3(0);
      for (int p = 0; p < k; ++p) {
        const ValueType bv = B[p * bs0 + j];
        s0 += a0[p] * bv;
        s1 += a1[p] * bv;
        s2 += a2[p] * bv;
        s3 += a3[p] * bv;
      }
      serial_gemm_update_elem(C[(i + 0) * cs0 + j], alpha, beta, s0);
      serial_gemm_update_elem(C[(i + 1) * cs0 + j], alpha, beta, s1);
      serial_gemm_update_elem(C[(i + 2) * cs0 + j], alpha, beta, s2);
      serial_gemm_update_elem(C[(i + 3) * cs0 + j], alpha, beta, s3);
    }
  }
  for (int i = m4; i < m; ++i) {
    const ValueType *KOKKOS_RESTRICT ai = A + i * as0;
    ValueType *KOKKOS_RESTRICT ci       = C + i * cs0;
    int j                               = 0;
    for (; j + 8 <= n; j += 8) {
      ValueType acc[8] = {};
      for (int p = 0; p < k; ++p) {
        const ValueType av                  = ai[p];
        const ValueType *KOKKOS_RESTRICT bp = B + p * bs0 + j;
        for (int jj = 0; jj < 8; ++jj) acc[jj] += av * bp[jj];
      }
      for (int jj = 0; jj < 8; ++jj) serial_gemm_update_elem(ci[j + jj], alpha, beta, acc[jj]);
    }
    for (; j < n; ++j) {
      ValueType s(0);
      for (int p = 0; p < k; ++p) s += ai[p] * B[p * bs0 + j];
      serial_gemm_update_elem(ci[j], alpha, beta, s);
    }
  }
}

template <typename ValueType>
inline void serial_gemm_host_rowmajor_blocked(const int m, const int n, const int k, const ValueType alpha,
                                              const ValueType *KOKKOS_RESTRICT A, const int as0,
                                              const ValueType *KOKKOS_RESTRICT B, const int bs0, const ValueType beta,
                                              ValueType *KOKKOS_RESTRICT C, const int cs0) {
  const int m4          = (m / 4) * 4;
  const int n8          = (n / 8) * 8;
  const bool beta_zero  = (beta == ValueType(0));
  const bool beta_one   = (beta == ValueType(1));
  for (int i = 0; i < m4; i += 4) {
    const ValueType *KOKKOS_RESTRICT a0 = A + (i + 0) * as0;
    const ValueType *KOKKOS_RESTRICT a1 = A + (i + 1) * as0;
    const ValueType *KOKKOS_RESTRICT a2 = A + (i + 2) * as0;
    const ValueType *KOKKOS_RESTRICT a3 = A + (i + 3) * as0;
    for (int j = 0; j < n8; j += 8) {
      ValueType acc[4][8] = {};
      for (int p = 0; p < k; ++p) {
        const ValueType av0 = a0[p], av1 = a1[p], av2 = a2[p], av3 = a3[p];
        const ValueType *KOKKOS_RESTRICT bp = B + p * bs0 + j;
        for (int jj = 0; jj < 8; ++jj) {
          const ValueType bv = bp[jj];
          acc[0][jj] += av0 * bv;
          acc[1][jj] += av1 * bv;
          acc[2][jj] += av2 * bv;
          acc[3][jj] += av3 * bv;
        }
      }
      if (beta_zero) {
        for (int ii = 0; ii < 4; ++ii) {
          ValueType *KOKKOS_RESTRICT cp = C + (i + ii) * cs0 + j;
          for (int jj = 0; jj < 8; ++jj) cp[jj] = alpha * acc[ii][jj];
        }
      } else if (beta_one) {
        for (int ii = 0; ii < 4; ++ii) {
          ValueType *KOKKOS_RESTRICT cp = C + (i + ii) * cs0 + j;
          for (int jj = 0; jj < 8; ++jj) cp[jj] += alpha * acc[ii][jj];
        }
      } else {
        for (int ii = 0; ii < 4; ++ii) {
          ValueType *KOKKOS_RESTRICT cp = C + (i + ii) * cs0 + j;
          for (int jj = 0; jj < 8; ++jj) cp[jj] = cp[jj] * beta + alpha * acc[ii][jj];
        }
      }
    }
  }
  if (m4 != m || n8 != n) {
    serial_gemm_host_rowmajor_tail(m, n, k, m4, n8, alpha, A, as0, B, bs0, beta, C, cs0);
  }
}

template <typename ValueType>
inline void serial_gemm_host_colmajor_tail(const int m, const int n, const int k, const int m8, const int n4,
                                           const ValueType alpha, const ValueType *KOKKOS_RESTRICT A, const int as1,
                                           const ValueType *KOKKOS_RESTRICT B, const int bs1, const ValueType beta,
                                           ValueType *KOKKOS_RESTRICT C, const int cs1) {
  for (int j = 0; j < n4; j += 4) {
    const ValueType *KOKKOS_RESTRICT b0 = B + (j + 0) * bs1;
    const ValueType *KOKKOS_RESTRICT b1 = B + (j + 1) * bs1;
    const ValueType *KOKKOS_RESTRICT b2 = B + (j + 2) * bs1;
    const ValueType *KOKKOS_RESTRICT b3 = B + (j + 3) * bs1;
    int i                               = m8;
    for (; i + 4 <= m; i += 4) {
      ValueType acc[4][4] = {};
      for (int p = 0; p < k; ++p) {
        const ValueType bv0 = b0[p], bv1 = b1[p], bv2 = b2[p], bv3 = b3[p];
        const ValueType *KOKKOS_RESTRICT ap = A + i + p * as1;
        for (int ii = 0; ii < 4; ++ii) {
          const ValueType av = ap[ii];
          acc[0][ii] += av * bv0;
          acc[1][ii] += av * bv1;
          acc[2][ii] += av * bv2;
          acc[3][ii] += av * bv3;
        }
      }
      for (int jj = 0; jj < 4; ++jj) {
        ValueType *KOKKOS_RESTRICT cp = C + i + (j + jj) * cs1;
        for (int ii = 0; ii < 4; ++ii) {
          serial_gemm_update_elem(cp[ii], alpha, beta, acc[jj][ii]);
        }
      }
    }
    for (; i < m; ++i) {
      ValueType s0(0), s1(0), s2(0), s3(0);
      for (int p = 0; p < k; ++p) {
        const ValueType av = A[i + p * as1];
        s0 += av * b0[p];
        s1 += av * b1[p];
        s2 += av * b2[p];
        s3 += av * b3[p];
      }
      serial_gemm_update_elem(C[i + (j + 0) * cs1], alpha, beta, s0);
      serial_gemm_update_elem(C[i + (j + 1) * cs1], alpha, beta, s1);
      serial_gemm_update_elem(C[i + (j + 2) * cs1], alpha, beta, s2);
      serial_gemm_update_elem(C[i + (j + 3) * cs1], alpha, beta, s3);
    }
  }
  for (int j = n4; j < n; ++j) {
    const ValueType *KOKKOS_RESTRICT bj = B + j * bs1;
    ValueType *KOKKOS_RESTRICT cj       = C + j * cs1;
    int i                               = 0;
    for (; i + 8 <= m; i += 8) {
      ValueType acc[8] = {};
      for (int p = 0; p < k; ++p) {
        const ValueType bv                  = bj[p];
        const ValueType *KOKKOS_RESTRICT ap = A + i + p * as1;
        for (int ii = 0; ii < 8; ++ii) acc[ii] += ap[ii] * bv;
      }
      for (int ii = 0; ii < 8; ++ii) serial_gemm_update_elem(cj[i + ii], alpha, beta, acc[ii]);
    }
    for (; i < m; ++i) {
      ValueType s(0);
      for (int p = 0; p < k; ++p) s += A[i + p * as1] * bj[p];
      serial_gemm_update_elem(cj[i], alpha, beta, s);
    }
  }
}

template <typename ValueType>
inline void serial_gemm_host_colmajor_blocked(const int m, const int n, const int k, const ValueType alpha,
                                              const ValueType *KOKKOS_RESTRICT A, const int as1,
                                              const ValueType *KOKKOS_RESTRICT B, const int bs1, const ValueType beta,
                                              ValueType *KOKKOS_RESTRICT C, const int cs1) {
  const int m8         = (m / 8) * 8;
  const int n4         = (n / 4) * 4;
  const bool beta_zero = (beta == ValueType(0));
  const bool beta_one  = (beta == ValueType(1));
  for (int j = 0; j < n4; j += 4) {
    const ValueType *KOKKOS_RESTRICT b0 = B + (j + 0) * bs1;
    const ValueType *KOKKOS_RESTRICT b1 = B + (j + 1) * bs1;
    const ValueType *KOKKOS_RESTRICT b2 = B + (j + 2) * bs1;
    const ValueType *KOKKOS_RESTRICT b3 = B + (j + 3) * bs1;
    for (int i = 0; i < m8; i += 8) {
      ValueType acc[4][8] = {};
      for (int p = 0; p < k; ++p) {
        const ValueType bv0 = b0[p], bv1 = b1[p], bv2 = b2[p], bv3 = b3[p];
        const ValueType *KOKKOS_RESTRICT ap = A + i + p * as1;
        for (int ii = 0; ii < 8; ++ii) {
          const ValueType av = ap[ii];
          acc[0][ii] += av * bv0;
          acc[1][ii] += av * bv1;
          acc[2][ii] += av * bv2;
          acc[3][ii] += av * bv3;
        }
      }
      if (beta_zero) {
        for (int jj = 0; jj < 4; ++jj) {
          ValueType *KOKKOS_RESTRICT cp = C + i + (j + jj) * cs1;
          for (int ii = 0; ii < 8; ++ii) cp[ii] = alpha * acc[jj][ii];
        }
      } else if (beta_one) {
        for (int jj = 0; jj < 4; ++jj) {
          ValueType *KOKKOS_RESTRICT cp = C + i + (j + jj) * cs1;
          for (int ii = 0; ii < 8; ++ii) cp[ii] += alpha * acc[jj][ii];
        }
      } else {
        for (int jj = 0; jj < 4; ++jj) {
          ValueType *KOKKOS_RESTRICT cp = C + i + (j + jj) * cs1;
          for (int ii = 0; ii < 8; ++ii) cp[ii] = cp[ii] * beta + alpha * acc[jj][ii];
        }
      }
    }
  }
  if (m8 != m || n4 != n) {
    serial_gemm_host_colmajor_tail(m, n, k, m8, n4, alpha, A, as1, B, bs1, beta, C, cs1);
  }
}

template <>
template <typename OpA, typename OpB, typename ScalarType, typename ValueType>
KOKKOS_INLINE_FUNCTION int SerialGemmInternal<Algo::Gemm::Blocked>::invoke(
    OpA opA, OpB opB, const int m, const int n, const int k, const ScalarType alpha, const ValueType *KOKKOS_RESTRICT A,
    const int as0, const int as1, const ValueType *KOKKOS_RESTRICT B, const int bs0, const int bs1,
    const ScalarType beta,
    /**/ ValueType *KOKKOS_RESTRICT C, const int cs0, const int cs1) {
  // C = beta C + alpha A B
  // C (m x n), A(m x k), B(k x n)

  const ScalarType one(1.0), zero(0.0);

  if (m <= 0 || n <= 0) return 0;

  if (alpha != zero && k > 0) {
    bool handled = false;
    KOKKOS_IF_ON_HOST((
      if constexpr (std::is_same_v<OpA, KokkosBlas::Impl::OpID> &&
                    std::is_same_v<OpB, KokkosBlas::Impl::OpID> &&
                    std::is_floating_point_v<ValueType> &&
                    std::is_arithmetic_v<ScalarType>) {
        const ValueType alpha_value(alpha);
        const ValueType beta_value(beta);
        if (as1 == 1 && bs1 == 1 && cs1 == 1) {
          serial_gemm_host_rowmajor_blocked(m, n, k, alpha_value, A, as0, B, bs0, beta_value, C, cs0);
          handled = true;
        } else if (as0 == 1 && bs0 == 1 && cs0 == 1) {
          serial_gemm_host_colmajor_blocked(m, n, k, alpha_value, A, as1, B, bs1, beta_value, C, cs1);
          handled = true;
        }
      }
    ))
    if (handled) return 0;
  }

  if (beta == zero)
    KokkosBlas::Impl::SerialSetInternal::invoke(m, n, zero, C, cs0, cs1);
  else if (beta != one)
    KokkosBlas::Impl::SerialScaleInternal::invoke(m, n, beta, C, cs0, cs1);

  if (alpha != zero) {
    if (k <= 0) return 0;
    const ValueType alpha_value(alpha);

    auto host_or_device = [&](auto tag) {
      constexpr int mb = Algo::Gemm::Blocked::Impl::mb<decltype(tag)>();
      constexpr int nb = Algo::Gemm::Blocked::Impl::mb<decltype(tag)>();
      InnerGemmFixC<mb, nb> inner(as0, as1, bs0, bs1, cs0, cs1);
      auto gemm = [&](const int ib, const int jb, const int pb, const ValueType *KOKKOS_RESTRICT AA,
                      const ValueType *KOKKOS_RESTRICT BB,
                      /**/ ValueType *KOKKOS_RESTRICT CC) {
        for (int i = 0; i < ib; i += mb)
          for (int j = 0; j < jb; j += nb)
            inner.serial_invoke(opA, opB, alpha_value, AA + i * as0, BB + j * bs1, (i + mb) > ib ? (ib - i) : mb,
                                (j + nb) > jb ? (jb - j) : nb, pb, CC + i * cs0 + j * cs1);
      };

      const bool is_small = true;  //(m*n*k <= 64*64*64);
      if (is_small) {
        gemm(m, n, k, A, B, C);
      } else {
        // // cache blocking
        // const int
        //   nc = nb*10, kc = mb*4, mc = mb*4;

        // for (int jj=0;jj<n;jj+=nc) {
        //   const int tj = n-jj, jb = (tj < nc ? tj : nc);
        //   for (int pp=0;pp<k;pp+=kc) {
        //     const int tp = k-pp, pb = (tp < kc ? tp : kc);
        //     //const int pb = k, pp = 0;
        //     for (int ii=0;ii<m;ii+=mc) {
        //       const int ti = m-ii, ib = (ti < mc ? ti : mc);

        //       const ValueType *KOKKOS_RESTRICT AA = A+ii*as0+pp*as1;
        //       const ValueType *KOKKOS_RESTRICT BB = B+pp*bs0+jj*bs1;
        //       /**/  ValueType *KOKKOS_RESTRICT CC = C+ii*cs0+jj*cs1;

        //       gemm(ib, jb, pb, AA, BB, CC);
        //     } // for ii
        //   } // for pp
        // } // for jj
      }
    };

    KOKKOS_IF_ON_HOST((host_or_device(Algo::Gemm::Blocked::Impl::Host{});))
    KOKKOS_IF_ON_DEVICE((host_or_device(Algo::Gemm::Blocked::Impl::Device{});))
  }

  return 0;
}

}  // namespace Impl

template <typename ArgAlgo>
struct [[deprecated("Use KokkosBatched::SerialGemm instead")]] SerialGemmInternal {
  template <typename ScalarType, typename ValueType>
  KOKKOS_INLINE_FUNCTION static int invoke(const int m, const int n, const int k, const ScalarType alpha,
                                           const ValueType *KOKKOS_RESTRICT A, const int as0, const int as1,
                                           const ValueType *KOKKOS_RESTRICT B, const int bs0, const int bs1,
                                           const ScalarType beta,
                                           /**/ ValueType *KOKKOS_RESTRICT C, const int cs0, const int cs1) {
    return Impl::SerialGemmInternal<ArgAlgo>::invoke(KokkosBlas::Impl::OpID(), KokkosBlas::Impl::OpID(), m, n, k, alpha,
                                                     A, as0, as1, B, bs0, bs1, beta, C, cs0, cs1);
  }
};

}  // namespace KokkosBatched

#endif
