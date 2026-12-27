// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef KOKKOSBLAS1_IAMAX_IMPL_HPP_
#define KOKKOSBLAS1_IAMAX_IMPL_HPP_

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <KokkosKernels_config.h>
#include <Kokkos_Core.hpp>
#include <KokkosBlas1_iamax_spec.hpp>

namespace KokkosBlas {
namespace Impl {

/// \brief Iamax functor for single vectors.
///
/// \tparam RV 0-D output View
/// \tparam XV 1-D input View
/// \tparam MagType Magnitude type
/// \tparam SizeType Index type.  Use int (32 bits) if possible.
template <class RV, class XV, class MagType, class SizeType = typename XV::size_type>
struct V_Iamax_Functor {
  using size_type   = SizeType;
  using mag_type    = MagType;
  using xvalue_type = typename XV::non_const_value_type;
  using IPT         = KokkosKernels::Details::InnerProductSpaceTraits<xvalue_type>;
  using value_type  = typename RV::value_type;

  typename XV::const_type m_x;

  V_Iamax_Functor(const XV& x) : m_x(x) {
    static_assert(Kokkos::is_view<RV>::value,
                  "KokkosBlas::Impl::V_Iamax_Functor: "
                  "R is not a Kokkos::View.");
    static_assert(Kokkos::is_view<XV>::value,
                  "KokkosBlas::Impl::V_Iamax_Functor: "
                  "X is not a Kokkos::View.");
    static_assert(std::is_same<typename RV::value_type, typename RV::non_const_value_type>::value,
                  "KokkosBlas::Impl::V_Iamax_Functor: R is const.  "
                  "It must be nonconst, because it is an output argument "
                  "(we have to be able to write to its entries).");
    static_assert(RV::rank == 0 && XV::rank == 1,
                  "KokkosBlas::Impl::V_Iamax_Functor: "
                  "RV must have rank 0 and XV must have rank 1.");
  }

  KOKKOS_INLINE_FUNCTION void operator()(const size_type i, value_type& lmaxloc) const {
    mag_type val    = IPT::norm(m_x(i - 1));
    mag_type maxval = IPT::norm(m_x(lmaxloc - 1));
    if (val > maxval) lmaxloc = i;
  }

  KOKKOS_INLINE_FUNCTION void init(value_type& update) const { update = 1; }

  KOKKOS_INLINE_FUNCTION void join(value_type& update, const value_type& source) const {
    mag_type source_val = IPT::norm(m_x(source - 1));
    mag_type update_val = IPT::norm(m_x(update - 1));
    if (update_val < source_val) update = source;
  }
};

/// \brief Find the index of the element with the maximum magnitude of the
/// single vector (1-D
///   View) X, and store the result in the 0-D View r.
template <class execution_space, class RV, class XV, class SizeType>
void V_Iamax_Invoke(const execution_space& space, const RV& r, const XV& X) {
  using AT       = KokkosKernels::ArithTraits<typename XV::non_const_value_type>;
  using mag_type = typename AT::mag_type;

  const SizeType numRows = static_cast<SizeType>(X.extent(0));

  // Avoid MaxLoc Reduction if this is a zero length view
  if (numRows == 0) {
    Kokkos::deep_copy(space, r, 0);
    return;
  }

#if defined(KOKKOS_ENABLE_SERIAL)
  if constexpr (std::is_same_v<execution_space, Kokkos::Serial> &&
                Kokkos::SpaceAccessibility<Kokkos::Serial, typename XV::memory_space>::accessible &&
                Kokkos::SpaceAccessibility<Kokkos::Serial, typename RV::memory_space>::accessible) {
    (void)space;
    using xvalue_type = typename XV::non_const_value_type;
    using IPT         = KokkosKernels::Details::InnerProductSpaceTraits<xvalue_type>;
    SizeType max_idx  = 0;
    if constexpr (std::is_floating_point_v<xvalue_type> && std::numeric_limits<xvalue_type>::is_iec559 &&
                  (sizeof(xvalue_type) == 4 || sizeof(xvalue_type) == 8)) {
      if (X.stride(0) == 1) {
        using UInt                          = std::conditional_t<sizeof(xvalue_type) == 8, uint64_t, uint32_t>;
        constexpr UInt kAbsMask             = (~UInt{0}) >> 1;
        const xvalue_type* x_ptr            = X.data();
        mag_type maxval                     = std::abs(x_ptr[0]);
        if (std::isnan(maxval)) {
          r() = static_cast<typename RV::value_type>(1);
          return;
        }
        UInt max_bits             = std::bit_cast<UInt>(maxval) & kAbsMask;
        constexpr SizeType kBlock = 64;
        const SizeType limit      = (numRows > kBlock) ? (1 + ((numRows - 1) / kBlock) * kBlock) : 1;
        SizeType i                = 1;
        for (; i < limit; i += kBlock) {
          UInt bmax = max_bits;
          for (SizeType d = 0; d < kBlock; ++d) {
            const UInt bits = std::bit_cast<UInt>(x_ptr[i + d]) & kAbsMask;
            bmax            = (bits > bmax) ? bits : bmax;
          }
          if (bmax > max_bits) {
            for (SizeType d = 0; d < kBlock; ++d) {
              const mag_type val = std::abs(x_ptr[i + d]);
              if (val > maxval) {
                maxval   = val;
                max_idx  = i + d;
                max_bits = std::bit_cast<UInt>(maxval) & kAbsMask;
              }
            }
          }
        }
        for (; i < numRows; ++i) {
          const mag_type val = std::abs(x_ptr[i]);
          if (val > maxval) {
            maxval  = val;
            max_idx = i;
          }
        }
        r() = static_cast<typename RV::value_type>(max_idx + 1);
        return;
      }
    }
    mag_type maxval = IPT::norm(X(0));
    for (SizeType i = 1; i < numRows; ++i) {
      const mag_type val = IPT::norm(X(i));
      if (val > maxval) {
        maxval  = val;
        max_idx = i;
      }
    }
    r() = static_cast<typename RV::value_type>(max_idx + 1);
    return;
  }
#endif

  Kokkos::RangePolicy<execution_space, SizeType> policy(space, 1, numRows + 1);

  using functor_type = V_Iamax_Functor<RV, XV, mag_type, SizeType>;
  functor_type op(X);
  Kokkos::parallel_reduce("KokkosBlas::Iamax::S0", policy, op, r);
}

/// \brief Find the index of the element with the maximum magnitude of the
/// columns of the
///   multivector (2-D View) X, and store result(s) in the 1-D View r.
template <class execution_space, class RV, class XMV, class SizeType>
void MV_Iamax_Invoke(const execution_space& space, const RV& r, const XMV& X) {
  for (size_t i = 0; i < X.extent(1); i++) {
    auto ri = Kokkos::subview(r, i);
    auto Xi = Kokkos::subview(X, Kokkos::ALL(), i);
    V_Iamax_Invoke<execution_space, decltype(ri), decltype(Xi), SizeType>(space, ri, Xi);
  }
}

}  // namespace Impl
}  // namespace KokkosBlas

#endif  // KOKKOSBLAS1_IAMAX_IMPL_HPP_
