#pragma once

#include "nb_common.hpp"
#include "nb_views.hpp"

namespace hydra3::tpu_nb {

using RootGateLogitsNd = nb::ndarray<const float, nb::shape<-1, 32>, nb::c_contig, nb::device::cpu>;
using RootGateDescNd =
    nb::ndarray<const std::int8_t, nb::shape<-1, 32, 16>, nb::c_contig, nb::device::cpu>;
using RootGateLegalCntNd =
    nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>;
using RootGateTokPubNd =
    nb::ndarray<const std::uint16_t, nb::shape<-1, 39, 128>, nb::c_contig, nb::device::cpu>;
using RootGateB2DangerNd =
    nb::ndarray<const float, nb::shape<-1, 3, 34>, nb::c_contig, nb::device::cpu>;

template <typename T, std::size_t N>
nb::ndarray<nb::numpy, T> compact_owned_nd(
    std::unique_ptr<T[]>& scratch,
    std::size_t bu,
    std::size_t nh,
    std::size_t row_elems,
    const std::size_t (&shape)[N]
) {
    if (bu > 0U && nh == bu) {
        return wrap_owned_nd(scratch, shape);
    }
    const std::size_t total = nh * row_elems;
    if (total == 0U) {
        auto empty_buf = std::make_unique<T[]>(1U);
        return wrap_owned_nd(empty_buf, shape);
    }
    auto compact = std::make_unique_for_overwrite<T[]>(total);
    std::memcpy(compact.get(), scratch.get(), total * sizeof(T));
    return wrap_owned_nd(compact, shape);
}

}  // namespace hydra3::tpu_nb
