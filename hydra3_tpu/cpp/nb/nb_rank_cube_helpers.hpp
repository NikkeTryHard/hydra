#pragma once

#include "nb_common.hpp"

namespace hydra3::tpu_nb {

using RankCubeMaskNd = nb::ndarray<nb::ro, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>;

inline const std::uint8_t* parse_rank_cube_mask(
    const std::optional<RankCubeMaskNd>& mask_opt,
    std::size_t gu,
    std::size_t ku,
    const char* arg_name
) {
    if (!mask_opt.has_value()) {
        return nullptr;
    }
    const RankCubeMaskNd& arr = *mask_opt;
    if (arr.shape(0) != gu || arr.shape(1) != ku) {
        throw std::invalid_argument(
            std::string("rank_cube_compress_batch: ") + arg_name + " must have shape (G, K)"
        );
    }
    static_assert(sizeof(bool) == 1U, "bool must be 1 byte");
    const auto dt = arr.dtype();
    const bool ok_u8_or_bool = (dt.lanes == 1U) && (dt.bits == 8U) &&
        (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) ||
         dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool));
    if (!ok_u8_or_bool) {
        throw std::invalid_argument(
            std::string("rank_cube_compress_batch: ") + arg_name +
            " must have scalar uint8 or bool dtype"
        );
    }
    return (gu > 0U && ku > 0U) ? static_cast<const std::uint8_t*>(arr.data()) : nullptr;
}

inline const std::uint8_t* parse_rank_cube_u8_or_bool_1d_opt(
    const nb::object& obj,
    std::size_t expected_len,
    const char* fn_name,
    const char* arg_name,
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>& hold
) {
    if (obj.is_none()) {
        return nullptr;
    }
    hold = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(obj);
    if (hold.ndim() != 1U || hold.shape(0) != expected_len) {
        throw std::invalid_argument(
            std::string(fn_name) + ": " + arg_name + " must have 1D shape matching batch length"
        );
    }
    const auto dt = hold.dtype();
    const bool ok_u8_or_bool = (dt.lanes == 1U) && (dt.bits == 8U) &&
        (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) ||
         dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool));
    if (!ok_u8_or_bool) {
        throw std::invalid_argument(
            std::string(fn_name) + ": " + arg_name + " must have scalar uint8 or bool dtype"
        );
    }
    return (expected_len > 0U) ? static_cast<const std::uint8_t*>(hold.data()) : nullptr;
}

inline const std::uint8_t* require_rank_cube_u8_or_bool_2d(
    const RankCubeMaskNd& arr,
    std::size_t d0,
    std::size_t d1,
    const char* fn_name,
    const char* arg_name
) {
    if (arr.shape(0) != d0 || arr.shape(1) != d1) {
        throw std::invalid_argument(std::string(fn_name) + ": " + arg_name + " shape mismatch");
    }
    const auto dt = arr.dtype();
    const bool ok_u8_or_bool = (dt.lanes == 1U) && (dt.bits == 8U) &&
        (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) ||
         dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool));
    if (!ok_u8_or_bool) {
        throw std::invalid_argument(
            std::string(fn_name) + ": " + arg_name + " must have scalar uint8 or bool dtype"
        );
    }
    return (d0 > 0U && d1 > 0U) ? static_cast<const std::uint8_t*>(arr.data()) : nullptr;
}

}  // namespace hydra3::tpu_nb
