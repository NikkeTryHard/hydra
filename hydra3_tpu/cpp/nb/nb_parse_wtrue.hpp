#pragma once

#include "nb_common.hpp"

namespace hydra3::tpu_nb {

struct ParsedWTrueU8 {
    bool present = false;
    const std::uint8_t* ptr = nullptr;
    std::size_t zones = 0U;
    std::size_t width = 0U;
    std::size_t stride = 0U;
};

inline ParsedWTrueU8 parse_opt_w_true_u8(
    const nb::object& obj,
    int G,
    const char* fn_name,
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>& hold
) {
    ParsedWTrueU8 res{};
    if (obj.is_none()) {
        return res;
    }
    hold = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(obj);
    const auto dt = hold.dtype();
    if (dt.bits != 8U ||
        (dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) &&
         dt.code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int))) {
        throw std::invalid_argument(
            std::string(fn_name) + ": w_true_u8 must be a contiguous uint8 array"
        );
    }
    std::size_t zones = 0U;
    std::size_t width = 0U;
    if (hold.ndim() == 3U) {
        if (static_cast<int>(hold.shape(0)) != G) {
            throw std::invalid_argument(std::string(fn_name) + ": w_true_u8 shape(0) must equal G");
        }
        zones = static_cast<std::size_t>(hold.shape(1));
        width = static_cast<std::size_t>(hold.shape(2));
    } else if (hold.ndim() == 4U) {
        if (static_cast<int>(hold.shape(0)) != G || hold.shape(1) != 1U) {
            throw std::invalid_argument(
                std::string(fn_name) + ": 4D w_true_u8 must have shape (G, 1, 3|4, 34|37)"
            );
        }
        zones = static_cast<std::size_t>(hold.shape(2));
        width = static_cast<std::size_t>(hold.shape(3));
    } else {
        throw std::invalid_argument(
            std::string(fn_name) +
            ": w_true_u8 must have shape (G, 4, 37), (G, 3, 37), (G, 4, 34), or (G, 1, 4, 37)"
        );
    }
    if ((zones != 3U && zones != 4U) || (width != 34U && width != 37U)) {
        throw std::invalid_argument(
            std::string(fn_name) + ": w_true_u8 trailing dimensions must be (3|4, 34|37)"
        );
    }
    res.present = true;
    res.ptr = static_cast<const std::uint8_t*>(hold.data());
    res.zones = zones;
    res.width = width;
    res.stride = zones * width;
    return res;
}

inline bool extract_w_true_34_and_red(
    const std::uint8_t* w_g,
    std::size_t width,
    const int (&unseen_37)[37],
    std::array<std::array<std::uint8_t, kJointDfaFaces>, kJointDfaOpps>& out_h34,
    std::uint8_t (*out_red3)[3]
) noexcept {
    if (w_g == nullptr || (width != 34U && width != 37U)) {
        return false;
    }
    for (int s = 0; s < kJointDfaOpps; ++s) {
        const auto su = static_cast<std::size_t>(s);
        const std::uint8_t* row = w_g + su * width;
        for (int f = 0; f < kJointDfaFaces; ++f) {
            if (row[f] > 4U) {
                return false;
            }
            out_h34[su][static_cast<std::size_t>(f)] = row[f];
        }
        if (out_red3 != nullptr) {
            out_red3[s][0] = 0U;
            out_red3[s][1] = 0U;
            out_red3[s][2] = 0U;
        }
    }
    if (width == 37U) {
        static constexpr int kRed5Faces[3] = {4, 13, 22};
        for (int m = 0; m < 3; ++m) {
            const int f = kRed5Faces[m];
            int sum_plain = 0;
            int sum_red = 0;
            for (int s = 0; s < kJointDfaOpps; ++s) {
                const auto su = static_cast<std::size_t>(s);
                const std::uint8_t plain_c = out_h34[su][static_cast<std::size_t>(f)];
                const std::uint8_t rc = w_g[su * width + static_cast<std::size_t>(34 + m)];
                const int tot_f = static_cast<int>(plain_c) + static_cast<int>(rc);
                if (tot_f > 4) {
                    return false;
                }
                out_h34[su][static_cast<std::size_t>(f)] = static_cast<std::uint8_t>(tot_f);
                sum_plain += static_cast<int>(plain_c);
                sum_red += static_cast<int>(rc);
                if (out_red3 != nullptr) {
                    out_red3[s][m] = rc;
                }
            }
            if (sum_plain > unseen_37[f] || sum_red > unseen_37[34 + m]) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace hydra3::tpu_nb
