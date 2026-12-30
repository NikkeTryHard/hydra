#pragma once

#include "mahcu_tpu_pool.hpp"
#include "nb_common.hpp"
#include "nb_parse_common.hpp"
#include "nb_views.hpp"

namespace hydra3::tpu_nb {

inline nb::ndarray<nb::numpy, std::int32_t> select_tv_capture_py(
    const hydra3::tpu_host::MahCuTpuPool& pool,
    int cohort,
    float c_tv,
    float p_calib,
    int crn_group,
    int total_lanes,
    std::uint64_t step_seed,
    const nb::object& hero_mask_obj,
    bool uniform_train
) {
    const std::uint8_t* hm_ptr = nullptr;
    nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu> hm_arr;
    if (!hero_mask_obj.is_none()) {
        hm_arr = nb::cast<nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu>>(hero_mask_obj);
        hm_ptr = require_u8_mask(hm_arr, pool.batch_per_cohort(), "hero_mask");
    }
    std::vector<std::int32_t> sel;
    {
        nb::gil_scoped_release release;
        sel = pool.select_tv_capture(
            cohort,
            c_tv,
            p_calib,
            crn_group,
            total_lanes,
            step_seed,
            hm_ptr,
            uniform_train
        );
    }
    const std::size_t n = sel.size();
    return copy_ptr_nd(sel.data(), n, {n});
}

inline int select_tv_capture_into_py(
    const hydra3::tpu_host::MahCuTpuPool& pool,
    int cohort,
    float c_tv,
    float p_calib,
    int crn_group,
    int total_lanes,
    std::uint64_t step_seed,
    nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> out_game_id,
    const nb::object& hero_mask_obj,
    const nb::object& ch_local_obj,
    const nb::object& out_tok_pub_obj,
    const nb::object& out_priv_extra_obj,
    const nb::object& out_events_obj,
    const nb::object& out_event_lens_obj,
    const nb::object& out_ch_desc_obj,
    const nb::object& out_seat_obj,
    const nb::object& out_weight_obj,
    const nb::object& out_tok_ext_obj,
    const nb::object& out_ch_cand_feat_obj,
    bool uniform_train,
    const nb::object& out_tok_tile_u32_obj = nb::none(),
    const nb::object& out_tok_meta_u16_obj = nb::none()
) {
    const int cap = static_cast<int>(out_game_id.shape(0));
    const int batch = pool.batch_per_cohort();
    const int max_ev = pool.max_events();

    hydra3::tpu_host::TvCaptureParams params{};
    params.c_tv = c_tv;
    params.p_calib = p_calib;
    params.crn_group = crn_group;
    params.total_lanes = total_lanes;
    params.step_seed = step_seed;
    params.uniform_train = uniform_train;

    hydra3::tpu_host::TvCaptureOutBufs out{};
    out.capacity = cap;
    out.out_game_id = out_game_id.data();

    nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu> hm_arr;
    if (!hero_mask_obj.is_none()) {
        hm_arr = nb::cast<nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu>>(hero_mask_obj);
        params.hero_mask = require_u8_mask(hm_arr, batch, "hero_mask");
    }

    nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> ch_arr;
    if (!ch_local_obj.is_none()) {
        ch_arr =
            nb::cast<nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(
                ch_local_obj
            );
        if (static_cast<int>(ch_arr.shape(0)) != batch) {
            throw std::invalid_argument("ch_local length must equal batch_per_cohort");
        }
        out.ch_local = ch_arr.data();
    }

    nb::ndarray<std::uint16_t, nb::shape<-1, 39, 128>, nb::c_contig, nb::device::cpu> tok_arr;
    if (!out_tok_pub_obj.is_none()) {
        tok_arr = nb::cast<
            nb::ndarray<std::uint16_t, nb::shape<-1, 39, 128>, nb::c_contig, nb::device::cpu>>(
            out_tok_pub_obj
        );
        if (static_cast<int>(tok_arr.shape(0)) < cap) {
            throw std::invalid_argument("out_tok_pub leading dim must be >= len(out_game_id)");
        }
        out.out_tok_pub = tok_arr.data();
    }

    nb::ndarray<std::uint16_t, nb::shape<-1, 39, 16>, nb::c_contig, nb::device::cpu> priv_arr;
    if (!out_priv_extra_obj.is_none()) {
        priv_arr = nb::cast<
            nb::ndarray<std::uint16_t, nb::shape<-1, 39, 16>, nb::c_contig, nb::device::cpu>>(
            out_priv_extra_obj
        );
        if (static_cast<int>(priv_arr.shape(0)) < cap) {
            throw std::invalid_argument("out_priv_extra leading dim must be >= len(out_game_id)");
        }
        out.out_priv_extra = priv_arr.data();
    }

    nb::ndarray<std::uint32_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> ev_arr;
    if (!out_events_obj.is_none()) {
        ev_arr =
            nb::cast<nb::ndarray<std::uint32_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>>(
                out_events_obj
            );
        if (static_cast<int>(ev_arr.shape(0)) < cap ||
            static_cast<int>(ev_arr.shape(1)) != max_ev) {
            throw std::invalid_argument(
                "out_events shape must be (>= len(out_game_id), max_events)"
            );
        }
        out.out_events = ev_arr.data();
    }

    nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> el_arr;
    if (!out_event_lens_obj.is_none()) {
        el_arr = nb::cast<nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(
            out_event_lens_obj
        );
        if (static_cast<int>(el_arr.shape(0)) < cap) {
            throw std::invalid_argument("out_event_lens length must be >= len(out_game_id)");
        }
        out.out_event_lens = el_arr.data();
    }

    nb::ndarray<std::int8_t, nb::shape<-1, 16>, nb::c_contig, nb::device::cpu> desc_arr;
    if (!out_ch_desc_obj.is_none()) {
        desc_arr =
            nb::cast<nb::ndarray<std::int8_t, nb::shape<-1, 16>, nb::c_contig, nb::device::cpu>>(
                out_ch_desc_obj
            );
        if (static_cast<int>(desc_arr.shape(0)) < cap) {
            throw std::invalid_argument("out_ch_desc leading dim must be >= len(out_game_id)");
        }
        out.out_ch_desc = desc_arr.data();
    }

    nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu> seat_arr;
    if (!out_seat_obj.is_none()) {
        seat_arr =
            nb::cast<nb::ndarray<nb::shape<-1>, nb::c_contig, nb::device::cpu>>(out_seat_obj);
        if (static_cast<int>(seat_arr.shape(0)) < cap) {
            throw std::invalid_argument("out_seat length must be >= len(out_game_id)");
        }
        const auto dt = seat_arr.dtype();
        if (dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) && dt.bits == 8U) {
            out.out_seat_i8 = static_cast<std::int8_t*>(seat_arr.data());
        } else if (
            dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Int) && dt.bits == 32U
        ) {
            out.out_seat_i32 = static_cast<std::int32_t*>(seat_arr.data());
        } else {
            throw std::invalid_argument("out_seat must have int8 or int32 dtype");
        }
    }

    nb::ndarray<float, nb::shape<-1>, nb::c_contig, nb::device::cpu> w_arr;
    if (!out_weight_obj.is_none()) {
        w_arr = nb::cast<nb::ndarray<float, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(
            out_weight_obj
        );
        if (static_cast<int>(w_arr.shape(0)) < cap) {
            throw std::invalid_argument("out_weight length must be >= len(out_game_id)");
        }
        out.out_weight = w_arr.data();
    }

    nb::ndarray<std::uint16_t, nb::shape<-1, 39, 16>, nb::c_contig, nb::device::cpu> ext_arr;
    if (!out_tok_ext_obj.is_none()) {
        ext_arr = nb::cast<
            nb::ndarray<std::uint16_t, nb::shape<-1, 39, 16>, nb::c_contig, nb::device::cpu>>(
            out_tok_ext_obj
        );
        if (static_cast<int>(ext_arr.shape(0)) < cap) {
            throw std::invalid_argument("out_tok_ext leading dim must be >= len(out_game_id)");
        }
        out.out_tok_ext = ext_arr.data();
    }

    nb::ndarray<std::uint16_t, nb::shape<-1, 16>, nb::c_contig, nb::device::cpu> cf_arr;
    if (!out_ch_cand_feat_obj.is_none()) {
        cf_arr =
            nb::cast<nb::ndarray<std::uint16_t, nb::shape<-1, 16>, nb::c_contig, nb::device::cpu>>(
                out_ch_cand_feat_obj
            );
        if (static_cast<int>(cf_arr.shape(0)) < cap) {
            throw std::invalid_argument("out_ch_cand_feat leading dim must be >= len(out_game_id)");
        }
        out.out_ch_cand_feat = cf_arr.data();
    }

    nb::ndarray<std::uint32_t, nb::shape<-1, 384>, nb::c_contig, nb::device::cpu> tile_arr;
    if (!out_tok_tile_u32_obj.is_none()) {
        tile_arr =
            nb::cast<nb::ndarray<std::uint32_t, nb::shape<-1, 384>, nb::c_contig, nb::device::cpu>>(
                out_tok_tile_u32_obj
            );
        if (static_cast<int>(tile_arr.shape(0)) < cap) {
            throw std::invalid_argument("out_tok_tile_u32 leading dim must be >= len(out_game_id)");
        }
        out.out_tok_tile_u32 = tile_arr.data();
    }

    nb::ndarray<std::uint16_t, nb::shape<-1, 5, 128>, nb::c_contig, nb::device::cpu> meta_arr;
    if (!out_tok_meta_u16_obj.is_none()) {
        meta_arr = nb::cast<
            nb::ndarray<std::uint16_t, nb::shape<-1, 5, 128>, nb::c_contig, nb::device::cpu>>(
            out_tok_meta_u16_obj
        );
        if (static_cast<int>(meta_arr.shape(0)) < cap) {
            throw std::invalid_argument("out_tok_meta_u16 leading dim must be >= len(out_game_id)");
        }
        out.out_tok_meta_u16 = meta_arr.data();
    }

    nb::gil_scoped_release release;
    return pool.select_tv_capture_into(cohort, params, out);
}

}  // namespace hydra3::tpu_nb
