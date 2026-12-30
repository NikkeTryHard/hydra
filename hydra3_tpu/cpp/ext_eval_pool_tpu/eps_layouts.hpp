#pragma once

namespace hydra3::tpu_ext {
struct EpsFlatSlice {
    std::size_t start = 0;
    std::size_t end = 0;
};

// Dtype-pure 128-element-aligned flat 1D H2D layout for Epsilon-Prism v760.
// Packs all 18 batch tensors into 3 contiguous 1D slabs (flat_i32, flat_f32, flat_i16) with
// zero cross-dtype bitcasts and zero 2D/3D PJRT host transposes.
struct EpsFlatLayout {
    int bsz = 0;
    int max_ev = 0;
    int max_tr = 0;
    int max_act = 0;
    bool rel_attr_only = true;

    EpsFlatSlice round_cat{};
    EpsFlatSlice seat_cat{};
    EpsFlatSlice tile_cat{};
    EpsFlatSlice event_cat{};
    EpsFlatSlice n_events{};
    EpsFlatSlice trans_cat{};
    EpsFlatSlice trans_code{};
    EpsFlatSlice n_trans{};
    EpsFlatSlice action_col{};
    EpsFlatSlice n_actions{};
    std::size_t total_i32 = 0;

    EpsFlatSlice round_scalar{};
    EpsFlatSlice seat_scalar{};
    EpsFlatSlice event_scalar{};
    EpsFlatSlice trans_scalar{};
    EpsFlatSlice discard_exact{};
    EpsFlatSlice action_exact{};
    EpsFlatSlice prior{};
    std::size_t total_f32 = 0;

    EpsFlatSlice rel{};
    std::size_t total_i16 = 0;
};

inline EpsFlatLayout compute_eps_flat_layout(
    int bsz,
    int max_ev,
    int max_tr,
    int max_act,
    bool rel_attr_only
) {
    if (bsz < 0 || max_ev < 0 || max_tr < 0 || max_act < 0) {
        throw std::invalid_argument("compute_eps_flat_layout: dimensions must be non-negative");
    }
    EpsFlatLayout L{};
    L.bsz = bsz;
    L.max_ev = max_ev;
    L.max_tr = max_tr;
    L.max_act = max_act;
    L.rel_attr_only = rel_attr_only;

    const auto B = static_cast<std::size_t>(bsz);
    const auto E = static_cast<std::size_t>(max_ev);
    const auto S = static_cast<std::size_t>(kEpsFixed + max_ev);
    const auto T = static_cast<std::size_t>(max_tr);
    const auto A = static_cast<std::size_t>(max_act);

    auto take = [](std::size_t& cur, std::size_t raw) noexcept -> EpsFlatSlice {
        const std::size_t s = cur;
        cur = s + ext_pool_detail::align128_elems(raw);
        return EpsFlatSlice{s, s + raw};
    };

    std::size_t cur_i32 = 0;
    L.round_cat = take(cur_i32, B * static_cast<std::size_t>(kEpsRoundCatW));
    L.seat_cat = take(cur_i32, B * 4U * static_cast<std::size_t>(kEpsSeatCatW));
    L.tile_cat = take(cur_i32, B * 34U * static_cast<std::size_t>(kEpsTileCatW));
    L.event_cat = take(cur_i32, B * E * static_cast<std::size_t>(kEpsEventCatW));
    L.n_events = take(cur_i32, B);
    L.trans_cat = take(cur_i32, B * T * static_cast<std::size_t>(kEpsTransCatW));
    L.trans_code = take(cur_i32, B * T * static_cast<std::size_t>(kEpsFixed));
    L.n_trans = take(cur_i32, B);
    L.action_col = take(cur_i32, B * A * static_cast<std::size_t>(kEpsActionColW));
    L.n_actions = take(cur_i32, B);
    L.total_i32 = cur_i32;

    std::size_t cur_f32 = 0;
    L.round_scalar = take(cur_f32, B);
    L.seat_scalar = take(cur_f32, B * 4U * static_cast<std::size_t>(kEpsSeatScalarW));
    L.event_scalar = take(cur_f32, B * E);
    L.trans_scalar = take(cur_f32, B * T * static_cast<std::size_t>(kEpsTransScalarW));
    L.discard_exact = take(cur_f32, B * T * static_cast<std::size_t>(kEpsDiscardExactW));
    L.action_exact = take(cur_f32, B * A * static_cast<std::size_t>(kEpsActionExactW));
    L.prior = take(cur_f32, B * A);
    L.total_f32 = cur_f32;

    std::size_t cur_i16 = 0;
    const std::size_t rel_raw =
        rel_attr_only ? (B * S * static_cast<std::size_t>(kEpsRelAttrW)) : (B * S * S * 2U);
    L.rel = take(cur_i16, rel_raw);
    L.total_i16 = cur_i16;
    return L;
}

struct EpsFlatPack {
    bool valid = false;
    EpsFlatLayout layout{};
    std::size_t cap_i32 = 0;
    std::size_t cap_f32 = 0;
    std::size_t cap_i16 = 0;
    hydra3::tpu_host::AlignedSlab<std::int32_t> flat_i32;
    hydra3::tpu_host::AlignedSlab<float> flat_f32;
    hydra3::tpu_host::AlignedSlab<std::int16_t> flat_i16;

    void ensure(const EpsFlatLayout& L) {
        layout = L;
        const std::size_t need_i32 = std::max<std::size_t>(128U, L.total_i32);
        const std::size_t need_f32 = std::max<std::size_t>(128U, L.total_f32);
        const std::size_t need_i16 = std::max<std::size_t>(128U, L.total_i16);
        if (cap_i32 < need_i32) {
            cap_i32 = need_i32;
            flat_i32.allocate(cap_i32);
        }
        if (cap_f32 < need_f32) {
            cap_f32 = need_f32;
            flat_f32.allocate(cap_f32);
        }
        if (cap_i16 < need_i16) {
            cap_i16 = need_i16;
            flat_i16.allocate(cap_i16);
        }
    }
};

// Exact C++ mirror of `eps_pack_2d_spec` / `pack_eps_dict_to_2d` in `epsilon_vmem.py`:
// 8-row-aligned, 256-col T(8,128)-native 2D slabs eliminating 100% of TPU VMEM evictions
// and XLA 1D->3D reshapes/pads/transposes.
struct Eps2DLayout {
    int bsz = 0;
    int b_pad = 0;
    int max_ev = 0;
    int max_tr = 0;
    int max_act = 0;
    int s_len = 0;
    int s128 = 0;
    int s_chunks = 0;
    int bg = 0;
    int n_tiles = 0;
    int n_t_256 = 0;
    int e_per_blk = 0;
    int e_slot = 0;
    int n_e_256 = 0;
    int n_scl_rows = 0;
    int n_ra_256 = 0;
    int t_slot = 0;
    int g_pack = 0;
    int n_super = 0;
    int n_sp4 = 0;
    int n_oct = 0;
    int n_b256 = 0;
    int n_meta_rows = 0;

    // Row offsets in units of 256-element rows.
    int gp_cat_r0 = 0;
    int t_cat_r0 = 0;
    int e_cat_r0 = 0;
    int tc_st_r0 = 0;
    int cand_cat_st_r0 = 0;
    int ac_4g_r0 = 0;
    int meta_r0 = 0;
    int total_i32_rows = 0;

    int scl_st_r0 = 0;
    int cand_cont_st_r0 = 0;
    int ae_4g_r0 = 0;
    int total_f32_rows = 0;

    int ra_i16_r0 = 0;
    int total_i16_rows = 0;
};

inline int eps_2d_align_up(int val, int align) noexcept {
    return ((val + align - 1) / align) * align;
}

inline int eps_2d_choose_bt(int count, int max_bt) noexcept {
    int bt = std::min(max_bt, std::max(1, count));
    while (bt > 1) {
        if ((count % bt) == 0) {
            return bt;
        }
        bt /= 2;
    }
    return 1;
}

inline Eps2DLayout compute_eps_2d_layout(int bsz, int max_ev, int max_tr, int max_act) {
    if (bsz <= 0 || max_ev < 0 || max_ev > 128 || max_tr <= 0 || max_tr > 128 || max_act <= 0 ||
        max_act > 63) {
        throw std::invalid_argument(
            "compute_eps_2d_layout requires B>0, 0<=E<=128, 0<T<=128, 0<A<=63"
        );
    }
    Eps2DLayout L{};
    L.bsz = bsz;
    L.max_ev = max_ev;
    L.max_tr = max_tr;
    L.max_act = max_act;
    L.s_len = kEpsFixed + max_ev;
    L.s128 = eps_2d_align_up(L.s_len, 128);
    L.s_chunks = L.s128 / 128;
    L.b_pad = eps_2d_align_up(bsz, 8);
    L.bg = eps_2d_choose_bt(L.b_pad, (L.s_len <= 128) ? 16 : 8);
    L.n_tiles = L.b_pad / L.bg;
    L.n_t_256 = L.bg / 4;
    const bool has_e = (max_ev > 0);
    L.e_per_blk = (max_ev <= 32) ? 4 : ((max_ev <= 64) ? 2 : 1);
    L.e_slot = 128 / L.e_per_blk;
    const int n_e_blk = has_e ? (L.bg / L.e_per_blk) : 2;
    L.n_e_256 = n_e_blk / 2;
    L.n_scl_rows = has_e ? 16 : 8;
    L.n_ra_256 = (L.s_chunks == 1) ? (L.bg / 2) : L.bg;
    if (max_tr <= 32) {
        L.t_slot = 32;
        L.g_pack = 8;
    } else if (max_tr <= 64) {
        L.t_slot = 64;
        L.g_pack = 4;
    } else {
        L.t_slot = 128;
        L.g_pack = 2;
    }
    L.n_super = L.b_pad / L.g_pack;
    L.n_sp4 = L.b_pad / 4;
    L.n_oct = L.b_pad / 8;
    L.n_b256 = std::max(1, (L.b_pad + 255) / 256);
    L.n_meta_rows = eps_2d_align_up(2 * L.n_b256, 8);

    int r = 0;
    L.gp_cat_r0 = r;
    r += L.n_tiles * 24;
    L.t_cat_r0 = r;
    r += L.n_tiles * L.n_t_256 * 24;
    L.e_cat_r0 = r;
    r += has_e ? (L.n_tiles * L.n_e_256 * 16) : 0;
    L.tc_st_r0 = r;
    r += L.n_super * 40;
    L.cand_cat_st_r0 = r;
    r += L.n_super * 24;
    L.ac_4g_r0 = r;
    r += L.n_sp4 * 8;
    L.meta_r0 = r;
    r += L.n_meta_rows;
    L.total_i32_rows = r;

    r = 0;
    L.scl_st_r0 = r;
    r += L.n_tiles * L.n_scl_rows;
    L.cand_cont_st_r0 = r;
    r += L.n_super * 16;
    L.ae_4g_r0 = r;
    r += L.n_sp4 * 16;
    L.total_f32_rows = r;

    L.ra_i16_r0 = 0;
    L.total_i16_rows = L.n_tiles * L.n_ra_256 * 16;
    return L;
}

struct Eps2DPack {
    bool valid = false;
    Eps2DLayout layout{};
    std::size_t cap_i32 = 0;
    std::size_t cap_f32 = 0;
    std::size_t cap_i16 = 0;
    hydra3::tpu_host::AlignedSlab<std::int32_t> i32_2d;
    hydra3::tpu_host::AlignedSlab<float> f32_2d;
    hydra3::tpu_host::AlignedSlab<std::int16_t> i16_2d;

    void ensure(const Eps2DLayout& L) {
        layout = L;
        const std::size_t need_i32 =
            std::max<std::size_t>(256U, static_cast<std::size_t>(L.total_i32_rows) * 256U);
        const std::size_t need_f32 =
            std::max<std::size_t>(256U, static_cast<std::size_t>(L.total_f32_rows) * 256U);
        const std::size_t need_i16 =
            std::max<std::size_t>(256U, static_cast<std::size_t>(L.total_i16_rows) * 256U);
        if (cap_i32 < need_i32) {
            cap_i32 = need_i32;
            i32_2d.allocate(cap_i32);
        }
        if (cap_f32 < need_f32) {
            cap_f32 = need_f32;
            f32_2d.allocate(cap_f32);
        }
        if (cap_i16 < need_i16) {
            cap_i16 = need_i16;
            i16_2d.allocate(cap_i16);
        }
    }
};
}  // namespace hydra3::tpu_ext
