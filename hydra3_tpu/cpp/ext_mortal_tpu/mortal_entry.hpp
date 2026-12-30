#pragma once

namespace hydra3::tpu_ext {
inline void encode_mortal_single(
    const mahcu::State& st,
    const mahcu::Tables& tables,
    MortalThreadCache& cache,
    float* out_obs_nlc_or_nchw,
    std::uint8_t* out_mask46,
    bool at_kan_select = false,
    bool nlc_layout = true
) noexcept {
    if (out_obs_nlc_or_nchw == nullptr || out_mask46 == nullptr) {
        return;
    }
    if (nlc_layout) {
        detail::encode_mortal_single_impl<true>(
            st,
            tables,
            cache,
            out_obs_nlc_or_nchw,
            out_mask46,
            at_kan_select,
            false
        );
    } else {
        detail::encode_mortal_single_impl<false>(
            st,
            tables,
            cache,
            out_obs_nlc_or_nchw,
            out_mask46,
            at_kan_select,
            false
        );
    }
}

inline void encode_mortal_single_ext(
    const mahcu::State& st,
    const mahcu::Tables& tables,
    MortalThreadCache& cache,
    float* out_obs_nlc_or_nchw,
    std::uint8_t* out_mask46,
    bool at_kan_select = false,
    bool riichi_step2 = false,
    bool nlc_layout = true,
    bool apply_agari_guard_mask = false
) noexcept {
    if (out_obs_nlc_or_nchw == nullptr || out_mask46 == nullptr) {
        return;
    }
    if (nlc_layout) {
        detail::encode_mortal_single_impl<true>(
            st,
            tables,
            cache,
            out_obs_nlc_or_nchw,
            out_mask46,
            at_kan_select,
            riichi_step2,
            apply_agari_guard_mask
        );
    } else {
        detail::encode_mortal_single_impl<false>(
            st,
            tables,
            cache,
            out_obs_nlc_or_nchw,
            out_mask46,
            at_kan_select,
            riichi_step2,
            apply_agari_guard_mask
        );
    }
}

// Lossless bit-packed single-state encoder writing uint32[34, 30] binary bitplanes +
// float32[34, 81] continuous channels (9.12x smaller output traffic, 0.000000e+00 diff).
inline void encode_mortal_packed_single(
    const mahcu::State& st,
    const mahcu::Tables& tables,
    MortalThreadCache& cache,
    std::uint32_t* out_bin_34x30,
    float* out_cont_34x81,
    std::uint8_t* out_mask46,
    bool at_kan_select = false,
    bool riichi_step2 = false,
    bool apply_agari_guard_mask = false
) noexcept {
    if (out_bin_34x30 == nullptr || out_cont_34x81 == nullptr || out_mask46 == nullptr) {
        return;
    }
    detail::encode_mortal_single_packed_impl(
        st,
        tables,
        cache,
        out_bin_34x30,
        out_cont_34x81,
        out_mask46,
        at_kan_select,
        riichi_step2,
        apply_agari_guard_mask
    );
}

// Fast exact shanten/turn classifier (no history replay) for sh==3 parallel splitting & LPT.
// Matches `extract_mortal_state + compute_discard_features` identically for all `rt_sh >= 1`.
inline void mortal_classify_sp_slot(
    const mahcu::State& st,
    const mahcu::Tables& tables,
    int& out_rt_sh,
    int& out_T,
    int& out_len_div3
) noexcept {
    const int self = static_cast<int>(st.current_player) & 3;
    const int last_p = static_cast<int>(st.round.last_player);
    const int target = static_cast<int>(st.round.target);
    const int target_rel = (last_p >= 0) ? ((last_p - self + 4) & 3) : 0;
    const int last_self_tsumo = (target < 0) ? static_cast<int>(st.round.last_draw) : -1;
    const int tiles_left = mahcu::clamp_int(
        static_cast<int>(st.round.next_deck_ix) - static_cast<int>(st.round.last_deck_ix) + 1,
        0,
        70
    );

    mahcu::u32 hm = 0U;
    mahcu::u32 hp = 0U;
    mahcu::u32 hs = 0U;
    mahcu::u32 hz = 0U;
    detail::pack_player_swar_hand(st, self, hm, hp, hs, hz);
    const int mc_self = static_cast<int>((hz >> 24U) & 7U);
    const int len_div3 = (mc_self <= 4) ? (4 - mc_self) : 0;
    out_len_div3 = len_div3;

    mahcu::u64 disc_aka = 0ULL;
    for (int t = 0; t < 37; ++t) {
        if (st.legal_action_mask[t] != 0U) {
            disc_aka |= (1ULL << static_cast<mahcu::u32>(t));
        }
    }
    if (st.legal_action_mask[mahcu::kActionTsumogiri] != 0U && last_self_tsumo >= 0) {
        disc_aka |= (1ULL << static_cast<mahcu::u32>(last_self_tsumo));
    }
    for (int s = 0; s < 3; ++s) {
        const int f5 = s * 9 + 4;
        if (((hz >> static_cast<mahcu::u32>(21 + s)) & 1U) != 0U &&
            detail::swar_cnt(hm, hp, hs, hz, f5) == 1) {
            disc_aka &= ~(1ULL << static_cast<mahcu::u32>(f5));
        }
    }
    const bool can_disc = (disc_aka != 0ULL);

    int tsumos_left = 0;
    if (tiles_left >= 4) {
        if (can_disc) {
            tsumos_left = tiles_left / 4;
        } else {
            const int off = 4 - target_rel;
            const int rem = (tiles_left > off) ? (tiles_left - off) : 0;
            tsumos_left = rem / 4;
        }
        if (tsumos_left > kMortalMaxSpTurns) {
            tsumos_left = kMortalMaxSpTurns;
        }
    }
    out_T = tsumos_left;

    mahcu::u32 h3n1_m = hm;
    mahcu::u32 h3n1_p = hp;
    mahcu::u32 h3n1_s = hs;
    mahcu::u32 h3n1_z = hz;
    if (last_self_tsumo >= 0) {
        detail::swar_sub_t37(h3n1_m, h3n1_p, h3n1_s, h3n1_z, last_self_tsumo);
    }
    const int st_sh = (can_disc && last_self_tsumo < 0)
        ? detail::shanten_swar(tables, hm, hp, hs, hz, len_div3)
        : detail::shanten_swar(tables, h3n1_m, h3n1_p, h3n1_s, h3n1_z, len_div3);
    const int e_sh = (st_sh < 0) ? 0 : st_sh;

    int rt_sh = e_sh;
    if (can_disc && (e_sh == 2 || e_sh == 3 || e_sh == 4) && tsumos_left >= 2) {
        detail::ShantenBase6 sb{};
        detail::shanten_base_init(tables, hm, hp, hs, hz, len_div3, sb);
        for (int f = 0; f < 34; ++f) {
            const int c = detail::swar_cnt(hm, hp, hs, hz, f);
            if (c <= 0) {
                continue;
            }
            const bool has_cand = (((disc_aka >> static_cast<mahcu::u32>(f)) & 1ULL) != 0ULL) ||
                (f == 4 && ((disc_aka >> 34U) & 1ULL) != 0ULL) ||
                (f == 13 && ((disc_aka >> 35U) & 1ULL) != 0ULL) ||
                (f == 22 && ((disc_aka >> 36U) & 1ULL) != 0ULL);
            if (has_cand && detail::shanten_inc_1tile(tables, sb, f, c, -1, len_div3) < e_sh) {
                rt_sh = e_sh - 1;
                break;
            }
        }
    }
    out_rt_sh = rt_sh;
}
}  // namespace hydra3::tpu_ext
