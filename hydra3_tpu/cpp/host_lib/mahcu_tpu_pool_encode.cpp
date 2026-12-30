#include "mahcu_tpu_pool.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

void MahCuTpuPool::encode_game_into_scratch(
    int cohort,
    int g,
    bool encode_priv,
    ShantenOutV71* sh_out,
    u64* genbutsu_out3,
    bool encode_belief
) noexcept {
    const State& s = states_[cohort][g];
    auto& bf = bufs_[cohort];

    bf.actor_seat.ptr[g] = static_cast<i32>(s.current_player);
    for (int p = 0; p < 4; ++p) {
        bf.scores4.ptr[g * 4 + p] = s.round.score[p];
    }
    bf.game_wall_seed.ptr[g] = seeds_[cohort][g];
    bf.quad_gen.ptr[g] = static_cast<i32>(game_gen_[cohort][g] & 0x7FFFFFFFULL);
    bf.round_key.ptr[g] =
        (static_cast<i32>(s.round.round) << 8) | std::min(static_cast<int>(s.round.honba), 255);
    bf.round_dealer.ptr[g] = static_cast<i32>(s.round.dealer);
    int init_d = 0;
    for (int p = 0; p < 4; ++p) {
        if (s.round.init_wind[p] == 0) {
            init_d = p;
            break;
        }
    }
    bf.init_dealer.ptr[g] = init_d;
    bf.kyotaku.ptr[g] = static_cast<i32>(s.round.kyotaku);

    ShantenOutV71 sh{};
    V72SharedForV73 v73_shared{};
    V72SharedForV73* v73_shared_ptr =
        (wire_version_ == kWireVersionV73 || genbutsu_out3 != nullptr) ? &v73_shared : nullptr;
    u16* v8_ext_dst = (wire_version_ == kTpuWireVersionV8)
        ? (bf.tok_ext.ptr +
           static_cast<std::size_t>(g) * static_cast<std::size_t>(kTpuTokExtFloatsV8))
        : nullptr;
    const u16* meta_rows = nullptr;
    if (packed_tok_pub_) {
        u32* tile_dst = bf.tok_tile_u32.ptr +
            static_cast<std::size_t>(g) * static_cast<std::size_t>(kTokTileU32Words);
        u16* meta_dst = bf.tok_meta_u16.ptr +
            static_cast<std::size_t>(g) * static_cast<std::size_t>(kTokMetaU16Elems);
        encode_actor_tokens_v72_packed(
            tables_,
            s,
            rules_,
            meta_,
            false,
            tile_dst,
            meta_dst,
            &sh,
            v73_shared_ptr,
            v8_ext_dst
        );
        meta_rows = meta_dst;
    } else {
        u16* pub_dst = bf.tok_pub.ptr +
            static_cast<std::size_t>(g) * static_cast<std::size_t>(kTpuTokenFloatsV72);
        encode_actor_tokens_v72_fast(
            tables_,
            s,
            rules_,
            meta_,
            false,
            pub_dst,
            &sh,
            v73_shared_ptr,
            v8_ext_dst
        );
        // Full 128-wide public wire aliases directly into raw1_u32 (tok_pub_pad128 == tok_pub).
        u16* pad_dst = bf.tok_pub_pad128.ptr + static_cast<std::size_t>(g) * 39U * 128U;
        if (pad_dst != pub_dst) {
            std::memcpy(
                pad_dst,
                pub_dst,
                static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
            );
        }
        meta_rows = pub_dst + 34U * static_cast<std::size_t>(kTpuTokenWidthV72);
    }
    if (sh_out != nullptr) {
        *sh_out = sh;
    }
    if (genbutsu_out3 != nullptr) {
        genbutsu_out3[0] = v73_shared.genbutsu_full[0];
        genbutsu_out3[1] = v73_shared.genbutsu_full[1];
        genbutsu_out3[2] = v73_shared.genbutsu_full[2];
    }

    if (encode_priv) {
        encode_priv_extra_v72(
            tables_,
            s,
            bf.priv_extra.ptr +
                static_cast<std::size_t>(g) *
                    static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
            encode_belief ? (bf.b1_cd1_u8.ptr + static_cast<std::size_t>(g) * 4U * 37U) : nullptr,
            encode_belief ? (bf.b2_wait_u64.ptr + static_cast<std::size_t>(g) * 3U) : nullptr,
            encode_belief ? (bf.b2_danger_u64.ptr + static_cast<std::size_t>(g) * 3U) : nullptr,
            &rules_,
            meta_.privq_factorization_a
        );
    }

    const std::size_t evu = static_cast<std::size_t>(max_events_);
    u32* ev_dst = bf.events_u32.ptr + static_cast<std::size_t>(g) * evu;
    int ev_len = 0;
    if (wire_version_ == kWireVersionV73) {
        PublicEventV72 ev_tmp[kMaxEventsV73];
        ev_len = encode_public_events_v73(s, ev_tmp);
        for (int i = 0; i < ev_len; ++i) {
            u32 bits = 0U;
            std::memcpy(&bits, &ev_tmp[i], sizeof(u32));
            ev_dst[i] = bits;
        }
        for (int i = ev_len; i < kMaxEventsV73; ++i) {
            ev_dst[i] = 0U;
        }
    } else {
        PublicEventV72 ev_tmp[kMaxEventsV72];
        ev_len = encode_public_events_v72(s, ev_tmp);
        for (int i = 0; i < ev_len; ++i) {
            u32 bits = 0U;
            std::memcpy(&bits, &ev_tmp[i], sizeof(u32));
            ev_dst[i] = bits;
        }
        for (int i = ev_len; i < kMaxEventsV72; ++i) {
            ev_dst[i] = 0U;
        }
    }
    bf.event_lens.ptr[g] = ev_len;

    i8* d_tmp = bf.scratch_desc.data() + static_cast<std::size_t>(g) * 125U * 16U;
    const int lc = encode_action_descriptors_v71(s, sh.riichi_tenpai_mask, nullptr, d_tmp);
    bf.legal_counts.ptr[g] = lc;
    // Wave-8: populate dense [B, 32, 16] desc_bk directly in parallel (zero TPU gather_fusion.9!)
    const int lc_copy = std::min(std::max(lc, 0), 32);
    i8* bk_dst = bf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U;
    if (lc_copy > 0) {
        std::memcpy(bk_dst, d_tmp, static_cast<std::size_t>(lc_copy) * 16U);
    }
    if (lc_copy < 32) {
        std::memset(
            bk_dst + static_cast<std::size_t>(lc_copy) * 16U,
            0,
            static_cast<std::size_t>(32 - lc_copy) * 16U
        );
    }
    if (wire_version_ == kWireVersionV73) {
        const std::size_t gu = static_cast<std::size_t>(g);
        encode_v73_ext_and_cand_feat(
            tables_,
            s,
            rules_,
            meta_,
            sh,
            bk_dst,
            lc_copy,
            ev_len,
            false,
            bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
            bf.cand_feat.ptr + gu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
            v73_shared_ptr
        );
    }
    // Wave-8.5C: populate dense [B, 32] cand_action_id_bk + pre-step opportunity flags in L1!
    i32* aid_bk_dst = bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U;
    for (int i = 0; i < lc_copy; ++i) {
        aid_bk_dst[i] = static_cast<i32>(static_cast<u8>(d_tmp[i * 16]));
    }
    for (int i = lc_copy; i < 32; ++i) {
        aid_bk_dst[i] = -1;
    }
    u8 has_call = 0U;
    u8 has_meld_or_kan = 0U;
    u8 has_riichi = 0U;
    u8 has_win = 0U;
    for (int i = 0; i < lc; ++i) {
        const int knd = static_cast<int>(d_tmp[i * 16 + 1]);
        if (knd >= 4 && knd <= 6) {  // Chi=4, Pon=5, OpenKan=6
            has_call = 1U;
            has_meld_or_kan = 1U;
        } else if (knd == 7 || knd == 8) {  // Ankan=7, Kakan=8
            has_meld_or_kan = 1U;
        } else if (knd == 3) {  // RiichiDiscard=3
            has_riichi = 1U;
        } else if (knd == 9 || knd == 10) {  // Ron=9, Tsumo=10
            has_win = 1U;
        }
    }
    bf.call_opp_u8.ptr[g] = has_call;
    bf.riichi_opp_u8.ptr[g] = has_riichi;
    bf.win_opp_u8.ptr[g] = has_win;

    // L1-hot G1-TV stratified capture weight matching CUDA v72_rl_ops.cu:146-150 (Chi..Kakan)!
    float tv_w = 1.0F;
    if (has_riichi != 0U) {
        tv_w += 7.0F;
    } else if (has_meld_or_kan != 0U) {
        tv_w += 5.0F;
    }
    bool opp_threat = false;
    constexpr std::size_t kTokW = static_cast<std::size_t>(kTpuTokenWidthV72);
    for (std::size_t r = 1U; r < 4U; ++r) {
        const u16* row_ptr = meta_rows + r * kTokW;
        if (row_ptr[26U] != 0U || row_ptr[33U] >= 0x3F00U) {
            opp_threat = true;
            break;
        }
    }
    if (opp_threat) {
        tv_w += 5.0F;
    }
    const int rnd_id = static_cast<int>(s.round.round);
    if (rnd_id >= 6) {
        tv_w += 5.0F;
    } else if (rnd_id >= 4) {
        const int seat_tv = static_cast<int>(s.current_player) & 3;
        const int hs_tv = s.round.score[seat_tv];
        int min_diff = 100000;
        for (int p = 0; p < 4; ++p) {
            if (p != seat_tv) {
                const int d = std::abs(s.round.score[p] - hs_tv);
                if (d < min_diff) {
                    min_diff = d;
                }
            }
        }
        if (min_diff <= 40) {
            tv_w += 3.0F;
        }
    }
    if (tv_w > 8.0F) {
        tv_w = 8.0F;
    }
    // P1-06: Preserve Oorasu tv_w (6..8) on win-legal turns where winning ends in 4th
    // (cert_bottom = Match[38, 114] > 0.5 or still_4th_ends = Match[38, 116] > 0.5).
    const bool oorasu_suicide_win =
        (v72_detail::bf16_bits_to_float(meta_rows[4U * kTokW + 114U]) > 0.5F) ||
        (v72_detail::bf16_bits_to_float(meta_rows[4U * kTokW + 116U]) > 0.5F);
    if (meta_rows[0U * kTokW + 56U] != 0U) {
        if (oorasu_suicide_win) {
            tv_w = std::max(tv_w, 6.0F);
        } else {
            tv_w = 1.0F;
        }
    }
    bf.tv_weight_f32.ptr[g] = tv_w;
}

void MahCuTpuPool::copy_encoded_lane(
    CohortBuffers& bf,
    int src_g,
    int dst_g,
    bool encode_priv,
    bool encode_belief
) noexcept {
    if (src_g == dst_g) {
        return;
    }
    const std::size_t su = static_cast<std::size_t>(src_g);
    const std::size_t du = static_cast<std::size_t>(dst_g);

    bf.actor_seat.ptr[du] = bf.actor_seat.ptr[su];
    std::memcpy(bf.scores4.ptr + du * 4U, bf.scores4.ptr + su * 4U, 4U * sizeof(i32));
    bf.game_wall_seed.ptr[du] = bf.game_wall_seed.ptr[su];
    bf.quad_gen.ptr[du] = bf.quad_gen.ptr[su];
    bf.round_key.ptr[du] = bf.round_key.ptr[su];
    bf.round_dealer.ptr[du] = bf.round_dealer.ptr[su];
    bf.init_dealer.ptr[du] = bf.init_dealer.ptr[su];
    bf.kyotaku.ptr[du] = bf.kyotaku.ptr[su];
    if (bf.packed_tok_pub) {
        std::memcpy(
            bf.tok_meta_u16.ptr + du * static_cast<std::size_t>(kTokMetaU16Elems),
            bf.tok_meta_u16.ptr + su * static_cast<std::size_t>(kTokMetaU16Elems),
            static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
        );
        std::memcpy(
            bf.tok_tile_u32.ptr + du * static_cast<std::size_t>(kTokTileU32Words),
            bf.tok_tile_u32.ptr + su * static_cast<std::size_t>(kTokTileU32Words),
            static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
        );
    } else {
        std::memcpy(
            bf.tok_pub_pad128.ptr + du * 39U * 128U,
            bf.tok_pub_pad128.ptr + su * 39U * 128U,
            39U * 128U * sizeof(u16)
        );
        if (bf.tok_pub.ptr != bf.tok_pub_pad128.ptr) {
            std::memcpy(
                bf.tok_pub.ptr + du * static_cast<std::size_t>(kTpuTokenFloatsV72),
                bf.tok_pub.ptr + su * static_cast<std::size_t>(kTpuTokenFloatsV72),
                static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
            );
        }
    }
    if (encode_priv) {
        std::memcpy(
            bf.priv_extra.ptr +
                du * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
            bf.priv_extra.ptr +
                su * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
            static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
        );
        if (encode_belief) {
            std::memcpy(
                bf.b1_cd1_u8.ptr + du * 4U * 37U,
                bf.b1_cd1_u8.ptr + su * 4U * 37U,
                4U * 37U
            );
            std::memcpy(
                bf.b2_wait_u64.ptr + du * 3U,
                bf.b2_wait_u64.ptr + su * 3U,
                3U * sizeof(u64)
            );
            std::memcpy(
                bf.b2_danger_u64.ptr + du * 3U,
                bf.b2_danger_u64.ptr + su * 3U,
                3U * sizeof(u64)
            );
        }
    }
    if (wire_has_tok_ext(bf.wire_version)) {
        std::memcpy(
            bf.tok_ext.ptr + du * static_cast<std::size_t>(kTpuTokExtFloatsV73),
            bf.tok_ext.ptr + su * static_cast<std::size_t>(kTpuTokExtFloatsV73),
            static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
        );
    }
    if (wire_has_cand_feat(bf.wire_version)) {
        std::memcpy(
            bf.cand_feat.ptr + du * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
            bf.cand_feat.ptr + su * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
            static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
        );
    }
    const std::size_t evu = static_cast<std::size_t>(bf.max_events);
    std::memcpy(bf.events_u32.ptr + du * evu, bf.events_u32.ptr + su * evu, evu * sizeof(u32));
    bf.event_lens.ptr[du] = bf.event_lens.ptr[su];

    const int lc = bf.legal_counts.ptr[su];
    bf.legal_counts.ptr[du] = lc;
    if (lc > 0) {
        std::memcpy(
            bf.scratch_desc.data() + du * 125U * 16U,
            bf.scratch_desc.data() + su * 125U * 16U,
            static_cast<std::size_t>(lc) * 16U
        );
    }
    std::memcpy(bf.desc_bk.ptr + du * 32U * 16U, bf.desc_bk.ptr + su * 32U * 16U, 32U * 16U);
    std::memcpy(
        bf.cand_action_id_bk.ptr + du * 32U,
        bf.cand_action_id_bk.ptr + su * 32U,
        32U * sizeof(i32)
    );
    bf.call_opp_u8.ptr[du] = bf.call_opp_u8.ptr[su];
    bf.riichi_opp_u8.ptr[du] = bf.riichi_opp_u8.ptr[su];
    bf.win_opp_u8.ptr[du] = bf.win_opp_u8.ptr[su];
    bf.tv_weight_f32.ptr[du] = bf.tv_weight_f32.ptr[su];
}

void MahCuTpuPool::compact_descriptors(int cohort) noexcept {
    auto& bf = bufs_[cohort];
    int running = 0;
    int written = 0;
    int overflows = 0;
    for (int g = 0; g < batch_; ++g) {
        const int lc = bf.legal_counts.ptr[g];
        if (lc <= 0) {
            bf.cand_offsets.ptr[g] = written;
            bf.legal_counts.ptr[g] = 0;
        } else if (running + lc <= bf.max_tc) {
            bf.cand_offsets.ptr[g] = written;
            const i8* src_d = bf.scratch_desc.data() + static_cast<std::size_t>(g) * 125U * 16U;
            std::memcpy(
                bf.desc_compact.ptr + static_cast<std::size_t>(written) * 16U,
                src_d,
                static_cast<std::size_t>(lc) * 16U
            );
            for (int i = 0; i < lc; ++i) {
                bf.cand_action_id.ptr[written + i] = static_cast<u8>(src_d[i * 16]);
                bf.cand_game_id.ptr[written + i] = g;
            }
            written += lc;
            running += lc;
        } else {
            // Overflow: keep offset in [0, max_tc], clamp dropped game cleanly to 0 legal slots
            // so no caller reads OOB, and record true candidate demand in actual_tc.
            bf.cand_offsets.ptr[g] = written;
            bf.legal_counts.ptr[g] = 0;
            std::memset(bf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U, 0, 32U * 16U);
            if (bf.cand_feat.ptr != nullptr) {
                std::memset(
                    bf.cand_feat.ptr +
                        static_cast<std::size_t>(g) *
                            static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                    0,
                    static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                );
            }
            std::fill_n(bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U, 32U, -1);
            ++overflows;
            running += lc;
        }
    }
    bf.actual_tc = running;
    bf.overflow_count = overflows;

    // Pad all unused tail slots [written, max_tc) to sentinel game_id = batch_
    // (masked out by segment_max/sum on TPU!), clearing stale data even after overflow.
    if (written < bf.max_tc) {
        const std::size_t rem = static_cast<std::size_t>(bf.max_tc - written);
        std::memset(bf.desc_compact.ptr + static_cast<std::size_t>(written) * 16U, 0, rem * 16U);
        std::memset(bf.cand_action_id.ptr + static_cast<std::size_t>(written), 0, rem);
        for (int i = written; i < bf.max_tc; ++i) {
            bf.cand_game_id.ptr[i] = batch_;
        }
    }
}

}  // namespace hydra3::tpu_host
