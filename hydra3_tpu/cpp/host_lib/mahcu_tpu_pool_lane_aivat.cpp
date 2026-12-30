#include "mahcu_tpu_pool.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

void MahCuTpuPool::set_aivat_u4_per_seat(const float u4_4x4[4][4]) {
    if (u4_4x4 == nullptr) {
        throw std::invalid_argument("set_aivat_u4_per_seat: u4_4x4 must not be null");
    }
    for (int s = 0; s < 4; ++s) {
        for (int r = 0; r < 4; ++r) {
            if (!std::isfinite(u4_4x4[s][r])) {
                throw std::invalid_argument("set_aivat_u4_per_seat: non-finite payoff");
            }
        }
    }
    aivat_v28_cfg_.set_per_seat_u4(u4_4x4);
}

bool MahCuTpuPool::aivat_v28() const noexcept {
    return aivat_v28_;
}

bool MahCuTpuPool::aivat_use_vgrp() const noexcept {
    return aivat_use_vgrp_;
}

void MahCuTpuPool::set_emit_draw_cv37(bool on) {
    if (!on) {
        emit_draw_cv37_ = false;
        for (int c = 0; c < num_cohorts_; ++c) {
            bufs_[c].release_draw_cv37();
        }
        return;
    }
    if (!meta_.privq_factorization_a) {
        throw std::logic_error(
            "DrawCV-37 requires privq_factorization_a=true to prevent live/dead wall "
            "filtration bias"
        );
    }
    if (!emit_draw_cv37_) {
        for (int c = 0; c < num_cohorts_; ++c) {
            bufs_[c].allocate_draw_cv37();
        }
    }
    emit_draw_cv37_ = true;
}

bool MahCuTpuPool::emit_draw_cv37() const noexcept {
    return emit_draw_cv37_;
}

int MahCuTpuPool::wire_version() const noexcept {
    return wire_version_;
}

int MahCuTpuPool::max_events() const noexcept {
    return max_events_;
}

bool MahCuTpuPool::packed_tok_pub() const noexcept {
    return packed_tok_pub_;
}

void MahCuTpuPool::reset_aivat_lane(int cohort, int g) noexcept {
    if (!aivat_states_.empty()) {
        AivatLaneState* av4 = aivat_states_[cohort].data() +
            static_cast<std::size_t>(g) * static_cast<std::size_t>(kPlayers);
        vr2_detail::sync_aivat_lane_state(states_[cohort][g], deals_[cohort][g], av4);
    }
    if (enable_aivat_vr2_ && !aivat_kyoku_accum_.empty()) {
        const std::size_t off =
            static_cast<std::size_t>(g) * 4U * static_cast<std::size_t>(kAivatChannels);
        std::memset(
            aivat_kyoku_accum_[cohort].data() + off,
            0,
            4U * static_cast<std::size_t>(kAivatChannels) * sizeof(float)
        );
    }
    if (aivat_v28_ && bufs_[cohort].aivat_kyoku_accum28.ptr != nullptr) {
        const std::size_t off28 =
            static_cast<std::size_t>(g) * 4U * static_cast<std::size_t>(kAivat28Channels);
        std::memset(
            bufs_[cohort].aivat_kyoku_accum28.ptr + off28,
            0,
            4U * static_cast<std::size_t>(kAivat28Channels) * sizeof(float)
        );
    }
    zero_aivat_lane_outputs(bufs_[cohort], g);
}

void MahCuTpuPool::encode_imag_row(
    const State& s,
    ImagDealBatch& out,
    int row,
    i32 cohort_id,
    i32 tick_id,
    i32 game_id,
    i32 seat_id,
    i32 draw_idx_val
) const noexcept {
    const std::size_t ru = static_cast<std::size_t>(row);
    out.cohort_ids.ptr[ru] = cohort_id;
    out.tick_ids.ptr[ru] = tick_id;
    out.game_ids.ptr[ru] = game_id;
    out.seat_ids.ptr[ru] = seat_id;
    out.draw_idx.ptr[ru] = draw_idx_val;

    ShantenOutV71 sh{};
    V72SharedForV73 v73_shared{};
    V72SharedForV73* v73_shared_ptr = (out.wire_version == kWireVersionV73) ? &v73_shared : nullptr;
    u16* v8_ext_dst = (out.wire_version == kTpuWireVersionV8 && out.tok_ext_u16.ptr != nullptr)
        ? (out.tok_ext_u16.ptr + ru * static_cast<std::size_t>(kTpuTokExtFloatsV8))
        : nullptr;
    u16* pub_dst = out.tok_pub_u16.ptr + ru * static_cast<std::size_t>(kTpuTokenFloatsV72);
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
    u16* pad_dst = out.tok_pub_pad128_u16.ptr + ru * 39U * 128U;
    if (pad_dst != pub_dst) {
        std::memcpy(pad_dst, pub_dst, static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16));
    }
    encode_priv_extra_v72(
        tables_,
        s,
        out.priv_extra_u16.ptr +
            ru * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
        nullptr,
        nullptr,
        nullptr,
        &rules_,
        meta_.privq_factorization_a
    );
    const std::size_t evu = static_cast<std::size_t>(out.max_events);
    u32* ev_dst = out.events_u32.ptr + ru * evu;
    int ev_len = 0;
    if (out.wire_version == kWireVersionV73) {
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
        if (out.tok_ext_u16.ptr != nullptr) {
            encode_v73_ext_and_cand_feat(
                tables_,
                s,
                rules_,
                meta_,
                sh,
                nullptr,
                0,
                ev_len,
                false,
                out.tok_ext_u16.ptr + ru * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                nullptr,
                v73_shared_ptr
            );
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
    out.event_lens.ptr[ru] = ev_len;
}

void MahCuTpuPool::reset_lane_crn(
    int cohort,
    int g,
    State& s,
    u64& sd_g,
    u32& dl_g,
    u64& gg_g
) const noexcept {
    gg_g += 1ULL;
    dl_g = 0U;
    if (crn_group_ == 4) {
        const int q = g / 4;
        sd_g = derive_game_seed(base_seed_, rank_, cohort, q, gg_g);
        WallRng rng = dealer_rng_init(sd_g);
        const int dealer0 = static_cast<int>(rng_below(rng, kPlayers));
        WallSlot slot;
        const u32 wall_key = ecfg_.crn_round_wall_key ? crn_wall_key(0, 0) : dl_g;
        prepare_next_wall(tables_, ecfg_.rules, sd_g, wall_key, slot);
        ++dl_g;
        reset_with_dealer<false>(tables_, s, dealer0, slot.round, ecfg_);
    } else {
        sd_g = derive_game_seed(base_seed_, rank_, cohort, g, gg_g);
        reset_with_seed(tables_, s, sd_g, dl_g, ecfg_);
    }
}

void MahCuTpuPool::validate_kyoku_specs(const KyokuSpecArrays& specs) {
    if (specs.round_idx == nullptr || specs.honba == nullptr || specs.riichi_sticks == nullptr ||
        specs.scores_4 == nullptr || specs.init_dealer == nullptr || specs.seeds == nullptr) {
        throw std::invalid_argument("reset_cohort_from_kyoku_specs: null spec pointer");
    }
}

void MahCuTpuPool::reset_single_lane_from_kyoku_spec(
    int cohort,
    int g,
    int spec_idx,
    const KyokuSpecArrays& specs,
    bool encode_priv
) noexcept {
    auto& st = states_[cohort];
    auto& sd = seeds_[cohort];
    auto& dl = deals_[cohort];
    auto& gg = game_gen_[cohort];
    auto& bf = bufs_[cohort];

    const int max_rk = static_cast<int>(ecfg_.round_limit) +
        (ecfg_.rules.enable_west_round ? kSuddenDeathRounds : 0);
    const int rk = clamp_int(specs.round_idx[spec_idx], 0, max_rk);
    const int hb = std::max(0, specs.honba[spec_idx]);
    const int ky = clamp_int(specs.riichi_sticks[spec_idx], 0, 127);
    const int init_d = specs.init_dealer[spec_idx] & 3;
    const int cur_d = (init_d + rk) & 3;

    gg[g] += 1ULL;
    sd[g] = specs.seeds[spec_idx];
    dl[g] = 0U;
    WallSlot slot;
    const u32 wall_key = ecfg_.crn_round_wall_key ? crn_wall_key(rk, hb) : dl[g];
    prepare_next_wall(tables_, ecfg_.rules, sd[g], wall_key, slot);
    ++dl[g];

    State& s = st[g];
    reset_state(s);
    s.current_player = static_cast<i8>(cur_d);
    s.round.dealer = static_cast<i8>(cur_d);
    s.round.round = static_cast<i8>(rk);
    s.round.round_limit = ecfg_.round_limit;
    s.round.honba = hb;
    s.round.kyotaku = static_cast<i8>(ky);
    s.round.per_seat_queues = ecfg_.per_seat_draw_queues ? 1U : 0U;
    calc_wind(init_d, s.round.init_wind);
    calc_wind(cur_d, s.round.seat_wind);
    const i32* sc_src = specs.scores_4 + static_cast<std::size_t>(spec_idx) * 4U;
    for (int p = 0; p < kPlayers; ++p) {
        const i32 raw = sc_src[p];
        s.round.score[p] =
            specs.scores_in_pts ? ((raw >= 0) ? ((raw + 50) / 100) : ((raw - 50) / 100)) : raw;
    }
    init_round_from_prepared<false>(tables_, s, slot.round, ecfg_.rules);

    bf.prev_actor_seat.ptr[g] = static_cast<i32>(s.current_player);
    bf.term_done.ptr[g] = 0U;
    bf.kyoku_done.ptr[g] = 0U;
    bf.kyoku_open_mask.ptr[g] = 0U;
    bf.is_terminated.ptr[g] = 0U;
    bf.dead_cleared.ptr[g] = 0U;
    bf.fork_frozen.ptr[g] = 0U;
    bf.step_call_opp.ptr[g] = 0U;
    bf.step_call_chosen.ptr[g] = 0U;
    bf.step_riichi_opp.ptr[g] = 0U;
    bf.step_riichi_ch.ptr[g] = 0U;
    bf.step_win_legal.ptr[g] = 0U;
    bf.step_win_chosen.ptr[g] = 0U;
    bf.step_ron.ptr[g] = 0U;
    bf.step_tsumo.ptr[g] = 0U;
    for (int p = 0; p < 4; ++p) {
        bf.kyoku_dama_win_mask.ptr[g * 4 + p] = 0U;
        bf.kyoku_open_win_mask.ptr[g * 4 + p] = 0U;
        bf.term_rank4.ptr[g * 4 + p] = 0;
        bf.rewards4.ptr[g * 4 + p] = 0.0F;
        bf.ds4_pts.ptr[g * 4 + p] = 0.0F;
    }
    if (enable_aivat_vr2_ || aivat_v28_) {
        reset_aivat_lane(cohort, g);
    }
    if (emit_draw_cv37_) {
        zero_draw_cv37_lane(bf, g);
    }
    encode_game_into_scratch(cohort, g, encode_priv);
}

int MahCuTpuPool::mem_copy_chunk(int total_work) const noexcept {
    return std::clamp(total_work / std::max(1, pool_.num_threads() * 4), 4, 32);
}

FlatPartSplitView MahCuTpuPool::make_flat_part_split_view(FlatPartBuffer* fb) noexcept {
    if (fb == nullptr) {
        return FlatPartSplitView{};
    }
    const std::size_t s_tail = fb->layout.split_tail_u32();
    const std::size_t total = fb->layout.total_words;
    u32* flat = fb->flat_u32.ptr;
    return FlatPartSplitView{
        (flat != nullptr && s_tail > 0U) ? reinterpret_cast<u16*>(flat) : nullptr,
        s_tail * 2U,
        (flat != nullptr && total > s_tail) ? (flat + s_tail) : nullptr,
        total - s_tail,
        fb
    };
}

FlatPart4SplitView MahCuTpuPool::make_flat_part4_split_view(FlatPart4Buffer* fb) noexcept {
    if (fb == nullptr) {
        return FlatPart4SplitView{};
    }
    const std::size_t s_tail = fb->layout.split_tail_u32();
    const std::size_t total = fb->layout.total_words;
    u32* flat = fb->flat_u32.ptr;
    return FlatPart4SplitView{
        (flat != nullptr && s_tail > 0U) ? reinterpret_cast<u16*>(flat) : nullptr,
        s_tail * 2U,
        (flat != nullptr && total > s_tail) ? (flat + s_tail) : nullptr,
        total - s_tail,
        fb
    };
}

RawKFlatBuffer* MahCuTpuPool::prepare_raw_k_slot(const RawKStageSpec& stage) {
    if (stage.buf_slot < 0 || stage.buf_slot >= 64) {
        throw std::out_of_range("stage_raw_tick: buf_slot out of [0, 64)");
    }
    const int k = (stage.k_steps > 0) ? stage.k_steps : raw_k_default_k_;
    if (k <= 0) {
        throw std::invalid_argument("stage_raw_tick: k_steps must be positive");
    }
    if (stage.tick_in_k < 0 || stage.tick_in_k >= k) {
        throw std::out_of_range("stage_raw_tick: tick_in_k out of [0, k_steps)");
    }
    if (static_cast<int>(raw_k_bufs_.size()) <= stage.buf_slot) {
        raw_k_bufs_.resize(static_cast<std::size_t>(stage.buf_slot + 1));
    }
    auto& slot_ptr = raw_k_bufs_[static_cast<std::size_t>(stage.buf_slot)];
    if (!slot_ptr) {
        slot_ptr = std::make_unique<RawKFlatBuffer>();
    }
    slot_ptr->ensure(k, batch_, wire_version_, packed_tok_pub_);
    return slot_ptr.get();
}

void MahCuTpuPool::stage_single_game_into_raw_k(
    const CohortBuffers& bf,
    u32* base,
    const FlatRawKLayout& RL,
    std::size_t dst_g,
    std::size_t gu,
    bool skip_belief_targets
) noexcept {
    const std::size_t evu = static_cast<std::size_t>(RL.max_events);
    const bool has_ext = wire_has_tok_ext(RL.wire_version);
    const bool has_cf = wire_has_cand_feat(RL.wire_version);
    if (RL.packed_tok_pub) {
        std::memcpy(
            base + RL.tok_meta_u16.start + dst_g * static_cast<std::size_t>(kTokMetaU32Words),
            bf.tok_meta_u16.ptr + gu * static_cast<std::size_t>(kTokMetaU16Elems),
            static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
        );
        std::memcpy(
            base + RL.tok_tile_u32.start + dst_g * static_cast<std::size_t>(kTokTileU32Words),
            bf.tok_tile_u32.ptr + gu * static_cast<std::size_t>(kTokTileU32Words),
            static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
        );
    } else {
        std::memcpy(
            base + RL.tok_pub_pad128_u16.start + dst_g * 39U * 64U,
            bf.tok_pub_pad128.ptr + gu * 39U * 128U,
            39U * 128U * sizeof(u16)
        );
    }
    std::memcpy(
        base + RL.priv_extra_u16.start +
            dst_g * 39U * static_cast<std::size_t>(kTpuPrivExtraColsV72 / 2),
        bf.priv_extra.ptr + gu * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
        static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
    );
    if (has_ext) {
        std::memcpy(
            base + RL.tok_ext_u16.start +
                dst_g * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
            bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
            static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
        );
    }
    if (has_cf) {
        std::memcpy(
            base + RL.cand_feat_u16.start +
                dst_g * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
            bf.cand_feat.ptr + gu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
            static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
        );
    }
    std::memcpy(
        base + RL.events_u32.start + dst_g * evu,
        bf.events_u32.ptr + gu * evu,
        evu * sizeof(u32)
    );
    base[RL.event_lens.start + dst_g] = static_cast<u32>(bf.event_lens.ptr[gu]);
    std::memcpy(
        base + RL.desc_bk.start + dst_g * 32U * 4U,
        bf.desc_bk.ptr + gu * 32U * 16U,
        32U * 16U
    );
    base[RL.legal_counts.start + dst_g] = static_cast<u32>(bf.legal_counts.ptr[gu]);
    if (!skip_belief_targets) {
        std::memcpy(
            base + RL.b1_cd1_u8.start + dst_g * 37U,
            bf.b1_cd1_u8.ptr + gu * 4U * 37U,
            4U * 37U
        );
        std::memcpy(
            base + RL.b2_wait_u32.start + dst_g * 6U,
            bf.b2_wait_u64.ptr + gu * 3U,
            3U * sizeof(u64)
        );
        std::memcpy(
            base + RL.b2_danger_u32.start + dst_g * 6U,
            bf.b2_danger_u64.ptr + gu * 3U,
            3U * sizeof(u64)
        );
        base[RL.actor_seat.start + dst_g] = static_cast<u32>(bf.actor_seat.ptr[gu]);
    } else {
        base[RL.lean_actor_seat_start() + dst_g] = static_cast<u32>(bf.actor_seat.ptr[gu]);
    }
}

}  // namespace hydra3::tpu_host
