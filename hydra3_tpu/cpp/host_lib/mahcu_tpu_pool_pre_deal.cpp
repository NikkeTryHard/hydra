#include "mahcu_tpu_pool.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

void MahCuTpuPool::pack_flat_part4_payload(
    const CohortBuffers& bf,
    FlatPart4Buffer& fb,
    const int n[4]
) {
    pack_flat_part4_payload_impl<false>(bf, fb, n, nullptr, 0, nullptr, 0U, false);
}

int MahCuTpuPool::validate_positive(const char* name, int val) {
    if (val <= 0) {
        throw std::invalid_argument(std::string("MahCuTpuPool: ") + name + " must be positive");
    }
    return val;
}

void MahCuTpuPool::check_cohort(int c) const {
    if (c < 0 || c >= num_cohorts_) {
        throw std::out_of_range("Invalid cohort index");
    }
}

void MahCuTpuPool::scrub_pre_deal_kyoku_state(State& s) noexcept {
    std::memset(s.players.hand, 0, sizeof(s.players.hand));
    std::memset(s.players.hand_with_red, 0, sizeof(s.players.hand_with_red));
    std::fill_n(
        &s.players.hand_ids[0][0],
        static_cast<std::size_t>(kPlayers * kMaxHandTiles),
        static_cast<i8>(-1)
    );
    std::memset(s.players.can_win, 0, sizeof(s.players.can_win));
    std::memset(s.players.has_yaku, 0, sizeof(s.players.has_yaku));
    std::memset(s.players.fan, 0, sizeof(s.players.fan));
    std::memset(s.players.fu, 0, sizeof(s.players.fu));
    std::memset(s.players.legal_action_mask, 0, sizeof(s.players.legal_action_mask));
    std::memset(s.legal_action_mask, 0, sizeof(s.legal_action_mask));
    std::fill_n(s.round.deck, static_cast<std::size_t>(kPhysicalTiles), static_cast<i8>(-1));
    std::fill_n(
        s.round.dora_indicators,
        static_cast<std::size_t>(kMaxDoraIndicators),
        static_cast<i8>(-1)
    );
    std::fill_n(
        s.round.ura_dora_indicators,
        static_cast<std::size_t>(kMaxDoraIndicators),
        static_cast<i8>(-1)
    );
    s.round.round_step = 0;
    s.round.next_deck_ix = kFirstDrawIndex;
    s.round.last_deck_ix = kDeadWallTiles;
    s.round.n_kan_doras = 0;
    s.round.last_draw = -1;
    s.round.last_player = -1;
    s.round.target = -1;
}

void MahCuTpuPool::zero_priv_lane_outputs(CohortBuffers& bf, int g) noexcept {
    const std::size_t gu = static_cast<std::size_t>(g);
    std::memset(
        bf.priv_extra.ptr + gu * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
        0,
        static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
    );
    std::memset(bf.b1_cd1_u8.ptr + gu * 4U * 37U, 0, 4U * 37U);
    std::memset(bf.b2_wait_u64.ptr + gu * 3U, 0, 3U * sizeof(u64));
    std::memset(bf.b2_danger_u64.ptr + gu * 3U, 0, 3U * sizeof(u64));
}

void MahCuTpuPool::encode_pre_deal_kyoku_frozen(int cohort, int g) noexcept {
    const State& s = states_[cohort][g];
    auto& bf = bufs_[cohort];
    const std::size_t gu = static_cast<std::size_t>(g);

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

    ShantenOutV71 sh_zero{};
    V72SharedForV73 v73_shared{};
    V72SharedForV73* v73_shared_ptr = (wire_version_ == kWireVersionV73) ? &v73_shared : nullptr;
    u16* v8_ext_dst = (wire_version_ == kTpuWireVersionV8)
        ? (bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV8))
        : nullptr;
    if (packed_tok_pub_) {
        encode_actor_tokens_v72_packed(
            tables_,
            s,
            rules_,
            meta_,
            true,
            bf.tok_tile_u32.ptr + gu * static_cast<std::size_t>(kTokTileU32Words),
            bf.tok_meta_u16.ptr + gu * static_cast<std::size_t>(kTokMetaU16Elems),
            &sh_zero,
            v73_shared_ptr,
            v8_ext_dst
        );
    } else {
        u16* pub_dst = bf.tok_pub.ptr + gu * static_cast<std::size_t>(kTpuTokenFloatsV72);
        encode_actor_tokens_v72_fast(
            tables_,
            s,
            rules_,
            meta_,
            true,
            pub_dst,
            &sh_zero,
            v73_shared_ptr,
            v8_ext_dst
        );
        u16* pad_dst = bf.tok_pub_pad128.ptr + gu * 39U * 128U;
        if (pad_dst != pub_dst) {
            std::memcpy(
                pad_dst,
                pub_dst,
                static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
            );
        }
    }

    zero_priv_lane_outputs(bf, g);

    const std::size_t evu = static_cast<std::size_t>(max_events_);
    std::memset(bf.events_u32.ptr + gu * evu, 0, evu * sizeof(u32));
    bf.event_lens.ptr[g] = 0;

    bf.legal_counts.ptr[g] = 0;
    bf.call_opp_u8.ptr[g] = 0U;
    bf.riichi_opp_u8.ptr[g] = 0U;
    bf.win_opp_u8.ptr[g] = 0U;
    bf.tv_weight_f32.ptr[g] = 1.0F;
    std::memset(bf.desc_bk.ptr + gu * 32U * 16U, 0, 32U * 16U);
    std::fill_n(bf.cand_action_id_bk.ptr + gu * 32U, 32U, -1);
    if (wire_version_ == kWireVersionV73) {
        encode_v73_ext_and_cand_feat(
            tables_,
            s,
            rules_,
            meta_,
            sh_zero,
            nullptr,
            0,
            0,
            true,
            bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
            bf.cand_feat.ptr + gu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
            v73_shared_ptr
        );
    }
}

}  // namespace hydra3::tpu_host
