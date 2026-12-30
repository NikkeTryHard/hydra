// Sampled-opponent-hand belief-world injection kernel and launcher.
#include <cuda_runtime.h>

#include <cstdint>

#include "../detail/swar_helpers.cuh"
#include "../fast_state.hpp"
#include "../search_primitives_launch.hpp"
#include "inject_detail.cuh"
#include "mahcu/engine.hpp"
#include "mahcu/search_primitives.hpp"
#include "primitives_detail.cuh"

namespace mahcu::cuda_detail {
namespace {

struct InjectArgs {
    BeliefWorldInjectViews v{};
    bool use_red_fives = true;
    bool enable_kan_dora = true;
    bool enable_ura_dora = true;
    bool enable_single_double_yakuman = false;
    bool enable_kokushi_ankan_chankan = true;
    bool allow_double_ron = true;
};

__global__ void __launch_bounds__(
    64,
    4
) inject_belief_worlds_kernel(fast::DeviceBatch batch, Tables tables, InjectArgs args) {
    const int k = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= args.v.num_worlds || k >= batch.games) {
        return;
    }

    const int hero = args.v.hero_seat & 3;
    u32 hi_word = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHiMasksAndYaku)];
    u32 flags0 = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kFlags0)];
    const u32 flags1 = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kFlags1)];
    u32 cold_act = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kColdAction)];
    const int tgt = static_cast<int>((flags1 >> 21U) & 0x3FU) - 1;
    const bool has_tgt = (tgt >= 0 && tgt < kTileTypesWithRed);
    const bool kan_decl = ((flags1 >> 28U) & 1U) != 0U;
    const int ttype = has_tgt ? to_tile_type(tgt) : -1;
    u32 opp_kokushi_tgt_mask = 0U;

    // 1. Overwrite each opponent's 4 SWAR hand words (preserving meld_count & n_kan in bits 24..29),
    //    recompute exact 34-bit wait mask, sync kColdAction tenpai_bits[opp], sync river-based
    //    furiten_by_discard, and clear leaked ground-truth furiten_by_pass.
#pragma unroll 1
    for (int rel = 1; rel <= 3; ++rel) {
        rebuild_injected_opponent(
            batch,
            tables,
            k,
            hero,
            rel,
            args.v,
            has_tgt,
            kan_decl,
            ttype,
            hi_word,
            flags0,
            cold_act,
            opp_kokushi_tgt_mask
        );
    }
    // Bug 1A: clear stale lookahead tile indices (bits 16..31 = 0xFFFF => -1, -1) so
    // download_states(materialize_yaku=true) never overwrites the rebuilt Hero/opponent win
    // cache with pre-injection lookahead tiles when yaku_stale = 1.
    hi_word |= 0xFFFF0000U;
    batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHiMasksAndYaku)] = hi_word;
    batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kFlags0)] = flags0;
    batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kColdAction)] = cold_act;

    // Mark yaku_stale so subsequent rollouts recompute yaku cleanly.
    u32 dm = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kDiscAndMeta)];
    dm |= (1U << 28U);
    batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kDiscAndMeta)] = dm;

    int total_kans = 0;
#pragma unroll
    for (int p = 0; p < kPlayers; ++p) {
        const u32 hz_p = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandZ0 + p)];
        total_kans += static_cast<int>((hz_p >> 27U) & 7U);
    }
    if (total_kans > kMaxKansPerRound) {
        total_kans = kMaxKansPerRound;
    }

    // 2. Deterministically shuffle unseen wall bag 1-to-1 into all unseen slots of
    //    deck[0..next_deck_ix] (live wall + un-drawn dead wall + remaining rinshan + ura-dora),
    //    strictly preserving revealed omote dora indicators deck[9 - 2*i] and drawn rinshan
    //    deck[10..10+total_kans-1]. Runs BEFORE claim/win yaku rebuild so BOTH Hero and injected
    //    opponents evaluate strictly against THIS world's sampled ura-dora (zero root leakage).
    if (args.v.wall_bag_34 != nullptr) {
        const u32 rp = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kRoundPack)];
        const int next_ix = static_cast<int>(static_cast<i8>(rp & 0xFFU));
        const int n_kan_doras = static_cast<int>((rp >> 24U) & 7U);
        const int n_ind =
            (n_kan_doras + 1 < kMaxDoraIndicators) ? (n_kan_doras + 1) : kMaxDoraIndicators;
        auto is_skipped = [&](int d) -> bool {
            if ((d & 1) == 1 && d <= kFirstDoraIndicatorIndex &&
                d >= kFirstDoraIndicatorIndex - 2 * (n_ind - 1)) {
                return true;
            }
            return d >= kRinshanIndex && d < kRinshanIndex + total_kans;
        };
        const int skip_cnt = n_ind + total_kans;
        const int unseen_dead = kDeadWallTiles - skip_cnt;
        auto logical_to_deck = [&](int pos) -> int {
            if (pos >= unseen_dead) {
                return pos + skip_cnt;
            }
            int seen = 0;
            for (int d = 0; d < kDeadWallTiles; ++d) {
                if (!is_skipped(d)) {
                    if (seen == pos) {
                        return d;
                    }
                    ++seen;
                }
            }
            return kDeadWallTiles;
        };

        const int max_slots = (next_ix >= kDeadWallTiles - 1 && next_ix < kPhysicalTiles)
            ? ((next_ix + 1) - skip_cnt)
            : 0;
        u8* const deck = batch.deck + static_cast<std::size_t>(k) * fast::kDeckStride;
        const std::uint8_t* const bag = args.v.wall_bag_34 + static_cast<std::size_t>(k) * 34U;
        const std::uint8_t* const waka = (args.v.wall_aka_3 != nullptr)
            ? (args.v.wall_aka_3 + static_cast<std::size_t>(k) * 3U)
            : nullptr;

        int written = 0;
        for (int f = 0; f < kTileTypes && written < max_slots; ++f) {
            const int c = static_cast<int>(bag[f]);
            int aka_c = 0;
            const int s_red = suit_of_red5_face(f);
            if (s_red >= 0 && waka != nullptr && waka[s_red] != 0U && c > 0) {
                aka_c = 1;
            }
            for (int j = 0; j < c && written < max_slots; ++j) {
                const u8 tile = static_cast<u8>((j < aka_c) ? (34 + s_red) : f);
                const int d_idx = logical_to_deck(written);
                if (d_idx <= next_ix && d_idx < kPhysicalTiles) {
                    deck[d_idx] = tile;
                }
                ++written;
            }
        }
        // In-place uniform Fisher-Yates across all `written` unseen wall + dead-wall slots.
        const u64 seed =
            (args.v.world_seeds != nullptr) ? args.v.world_seeds[k] : lane_seed(0x574F524C44ULL, k);
        WallRng rng = wall_rng_init(seed, static_cast<u32>(k));
        for (int idx = written - 1; idx > 0; --idx) {
            const int other = static_cast<int>(rng_below(rng, static_cast<u32>(idx + 1)));
            const int da = logical_to_deck(idx);
            const int db = logical_to_deck(other);
            if (da <= next_ix && db <= next_ix) {
                const u8 tmp = deck[da];
                deck[da] = deck[db];
                deck[db] = tmp;
            }
        }
        // Sync ura_dora_indicators in ColdMeta from shuffled deck[8 - 2*i]; clear unrevealed slots.
        fast::ColdMeta& cm = batch.cold[k];
        for (int i = 0; i < kMaxDoraIndicators; ++i) {
            if (i < n_ind) {
                const int ura_idx = kFirstDoraIndicatorIndex - 1 - 2 * i;
                cm.ura_dora_indicators[i] =
                    (ura_idx >= 0 && ura_idx <= next_ix) ? static_cast<i8>(deck[ura_idx]) : -1;
            } else {
                cm.ura_dora_indicators[i] = -1;
            }
        }
        // Wave C Per-Seat Draw Queues: when enabled on this rollout lane, mark already-drawn
        // upper slots [next_ix+1..83] with kDrawnDeckSentinel and initialize exact bijective
        // per-seat draw cursors matching [14..next_ix].
        if (deck[kDeckPerSeatFlagOff] != 0U && next_ix >= kDeadWallTiles - 1 &&
            next_ix <= kFirstDrawIndex) {
            for (int ix = next_ix + 1; ix <= kFirstDrawIndex; ++ix) {
                deck[ix] = kDrawnDeckSentinel;
            }
            const int d = kFirstDrawIndex - next_ix;
            const u32 f1_w = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kFlags1)];
            const int dealer = static_cast<int>((f1_w >> 10U) & 3U);
            for (int p = 0; p < kPlayers; ++p) {
                const int rel = (p - dealer) & 3;
                deck[kDeckSeatCntOff + p] = static_cast<u8>((d - rel + 3) >> 2);
            }
        }
    }

    // 3. Rebuild Hero's immediate Ron/Tsumo win-scoring cache AND (Bug 1B) on Hero claim/chankan
    //    turns (`tgt >= 0`) clear stale opponent claims/ColdMeta and rebuild injected opponents'
    //    exact Ron (+ Pon/OpenKan/Shimocha Chi) claims strictly from THIS world's hands & sampled
    //    ura-dora using one shared `yaku_evaluate` call site and `sh_hw` SMEM (ZERO extra SMEM,
    //    STACK: 0).
    __shared__ InjectHeroWinSmem sh_hw;
    const int tid = static_cast<int>(threadIdx.x);
    fast::ColdMeta& cm_h = batch.cold[k];
    cm_h.has_yaku[hero][0] = 0U;
    cm_h.has_yaku[hero][1] = 0U;
    cm_h.fan[hero][0] = 0;
    cm_h.fan[hero][1] = 0;
    cm_h.fu[hero][0] = 0;
    cm_h.fu[hero][1] = 0;

    u32 clo = 0U;
    u32 chi = 0U;
    u32 hero_claim = 0U;
    const u32 pending_win_mask = (flags1 >> 4U) & 0xFU;
    if (has_tgt) {
        clo = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kClaimLo)];
        chi = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kClaimHi)];
        hero_claim = fast::get_claim(clo, chi, hero);
#pragma unroll
        for (int rel = 1; rel <= 3; ++rel) {
            const int opp = (hero + rel) & 3;
            if (((pending_win_mask >> static_cast<u32>(opp)) & 1U) != 0U) {
                continue;
            }
            fast::set_claim(clo, chi, opp, 0U);
            batch.pmask[fast::aosoa_idx(k, 12, opp * 3 + 0)] = 0U;
            batch.pmask[fast::aosoa_idx(k, 12, opp * 3 + 1)] = 0U;
            batch.pmask[fast::aosoa_idx(k, 12, opp * 3 + 2)] = 0U;
            cm_h.has_yaku[opp][0] = 0U;
            cm_h.has_yaku[opp][1] = 0U;
            cm_h.fan[opp][0] = 0;
            cm_h.fan[opp][1] = 0;
            cm_h.fu[opp][0] = 0;
            cm_h.fu[opp][1] = 0;
        }
    }

    const u32 em2 = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kEnvMask2)];
    const bool hero_can_tsumo = ((em2 >> static_cast<u32>(kActionTsumo - 64)) & 1U) != 0U;
    const bool hero_can_ron = ((em2 >> static_cast<u32>(kActionRon - 64)) & 1U) != 0U;
    const u32 hero_open_claims = (em2 >> 10U) & 0x7FFU;
    const bool hero_open_pon_kan = (hero_open_claims & fast::kClaimPonKanBits) != 0U;
    const int last_draw = static_cast<int>((flags1 >> 15U) & 0x3FU) - 1;
    const bool post_ron = pending_win_mask != 0U;
    const int last_p = static_cast<int>((flags1 >> 12U) & 7U) - 1;
    const u32 rp_c = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kRoundPack)];
    const int next_ix_c = static_cast<int>(static_cast<i8>(rp_c & 0xFFU));
    const int last_ix_c = static_cast<int>(static_cast<i8>((rp_c >> 8U) & 0xFFU));
    const bool is_haitei_c = (((flags1 >> 30U) & 1U) != 0U) || (next_ix_c < last_ix_c);
    const int left_p = (last_p >= 0 && last_p < kPlayers) ? ((last_p + 1) & 3) : -1;
    const int dist_hero = (last_p >= 0 && last_p < kPlayers) ? ((hero - last_p + 4) & 3) : 0;
    const int tgroup = (ttype >= 0 && ttype < 27) ? (ttype / 9) : 3;
    const int tidx = (tgroup < 3) ? (ttype - tgroup * 9) : (ttype - 27);
    const bool can_opp_claim = has_tgt && last_p >= 0 && last_p < kPlayers;
    const int prev_wind = static_cast<int>(cm_h.round) / kPlayers;

    // Distinguish closed-kan (Ankan) vs added-kan (Kakan) during Chankan windows:
    // ONLY Kokushi Musou may Chankan an Ankan (`rules.hpp:703-710`).
    bool is_ankan_chankan = false;
    if (kan_decl && can_opp_claim) {
        const int l_mc = static_cast<int>(
            (batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandZ0 + last_p)] >> 24U) & 7U
        );
        for (int m = 0; m < l_mc && m < kMaxMelds; ++m) {
            const u16 mw = batch.melds[fast::aosoa_idx(k, 16, last_p * kMaxMelds + m)];
            if (!meld_is_empty(mw) && meld_target_type(mw) == ttype && meld_is_closed_kan(mw)) {
                is_ankan_chankan = true;
                break;
            }
        }
    }

#pragma unroll 1
    for (int pass = 0; pass < 5; ++pass) {
        const int seat = (pass < kPlayers) ? ((hero + pass) & 3) : (kan_decl ? last_p : left_p);
        bool do_eval = false;
        bool is_ron = true;
        int win_tile = tgt;
        int extra_kan_doras = 0;
        u32 opp_c = 0U;
        const bool seat_rii = (seat >= 0 && seat < kPlayers)
            ? (((flags0 >> static_cast<u32>(seat)) & 1U) != 0U)
            : false;

        if (pass == 0) {
            if (hero_can_tsumo || hero_can_ron) {
                is_ron = hero_can_ron;
                win_tile = is_ron ? tgt : last_draw;
                do_eval = (win_tile >= 0 && win_tile < kTileTypesWithRed);
            }
        } else if (pass == 4) {
            // Rebuild cm_h.{has_yaku,fan,fu}[seat][1] (kWinNextDraw) from THIS world's shuffled
            // deck and ura-dora using the single shared yaku_evaluate call site (STACK: 0):
            //   - ordinary discard (!kan_decl): left_p's next live-wall draw
            //   - Chankan window (kan_decl):    last_p's dead-wall Rinshan draw + post-pass dora
            if (has_tgt && !kan_decl && !post_ron && left_p >= 0 && next_ix_c >= last_ix_c) {
                const u8* const dk_l = batch.deck + static_cast<std::size_t>(k) * fast::kDeckStride;
                const int dealer_l = static_cast<int>((flags1 >> 10U) & 3U);
                const int draw_ix = (dk_l[kDeckPerSeatFlagOff] != 0U)
                    ? peek_seat_draw_ix(dk_l, dk_l + kDeckSeatCntOff, dealer_l, left_p, last_ix_c)
                    : next_ix_c;
                const int next_tile = (draw_ix >= 0 && draw_ix < kPhysicalTiles)
                    ? static_cast<int>(dk_l[draw_ix])
                    : -1;
                const int next_type = (next_tile >= 0 && next_tile < kTileTypesWithRed)
                    ? to_tile_type(next_tile)
                    : -1;
                if (next_type >= 0) {
                    const u32 cw_lo =
                        batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kCanWinLo0 + left_p)];
                    const u32 cw_hi = (hi_word >> static_cast<u32>(left_p * 2)) & 3U;
                    const bool left_cw = (next_type < 32)
                        ? (((cw_lo >> static_cast<u32>(next_type)) & 1U) != 0U)
                        : (((cw_hi >> static_cast<u32>(next_type - 32)) & 1U) != 0U);
                    if (left_cw) {
                        is_ron = false;
                        win_tile = next_tile;
                        do_eval = true;
                    }
                }
            } else if (
                has_tgt && kan_decl && !post_ron && last_p >= 0 && last_p < kPlayers &&
                total_kans < kMaxKansPerRound
            ) {
                const u8* const dk_l = batch.deck + static_cast<std::size_t>(k) * fast::kDeckStride;
                const int rin_tile = static_cast<int>(dk_l[kRinshanIndex + total_kans]);
                const int rin_type =
                    (rin_tile >= 0 && rin_tile < kTileTypesWithRed) ? to_tile_type(rin_tile) : -1;
                if (rin_type >= 0) {
                    const u32 cw_lo =
                        batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kCanWinLo0 + last_p)];
                    const u32 cw_hi = (hi_word >> static_cast<u32>(last_p * 2)) & 3U;
                    const bool rin_cw = (rin_type < 32)
                        ? (((cw_lo >> static_cast<u32>(rin_type)) & 1U) != 0U)
                        : (((cw_hi >> static_cast<u32>(rin_type - 32)) & 1U) != 0U);
                    if (rin_cw) {
                        is_ron = false;
                        win_tile = rin_tile;
                        do_eval = true;
                        if (args.enable_kan_dora) {
                            const int n_kd = static_cast<int>((rp_c >> 24U) & 7U);
                            extra_kan_doras =
                                ((n_kd < total_kans) ? 1 : 0) + (is_ankan_chankan ? 1 : 0);
                        }
                    }
                }
            }
        } else if (
            can_opp_claim && seat != last_p &&
            (((pending_win_mask >> static_cast<u32>(seat)) & 1U) == 0U)
        ) {
            const int dist_seat = (seat - last_p + 4) & 3;
            const u32 cw_lo =
                batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kCanWinLo0 + seat)];
            const u32 cw_hi = (hi_word >> static_cast<u32>(seat * 2)) & 3U;
            const bool opp_cw = (ttype < 32)
                ? (((cw_lo >> static_cast<u32>(ttype)) & 1U) != 0U)
                : (((cw_hi >> static_cast<u32>(ttype - 32)) & 1U) != 0U);
            const bool opp_fur = (((flags0 >> static_cast<u32>(16 + seat)) |
                                   (flags0 >> static_cast<u32>(20 + seat))) &
                                  1U) != 0U;
            const bool opp_kokushi_tgt =
                ((opp_kokushi_tgt_mask >> static_cast<u32>(pass - 1)) & 1U) != 0U;
            const bool ankan_blocks_ron =
                is_ankan_chankan && (!args.enable_kokushi_ankan_chankan || !opp_kokushi_tgt);
            // Respect claim priority (`mask.hpp:204-295`): an opponent can only still hold an
            // unanswered Ron when Hero is currently at Priority 3 (Ron) AND `seat` follows Hero
            // in counterclockwise order from `last_p`. Earlier seats or lower Hero claim tiers
            // (Pon/OpenKan/Chi) mean `seat`'s Ron opportunity already elapsed.
            const bool opp_ron_still_open =
                hero_can_ron && (dist_seat > dist_hero) && (!post_ron || args.allow_double_ron);
            if (opp_cw && !opp_fur && !ankan_blocks_ron) {
                if (opp_ron_still_open) {
                    do_eval = true;
                    is_ron = true;
                    win_tile = tgt;
                } else {
                    // Seat's Ron window already elapsed without Ronning -> pass-furiten!
                    flags0 |= 1U << static_cast<u32>(20 + seat);
                }
            }
            if (!post_ron && !kan_decl && !is_haitei_c && !seat_rii) {
                const u32 ohm =
                    batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandM0 + seat)];
                const u32 ohp =
                    batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandP0 + seat)];
                const u32 ohs =
                    batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandS0 + seat)];
                const u32 ohz =
                    batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandZ0 + seat)];
                // Pon/OpenKan (Priority 2/1) is only still open to an opponent while Hero is at
                // Priority 3 (Ron); once Hero is offered Pon/OpenKan or Chi, opponent Pon/Kan has
                // already elapsed (or is impossible by tile conservation).
                if (hero_can_ron && (hero_claim & fast::kClaimPonKanBits) == 0U) {
                    const u32 grp_w =
                        (tgroup == 0) ? ohm : ((tgroup == 1) ? ohp : ((tgroup == 2) ? ohs : ohz));
                    const u32 folded = (grp_w >> static_cast<u32>(tidx * 3)) & 7U;
                    if (folded >= 2U) {
                        if (tgroup < 3 && tidx == 4) {
                            const u32 hr = (ohz >> static_cast<u32>(21 + tgroup)) & 1U;
                            const u32 blk = folded - hr;
                            if (blk >= 2U) {
                                opp_c |= fast::kClaimPonBit;
                            }
                            if (blk >= 1U && hr != 0U) {
                                opp_c |= fast::kClaimPonRedBit;
                            }
                        } else {
                            opp_c |= fast::kClaimPonBit;
                        }
                        if (total_kans < kMaxKansPerRound && folded == 3U) {
                            opp_c |= fast::kClaimOpenKanBit;
                        }
                    }
                }
                // Shimocha Chi (Priority 0) is only still open when Hero is at Ron or Pon/OpenKan.
                if ((hero_can_ron || hero_open_pon_kan) && seat == left_p && tgroup < 3) {
                    opp_c |= compute_chi_claims_word(ohm, ohp, ohs, ohz, tgroup, tidx);
                }
            }
        }

        if (do_eval) {
            i8* const dora = sh_hw.dora[tid];
#pragma unroll
            for (int f = 0; f < kTileTypes; ++f) {
                dora[f] = 0;
            }
#pragma unroll
            for (int i = 0; i < kMaxDoraIndicators; ++i) {
                const int ind = static_cast<int>(cm_h.dora_indicators[i]);
                if (ind >= 0) {
                    dora[dora_of_indicator(to_tile_type(ind))] += 1;
                }
                if (seat_rii && args.enable_ura_dora) {
                    const int ura = static_cast<int>(cm_h.ura_dora_indicators[i]);
                    if (ura >= 0) {
                        dora[dora_of_indicator(to_tile_type(ura))] += 1;
                    }
                }
            }
            if (extra_kan_doras > 0) {
                const u8* const dk_d = batch.deck + static_cast<std::size_t>(k) * fast::kDeckStride;
                const int n_kd = static_cast<int>((rp_c >> 24U) & 7U);
                for (int step = 1; step <= extra_kan_doras; ++step) {
                    const int dk = n_kd + step;
                    if (dk < kMaxDoraIndicators) {
                        const int kdix = kFirstDoraIndicatorIndex - 2 * dk;
                        if (kdix >= 1 && kdix < kPhysicalTiles) {
                            const int kind = static_cast<int>(dk_d[kdix]);
                            if (kind >= 0 && kind < kTileTypesWithRed) {
                                dora[dora_of_indicator(to_tile_type(kind))] += 1;
                            }
                            if (seat_rii && args.enable_ura_dora) {
                                const int kura = static_cast<int>(dk_d[kdix - 1]);
                                if (kura >= 0 && kura < kTileTypesWithRed) {
                                    dora[dora_of_indicator(to_tile_type(kura))] += 1;
                                }
                            }
                        }
                    }
                }
            }
            const u32 hm = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandM0 + seat)];
            const u32 hp = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandP0 + seat)];
            const u32 hs = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandS0 + seat)];
            const u32 hz = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandZ0 + seat)];
            const int n_meld = static_cast<int>((hz >> 24U) & 7U);
            i8* const h37 = sh_hw.hand37[tid];
            expand_hand37_local(h37, hm, hp, hs, hz);
            if (pass == 0 && !is_ron && h37[win_tile] > 0) {
                // Hero's 14-tile Tsumo hand already includes last_draw; yaku_evaluate folds
                // `win_tile` in, matching pre-draw yaku_lookahead.
                h37[win_tile] = static_cast<i8>(h37[win_tile] - 1);
            }
            u16* const melds = sh_hw.melds[tid];
#pragma unroll
            for (int m = 0; m < kMaxMelds; ++m) {
                melds[m] = batch.melds[fast::aosoa_idx(k, 16, seat * kMaxMelds + m)];
            }
            const int seat_wind = static_cast<int>(cm_h.seat_wind[seat]);
            const YakuValue yv = yaku_evaluate(
                tables,
                h37,
                melds,
                n_meld,
                win_tile,
                seat_rii,
                is_ron,
                prev_wind,
                seat_wind,
                dora,
                args.use_red_fives,
                nullptr,
                args.enable_single_double_yakuman
            );
            const int ycol = (pass == 4) ? 1 : 0;
            cm_h.has_yaku[seat][ycol] = yv.has_yaku ? 1U : 0U;
            cm_h.fan[seat][ycol] = yv.fan;
            cm_h.fu[seat][ycol] = yv.fu;
            if (pass > 0 && pass < kPlayers) {
                if (yv.has_yaku || is_haitei_c || kan_decl) {
                    opp_c |= fast::kClaimRonBit;
                } else {
                    // Completed hand without yaku triggers temporary pass-furiten (rules.hpp:414).
                    flags0 |= 1U << static_cast<u32>(20 + seat);
                }
            }
        }

        if (pass > 0 && pass < kPlayers && opp_c != 0U) {
            fast::set_claim(clo, chi, seat, opp_c);
            batch.pmask[fast::aosoa_idx(k, 12, seat * 3 + 2)] = opp_c << 10U;
        }
    }

    if (has_tgt) {
        batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kClaimLo)] = clo;
        batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kClaimHi)] = chi;
        batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kFlags0)] = flags0;
    }
}

}  // namespace

void launch_inject_belief_worlds(
    const fast::DeviceBatch& batch,
    const Tables& tables,
    const BeliefWorldInjectViews& views,
    const RuleConfig& rules,
    cudaStream_t stream
) {
    if (views.num_worlds <= 0) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>((views.num_worlds + 63) / 64);
    inject_belief_worlds_kernel<<<blocks, 64U, 0U, stream>>>(
        batch,
        tables,
        {views,
         rules.use_red_fives,
         rules.enable_kan_dora,
         rules.enable_ura_dora,
         rules.enable_single_double_yakuman,
         rules.enable_kokushi_ankan_chankan,
         rules.allow_double_ron}
    );
}

}  // namespace mahcu::cuda_detail
