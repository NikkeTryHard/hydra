#pragma once

#include "mortal_obs_types.cuh"

namespace hydra3::ext::mortal_detail {
namespace {

__device__ __forceinline__ void mortal_obs_encode_realtime(
    const MortalEncodeBaseArgs& a,
    MortalObsSmem& sm,
    int slot,
    int tid
) noexcept {
    const MortalExtractedState& e = sm.ext;
    const bool can_disc = (e.flags & kMfCanDiscard) != 0U;
    if (can_disc && tid < 34) {
        const int c = mortal_swar_cnt(e.hm, e.hp, e.hs, e.hz, tid);
        if (c > 0) {
            u32 tm = e.hm, tp = e.hp, ts = e.hs, tz = e.hz;
            mortal_swar_add(tm, tp, ts, tz, tid, -1);
            const int sh_d =
                mortal_shanten_swar(a.tables, tm, tp, ts, tz, static_cast<int>(e.len_div3));
            sm.sh_after_disc[tid] = static_cast<u8>((sh_d < 0) ? 0 : sh_d);
            const bool has_cand =
                (((e.discard_cand_aka_mask >> static_cast<u32>(tid)) & 1ULL) != 0ULL) ||
                (tid == 4 && ((e.discard_cand_aka_mask >> 34U) & 1ULL) != 0ULL) ||
                (tid == 13 && ((e.discard_cand_aka_mask >> 35U) & 1ULL) != 0ULL) ||
                (tid == 22 && ((e.discard_cand_aka_mask >> 36U) & 1ULL) != 0ULL);
            if (has_cand) {
                if (sh_d == static_cast<int>(e.shanten)) {
                    sm.keep_sh_mask[tid] = 1U;
                } else if (sh_d < static_cast<int>(e.shanten)) {
                    sm.next_sh_mask[tid] = 1U;
                }
            }
        }
    }
    __syncthreads();

    // Thread 0 computes real_time_shanten & riichi_discard_aka_mask, then warp 0 computes
    // ch 877 unconditional_tenpai in 32-way parallel (replaces 476 serial shanten calls on tid 0!).
    if (tid == 0) {
        MortalExtractedState& em = sm.ext;
        int rt_sh = static_cast<int>(em.shanten);
        bool any_next = false;
        for (int f = 0; f < 34; ++f) {
            if (sm.next_sh_mask[f] != 0U)
                any_next = true;
        }
        if (can_disc) {
            if (em.shanten > 0) {
                if (any_next)
                    rt_sh = static_cast<int>(em.shanten) - 1;
            } else if (em.last_self_tsumo >= 0) {
                const int lf = to_tile_type(static_cast<int>(em.last_self_tsumo));
                if (((em.waits_mask >> static_cast<u32>(lf)) & 1ULL) != 0ULL) {
                    rt_sh = -1;
                }
            } else {
                rt_sh = mortal_shanten_swar(
                    a.tables,
                    em.hm,
                    em.hp,
                    em.hs,
                    em.hz,
                    static_cast<int>(em.len_div3)
                );
            }
        }
        em.real_time_shanten = static_cast<i8>(rt_sh);

        // Step-2 Riichi tenpai-making discard mask (0..36)
        u64 rii_d = 0ULL;
        if ((em.flags & kMfCanRiichi) != 0U) {
            for (int t = 0; t < 37; ++t) {
                if (((em.discard_cand_aka_mask >> static_cast<u32>(t)) & 1ULL) != 0ULL) {
                    const int f = to_tile_type(t);
                    if (sm.sh_after_disc[f] == 0U) {
                        rii_d |= (1ULL << static_cast<u32>(t));
                    }
                }
            }
        }
        em.riichi_discard_aka_mask = rii_d;

        if (can_disc && em.shanten <= 1 && em.tiles_left > 0U && rt_sh >= 0 &&
            ((em.flags2 & kMf2RiichiAcc) != 0U)) {
            if ((em.flags2 & kMf2AtFuriten) == 0U && em.last_self_tsumo >= 0) {
                sm.uncond_tp_mask[to_tile_type(static_cast<int>(em.last_self_tsumo))] = 1U;
            }
        }
        a.ext[slot] = sm.ext;
    }
    if (tid < 32) {
        __syncwarp();
        const MortalExtractedState& em = sm.ext;
        const int rt_sh = static_cast<int>(em.real_time_shanten);
        if (can_disc && em.shanten <= 1 && em.tiles_left > 0U && rt_sh >= 0 &&
            ((em.flags2 & kMf2RiichiAcc) == 0U)) {
            constexpr u32 kFullMask = 0xFFFFFFFFU;
            const bool live0 = (sm.tiles_seen[tid] < 4U);
            const bool live1 = (tid < 2) && (sm.tiles_seen[32 + tid] < 4U);
            const u64 live_mask = static_cast<u64>(__ballot_sync(kFullMask, live0)) |
                (static_cast<u64>(__ballot_sync(kFullMask, live1) & 3U) << 32U);
            const bool cd0 = (sm.sh_after_disc[tid] == 0U) &&
                (sm.keep_sh_mask[tid] != 0U || sm.next_sh_mask[tid] != 0U);
            const bool cd1 = (tid < 2) && (sm.sh_after_disc[32 + tid] == 0U) &&
                (sm.keep_sh_mask[32 + tid] != 0U || sm.next_sh_mask[32 + tid] != 0U);
            u64 cd_mask = static_cast<u64>(__ballot_sync(kFullMask, cd0)) |
                (static_cast<u64>(__ballot_sync(kFullMask, cd1) & 3U) << 32U);
            const int mc = static_cast<int>((em.hz >> 24U) & 7U);
            while (cd_mask != 0ULL) {
                const int d = __ffsll(static_cast<long long>(cd_mask)) - 1;
                cd_mask &= (cd_mask - 1ULL);
                u32 tm = em.hm, tp = em.hp, ts = em.hs, tz = em.hz;
                mortal_swar_add(tm, tp, ts, tz, d, -1);
                bool w0 = false;
                if (mortal_swar_cnt(tm, tp, ts, tz, tid) < 4) {
                    u32 wm = tm, wp = tp, ws = ts, wz = tz;
                    mortal_swar_add(wm, wp, ws, wz, tid, 1);
                    w0 =
                        (mortal_shanten_swar(
                             a.tables,
                             wm,
                             wp,
                             ws,
                             wz,
                             static_cast<int>(em.len_div3)
                         ) == -1);
                }
                bool w1 = false;
                if (tid < 2 && mortal_swar_cnt(tm, tp, ts, tz, 32 + tid) < 4) {
                    u32 wm = tm, wp = tp, ws = ts, wz = tz;
                    mortal_swar_add(wm, wp, ws, wz, 32 + tid, 1);
                    w1 =
                        (mortal_shanten_swar(
                             a.tables,
                             wm,
                             wp,
                             ws,
                             wz,
                             static_cast<int>(em.len_div3)
                         ) == -1);
                }
                const u64 win_mask = static_cast<u64>(__ballot_sync(kFullMask, w0)) |
                    (static_cast<u64>(__ballot_sync(kFullMask, w1) & 3U) << 32U);
                const bool fur =
                    ((win_mask & (em.discarded_mask | (1ULL << static_cast<u32>(d)))) != 0ULL);
                u64 live_waits = fur ? 0ULL : (win_mask & live_mask);
                if (live_waits != 0ULL && tid == 0) {
                    swar_to_h37(tm, tp, ts, tz, sm.h37_tmp);
                    while (live_waits != 0ULL) {
                        const int w = __ffsll(static_cast<long long>(live_waits)) - 1;
                        live_waits &= (live_waits - 1ULL);
                        const YakuValue yv = yaku_evaluate(
                            a.tables,
                            sm.h37_tmp,
                            em.melds,
                            mc,
                            w,
                            false,
                            true,
                            static_cast<int>(em.bakaze) - 27,
                            static_cast<int>(em.jikaze) - 27,
                            sm.zero_dora,
                            false,
                            nullptr,
                            false
                        );
                        if (yv.has_yaku) {
                            sm.uncond_tp_mask[d] = 1U;
                            break;
                        }
                    }
                }
                __syncwarp();
            }
        }
    }
}

__device__ __forceinline__ void mortal_obs_zero_obs(float* obs, int tid) noexcept {
    static_assert((kInCh * kLen) % 4 == 0, "Mortal obs size must be a multiple of 4 floats");
    {
        auto* const obs4 = reinterpret_cast<float4*>(obs);
        constexpr int kObsF4 = (kInCh * kLen) / 4;
        const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        for (int i = tid; i < kObsF4; i += 64) {
            obs4[i] = z4;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void mortal_obs_encode_emit(
    const MortalEncodeBaseArgs& a,
    MortalObsSmem& sm,
    float* obs,
    int slot,
    int g,
    int tid
) noexcept {
    const MortalExtractedState& e = sm.ext;
    const bool can_disc = (e.flags & kMfCanDiscard) != 0U;
    if (tid < 34) {
        const int c = mortal_swar_cnt(e.hm, e.hp, e.hs, e.hz, tid);
        for (int k = 0; k < c && k < 4; ++k) {
            obs_assign(obs, k, tid, 1.0F);
        }
        // Ch 835: tiles_seen / 4.0
        obs_assign(obs, 835, tid, static_cast<float>(sm.tiles_seen[tid]) * 0.25F);
        // Ch 860: self waits
        if (((e.waits_mask >> static_cast<u32>(tid)) & 1ULL) != 0ULL) {
            obs_assign(obs, 860, tid, 1.0F);
        }
        // Ch 885..886: ankan / kakan candidates
        if (((e.kan_cand_mask >> static_cast<u32>(tid)) & 1ULL) != 0ULL) {
            const bool is_kk = ((sm.pon_mask[e.self_seat] >> static_cast<u32>(tid)) & 1ULL) != 0ULL;
            obs_assign(obs, is_kk ? 886 : 885, tid, 1.0F);
        }
        // Ch 874..877: discard-turn features
        if (can_disc) {
            const bool has_d =
                (((e.discard_cand_aka_mask >> static_cast<u32>(tid)) & 1ULL) != 0ULL) ||
                (tid == 4 && ((e.discard_cand_aka_mask >> 34U) & 1ULL) != 0ULL) ||
                (tid == 13 && ((e.discard_cand_aka_mask >> 35U) & 1ULL) != 0ULL) ||
                (tid == 22 && ((e.discard_cand_aka_mask >> 36U) & 1ULL) != 0ULL);
            if (has_d)
                obs_assign(obs, 874, tid, 1.0F);
            if (sm.keep_sh_mask[tid] != 0U)
                obs_assign(obs, 875, tid, 1.0F);
            if (sm.next_sh_mask[tid] != 0U)
                obs_assign(obs, 876, tid, 1.0F);
            if (sm.uncond_tp_mask[tid] != 0U)
                obs_assign(obs, 877, tid, 1.0F);
        }
        // Ch 723..750: kawa_overview[0..3] (tile counts)
        for (int rel = 0; rel < 4; ++rel) {
            const int cnt = static_cast<int>(sm.kawa_ov_cnt[rel][tid]);
            for (int k = 0; k < cnt && k < 4; ++k) {
                obs_assign(obs, 723 + rel * 7 + k, tid, 1.0F);
            }
            if (((sm.ankan_mask[rel] >> static_cast<u32>(tid)) & 1ULL) != 0ULL) {
                obs_assign(obs, 831 + rel, tid, 1.0F);
            }
        }
    }

    // Constant-plane channels (filled cooperatively across 64 threads)
    for (int s = 0; s < 3; ++s) {
        if (((e.hz >> static_cast<u32>(21 + s)) & 1U) != 0U) {
            obs_fill(obs, 4 + s, 1.0F, tid, 64);
        }
    }
    for (int rel = 0; rel < 4; ++rel) {
        const float sc = static_cast<float>(e.scores_rel[rel]);
        obs_fill(obs, 7 + 2 * rel, fminf(fmaxf(sc, 0.0F), 100000.0F) * 1.0e-5F, tid, 64);
        obs_fill(obs, 8 + 2 * rel, fminf(fmaxf(sc, 0.0F), 30000.0F) / 30000.0F, tid, 64);
        obs_fill(
            obs,
            718 + rel,
            fminf(static_cast<float>(sm.doras_owned[rel]), 12.0F) / 12.0F,
            tid,
            64
        );
        for (int s = 0; s < 3; ++s) {
            if (((sm.kawa_ov_aka[rel] >> static_cast<u32>(s)) & 1U) != 0U) {
                obs_fill(obs, 723 + rel * 7 + 4 + s, 1.0F, tid, 64);
            }
        }
    }
    obs_fill(obs, 15 + static_cast<int>(e.rank), 1.0F, tid, 64);
    obs_fill(obs, 19 + static_cast<int>(e.kyoku), 1.0F, tid, 64);
    obs_fill(obs, 23, fminf(static_cast<float>(e.honba), 10.0F) * 0.1F, tid, 64);
    obs_fill(obs, 24, fminf(static_cast<float>(e.kyotaku), 10.0F) * 0.1F, tid, 64);
    const int grand_k =
        (((static_cast<int>(e.bakaze) - 27) > 1) ? 1 : (static_cast<int>(e.bakaze) - 27)) * 4 +
        static_cast<int>(e.kyoku);
    obs_fill(obs, 27, static_cast<float>(grand_k) / 7.0F, tid, 64);
    obs_fill(obs, 717, static_cast<float>(e.tiles_left) / 69.0F, tid, 64);
    {
        int d_seen = __popc(sm.akas_seen & 7U);
        for (int f = 0; f < 34; ++f) {
            d_seen += static_cast<int>(sm.tiles_seen[f]) * static_cast<int>(sm.dora_f_final[f]);
        }
        const int d_uns = static_cast<int>(e.n_dora_ind) * 4 + 3 - d_seen;
        obs_fill(obs, 722, fminf(fmaxf(static_cast<float>(d_uns), 0.0F), 23.0F) / 23.0F, tid, 64);
    }

    // Ch 28..34: dora indicators encode_tile_set
    if (tid == 0) {
        obs_assign(obs, 25, static_cast<int>(e.bakaze), 1.0F);
        obs_assign(obs, 26, static_cast<int>(e.jikaze), 1.0F);
        for (int f = 0; f < 34; ++f)
            sm.di_cnt[f] = 0U;
        for (int d = 0; d < static_cast<int>(e.n_dora_ind); ++d) {
            const int t = static_cast<int>(e.dora_ind[d]);
            if (t < 37) {
                const int f = to_tile_type(t);
                const int k = sm.di_cnt[f]++;
                if (k < 4)
                    obs_assign(obs, 28 + k, f, 1.0F);
            }
        }
    }
    for (int d = 0; d < static_cast<int>(e.n_dora_ind); ++d) {
        const int t = static_cast<int>(e.dora_ind[d]);
        if (t >= 34 && t < 37) {
            obs_fill(obs, 32 + (t - 34), 1.0F, tid, 64);
        }
    }

    // Ch 35..716: kawa[0..3] (first 6, last 18 reversed, exp decay)
    int max_kl = 0;
    for (int r = 0; r < 4; ++r) {
        if (static_cast<int>(sm.kawa_len[r]) > max_kl)
            max_kl = static_cast<int>(sm.kawa_len[r]);
    }
    // Self kawa (rel=0): first 6 (ch 35..58), last 18 rev (ch 59..130), decay (ch 131)
    auto emit_self_kawa_slot = [&](int ch_base, const KawaEntry& ke) {
        if ((ke.flags & 1U) == 0U)
            return;
        if (tid == 0) {
            for (int k = 0; k < static_cast<int>(ke.n_kan) && k < 4; ++k) {
                obs_assign(obs, ch_base + 0, static_cast<int>(ke.kan[k]), 1.0F);
            }
            obs_assign(obs, ch_base + 1, to_tile_type(static_cast<int>(ke.t37)), 1.0F);
        }
        if ((ke.flags & 2U) != 0U)
            obs_fill(obs, ch_base + 2, 1.0F, tid, 64);
        if ((ke.flags & 4U) != 0U)
            obs_fill(obs, ch_base + 3, 1.0F, tid, 64);
    };
    const int kl0 = static_cast<int>(sm.kawa_len[0]);
    for (int i = 0; i < 6 && i < kl0; ++i) {
        emit_self_kawa_slot(35 + i * 4, sm.kawa[0][i]);
    }
    for (int i = 0; i < 18 && i < kl0; ++i) {
        emit_self_kawa_slot(59 + i * 4, sm.kawa[0][kl0 - 1 - i]);
    }
    // Opponents kawa (rel=1..3): base = 132 + (rel-1)*195
    auto emit_opp_kawa_slot = [&](int ch_base, const KawaEntry& ke) {
        if ((ke.flags & 1U) == 0U)
            return;
        if (tid == 0) {
            if (ke.cp0 != 0xFFU)
                obs_assign(obs, ch_base + 0, static_cast<int>(ke.cp0), 1.0F);
            if (ke.cp1 != 0xFFU)
                obs_assign(obs, ch_base + 1, static_cast<int>(ke.cp1), 1.0F);
            for (int k = 0; k < static_cast<int>(ke.n_kan) && k < 4; ++k) {
                obs_assign(obs, ch_base + 2, static_cast<int>(ke.kan[k]), 1.0F);
            }
            obs_assign(obs, ch_base + 3, to_tile_type(static_cast<int>(ke.t37)), 1.0F);
        }
        if ((ke.flags & 2U) != 0U)
            obs_fill(obs, ch_base + 4, 1.0F, tid, 64);
        if ((ke.flags & 4U) != 0U)
            obs_fill(obs, ch_base + 5, 1.0F, tid, 64);
        if ((ke.flags & 8U) != 0U)
            obs_fill(obs, ch_base + 6, 1.0F, tid, 64);
        if ((ke.flags & 16U) != 0U)
            obs_fill(obs, ch_base + 7, 1.0F, tid, 64);
    };
    for (int rel = 1; rel <= 3; ++rel) {
        const int base_r = 132 + (rel - 1) * 195;
        const int kl = static_cast<int>(sm.kawa_len[rel]);
        for (int i = 0; i < 6 && i < kl; ++i) {
            emit_opp_kawa_slot(base_r + i * 8, sm.kawa[rel][i]);
        }
        for (int i = 0; i < 18 && i < kl; ++i) {
            emit_opp_kawa_slot(base_r + 48 + i * 8, sm.kawa[rel][kl - 1 - i]);
        }
    }
    // 4-way parallel exponential river-decay emission (one thread per player rel=0..3,
    // preserving exact chronological turn overwrite order for duplicate discarded faces).
    if (tid < 4) {
        const int rel = tid;
        const int kl = static_cast<int>(sm.kawa_len[rel]);
        if (rel == 0) {
            for (int turn = 0; turn < kl; ++turn) {
                const KawaEntry& ke = sm.kawa[0][turn];
                if ((ke.flags & 1U) != 0U) {
                    const float v = expf(-0.2F * static_cast<float>(max_kl - 1 - turn));
                    obs_assign(obs, 131, to_tile_type(static_cast<int>(ke.t37)), v);
                }
            }
        } else {
            const int base_r = 132 + (rel - 1) * 195;
            for (int turn = 0; turn < kl; ++turn) {
                const KawaEntry& ke = sm.kawa[rel][turn];
                if ((ke.flags & 1U) != 0U) {
                    const float v = expf(-0.2F * static_cast<float>(max_kl - 1 - turn));
                    const int f = to_tile_type(static_cast<int>(ke.t37));
                    obs_assign(obs, base_r + 192, f, v);
                    if ((ke.flags & 8U) != 0U)
                        obs_assign(obs, base_r + 193, f, v);
                    if ((ke.flags & 16U) != 0U)
                        obs_assign(obs, base_r + 194, f, v);
                }
            }
        }
    }

    // Ch 751..830: fuuro_overview[0..3] (open melds only, 4 slots x 5 ch)
    for (int rel = 0; rel < 4; ++rel) {
        for (int m = 0; m < static_cast<int>(sm.fuuro_cnt[rel]) && m < 4; ++m) {
            const FuuroSlot& fs = sm.fuuro[rel][m];
            const int cb = 751 + (rel * 4 + m) * 5;
            if (tid == 0) {
                for (int k = 0; k < static_cast<int>(fs.n_tiles); ++k) {
                    int dup = 0;
                    for (int prev = 0; prev < k; ++prev) {
                        if (fs.tiles[prev] == fs.tiles[k])
                            ++dup;
                    }
                    obs_assign(obs, cb + dup, static_cast<int>(fs.tiles[k]), 1.0F);
                }
            }
            if (fs.has_aka != 0U) {
                obs_fill(obs, cb + 4, 1.0F, tid, 64);
            }
        }
    }

    // Ch 836..859: last_tedashis[1..3], riichi_sutehais[1..3], riichi_decl/acc[1..3]
    const u32 f0 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags0)];
    for (int rel = 1; rel <= 3; ++rel) {
        const int abs_p = (static_cast<int>(e.self_seat) + rel) & 3;
        if (sm.last_ted[rel][0] < 37U) {
            const int t = static_cast<int>(sm.last_ted[rel][0]);
            if (tid == 0)
                obs_assign(obs, 836 + (rel - 1) * 3 + 0, to_tile_type(t), 1.0F);
            if (t >= 34)
                obs_fill(obs, 836 + (rel - 1) * 3 + 1, 1.0F, tid, 64);
            if (sm.last_ted[rel][1] != 0U)
                obs_fill(obs, 836 + (rel - 1) * 3 + 2, 1.0F, tid, 64);
        }
        if (sm.rii_sute[rel][0] < 37U) {
            const int t = static_cast<int>(sm.rii_sute[rel][0]);
            if (tid == 0)
                obs_assign(obs, 845 + (rel - 1) * 3 + 0, to_tile_type(t), 1.0F);
            if (t >= 34)
                obs_fill(obs, 845 + (rel - 1) * 3 + 1, 1.0F, tid, 64);
            if (sm.rii_sute[rel][1] != 0U)
                obs_fill(obs, 845 + (rel - 1) * 3 + 2, 1.0F, tid, 64);
        }
        const bool o_acc = ((f0 >> static_cast<u32>(abs_p)) & 1U) != 0U;
        const bool o_dec = o_acc || (((f0 >> static_cast<u32>(4 + abs_p)) & 1U) != 0U) ||
            (sm.riichi_decl_flag[rel] != 0U);
        if (o_dec)
            obs_fill(obs, 854 + (rel - 1), 1.0F, tid, 64);
        if (o_acc)
            obs_fill(obs, 857 + (rel - 1), 1.0F, tid, 64);
    }

    // Ch 861..888: self furiten, shanten, riichi, at_kan_select, offered tile, action cans
    if ((e.flags2 & kMf2AtFuriten) != 0U)
        obs_fill(obs, 861, 1.0F, tid, 64);
    obs_fill(obs, 862 + ((e.shanten > 6) ? 6 : static_cast<int>(e.shanten)), 1.0F, tid, 64);
    if ((e.flags2 & kMf2RiichiAcc) != 0U)
        obs_fill(obs, 869, 1.0F, tid, 64);
    if (a.at_kan_select)
        obs_fill(obs, 870, 1.0F, tid, 64);
    if ((e.flags3 & kMf3CanPass) != 0U && e.last_kawa_tile >= 0) {
        const int lt = static_cast<int>(e.last_kawa_tile);
        const int lf = to_tile_type(lt);
        if (tid == 0)
            obs_assign(obs, 871, lf, 1.0F);
        if (lt >= 34)
            obs_fill(obs, 872, 1.0F, tid, 64);
        if (sm.dora_f_final[lf] > 0U)
            obs_fill(obs, 873, 1.0F, tid, 64);
    }
    if (can_disc && ((e.flags2 & kMf2RiichiDecl) != 0U))
        obs_fill(obs, 878, 1.0F, tid, 64);
    if ((e.flags & kMfCanRiichi) != 0U)
        obs_fill(obs, 879, 1.0F, tid, 64);
    if (pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiL) ||
        pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiLRed))
        obs_fill(obs, 880, 1.0F, tid, 64);
    if (pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiM) ||
        pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiMRed))
        obs_fill(obs, 881, 1.0F, tid, 64);
    if (pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiR) ||
        pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiRRed))
        obs_fill(obs, 882, 1.0F, tid, 64);
    if (pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionPon) ||
        pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionPonRed))
        obs_fill(obs, 883, 1.0F, tid, 64);
    if ((e.flags & kMfCanDaiminkan) != 0U)
        obs_fill(obs, 884, 1.0F, tid, 64);
    if ((e.flags & (kMfCanTsumo | kMfCanRon)) != 0U)
        obs_fill(obs, 887, 1.0F, tid, 64);
    if ((e.flags & kMfCanRyukyoku) != 0U)
        obs_fill(obs, 888, 1.0F, tid, 64);
}

}  // namespace
}  // namespace hydra3::ext::mortal_detail
