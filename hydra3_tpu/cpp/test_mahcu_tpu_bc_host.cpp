// Pure-CPU verification test for Hydra3 TPU Human-BC Prefetcher (`BcTpuPrefetcher`):
//   1. Bit-exact wire parity (v7.2 wire_version=6 & v7.3 wire_version=7) vs reference
//      `mahcu::encode_actor_tokens_v72`, `mahcu::encode_priv_tokens_v72`,
//      `encode_public_events_v72/v73`, and `encode_action_descriptors_v71`.
//   2. Zero chosen-action mismatches, exact actor-relative rank rotation, kyoku_dpts_f32 raw
//      points, forced_u8 & actor_weight_f32 masking, B1 [4, 37] conservation, B2 [3, 34] 0/1
//      unpacking, and NaN-free tail padding.
//   3. Multi-epoch train split + validation split + `critic_subsample_kyoku` count invariants.
//   4. Async 3-slot ring buffer throughput & immediate `close()` cancellation safety.
//   5. Upstream `drop_forced=true` + dense compacted PrivQ ring buffer (`privq_batch_size=16`)
//      invariants, bit-exact wire parity (v7.2 & v7.3), validation overrides, and early cancel.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef HYDRA3_HAS_BC_RUST

#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/token_wire_v72.hpp"
#include "mahcu_tpu_bc.hpp"
#include "tests/mahcu_tpu_bc_host/host_tests.hpp"

using namespace hydra3::tpu_host;
using namespace hydra3_tpu_tests::mahcu_tpu_bc_host;

int main(int argc, char** argv) try {
    const std::string tables_dir = (argc > 1) ? argv[1] : "mahcu/assets";
    mahcu::TableSet table_set{};
    std::string tbl_err;
    if (!mahcu::load_tables(tables_dir, table_set, tbl_err)) {
        std::fprintf(stderr, "FAIL: load_tables(%s): %s\n", tables_dir.c_str(), tbl_err.c_str());
        return 1;
    }

    const std::string mjai(kRealisticMjaiGame);
    ReplayGuard rep_guard{};
    if (h3_bc_replay_v72_bytes(
            reinterpret_cast<const std::uint8_t*>(mjai.data()),
            mjai.size(),
            &rep_guard.res
        ) != 0) {
        std::fprintf(stderr, "FAIL: h3_bc_replay_v72_bytes: %s\n", h3_bc_last_error());
        return 1;
    }
    if (rep_guard.res.decisions_len == 0U) {
        std::fprintf(stderr, "FAIL: direct replay yielded 0 decisions\n");
        return 1;
    }
    const auto decs_per_game = rep_guard.res.decisions_len;

    // 1. Exact wire parity for wire_version=6 (v7.2) and wire_version=7 (v7.3)
    {
        TempDirGuard tmp("parity");
        const auto single_dir = tmp.dir / "single";
        write_file_text(single_dir / tenhou_filename(1), mjai);
        verify_wire_parity_for_version(
            tables_dir,
            single_dir,
            rep_guard.res,
            table_set.view,
            mahcu::kWireVersionV72,
            mahcu::kMaxEventsV72
        );
        verify_wire_parity_for_version(
            tables_dir,
            single_dir,
            rep_guard.res,
            table_set.view,
            mahcu::kWireVersionV73,
            mahcu::kMaxEventsV73
        );
        std::printf(
            "[TEST 1] Bit-exact wire parity (v7.2 & v7.3, %zu decs/game, 0 mismatches): PASS\n",
            decs_per_game
        );
    }

    // 2. Multi-epoch train + explicit val split + critic_subsample_kyoku + async 3-slot throughput
    {
        TempDirGuard tmp("fleet");
        const auto train_dir = tmp.dir / "train";
        const auto val_dir = tmp.dir / "val";
        constexpr int kTrainGames = 64;
        constexpr int kValGames = 12;
        for (int g = 0; g < kTrainGames; ++g) {
            write_file_text(train_dir / tenhou_filename(1000 + g), mjai);
        }
        for (int g = 0; g < kValGames; ++g) {
            write_file_text(val_dir / tenhou_filename(2000 + g), mjai);
        }

        // Train 2 epochs with reservoir shuffle & kyoku critic subsampling
        BcTpuPrefetcherConfig tcfg{};
        tcfg.tables_dir = tables_dir;
        tcfg.train_dirs = {train_dir.string()};
        tcfg.val_dirs = {val_dir.string()};
        tcfg.batch_size = 256;
        tcfg.wire_version = mahcu::kWireVersionV73;
        tcfg.max_events = mahcu::kMaxEventsV73;
        tcfg.max_cands = 32;
        tcfg.reservoir_decisions = 2048U;
        tcfg.chunk_decisions = 512U;
        tcfg.rust_workers = 4;
        tcfg.encode_workers = 8;
        tcfg.seed = 742026ULL;
        tcfg.tenhou_00a9_only = true;
        tcfg.privq_factorization_a = true;
        tcfg.critic_subsample_kyoku = true;
        tcfg.is_val = false;
        tcfg.epochs = 2;

        const auto t0 = std::chrono::steady_clock::now();
        BcTpuPrefetcher train_pf(tcfg);
        const auto tsum = train_pf.manifest_summary();
        if (tsum.train_games != static_cast<std::size_t>(kTrainGames) ||
            tsum.val_games != static_cast<std::size_t>(kValGames)) {
            throw std::runtime_error("Train/val split count mismatch in manifest_summary");
        }

        std::size_t train_seen = 0U;
        std::uint64_t train_mm = 0ULL;
        double critic_kept = 0.0;
        int batches = 0;
        while (true) {
            const int sid = train_pf.pop_batch_slot();
            if (sid < 0) {
                break;
            }
            const auto& sl = train_pf.slot_buffers(sid);
            train_seen += static_cast<std::size_t>(sl.valid_count);
            train_mm += sl.mismatches;
            for (int i = 0; i < sl.valid_count; ++i) {
                critic_kept += static_cast<double>(sl.critic_mask_f32.ptr[i]);
            }
            check_padded_tail(sl, sl.valid_count, tcfg.batch_size, tcfg.max_events, 32, true);
            train_pf.release_slot(sid);
            ++batches;
        }
        train_pf.close();
        const auto t1 = std::chrono::steady_clock::now();
        const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
        const std::size_t exp_train = static_cast<std::size_t>(kTrainGames) * decs_per_game * 2U;
        if (train_seen != exp_train || train_mm != 0ULL) {
            throw std::runtime_error(
                "Train count/mismatch failure: seen=" + std::to_string(train_seen) +
                " exp=" + std::to_string(exp_train) + " mm=" + std::to_string(train_mm)
            );
        }
        const double exp_critic = static_cast<double>(kTrainGames * 2);
        if (std::fabs(critic_kept - exp_critic) > 1.0e-3) {
            throw std::runtime_error(
                "critic_subsample_kyoku kept mismatch: got=" + std::to_string(critic_kept) +
                " exp=" + std::to_string(exp_critic)
            );
        }
        std::printf(
            "[TEST 2] 2-epoch async 3-slot train (%zu decs, %d batches, %.0f dec/s, 0 mm, "
            "critic_kept=%.0f/%.0f): PASS\n",
            train_seen,
            batches,
            static_cast<double>(train_seen) / std::max(elapsed_s, 1.0e-6),
            critic_kept,
            exp_critic
        );

        // Validation split check (is_val=true -> 1 pass, critic_mask=1, actor_weight=1 on non-forced)
        BcTpuPrefetcherConfig vcfg = tcfg;
        vcfg.is_val = true;
        vcfg.epochs = 1;
        BcTpuPrefetcher val_pf(vcfg);
        std::size_t val_seen = 0U;
        std::uint64_t val_mm = 0ULL;
        while (true) {
            const int sid = val_pf.pop_batch_slot();
            if (sid < 0) {
                break;
            }
            const auto& sl = val_pf.slot_buffers(sid);
            val_seen += static_cast<std::size_t>(sl.valid_count);
            val_mm += sl.mismatches;
            for (int i = 0; i < sl.valid_count; ++i) {
                if (sl.critic_mask_f32.ptr[i] != 1.0F) {
                    throw std::runtime_error("Val decision must have critic_mask_f32 == 1.0");
                }
                const float exp_aw = (sl.forced_u8.ptr[i] != 0U) ? 0.0F : 1.0F;
                if (sl.actor_weight_f32.ptr[i] != exp_aw) {
                    throw std::runtime_error("Val actor_weight_f32 mismatch");
                }
            }
            val_pf.release_slot(sid);
        }
        val_pf.close();
        const std::size_t exp_val = static_cast<std::size_t>(kValGames) * decs_per_game;
        if (val_seen != exp_val || val_mm != 0ULL) {
            throw std::runtime_error("Val split count or mismatch failure");
        }
        std::printf("[TEST 3] Validation split (%zu decs, 0 mm): PASS\n", val_seen);

        // Early cancel & idempotent close safety while producer has slots queued/in-flight
        BcTpuPrefetcherConfig ccfg = tcfg;
        ccfg.epochs = 4;
        ccfg.batch_size = 64;
        BcTpuPrefetcher cancel_pf(ccfg);
        const int first_slot = cancel_pf.pop_batch_slot();
        if (first_slot < 0) {
            throw std::runtime_error("Expected first batch before early close()");
        }
        cancel_pf.close();
        cancel_pf.close();
        if (cancel_pf.pop_batch_slot() != -1) {
            throw std::runtime_error("pop_batch_slot() after close() must return -1");
        }
        std::printf("[TEST 4] Early cancel & idempotent close(): PASS\n");
    }

    // 5. drop_forced=true + dense compacted PrivQ ring buffer (wire_version=6 & 7) + early cancel
    {
        const std::string forced_mjai(kTwoKyokuMjaiWithForced);
        ReplayGuard forced_rep{};
        if (h3_bc_replay_v72_bytes(
                reinterpret_cast<const std::uint8_t*>(forced_mjai.data()),
                forced_mjai.size(),
                &forced_rep.res
            ) != 0) {
            throw std::runtime_error(
                std::string("h3_bc_replay_v72_bytes(forced) failed: ") + h3_bc_last_error()
            );
        }
        std::size_t forced_per_game = 0U;
        for (std::size_t i = 0U; i < forced_rep.res.decisions_len; ++i) {
            if (forced_rep.res.decisions[i].forced != 0U) {
                ++forced_per_game;
            }
        }
        if (forced_per_game == 0U || forced_rep.res.decisions_len <= forced_per_game) {
            throw std::runtime_error(
                "Synthetic forced test game must have forced & non-forced rows"
            );
        }
        const auto ref_rows = build_nonforced_ref_rows(forced_rep.res, table_set.view);

        TempDirGuard tmp("compact_privq");
        const auto train_dir = tmp.dir / "train";
        const auto val_dir = tmp.dir / "val";
        // 45 games * 2 kyokus * 2 epochs = 180 critic_keep rows = 11 * 16 + 4 (exercises tail pad).
        constexpr int kCompactGames = 45;
        constexpr int kCompactValGames = 6;
        for (int g = 0; g < kCompactGames; ++g) {
            write_file_text(train_dir / tenhou_filename(3000 + g), forced_mjai);
        }
        for (int g = 0; g < kCompactValGames; ++g) {
            write_file_text(val_dir / tenhou_filename(4000 + g), forced_mjai);
        }

        // Constructor validation checks
        {
            BcTpuPrefetcherConfig bad_neg{};
            bad_neg.tables_dir = tables_dir;
            bad_neg.train_dirs = {train_dir.string()};
            bad_neg.privq_batch_size = -1;
            bool threw_neg = false;
            try {
                (void)BcTpuPrefetcher(bad_neg);
            } catch (const std::invalid_argument&) {
                threw_neg = true;
            }
            if (!threw_neg) {
                throw std::runtime_error("Expected invalid_argument for privq_batch_size < 0");
            }

            BcTpuPrefetcherConfig bad_sub{};
            bad_sub.tables_dir = tables_dir;
            bad_sub.train_dirs = {train_dir.string()};
            bad_sub.critic_subsample_kyoku = false;
            bad_sub.privq_batch_size = 16;
            bool threw_sub = false;
            try {
                (void)BcTpuPrefetcher(bad_sub);
            } catch (const std::invalid_argument&) {
                threw_sub = true;
            }
            if (!threw_sub) {
                throw std::runtime_error(
                    "Expected invalid_argument for privq_batch_size > 0 without subsample"
                );
            }

            // is_val=true must override drop_forced=false and privq_batch_size=0 (inline scoring)
            BcTpuPrefetcherConfig val_ov{};
            val_ov.tables_dir = tables_dir;
            val_ov.train_dirs = {train_dir.string()};
            val_ov.val_dirs = {val_dir.string()};
            val_ov.batch_size = 128;
            val_ov.wire_version = mahcu::kWireVersionV73;
            val_ov.max_events = mahcu::kMaxEventsV73;
            val_ov.critic_subsample_kyoku = false;
            val_ov.is_val = true;
            val_ov.drop_forced = true;
            val_ov.privq_batch_size = 16;
            BcTpuPrefetcher val_pf(val_ov);
            if (val_pf.drop_forced() || val_pf.privq_batch_size() != 0) {
                throw std::runtime_error("is_val=true must force drop_forced=false & privq=0");
            }
            const int vsid = val_pf.pop_batch_slot();
            if (vsid < 0) {
                throw std::runtime_error("Expected val batch under is_val override check");
            }
            const auto& vsl = val_pf.slot_buffers(vsid);
            if (vsl.priv_extra_u16.ptr == nullptr || vsl.dropped_forced != 0ULL) {
                throw std::runtime_error("is_val=true must keep inline priv_extra_u16 & 0 drops");
            }
            val_pf.release_slot(vsid);
            val_pf.close();
        }

        const std::size_t exp_raw =
            static_cast<std::size_t>(kCompactGames) * forced_rep.res.decisions_len * 2U;
        const std::size_t exp_forced =
            static_cast<std::size_t>(kCompactGames) * forced_per_game * 2U;

        verify_compact_privq_for_version(
            tables_dir,
            train_dir,
            val_dir,
            ref_rows,
            exp_raw,
            exp_forced,
            mahcu::kWireVersionV72,
            mahcu::kMaxEventsV72
        );
        verify_compact_privq_for_version(
            tables_dir,
            train_dir,
            val_dir,
            ref_rows,
            exp_raw,
            exp_forced,
            mahcu::kWireVersionV73,
            mahcu::kMaxEventsV73
        );

        // Early close() cancellation safety while compacted PrivQ ring is active
        BcTpuPrefetcherConfig cancel_cfg{};
        cancel_cfg.tables_dir = tables_dir;
        cancel_cfg.train_dirs = {train_dir.string()};
        cancel_cfg.val_dirs = {val_dir.string()};
        cancel_cfg.batch_size = 64;
        cancel_cfg.wire_version = mahcu::kWireVersionV73;
        cancel_cfg.max_events = mahcu::kMaxEventsV73;
        cancel_cfg.reservoir_decisions = 1024U;
        cancel_cfg.chunk_decisions = 256U;
        cancel_cfg.rust_workers = 4;
        cancel_cfg.encode_workers = 4;
        cancel_cfg.critic_subsample_kyoku = true;
        cancel_cfg.drop_forced = true;
        cancel_cfg.privq_batch_size = 16;
        cancel_cfg.epochs = 4;
        BcTpuPrefetcher cancel_pf(cancel_cfg);
        const int sid0 = cancel_pf.pop_batch_slot();
        if (sid0 < 0) {
            throw std::runtime_error("Expected initial Actor batch before compacted early close()");
        }
        cancel_pf.close();
        cancel_pf.close();
        if (cancel_pf.pop_batch_slot() != -1 || cancel_pf.pop_privq_batch_slot(false) != -1 ||
            cancel_pf.pop_privq_batch_slot(true) != -1) {
            throw std::runtime_error("Pop methods after close() must return -1");
        }

        std::printf(
            "[TEST 5] drop_forced=true + dense PrivQ ring (B_pq=16, v7.2 & v7.3, %zu forced "
            "dropped, 180 critic rows bit-exact, early close): PASS\n",
            exp_forced
        );
    }

    // 6. Offered-win yaku population (1-han 30-fu Oorasu 4th-place Ron & Tsumo -> NO Fake Yakuman)
    //    + belt-and-suspenders fan=0/fu=0 guard + red-5 Kakan meld_target_is_red parity.
    {
        const mahcu::RuleConfig rules = mahcu::RuleConfig::tenhou_houou();
        mahcu::V72EncodeMeta meta{};
        meta.privq_factorization_a = true;
        auto bf = [](mahcu::u16 bits) noexcept -> float {
            return mahcu::v72_detail::bf16_bits_to_float(bits);
        };

        // Oorasu (South 4, round=7), dealer=3, hero=0 non-dealer in deep 4th place (10,000 pts).
        // Open Tanyao hand: open Chi 2m-3m-4m + 5m6m7m 2p3p4p 3s3s 6s7s, waiting on 8s (face 25).
        // Zero dora (indicator East=27 -> dora South=28), zero red fives -> exact 1-han 30-fu!
        H3BcV72RawDecision raw_ron{};
        raw_ron.pub.valid = 1U;
        raw_ron.pub.seat = 0U;
        raw_ron.pub.round_index = 7U;
        raw_ron.pub.dealer = 3U;
        raw_ron.pub.honba = 0U;
        raw_ron.pub.kyotaku = 0U;
        raw_ron.pub.live_wall = 20U;
        raw_ron.pub.dora_len = 1U;
        raw_ron.pub.dora[0] = 27;
        for (int i = 1; i < 5; ++i) {
            raw_ron.pub.dora[i] = -1;
        }
        raw_ron.pub.scores[0] = 10000;
        raw_ron.pub.scores[1] = 28000;
        raw_ron.pub.scores[2] = 30000;
        raw_ron.pub.scores[3] = 32000;
        for (int p = 0; p < 4; ++p) {
            raw_ron.pub.init_wind[p] = static_cast<std::uint8_t>(p);
            raw_ron.pub.seat_wind[p] = static_cast<std::uint8_t>((p + 1) & 3);
        }
        raw_ron.pub.meld_len[0] = 1U;
        raw_ron.pub.meld_kind[0][0] = 4U;  // Chi 2m-3m-4m
        raw_ron.pub.meld_faces[0][0][0] = 1U;
        raw_ron.pub.meld_faces[0][0][1] = 2U;
        raw_ron.pub.meld_faces[0][0][2] = 3U;
        raw_ron.pub.meld_called_slot[0][0] = 0;
        raw_ron.pub.meld_source_abs[0][0] = 3U;
        const int base_tiles[10] = {4, 5, 6, 10, 11, 12, 20, 20, 23, 24};
        for (int t : base_tiles) {
            raw_ron.pub.hero_hand_with_red[t] += 1U;
            raw_ron.all_hands_with_red[0][t] += 1U;
        }
        raw_ron.pub.last_draw = -1;
        raw_ron.pub.last_player = 2;
        raw_ron.pub.target_tile = 25;  // 8s discarded by seat 2
        raw_ron.pub.legal_mask[mahcu::kActionRon] = 1U;
        raw_ron.pub.legal_mask[mahcu::kActionPass] = 1U;

        mahcu::State st_ron{};
        hydra3::v72::v72_bc_raw_to_mahcu_state(raw_ron, st_ron, &table_set.view, rules);
        if (st_ron.players.has_yaku[0][mahcu::kWinCurrentTile] != 1 ||
            st_ron.players.fan[0][mahcu::kWinCurrentTile] != 1 ||
            st_ron.players.fu[0][mahcu::kWinCurrentTile] != 30) {
            throw std::runtime_error(
                "Offered Ron yaku mismatch: has_yaku=" +
                std::to_string(st_ron.players.has_yaku[0][mahcu::kWinCurrentTile]) +
                " fan=" + std::to_string(st_ron.players.fan[0][mahcu::kWinCurrentTile]) +
                " fu=" + std::to_string(st_ron.players.fu[0][mahcu::kWinCurrentTile])
            );
        }
        std::vector<mahcu::u16> tok_ron(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
        mahcu::encode_actor_tokens_v72(table_set.view, st_ron, rules, meta, false, tok_ron.data());
        const float ron_han = bf(tok_ron[34U * mahcu::kTokenWidthV72 + 112U]);
        const float ron_pts = bf(tok_ron[34U * mahcu::kTokenWidthV72 + 113U]);
        const float ron_ends = bf(tok_ron[38U * mahcu::kTokenWidthV72 + 112U]);
        const float ron_esc = bf(tok_ron[38U * mahcu::kTokenWidthV72 + 113U]);
        const float ron_still4 = bf(tok_ron[38U * mahcu::kTokenWidthV72 + 116U]);
        if (std::fabs(ron_han - 0.125F) > 1.0e-3F || std::fabs(ron_pts - 0.0625F) > 1.0e-3F ||
            ron_pts >= 0.2F || ron_ends != 1.0F || ron_esc != 0.0F || ron_still4 != 1.0F) {
            throw std::runtime_error(
                "Offered Ron wire mismatch: han=" + std::to_string(ron_han) +
                " pts=" + std::to_string(ron_pts) + " ends=" + std::to_string(ron_ends) +
                " esc=" + std::to_string(ron_esc) + " still4=" + std::to_string(ron_still4)
            );
        }

        // Offered Tsumo on 8s (300/500 = 1,100 pts -> pts_norm=0.06875, is_cert_bottom=1.0).
        H3BcV72RawDecision raw_tsumo = raw_ron;
        std::memset(raw_tsumo.pub.legal_mask, 0, sizeof(raw_tsumo.pub.legal_mask));
        raw_tsumo.pub.hero_hand_with_red[25] += 1U;
        raw_tsumo.all_hands_with_red[0][25] += 1U;
        raw_tsumo.pub.last_draw = 25;
        raw_tsumo.pub.last_player = 3;
        raw_tsumo.pub.target_tile = -1;
        raw_tsumo.pub.legal_mask[mahcu::kActionTsumo] = 1U;
        raw_tsumo.pub.legal_mask[mahcu::kActionTsumogiri] = 1U;

        mahcu::State st_tsumo{};
        hydra3::v72::v72_bc_raw_to_mahcu_state(raw_tsumo, st_tsumo, &table_set.view, rules);
        if (st_tsumo.players.has_yaku[0][mahcu::kWinCurrentTile] != 1 ||
            st_tsumo.players.fan[0][mahcu::kWinCurrentTile] != 1 ||
            st_tsumo.players.fu[0][mahcu::kWinCurrentTile] != 30) {
            throw std::runtime_error(
                "Offered Tsumo yaku mismatch: has_yaku=" +
                std::to_string(st_tsumo.players.has_yaku[0][mahcu::kWinCurrentTile]) +
                " fan=" + std::to_string(st_tsumo.players.fan[0][mahcu::kWinCurrentTile]) +
                " fu=" + std::to_string(st_tsumo.players.fu[0][mahcu::kWinCurrentTile])
            );
        }
        std::vector<mahcu::u16> tok_tsumo(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
        mahcu::encode_actor_tokens_v72(
            table_set.view,
            st_tsumo,
            rules,
            meta,
            false,
            tok_tsumo.data()
        );
        const float ts_han = bf(tok_tsumo[34U * mahcu::kTokenWidthV72 + 112U]);
        const float ts_pts = bf(tok_tsumo[34U * mahcu::kTokenWidthV72 + 113U]);
        const float ts_cb = bf(tok_tsumo[38U * mahcu::kTokenWidthV72 + 114U]);
        const float ts_still4 = bf(tok_tsumo[38U * mahcu::kTokenWidthV72 + 116U]);
        if (std::fabs(ts_han - 0.125F) > 1.0e-3F || std::fabs(ts_pts - 0.06875F) > 2.0e-3F ||
            ts_pts >= 0.2F || ts_cb != 1.0F || ts_still4 != 1.0F) {
            throw std::runtime_error(
                "Offered Tsumo wire mismatch: han=" + std::to_string(ts_han) +
                " pts=" + std::to_string(ts_pts) + " cert_bottom=" + std::to_string(ts_cb) +
                " still4=" + std::to_string(ts_still4)
            );
        }

        // Belt-and-suspenders guard: unpopulated (tables=nullptr -> fan=0, fu=0) must output 0,
        // never Fake Yakuman (2.0+).
        mahcu::State st_unpop{};
        hydra3::v72::v72_bc_raw_to_mahcu_state(raw_ron, st_unpop);
        std::vector<mahcu::u16> tok_unpop(static_cast<std::size_t>(mahcu::kTokenFloatsV72), 0U);
        mahcu::encode_actor_tokens_v72(
            table_set.view,
            st_unpop,
            rules,
            meta,
            false,
            tok_unpop.data()
        );
        if (bf(tok_unpop[34U * mahcu::kTokenWidthV72 + 113U]) != 0.0F) {
            throw std::runtime_error("Unpopulated fan=0/fu=0 leaked non-zero offered-win pts_norm");
        }

        // Red-5 Kakan meld_target_is_red parity vs live mahcu::added_kan.
        H3BcV72RawDecision raw_kakan = raw_ron;
        raw_kakan.pub.meld_kind[0][0] = 8U;  // Kakan of 5m containing red 5m
        raw_kakan.pub.meld_faces[0][0][0] = 4U;
        raw_kakan.pub.meld_faces[0][0][1] = 4U;
        raw_kakan.pub.meld_faces[0][0][2] = 4U;
        raw_kakan.pub.meld_faces[0][0][3] = 4U;
        raw_kakan.pub.meld_red[0][0][0] = 1U;
        raw_kakan.pub.meld_source_abs[0][0] = 2U;
        mahcu::State st_kakan{};
        hydra3::v72::v72_bc_raw_to_mahcu_state(raw_kakan, st_kakan, &table_set.view, rules);
        const mahcu::u16 kmw = st_kakan.players.melds[0][0];
        if (mahcu::meld_target_is_red(kmw) || !mahcu::meld_contains_red(kmw) ||
            mahcu::meld_target_tile(kmw) != 4) {
            throw std::runtime_error("Red-5 Kakan meld_target_is_red parity mismatch");
        }

        std::printf(
            "[TEST 6] Oorasu 1-30 Ron (pts_norm=%.4f, still4=%.0f) & Tsumo (pts_norm=%.4f, "
            "cert_bottom=%.0f, still4=%.0f) + unpop guard + red-5 Kakan parity: PASS\n",
            ron_pts,
            ron_still4,
            ts_pts,
            ts_cb,
            ts_still4
        );
    }

    std::printf("ALL BcTpuPrefetcher host tests PASSED.\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: unhandled exception: %s\n", e.what());
    return 1;
}

#else

int main() {
    std::printf("SKIP: HYDRA3_HAS_BC_RUST not enabled.\n");
    return 0;
}

#endif
