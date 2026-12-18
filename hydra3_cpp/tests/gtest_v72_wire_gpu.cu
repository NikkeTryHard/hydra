#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "hydra3/v72/opt_muon_v72.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/token_wire_v72.hpp"

namespace {

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    std::size_t n = 0;

    explicit DevBuf(std::size_t count) : n(count) {
        EXPECT_EQ(cudaMalloc(&ptr, count * sizeof(T)), cudaSuccess);
        EXPECT_EQ(cudaMemset(ptr, 0, count * sizeof(T)), cudaSuccess);
    }

    ~DevBuf() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }

    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void copy_from(const std::vector<T>& src) {
        ASSERT_EQ(src.size(), n);
        ASSERT_EQ(cudaMemcpy(ptr, src.data(), n * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
    }

    std::vector<T> copy_to() const {
        std::vector<T> out(n);
        EXPECT_EQ(cudaMemcpy(out.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
        return out;
    }
};

TEST(V72WireGpu, BitExactPublicEventsPrivAndB1Conservation) {
    mahcu::TableSet ts{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;

    // Upload lookup tables to GPU for device shanten/wait helpers.
    DevBuf<mahcu::u32> d_shanten(ts.shanten.size());
    DevBuf<mahcu::u32> d_hand(ts.hand.size());
    DevBuf<mahcu::u8> d_suit_flags(ts.suit_flags.size());
    DevBuf<mahcu::u32> d_yaku(ts.yaku.size());
    d_shanten.copy_from(ts.shanten);
    d_hand.copy_from(ts.hand);
    d_suit_flags.copy_from(ts.suit_flags);
    d_yaku.copy_from(ts.yaku);
    mahcu::Tables dev_tables = ts.view;
    dev_tables.shanten = d_shanten.ptr;
    dev_tables.hand_bits = d_hand.ptr;
    dev_tables.suit_flags = d_suit_flags.ptr;
    dev_tables.yaku = d_yaku.ptr;

    constexpr int kGames = 64;
    const mahcu::RuleConfig rules{};
    const mahcu::EngineConfig ecfg{};
    mahcu::V72EncodeMeta meta{};
    meta.lambda_id = 2;
    meta.lambda_val = 8.5F;
    meta.rule_meta.era_year_norm = 0.0F;
    meta.rule_meta.lobby_skill_tier = 1.0F;

    std::vector<mahcu::State> h_states(kGames);
    std::vector<mahcu::u16> h_tok71(static_cast<std::size_t>(kGames) * mahcu::kTokenFloatsV71);
    std::vector<mahcu::u16> ref_tok72(static_cast<std::size_t>(kGames) * mahcu::kTokenFloatsV72);
    std::vector<mahcu::u16> ref_priv72(
        static_cast<std::size_t>(kGames) * mahcu::kPrivTokenFloatsV72
    );
    std::vector<mahcu::u16> ref_priv72_fa(
        static_cast<std::size_t>(kGames) * mahcu::kPrivTokenFloatsV72
    );
    std::vector<mahcu::u32> ref_ev(static_cast<std::size_t>(kGames) * mahcu::kMaxEventsV72, 0U);
    std::vector<mahcu::i32> ref_ev_len(kGames, 0);

    mahcu::V72EncodeMeta meta_fa = meta;
    meta_fa.privq_factorization_a = true;

    std::mt19937 rng(20261210);
    for (int g = 0; g < kGames; ++g) {
        mahcu::u8 deck_order[mahcu::kPhysicalTiles];
        for (int i = 0; i < mahcu::kPhysicalTiles; ++i) {
            deck_order[i] = static_cast<mahcu::u8>(i);
        }
        std::shuffle(deck_order, deck_order + mahcu::kPhysicalTiles, rng);
        mahcu::PreparedRound prep{};
        mahcu::prepare_round_assets(ts.view, rules, deck_order, prep);
        mahcu::reset_with_dealer(ts.view, h_states[static_cast<std::size_t>(g)], g & 3, prep, ecfg);
        auto& st = h_states[static_cast<std::size_t>(g)];
        // Diversify round (East / South / Oorasu / West), honba, kyotaku, and scores.
        st.round.round = static_cast<mahcu::i8>(g % 9);
        st.round.honba = g % 4;
        st.round.kyotaku = static_cast<mahcu::i8>(g % 3);
        for (int p = 0; p < 4; ++p) {
            st.round.score[p] = 250 + ((g * 37 + p * 73) % 240) - 120;
        }

        const int steps = 5 + (g * 11) % 65;
        for (int s = 0; s < steps && !st.terminated && !st.round.terminated_round; ++s) {
            std::vector<int> leg;
            for (int a = 0; a < mahcu::kMaxActions; ++a) {
                if (st.legal_action_mask[a] != 0U) {
                    leg.push_back(a);
                }
            }
            if (leg.empty()) {
                break;
            }
            // Bias toward Riichi and calls on alternating games to exercise every feature path.
            int chosen = leg[rng() % leg.size()];
            if ((g & 1) != 0) {
                for (int a : leg) {
                    if (a == mahcu::kActionRiichi ||
                        (a >= mahcu::kActionPon && a <= mahcu::kActionChiRRed)) {
                        chosen = a;
                        break;
                    }
                }
            }
            mahcu::step(ts.view, st, chosen, prep, ecfg);
        }

        const auto gu = static_cast<std::size_t>(g);
        mahcu::encode_actor_tokens_v71(
            ts.view,
            st,
            rules,
            false,
            h_tok71.data() + gu * mahcu::kTokenFloatsV71,
            nullptr
        );
        mahcu::encode_actor_tokens_v72(
            ts.view,
            st,
            rules,
            meta,
            false,
            ref_tok72.data() + gu * mahcu::kTokenFloatsV72,
            nullptr
        );
        mahcu::encode_priv_tokens_v72(
            ts.view,
            st,
            rules,
            meta,
            ref_priv72.data() + gu * mahcu::kPrivTokenFloatsV72
        );
        mahcu::encode_priv_tokens_v72(
            ts.view,
            st,
            rules,
            meta_fa,
            ref_priv72_fa.data() + gu * mahcu::kPrivTokenFloatsV72
        );
        mahcu::PublicEventV72 ev_tmp[mahcu::kMaxEventsV72];
        ref_ev_len[gu] = mahcu::encode_public_events_v72(st, ev_tmp);
        std::memcpy(
            ref_ev.data() + gu * mahcu::kMaxEventsV72,
            ev_tmp,
            sizeof(mahcu::u32) * mahcu::kMaxEventsV72
        );
    }

    DevBuf<mahcu::State> d_states(kGames);
    DevBuf<mahcu::u16> d_tok71(h_tok71.size());
    DevBuf<mahcu::u16> d_tok72(ref_tok72.size());
    DevBuf<mahcu::u16> d_priv72(ref_priv72.size());
    DevBuf<mahcu::u32> d_ev(ref_ev.size());
    DevBuf<mahcu::i32> d_ev_len(kGames);
    DevBuf<float> d_b1(static_cast<std::size_t>(kGames) * 4U * 37U);
    DevBuf<float> d_b1_rs(static_cast<std::size_t>(kGames) * 4U);
    DevBuf<float> d_b1_cs(static_cast<std::size_t>(kGames) * 37U);
    d_states.copy_from(h_states);
    d_tok71.copy_from(h_tok71);

    mahcu::cuda_detail::PacketV72Config cfg{kGames, rules, meta};
    cfg.tables = dev_tables;
    mahcu::cuda_detail::PacketV72PublicViews pviews{
        d_tok71.ptr,
        d_tok72.ptr,
        d_ev.ptr,
        d_ev_len.ptr
    };
    mahcu::cuda_detail::launch_packet_v72_public_state(d_states.ptr, cfg, pviews, nullptr);

    mahcu::cuda_detail::PacketV72PrivViews
        priv_views{d_tok72.ptr, d_priv72.ptr, d_b1.ptr, d_b1_rs.ptr, d_b1_cs.ptr};
    mahcu::cuda_detail::launch_packet_v72_priv_state(
        d_states.ptr,
        dev_tables,
        cfg,
        priv_views,
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto got_tok72 = d_tok72.copy_to();
    const auto got_priv72 = d_priv72.copy_to();
    const auto got_ev = d_ev.copy_to();
    const auto got_ev_len = d_ev_len.copy_to();
    const auto got_b1 = d_b1.copy_to();
    const auto got_b1_rs = d_b1_rs.copy_to();
    const auto got_b1_cs = d_b1_cs.copy_to();

    int tok_mismatches = 0;
    for (std::size_t i = 0U; i < ref_tok72.size(); ++i) {
        if (got_tok72[i] != ref_tok72[i]) {
            if (tok_mismatches < 8) {
                const std::size_t g = i / mahcu::kTokenFloatsV72;
                const std::size_t rem = i % mahcu::kTokenFloatsV72;
                ADD_FAILURE() << "tok72 mismatch g=" << g << " r=" << (rem / mahcu::kTokenWidthV72)
                              << " c=" << (rem % mahcu::kTokenWidthV72) << " got=0x" << std::hex
                              << got_tok72[i] << " ref=0x" << ref_tok72[i] << std::dec;
            }
            ++tok_mismatches;
        }
    }
    EXPECT_EQ(tok_mismatches, 0);

    int priv_mismatches = 0;
    for (std::size_t i = 0U; i < ref_priv72.size(); ++i) {
        if (got_priv72[i] != ref_priv72[i]) {
            if (priv_mismatches < 8) {
                const std::size_t g = i / mahcu::kPrivTokenFloatsV72;
                const std::size_t rem = i % mahcu::kPrivTokenFloatsV72;
                ADD_FAILURE() << "priv72 mismatch g=" << g
                              << " r=" << (rem / mahcu::kPrivTokenWidthV72)
                              << " c=" << (rem % mahcu::kPrivTokenWidthV72) << " got=0x" << std::hex
                              << got_priv72[i] << " ref=0x" << ref_priv72[i] << std::dec;
            }
            ++priv_mismatches;
        }
    }
    EXPECT_EQ(priv_mismatches, 0);
    EXPECT_EQ(got_ev_len, ref_ev_len);
    EXPECT_EQ(got_ev, ref_ev);

    // Also verify GPU Fast path (`CudaBatch::encode_packet_v72_dense_async`) bit-exact on all 64 games
    // for BOTH legacy priv and Factorization-A priv!
    {
        mahcu::CudaBatch batch(ts.view, ecfg, kGames, 72664ULL, false);
        batch.upload_states_async(h_states.data(), kGames, nullptr);
        DevBuf<mahcu::u16> df_t71(h_tok71.size());
        DevBuf<mahcu::u16> df_t72(ref_tok72.size());
        DevBuf<mahcu::u16> df_priv(ref_priv72.size());
        DevBuf<mahcu::u16> df_priv_fa(ref_priv72_fa.size());
        DevBuf<mahcu::i8> df_desc(static_cast<std::size_t>(kGames) * 125U * 16U);
        DevBuf<mahcu::u32> df_ev(ref_ev.size());
        DevBuf<mahcu::i32> df_evl(kGames);
        mahcu::PacketV72DenseViews dv{};
        dv.tok_v71_bf16 = df_t71.ptr;
        dv.desc_i8 = df_desc.ptr;
        dv.tok_v72_pub_bf16 = df_t72.ptr;
        dv.tok_v72_priv_bf16 = df_priv.ptr;
        dv.events_u32 = df_ev.ptr;
        dv.event_lens = df_evl.ptr;
        batch.encode_packet_v72_dense_async(dv, nullptr);
        {
            const mahcu::cuda_detail::ScopedPacketV72PrivFactorizationA guard(true);
            dv.tok_v72_priv_bf16 = df_priv_fa.ptr;
            batch.encode_packet_v72_dense_async(dv, nullptr);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto fast_tok72 = df_t72.copy_to();
        const auto fast_priv72 = df_priv.copy_to();
        const auto fast_priv72_fa = df_priv_fa.copy_to();
        int fast_pub_err = 0;
        for (std::size_t i = 0U; i < ref_tok72.size(); ++i) {
            if (fast_tok72[i] != ref_tok72[i]) {
                if (fast_pub_err < 8) {
                    const std::size_t g = i / mahcu::kTokenFloatsV72;
                    const std::size_t rem = i % mahcu::kTokenFloatsV72;
                    ADD_FAILURE() << "FAST tok72 mismatch g=" << g
                                  << " r=" << (rem / mahcu::kTokenWidthV72)
                                  << " c=" << (rem % mahcu::kTokenWidthV72) << " got=0x" << std::hex
                                  << fast_tok72[i] << " ref=0x" << ref_tok72[i] << std::dec;
                }
                ++fast_pub_err;
            }
        }
        EXPECT_EQ(fast_pub_err, 0);

        int fast_priv_err = 0;
        int fast_fa_err = 0;
        for (std::size_t i = 0U; i < ref_priv72.size(); ++i) {
            if (fast_priv72[i] != ref_priv72[i]) {
                if (fast_priv_err < 8) {
                    const std::size_t g = i / mahcu::kPrivTokenFloatsV72;
                    const std::size_t rem = i % mahcu::kPrivTokenFloatsV72;
                    ADD_FAILURE() << "FAST priv72 mismatch g=" << g
                                  << " r=" << (rem / mahcu::kPrivTokenWidthV72)
                                  << " c=" << (rem % mahcu::kPrivTokenWidthV72) << " got=0x"
                                  << std::hex << fast_priv72[i] << " ref=0x" << ref_priv72[i]
                                  << std::dec;
                }
                ++fast_priv_err;
            }
            if (fast_priv72_fa[i] != ref_priv72_fa[i]) {
                if (fast_fa_err < 8) {
                    const std::size_t g = i / mahcu::kPrivTokenFloatsV72;
                    const std::size_t rem = i % mahcu::kPrivTokenFloatsV72;
                    ADD_FAILURE() << "FAST priv72_fa mismatch g=" << g
                                  << " r=" << (rem / mahcu::kPrivTokenWidthV72)
                                  << " c=" << (rem % mahcu::kPrivTokenWidthV72) << " got=0x"
                                  << std::hex << fast_priv72_fa[i] << " ref=0x" << ref_priv72_fa[i]
                                  << std::dec;
                }
                ++fast_fa_err;
            }
        }
        EXPECT_EQ(fast_priv_err, 0);
        EXPECT_EQ(fast_fa_err, 0);
        EXPECT_EQ(df_evl.copy_to(), ref_ev_len);
        EXPECT_EQ(df_ev.copy_to(), ref_ev);
    }

    // Exact B1_CD1 row & column conservation on all 64 games!
    for (int g = 0; g < kGames; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        for (std::size_t z = 0U; z < 4U; ++z) {
            float rs = 0.0F;
            for (std::size_t f = 0U; f < 37U; ++f) {
                rs += got_b1[(gu * 4U + z) * 37U + f];
            }
            EXPECT_NEAR(rs, got_b1_rs[gu * 4U + z], 1.0e-5F) << "g=" << g << " z=" << z;
        }
        for (std::size_t f = 0U; f < 37U; ++f) {
            float cs = 0.0F;
            for (std::size_t z = 0U; z < 4U; ++z) {
                cs += got_b1[(gu * 4U + z) * 37U + f];
            }
            EXPECT_NEAR(cs, got_b1_cs[gu * 37U + f], 1.0e-5F) << "g=" << g << " f=" << f;
        }
    }
}

TEST(V72Opt, MuonV72OrthogonalizationQkvSlicesAndNonfiniteSkip) {
    using namespace hydra3::v72;
    cublasHandle_t cublas = nullptr;
    ASSERT_EQ(cublasCreate(&cublas), CUBLAS_STATUS_SUCCESS);

    constexpr int kR = 64;
    constexpr int kC = 128;
    constexpr int kSlices = 3;
    constexpr std::size_t kSliceElems = static_cast<std::size_t>(kR) * kC;
    constexpr std::size_t kTotalElems = kSliceElems * kSlices;

    std::mt19937 rng(20261210);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    std::vector<float> h_w(kTotalElems, 0.0F);
    std::vector<float> h_g(kTotalElems);
    for (float& x : h_g) {
        x = nd(rng);
    }

    DevBuf<float> d_w(kTotalElems), d_g(kTotalElems), d_m(kTotalElems);
    DevBuf<float> d_scratch(v72_muon_scratch_floats(kR, kC, kSlices));
    DevBuf<std::uint32_t> d_nf(1);
    d_w.copy_from(h_w);
    d_g.copy_from(h_g);

    // 1. Verify BOTH BF16 TensorCore NS-5 (default fast path) AND exact FP32 NS-5!
    for (bool use_bf16 : {true, false}) {
        d_w.copy_from(h_w);
        std::vector<float> zero_m(kTotalElems, 0.0F);
        d_m.copy_from(zero_m);
        MuonV72Config cfg{};
        cfg.rows = kR;
        cfg.cols = kC;
        cfg.num_slices = kSlices;
        cfg.lr = 1.0F;
        cfg.beta1 = 0.0F;
        cfg.weight_decay = 0.0F;
        cfg.rms_scale = 0.2F;
        cfg.allow_tf32 = false;
        cfg.bf16_ns = use_bf16;
        MuonV72Views views{d_w.ptr, nullptr, d_g.ptr, d_m.ptr, d_scratch.ptr, nullptr, d_nf.ptr};
        launch_v72_muon_step(cublas, cfg, views, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto w_after = d_w.copy_to();
        const float eff_rms = cfg.rms_scale * std::sqrt(static_cast<float>(kC));
        for (int sl = 0; sl < kSlices; ++sl) {
            double diag_sum = 0.0;
            double off_sq = 0.0;
            const std::size_t base = static_cast<std::size_t>(sl) * kSliceElems;
            for (int i = 0; i < kR; ++i) {
                for (int j = 0; j < kR; ++j) {
                    double dot = 0.0;
                    for (int k = 0; k < kC; ++k) {
                        const auto ku = static_cast<std::size_t>(k);
                        const double ui = -static_cast<double>(
                                              w_after[base + static_cast<std::size_t>(i) * kC + ku]
                                          ) /
                            eff_rms;
                        const double uj = -static_cast<double>(
                                              w_after[base + static_cast<std::size_t>(j) * kC + ku]
                                          ) /
                            eff_rms;
                        dot += ui * uj;
                    }
                    if (i == j) {
                        diag_sum += dot;
                    } else {
                        off_sq += dot * dot;
                    }
                }
            }
            const double mean_diag = diag_sum / static_cast<double>(kR);
            const double rms_off = std::sqrt(off_sq / static_cast<double>(kR * (kR - 1)));
            EXPECT_GT(mean_diag, 0.70) << "bf16=" << use_bf16 << " slice=" << sl;
            EXPECT_LT(mean_diag, 1.25) << "bf16=" << use_bf16 << " slice=" << sl;
            EXPECT_LT(rms_off, 0.08) << "bf16=" << use_bf16 << " slice=" << sl;
        }
    }

    // 2. Nonfinite flag == 1 must leave weights & momentum 100% untouched!
    const auto w_before_nf = d_w.copy_to();
    std::vector<std::uint32_t> one = {1U};
    d_nf.copy_from(one);
    MuonV72Config nf_cfg{};
    nf_cfg.rows = kR;
    nf_cfg.cols = kC;
    nf_cfg.num_slices = kSlices;
    MuonV72Views nf_views{d_w.ptr, nullptr, d_g.ptr, d_m.ptr, d_scratch.ptr, nullptr, d_nf.ptr};
    launch_v72_muon_step(cublas, nf_cfg, nf_views, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(d_w.copy_to(), w_before_nf);

    cublasDestroy(cublas);
}

TEST(V72WireGpu, CritiqueA3WaitVsDangerA4ChronologicalMeldA5MonotonicEpochReset) {
    mahcu::TableSet ts{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;

    // 1. Critique A3: Structural wait (b2_wait_u64) MUST separate from legal Ron danger (b2_danger_u64)!
    //    Seat 0 = hero; Seat 1 (rel 0) = tenpai waiting on 1m(0) BUT 1m is in seat 1's own river (FURITEN -> wait=1, danger=0);
    //    Seat 2 (rel 1) = riichi tenpai waiting on 9s(26) NOT in river (wait=1, danger=1!).
    {
        mahcu::State st{};
        mahcu::reset_state(st);
        st.current_player = 0;
        st.round.dealer = 0;
        st.round.dora_indicators[0] = 31;  // white dragon indicator
        for (int p = 0; p < 4; ++p) {
            st.round.score[p] = 250;
            st.round.seat_wind[p] = static_cast<mahcu::i8>(p);
            st.players.is_hand_concealed[p] = true;
        }
        // Seat 1 (rel 0): 1m 2m 3m 4m 5m 6m 2p 3p 4p 5s 6s 7s + single 1m -> tanki wait on 1m (face 0),
        // with 1m in river -> FURITEN!
        const int h1[13] = {0, 0, 1, 2, 3, 4, 5, 10, 11, 12, 22, 23, 24};
        for (int f : h1) {
            st.players.hand[1][f]++;
            st.players.hand_with_red[1][f]++;
        }
        st.players.river[1][0] = static_cast<mahcu::u16>(0);  // 1m discarded -> furiten!
        st.players.discard_counts[1] = 1;
        st.players.furiten_by_discard[1] = true;
        st.players.can_win[1][0] = true;

        // Seat 2 (rel 1): 2m 3m 4m 5m 6m 7m 2p 3p 4p 5s 6s 7s + single 9s -> riichi tanki wait on 9s (face 26), NOT furiten!
        const int h2[13] = {1, 2, 3, 4, 5, 6, 10, 11, 12, 22, 23, 24, 26};
        for (int f : h2) {
            st.players.hand[2][f]++;
            st.players.hand_with_red[2][f]++;
        }
        st.players.riichi[2] = true;
        st.players.river[2][0] = static_cast<mahcu::u16>(27);  // 1z discarded -> NOT furiten on 9s!
        st.players.discard_counts[2] = 1;
        st.players.can_win[2][26] = true;

        mahcu::EngineConfig ecfg{};
        mahcu::CudaBatch batch(ts.view, ecfg, 1, 72510ULL, false);
        batch.upload_states_async(&st, 1, nullptr);

        DevBuf<mahcu::u16> d_t71(mahcu::kTokenFloatsV71);
        DevBuf<mahcu::u16> d_t72(mahcu::kTokenFloatsV72);
        DevBuf<mahcu::i8> d_desc(125U * 16U);
        DevBuf<mahcu::u64> d_wait(3U), d_dang(3U);
        mahcu::PacketV72DenseViews pv{};
        pv.tok_v71_bf16 = d_t71.ptr;
        pv.desc_i8 = d_desc.ptr;
        pv.tok_v72_pub_bf16 = d_t72.ptr;
        pv.b2_wait_u64 = d_wait.ptr;
        pv.b2_danger_u64 = d_dang.ptr;
        batch.encode_packet_v72_dense_async(pv, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto hw = d_wait.copy_to();
        const auto hd = d_dang.copy_to();
        // Seat 1 (rel 0): structural wait on 1m == 1, legal Ron danger on 1m == 0 (furiten)!
        EXPECT_EQ((hw[0] >> 0U) & 1ULL, 1ULL);
        EXPECT_EQ((hd[0] >> 0U) & 1ULL, 0ULL);
        // Seat 2 (rel 1): riichi non-furiten wait on 9s(26): BOTH wait == 1 AND legal Ron danger == 1!
        EXPECT_EQ((hw[1] >> 26U) & 1ULL, 1ULL);
        EXPECT_EQ((hd[1] >> 26U) & 1ULL, 1ULL);
    }

    // 2. Critique A4: Chronological PublicEventV72 MUST place mid-round Pon BEFORE later discards!
    {
        mahcu::State st{};
        mahcu::reset_state(st);
        st.current_player = 0;
        st.round.dora_indicators[0] = 31;
        // action_history[0] = player, [1] = action, [2] = tile/meta
        // Step 0: seat 0 discards 1m (act=0)
        st.round.action_history[0][0] = 0;
        st.round.action_history[1][0] = 0;
        st.round.action_history[2][0] = 0;
        // Step 1: seat 1 calls Pon on 1m (act=kActionPon)
        st.round.action_history[0][1] = 1;
        st.round.action_history[1][1] = static_cast<mahcu::i8>(mahcu::kActionPon);
        st.round.action_history[2][1] = 0;
        // Step 2: seat 1 discards 9p (act=17)
        st.round.action_history[0][2] = 1;
        st.round.action_history[1][2] = 17;
        st.round.action_history[2][2] = 17;
        // Step 3: seat 2 discards 9s (act=26)
        st.round.action_history[0][3] = 2;
        st.round.action_history[1][3] = 26;
        st.round.action_history[2][3] = 26;
        st.round.round_step = 4;

        mahcu::PublicEventV72 evs[mahcu::kMaxEventsV72]{};
        const int ev_len = mahcu::encode_public_events_v72(st, evs);
        ASSERT_GE(ev_len, 5);
        int pon_idx = -1;
        int disc9p_idx = -1;
        int disc9s_idx = -1;
        for (int i = 0; i < ev_len; ++i) {
            const mahcu::u32 kind = evs[i].kind;
            const mahcu::u32 tile = evs[i].tile37;
            if (kind == mahcu::kPubEvPon) {
                pon_idx = i;
            }
            if ((kind == mahcu::kPubEvDiscTed || kind == mahcu::kPubEvDiscTsumo) && tile == 17U) {
                disc9p_idx = i;
            }
            if ((kind == mahcu::kPubEvDiscTed || kind == mahcu::kPubEvDiscTsumo) && tile == 26U) {
                disc9s_idx = i;
            }
        }
        EXPECT_GE(pon_idx, 1);
        EXPECT_GT(disc9p_idx, pon_idx);
        EXPECT_GT(disc9s_idx, disc9p_idx);
    }

    // 3. Critique A5: reset_with_epoch_async MUST deal distinct hands on distinct monotonic epochs!
    {
        constexpr int kB = 8;
        mahcu::EngineConfig ecfg{};
        mahcu::CudaBatch batch(ts.view, ecfg, kB, 72520ULL, false);
        std::vector<mahcu::State> s_e1(kB), s_e2(kB);
        batch.reset_with_epoch_async(100ULL, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        batch.download_states(s_e1.data());

        batch.reset_with_epoch_async(200ULL, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        batch.download_states(s_e2.data());

        int distinct_lanes = 0;
        for (int g = 0; g < kB; ++g) {
            if (std::memcmp(
                    s_e1[static_cast<std::size_t>(g)].players.hand[0],
                    s_e2[static_cast<std::size_t>(g)].players.hand[0],
                    sizeof(s_e1[0].players.hand[0])
                ) != 0) {
                ++distinct_lanes;
            }
        }
        EXPECT_EQ(distinct_lanes, kB);
    }
}

TEST(V72WireGpu, Batch1OppDoraCol101AndKakanPublicEventOrder) {
    mahcu::TableSet ts{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;

    mahcu::State st{};
    mahcu::reset_state(st);
    st.current_player = 0;
    st.round.dealer = 0;
    st.round.dora_indicators[0] = 0;  // 1m indicator -> 2m (face 1) is dora!
    st.round.n_kan_doras = 0;
    for (int p = 0; p < 4; ++p) {
        st.round.score[p] = 250;
        st.round.seat_wind[p] = static_cast<mahcu::i8>(p);
        st.players.is_hand_concealed[p] = true;
    }
    // Seat 1 (rel 0 -> row 35): holds 3 non-red dora (2m, face 1) and 0 red-5s!
    // Before fix, col 101 erroneously duplicated red_cnt/8 (=0.0) instead of opp_dora/8 (=0.375)!
    st.players.hand[1][1] = 3;
    st.players.hand_with_red[1][1] = 3;
    st.players.hand[1][10] = 10;
    st.players.hand_with_red[1][10] = 10;

    // Seat 1 melds: slot 0 was Pon 3m upgraded in-place to Kakan 3m (src=3, action=37+2=39);
    // slot 1 is a later Chi on 6p (face 14, ChiL action, src=3).
    st.players.melds[1][0] = mahcu::meld_make(mahcu::kTileTypesWithRed + 2, 2, 3);
    st.players.melds[1][1] = mahcu::meld_make(mahcu::kActionChiL, 14, 3);
    st.players.meld_counts[1] = 2;

    // Action history:
    //  0: seat 0 discards 3m (act=2)
    //  1: seat 1 calls Pon (act=kActionPon) -> MUST emit kPubEvPon(3m), consuming slot 0
    //  2: seat 1 calls Kakan on 3m (act=37+2) -> MUST emit kPubEvKakan(3m) WITHOUT advancing m_idx!
    //  3: seat 0 discards 6p (act=14)
    //  4: seat 1 calls ChiL (act=kActionChiL) -> MUST emit kPubEvChi(6p), consuming slot 1!
    st.round.action_history[0][0] = 0;
    st.round.action_history[1][0] = 2;
    st.round.action_history[0][1] = 1;
    st.round.action_history[1][1] = static_cast<mahcu::i8>(mahcu::kActionPon);
    st.round.action_history[0][2] = 1;
    st.round.action_history[1][2] = static_cast<mahcu::i8>(mahcu::kTileTypesWithRed + 2);
    st.round.action_history[0][3] = 0;
    st.round.action_history[1][3] = 14;
    st.round.action_history[0][4] = 1;
    st.round.action_history[1][4] = static_cast<mahcu::i8>(mahcu::kActionChiL);
    st.round.round_step = 5;

    // CPU check
    mahcu::PublicEventV72 cpu_evs[mahcu::kMaxEventsV72]{};
    const int cpu_len = mahcu::encode_public_events_v72(st, cpu_evs);
    int pon_i = -1;
    int kakan_i = -1;
    int chi_i = -1;
    for (int i = 0; i < cpu_len; ++i) {
        if (cpu_evs[i].kind == mahcu::kPubEvPon && cpu_evs[i].tile37 == 2U) {
            pon_i = i;
        } else if (cpu_evs[i].kind == mahcu::kPubEvKakan && cpu_evs[i].tile37 == 2U) {
            kakan_i = i;
        } else if (cpu_evs[i].kind == mahcu::kPubEvChi && cpu_evs[i].tile37 == 14U) {
            chi_i = i;
        }
    }
    EXPECT_GE(pon_i, 1);
    EXPECT_GT(kakan_i, pon_i);
    EXPECT_GT(chi_i, kakan_i);

    // GPU check + CPU==GPU bit-exact parity for both events and priv col 101
    mahcu::EngineConfig ecfg{};
    mahcu::CudaBatch batch(ts.view, ecfg, 1, 72530ULL, false);
    batch.upload_states_async(&st, 1, nullptr);

    DevBuf<mahcu::u16> d_t71(mahcu::kTokenFloatsV71);
    DevBuf<mahcu::u16> d_t72(mahcu::kTokenFloatsV72);
    DevBuf<mahcu::u16> d_priv(mahcu::kPrivTokenFloatsV72);
    DevBuf<mahcu::i8> d_desc(125U * 16U);
    DevBuf<mahcu::u32> d_ev(mahcu::kMaxEventsV72);
    DevBuf<mahcu::i32> d_ev_len(1U);
    mahcu::PacketV72DenseViews pv{};
    pv.tok_v71_bf16 = d_t71.ptr;
    pv.desc_i8 = d_desc.ptr;
    pv.tok_v72_pub_bf16 = d_t72.ptr;
    pv.tok_v72_priv_bf16 = d_priv.ptr;
    pv.events_u32 = d_ev.ptr;
    pv.event_lens = d_ev_len.ptr;
    batch.encode_packet_v72_dense_async(pv, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto gpu_ev = d_ev.copy_to();
    const auto gpu_ev_len = d_ev_len.copy_to();
    ASSERT_EQ(gpu_ev_len[0], cpu_len);
    for (int i = 0; i < cpu_len; ++i) {
        mahcu::u32 cpu_u32 = 0U;
        std::memcpy(&cpu_u32, &cpu_evs[i], sizeof(cpu_u32));
        EXPECT_EQ(gpu_ev[static_cast<std::size_t>(i)], cpu_u32) << "ev=" << i;
    }

    const auto gpu_priv = d_priv.copy_to();
    auto bf16_f = [](mahcu::u16 b) -> float {
        const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16U;
        float out = 0.0F;
        std::memcpy(&out, &bits, sizeof(out));
        return out;
    };
    constexpr std::size_t kPrivBase = static_cast<std::size_t>(mahcu::kTokenWidthV72);
    const float col_red = bf16_f(gpu_priv[35U * mahcu::kPrivTokenWidthV72 + kPrivBase + 4U]);
    const float col_dora = bf16_f(gpu_priv[35U * mahcu::kPrivTokenWidthV72 + kPrivBase + 5U]);
    const float col_dr = bf16_f(gpu_priv[35U * mahcu::kPrivTokenWidthV72 + kPrivBase + 11U]);
    EXPECT_NEAR(col_red, 0.0F, 1.0e-4F);
    EXPECT_NEAR(col_dora, 3.0F / 8.0F, 1.0e-2F);
    EXPECT_NEAR(col_dr, 3.0F / 8.0F, 1.0e-2F);
}

TEST(V72WireGpu, ScoreLadderExactUnitChecks) {
    using mahcu::v72_detail::compute_score_ladder;
    const mahcu::i8 iw[4] = {0, 1, 2, 3};

    // 1. Exact tie with init_wind tiebreak:
    //    Hero=0 (East start) vs Opp=1 (South start) tied at 25,000 -> Hero is already ahead (0),
    //    Opp=1 needs +100 pts to pass Hero=0 -> grade 1 for direct ron and tsumo!
    {
        const mahcu::i32 sc[4] = {250, 250, 250, 250};
        const auto g = compute_score_ladder(sc, iw, 0, 0, 0, 0, 1);
        EXPECT_EQ(g.by_direct_ron, 0);
        EXPECT_EQ(g.by_other_ron, 0);
        EXPECT_EQ(g.by_tsumo, 0);
        EXPECT_EQ(g.passed_by_ron, 1);
        EXPECT_EQ(g.passed_by_tsumo, 1);
    }

    // 2. Non-dealer Hero=1 (25,000) vs dealer Opp=0 (33,000), 0 honba, 0 kyotaku:
    //    gap_ho = 8000 + 100 (iw[1] > iw[0]) = 8100.
    //    BY_DIRECT_RON: req = (8100 + 1)/2 = 4050 -> grade 5 (5200).
    //    BY_OTHER_RON:  req = 8100 -> grade 8 (12000).
    //    BY_TSUMO (non-dealer vs dealer): 2*ceil100(2B)+2*ceil100(B):
    //      B=1600 (g6): 2*3200+2*1600 = 9600 >= 8100; B=1280 (g5): 2*2600+2*1300 = 7800 < 8100 -> g6!
    {
        const mahcu::i32 sc[4] = {330, 250, 200, 220};
        const auto g = compute_score_ladder(sc, iw, 0, 0, 0, 1, 0);
        EXPECT_EQ(g.by_direct_ron, 5);
        EXPECT_EQ(g.by_other_ron, 8);
        EXPECT_EQ(g.by_tsumo, 6);
        EXPECT_EQ(g.passed_by_ron, 0);
        EXPECT_EQ(g.passed_by_tsumo, 0);
    }

    // 3. Same scores with 1 kyotaku (1000) + 2 honba:
    //    gap_ho = 8100.
    //    BY_DIRECT_RON: rem = 8100 - 1000 - 1200 = 5900 -> req = 2950 -> grade 3 (3200).
    //    BY_OTHER_RON:  rem = 8100 - 1000 - 600 = 6500 -> req = 6500 -> grade 7 (8000).
    //    BY_TSUMO: pot = 1000 + 800 = 1800; need base >= 6300:
    //      B=960 (g4): 2*2000+2*1000 = 6000 < 6300; B=1280 (g5): 7800 >= 6300 -> g5!
    {
        const mahcu::i32 sc[4] = {330, 250, 200, 220};
        const auto g = compute_score_ladder(sc, iw, 0, 1, 2, 1, 0);
        EXPECT_EQ(g.by_direct_ron, 3);
        EXPECT_EQ(g.by_other_ron, 7);
        EXPECT_EQ(g.by_tsumo, 5);
    }

    // 4. Dealer Hero=0 (20,000) vs Non-dealer Opp=2 (32,000), iw[0] < iw[2] -> tb = 0, gap = 12000:
    //    BY_DIRECT_RON: req = 6000 -> dealer table: 5800 < 6000 <= 7700 -> grade 5.
    //    BY_OTHER_RON:  req = 12000 -> dealer table: <= 12000 -> grade 7.
    //    BY_TSUMO (dealer): 4*ceil100(2B): B=1600 (g6): 4*3200=12800 >= 12000; B=1280 (g5): 4*2600=10400 -> g6!
    {
        const mahcu::i32 sc[4] = {200, 250, 320, 230};
        const auto g = compute_score_ladder(sc, iw, 0, 0, 0, 0, 2);
        EXPECT_EQ(g.by_direct_ron, 5);
        EXPECT_EQ(g.by_other_ron, 7);
        EXPECT_EQ(g.by_tsumo, 6);
    }

    // 5. Non-dealer vs Non-dealer Tsumo + Unreachable (> 64k / 96k) + Symmetric PASSED_BY_*:
    //    Hero=1 (10,000) vs Opp=2 (150,000), dealer=0 -> gap = 140,000 -> all 13 (unreachable).
    //    Hero=2 (150,000) vs Opp=1 (10,000) -> PASSED_BY_RON=13, PASSED_BY_TSUMO=13!
    {
        const mahcu::i32 sc[4] = {250, 100, 1500, 150};
        const auto g12 = compute_score_ladder(sc, iw, 0, 0, 0, 1, 2);
        const auto g21 = compute_score_ladder(sc, iw, 0, 0, 0, 2, 1);
        EXPECT_EQ(g12.by_direct_ron, 13);
        EXPECT_EQ(g12.by_other_ron, 13);
        EXPECT_EQ(g12.by_tsumo, 13);
        EXPECT_EQ(g21.passed_by_ron, 13);
        EXPECT_EQ(g21.passed_by_tsumo, 13);
    }
}

TEST(V72WireGpu, ExpandedWire112And128DomainFeaturesAndFastParity) {
    mahcu::TableSet ts{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;

    mahcu::State st{};
    mahcu::reset_state(st);
    st.current_player = 0;
    st.round.dealer = 0;
    st.round.round = 7;  // Oorasu (South 4)
    st.round.honba = 1;
    st.round.kyotaku = 1;
    st.round.dora_indicators[0] = 0;  // 1m indicator -> 2m (face 1) is dora!
    st.round.n_kan_doras = 0;
    st.round.score[0] = 280;  // Hero=dealer is 1st (28,000 < 30,000 -> west ext & agariyame!)
    st.round.score[1] = 240;  // 2nd (gap 40 <= 80 -> close 1st-2nd!)
    st.round.score[2] = 240;  // 3rd (same score, higher init_wind)
    st.round.score[3] = 230;  // 4th (gap 10 <= 80 -> close 3rd-4th!)
    for (int p = 0; p < 4; ++p) {
        st.round.init_wind[p] = static_cast<mahcu::i8>(p);
        st.round.seat_wind[p] = static_cast<mahcu::i8>(p);
        st.players.is_hand_concealed[p] = true;
    }

    // Hero (seat 0): 14-tile hand with 4 copies of 2p (face 10) -> NO_CHANCE_OUTER_KABE on 1p (9)!
    // 1m2m3m 4m5m6m 2p2p2p2p 5s6s7s 9s -> discarding 9s is 1-shanten or tenpai test;
    // make exact 14-tile tenpai: 2p2p2p 2p(4th) -> 2p2p2p 3p4p5p 5s6s7s 1m2m3m 8s 9s (wait: use 4x 2p in rivers+hand)
    const int h0[14] = {0, 1, 2, 10, 10, 10, 12, 13, 14, 22, 23, 24, 31, 32};
    for (int f : h0) {
        st.players.hand[0][f]++;
        st.players.hand_with_red[0][f]++;
    }
    st.legal_action_mask[31] = 1;
    st.legal_action_mask[32] = 1;
    st.players.legal_action_mask[0][31] = 1;
    st.players.legal_action_mask[0][32] = 1;

    // Seat 1 (rel 0, row 35): Open South seat in South round -> DOUBLE WIND South Pon (face 28)!
    // Plus 2nd open meld (Pon of 5m), 1 post-call tedashi of 5m (face 4 -> PF danger on 3m,4m,6m,7m),
    // followed by 2 post-call tsumogiris!
    st.players.is_hand_concealed[1] = false;
    st.players.melds[1][0] =
        mahcu::meld_make(mahcu::kActionPon, 28, 3);  // South (round=South, seat=South -> +2!)
    st.players.melds[1][1] = mahcu::meld_make(mahcu::kActionPon, 4, 2);  // 5m
    st.players.meld_counts[1] = 2;
    const int h1[7] = {1, 2, 3, 21, 22, 23, 27};  // 7 tiles (2 melds): tenpai tanki on 1z (27)
    for (int f : h1) {
        st.players.hand[1][f]++;
        st.players.hand_with_red[1][f]++;
    }
    st.players.can_win[1][27] = true;

    // Seat 2 (rel 1, row 36): Riichi on slot 1 (tedashi 3p -> early sotogawa on 1p, 2p!).
    st.players.riichi[2] = true;
    const int h2[13] = {1, 2, 3, 4, 5, 6, 12, 13, 14, 20, 21, 22, 26};  // tenpai tanki on 9s (26)
    for (int f : h2) {
        st.players.hand[2][f]++;
        st.players.hand_with_red[2][f]++;
    }
    st.players.can_win[2][26] = true;

    // Seat 3 (rel 2, row 37): 1-shanten concealed hand.
    const int h3[13] = {0, 1, 2, 11, 12, 13, 19, 20, 21, 24, 25, 29, 30};
    for (int f : h3) {
        st.players.hand[3][f]++;
        st.players.hand_with_red[3][f]++;
    }

    // Rivers + exact chronological action_history:
    //   stp 0: p=0 disc 2p (10, ted) -> 4th 2p visible -> NO_CHANCE_OUTER_KABE on 1p (9)!
    //   stp 1: p=1 calls Pon (75)
    //   stp 2: p=1 disc 5m (4, ted) -> post-fuuro tedashi (danger on 3m,4m,6m,7m)!
    //   stp 3: p=2 disc 3p (11, ted) -> slot 0 (<6) -> early sotogawa on 1p (9) & 2p (10)!
    //   stp 4: p=2 calls Riichi (72)
    //   stp 5: p=2 disc 7s (24, ted, riichi!) -> riichi_disc_slot=1, tedashi=+1.0
    //   stp 6: p=1 disc 9p (17, tsumogiri) -> pc_tsumo_streak[1] = 1
    //   stp 7: p=1 disc 8p (16, tsumogiri) -> pc_tsumo_streak[1] = 2
    //   stp 8: p=3 disc 1s (18, ted) -> PASSED_THIS_CYCLE for opp 1 (p=1) and opp 2 (p=2), NOT opp 3 (p=3)!
    st.players.river[0][0] = mahcu::river_pack_discard(10, false, false);
    st.players.discard_counts[0] = 1;
    st.players.river[1][0] = mahcu::river_pack_discard(4, false, false);
    st.players.river[1][1] = mahcu::river_pack_discard(17, true, false);
    st.players.river[1][2] = mahcu::river_pack_discard(16, true, false);
    st.players.discard_counts[1] = 3;
    st.players.river[2][0] = mahcu::river_pack_discard(11, false, false);
    st.players.river[2][1] = mahcu::river_pack_discard(24, false, true);
    st.players.discard_counts[2] = 2;
    st.players.river[3][0] = mahcu::river_pack_discard(18, false, false);
    st.players.discard_counts[3] = 1;

    const int ah_p[9] = {0, 1, 1, 2, 2, 2, 1, 1, 3};
    const int ah_a[9] = {10, mahcu::kActionPon, 4, 11, mahcu::kActionRiichi, 24, 17, 16, 18};
    const int ah_t[9] = {0, -1, 0, 0, -1, 0, 1, 1, 0};
    for (int i = 0; i < 9; ++i) {
        st.round.action_history[0][i] = static_cast<mahcu::i8>(ah_p[i]);
        st.round.action_history[1][i] = static_cast<mahcu::i8>(ah_a[i]);
        st.round.action_history[2][i] = static_cast<mahcu::i8>(ah_t[i]);
    }
    st.round.round_step = 9;

    const mahcu::RuleConfig rules{};
    mahcu::V72EncodeMeta meta{};
    std::vector<mahcu::u16> ref_pub(mahcu::kTokenFloatsV72);
    std::vector<mahcu::u16> ref_priv(mahcu::kPrivTokenFloatsV72);
    mahcu::encode_actor_tokens_v72(ts.view, st, rules, meta, false, ref_pub.data(), nullptr);
    mahcu::encode_priv_tokens_v72(ts.view, st, rules, meta, ref_priv.data());

    auto bf = [](mahcu::u16 b) -> float {
        return mahcu::v72_detail::bf16_bits_to_float(b);
    };
    auto pub_at = [&](int r, int c) -> float {
        return bf(ref_pub[static_cast<std::size_t>(r * mahcu::kTokenWidthV72 + c)]);
    };
    auto priv_at = [&](int r, int c) -> float {
        return bf(ref_priv[static_cast<std::size_t>(r * mahcu::kPrivTokenWidthV72 + c)]);
    };

    // Doujun furiten (PASSED_THIS_CYCLE): 1s (face 18) passed for opp0 (p=1) & opp1 (p=2), NOT opp2 (p=3)!
    EXPECT_FLOAT_EQ(pub_at(18, 96), 1.0F);
    EXPECT_FLOAT_EQ(pub_at(18, 97), 1.0F);
    EXPECT_FLOAT_EQ(pub_at(18, 98), 0.0F);
    // Kabe: 4 copies of 2p (face 10) visible -> NO_CHANCE_OUTER_KABE on 1p (face 9) == 1.0!
    EXPECT_FLOAT_EQ(pub_at(9, 100), 1.0F);
    // Early sotogawa: p=2 discarded 3p (11) at slot 0 -> 1p (9) & 2p (10) == 1.0, 4p (12) == 0.0!
    EXPECT_FLOAT_EQ(pub_at(9, 102), 1.0F);
    EXPECT_FLOAT_EQ(pub_at(10, 102), 1.0F);
    EXPECT_FLOAT_EQ(pub_at(12, 102), 0.0F);
    // Post-fuuro tedashi danger: p=1 tedashi 5m (4) -> 3m(2), 4m(3), 6m(5), 7m(6) == 1/3!
    EXPECT_NEAR(pub_at(3, 103), 1.0F / 3.0F, 1.0e-2F);
    EXPECT_NEAR(pub_at(5, 103), 1.0F / 3.0F, 1.0e-2F);
    EXPECT_FLOAT_EQ(pub_at(0, 103), 0.0F);
    // Dora proximity: 2m (face 1) is dora -> 1.0, 1m (0) & 3m (2) -> 0.5, 4m (3) -> 0.0!
    EXPECT_FLOAT_EQ(pub_at(1, 107), 1.0F);
    EXPECT_FLOAT_EQ(pub_at(0, 107), 0.5F);
    EXPECT_FLOAT_EQ(pub_at(2, 107), 0.5F);
    EXPECT_FLOAT_EQ(pub_at(3, 107), 0.0F);
    // Opp0 (p=1, row 35): double-wind South Pon -> +2 yakuhai (/4 = 0.5), 2 post-call tsumogiris (/12),
    // has_post_fuuro_tedashi == 1.0, toitoi == 1.0!
    EXPECT_NEAR(pub_at(35, 105), 2.0F / 12.0F, 1.0e-2F);
    EXPECT_FLOAT_EQ(pub_at(35, 106), 0.5F);
    EXPECT_FLOAT_EQ(pub_at(35, 109), 1.0F);
    EXPECT_FLOAT_EQ(pub_at(35, 111), 1.0F);
    // Opp1 (p=2, row 36): Riichi on slot 1 (turn=2 -> 2/18), tedashi (+1.0), riichi_step=4 -> (9-4)/72!
    EXPECT_NEAR(pub_at(36, 101), 2.0F / 18.0F, 1.0e-2F);
    EXPECT_FLOAT_EQ(pub_at(36, 102), 1.0F);
    EXPECT_NEAR(pub_at(36, 103), 5.0F / 72.0F, 1.0e-2F);
    // Match row 38: Oorasu (round=7), West ext possible (max=280<300), agariyame possible (dealer rank=0),
    // close 3rd-4th (240-230<=80), close 1st-2nd (280-240<=80), opp_riichi_count=1/3, min_opp_riichi_turn=2/18!
    EXPECT_FLOAT_EQ(pub_at(38, 97), 1.0F);
    EXPECT_FLOAT_EQ(pub_at(38, 98), 1.0F);
    EXPECT_NEAR(pub_at(38, 101), 1.0F / 3.0F, 1.0e-2F);
    EXPECT_FLOAT_EQ(pub_at(38, 102), 1.0F);
    EXPECT_NEAR(pub_at(38, 103), 2.0F / 18.0F, 1.0e-2F);
    EXPECT_FLOAT_EQ(pub_at(38, 107), 1.0F);
    EXPECT_FLOAT_EQ(pub_at(38, 108), 1.0F);
    EXPECT_FLOAT_EQ(pub_at(38, 109), 1.0F);
    EXPECT_FLOAT_EQ(pub_at(38, 110), 1.0F);
    // Privileged cols kTokenWidthV72 + 8..15: opp1 (p=2) is riichi waiting on 9s (26) -> tile col +13 == 1.0!
    // opp2 (p=3, row 37) is 1-shanten -> opp col +9 == 1.0, Hero col +9 == 1/3, Match col +12 == 1/3!
    constexpr int kPrivBase = mahcu::kTokenWidthV72;
    EXPECT_FLOAT_EQ(priv_at(26, kPrivBase + 13), 1.0F);
    EXPECT_FLOAT_EQ(priv_at(37, kPrivBase + 9), 1.0F);
    EXPECT_NEAR(priv_at(34, kPrivBase + 9), 1.0F / 3.0F, 1.0e-2F);
    EXPECT_NEAR(priv_at(38, kPrivBase + 12), 1.0F / 3.0F, 1.0e-2F);

    // Verify bit-exact GPU Fast parity on this edge-case state!
    mahcu::EngineConfig ecfg{};
    mahcu::CudaBatch batch(ts.view, ecfg, 1, 72688ULL, false);
    batch.upload_states_async(&st, 1, nullptr);
    DevBuf<mahcu::u16> d_t71(mahcu::kTokenFloatsV71);
    DevBuf<mahcu::u16> d_t72(mahcu::kTokenFloatsV72);
    DevBuf<mahcu::u16> d_priv(mahcu::kPrivTokenFloatsV72);
    DevBuf<mahcu::i8> d_desc(125U * 16U);
    mahcu::PacketV72DenseViews pv{};
    pv.tok_v71_bf16 = d_t71.ptr;
    pv.desc_i8 = d_desc.ptr;
    pv.tok_v72_pub_bf16 = d_t72.ptr;
    pv.tok_v72_priv_bf16 = d_priv.ptr;
    batch.encode_packet_v72_dense_async(pv, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(d_t72.copy_to(), ref_pub);
    EXPECT_EQ(d_priv.copy_to(), ref_priv);
}

TEST(V72WireGpu, Stage2BPlusDamaRyukyokuAndClaimLookaheadBitExact) {
    mahcu::TableSet ts{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;

    DevBuf<mahcu::u32> d_shanten(ts.shanten.size());
    DevBuf<mahcu::u32> d_hand(ts.hand.size());
    DevBuf<mahcu::u8> d_suit_flags(ts.suit_flags.size());
    DevBuf<mahcu::u32> d_yaku(ts.yaku.size());
    d_shanten.copy_from(ts.shanten);
    d_hand.copy_from(ts.hand);
    d_suit_flags.copy_from(ts.suit_flags);
    d_yaku.copy_from(ts.yaku);
    mahcu::Tables dev_tables = ts.view;
    dev_tables.shanten = d_shanten.ptr;
    dev_tables.hand_bits = d_hand.ptr;
    dev_tables.suit_flags = d_suit_flags.ptr;
    dev_tables.yaku = d_yaku.ptr;

    auto set_hand = [](mahcu::State& s, int p, const std::vector<int>& tiles37) {
        std::memset(s.players.hand[p], 0, sizeof(s.players.hand[p]));
        std::memset(s.players.hand_with_red[p], 0, sizeof(s.players.hand_with_red[p]));
        for (int t : tiles37) {
            ++s.players.hand_with_red[p][t];
            ++s.players.hand[p][mahcu::to_tile_type(t)];
        }
    };

    constexpr int kGames = 8;
    std::vector<mahcu::State> h_states(kGames);
    for (int g = 0; g < kGames; ++g) {
        mahcu::reset_state(h_states[static_cast<std::size_t>(g)]);
        h_states[static_cast<std::size_t>(g)].round.dora_indicators[0] = 27;
    }

    // Game 0: Concealed no-yaku tenpai discard -> Riichi > Dama gain + stick risk 2/3 + hit_{1,3}.
    {
        auto& s = h_states[0];
        s.current_player = 0;
        s.round.dealer = 3;
        s.round.round = 7;
        s.round.round_limit = 7;
        s.round.next_deck_ix = 40;
        s.round.last_deck_ix = 14;
        s.round.score[0] = 275;
        s.round.score[1] = 270;
        s.round.score[2] = 270;
        s.round.score[3] = 310;
        set_hand(s, 0, {0, 1, 2, 3, 4, 5, 9, 10, 11, 17, 17, 24, 26, 30});
        s.legal_action_mask[30] = 1;
        s.legal_action_mask[mahcu::kActionTsumogiri] = 1;
        s.players.legal_action_mask[0][30] = 1;
        s.players.legal_action_mask[0][mahcu::kActionTsumogiri] = 1;
    }
    // Game 1: South-4 4th place -> dama_win_still_4th_ends == 1.0, noten_ends_4th == 1.0, dealer renchan.
    {
        auto& s = h_states[1];
        s.current_player = 0;
        s.round.dealer = 3;
        s.round.round = 7;
        s.round.round_limit = 7;
        s.round.score[0] = 100;
        s.round.score[1] = 235;
        s.round.score[2] = 260;
        s.round.score[3] = 360;
        set_hand(s, 0, {0, 1, 2, 3, 4, 5, 9, 10, 11, 17, 17, 24, 26, 30});
        s.legal_action_mask[30] = 1;
        s.players.legal_action_mask[0][30] = 1;
    }
    // Game 2: Pon Haku -> tenpai + Yakuhai 1.0 + safe-1st noten_locks_1st_ends == 1.0.
    {
        auto& s = h_states[2];
        s.current_player = 0;
        s.round.dealer = 3;
        s.round.round = 7;
        s.round.round_limit = 7;
        s.round.last_player = 1;
        s.round.target = 31;
        s.round.score[0] = 360;
        s.round.score[1] = 310;
        s.round.score[2] = 200;
        s.round.score[3] = 130;
        set_hand(s, 0, {1, 2, 3, 13, 14, 18, 19, 20, 24, 24, 31, 31, 8});
        s.players.river[1][0] = mahcu::river_pack_discard(31, false, false);
        s.players.discard_counts[1] = 1;
        s.legal_action_mask[mahcu::kActionPon] = 1;
        s.legal_action_mask[mahcu::kActionPass] = 1;
        s.players.legal_action_mask[0][mahcu::kActionPon] = 1;
        s.players.legal_action_mask[0][mahcu::kActionPass] = 1;
    }
    // Game 3: Chi-L with suji-kuikae forbidding 5m(4) + pure Tanyao 1-shanten (0.6F).
    {
        auto& s = h_states[3];
        s.current_player = 0;
        s.round.dealer = 0;
        s.round.last_player = 3;
        s.round.target = 1;
        set_hand(s, 0, {2, 3, 4, 10, 11, 12, 13, 14, 20, 21, 23, 24, 24});
        s.players.river[3][0] = mahcu::river_pack_discard(1, false, false);
        s.players.discard_counts[3] = 1;
        s.legal_action_mask[mahcu::kActionChiL] = 1;
        s.legal_action_mask[mahcu::kActionPass] = 1;
        s.players.legal_action_mask[0][mahcu::kActionChiL] = 1;
        s.players.legal_action_mask[0][mahcu::kActionPass] = 1;
    }
    // Game 4: Simultaneous Pon + ChiRRed (red 0m=34 in hand) -> tests SWAR red-5 hand unpack parity!
    {
        auto& s = h_states[4];
        s.current_player = 0;
        s.round.dealer = 1;
        s.round.last_player = 3;
        s.round.target = 5;  // 6m
        set_hand(s, 0, {3, 34, 5, 5, 10, 11, 12, 19, 20, 21, 24, 24, 16});
        s.players.river[3][0] = mahcu::river_pack_discard(5, false, false);
        s.players.discard_counts[3] = 1;
        s.legal_action_mask[mahcu::kActionPon] = 1;
        s.legal_action_mask[mahcu::kActionChiRRed] = 1;
        s.legal_action_mask[mahcu::kActionPass] = 1;
        s.players.legal_action_mask[0][mahcu::kActionPon] = 1;
        s.players.legal_action_mask[0][mahcu::kActionChiRRed] = 1;
        s.players.legal_action_mask[0][mahcu::kActionPass] = 1;
    }
    // Game 5: Simultaneous need_win + need_dama (13-tile own_wait_mask) + need_claim (SMEM safety).
    {
        auto& s = h_states[5];
        s.current_player = 0;
        s.round.dealer = 0;
        s.round.last_player = 1;
        s.round.target = 15;  // 7p
        set_hand(s, 0, {1, 2, 3, 12, 13, 14, 19, 20, 23, 24, 25, 15, 15});
        s.players.river[1][0] = mahcu::river_pack_discard(15, false, false);
        s.players.discard_counts[1] = 1;
        s.players.fan[0][0] = 2;
        s.players.fu[0][0] = 30;
        s.legal_action_mask[mahcu::kActionRon] = 1;
        s.legal_action_mask[mahcu::kActionPon] = 1;
        s.legal_action_mask[mahcu::kActionPass] = 1;
        s.players.legal_action_mask[0][mahcu::kActionRon] = 1;
        s.players.legal_action_mask[0][mahcu::kActionPon] = 1;
        s.players.legal_action_mask[0][mahcu::kActionPass] = 1;
    }
    // Game 6: Open-hand tenpai discard -> dama active, riichi_minus_dama == 0, stick_risk == 0.
    {
        auto& s = h_states[6];
        s.current_player = 0;
        s.round.dealer = 0;
        s.players.is_hand_concealed[0] = 0;
        s.players.meld_counts[0] = 1;
        s.players.melds[0][0] = mahcu::meld_make(mahcu::kActionPon, 31, 1);
        set_hand(s, 0, {1, 2, 3, 12, 13, 14, 19, 20, 15, 15, 8});
        s.legal_action_mask[8] = 1;
        s.players.legal_action_mask[0][8] = 1;
    }
    // Game 7: Terminated state -> ALL cols 112..127 must remain strictly 0.
    {
        h_states[7] = h_states[2];
        h_states[7].terminated = true;
    }

    const mahcu::RuleConfig rules{};
    const mahcu::EngineConfig ecfg{};
    mahcu::V72EncodeMeta meta{};

    std::vector<mahcu::u16> h_tok71(static_cast<std::size_t>(kGames) * mahcu::kTokenFloatsV71);
    std::vector<mahcu::u16> h_tok71_pub(static_cast<std::size_t>(kGames) * mahcu::kTokenFloatsV71);
    std::vector<mahcu::u16> ref_tok72(static_cast<std::size_t>(kGames) * mahcu::kTokenFloatsV72);
    std::vector<mahcu::u16> ref_tok72_pub(
        static_cast<std::size_t>(kGames) * mahcu::kTokenFloatsV72
    );
    for (int g = 0; g < kGames; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        mahcu::encode_actor_tokens_v71(
            ts.view,
            h_states[gu],
            rules,
            false,
            h_tok71.data() + gu * mahcu::kTokenFloatsV71,
            nullptr
        );
        mahcu::encode_actor_tokens_v71(
            ts.view,
            h_states[gu],
            rules,
            true,
            h_tok71_pub.data() + gu * mahcu::kTokenFloatsV71,
            nullptr
        );
        mahcu::encode_actor_tokens_v72(
            ts.view,
            h_states[gu],
            rules,
            meta,
            false,
            ref_tok72.data() + gu * mahcu::kTokenFloatsV72,
            nullptr
        );
        mahcu::encode_actor_tokens_v72(
            ts.view,
            h_states[gu],
            rules,
            meta,
            true,
            ref_tok72_pub.data() + gu * mahcu::kTokenFloatsV72,
            nullptr
        );
    }

    // 1. GPU State path bit-exact parity (both actor view and public_view == true).
    DevBuf<mahcu::State> d_states(kGames);
    DevBuf<mahcu::u16> d_tok71(h_tok71.size());
    DevBuf<mahcu::u16> d_tok72(ref_tok72.size());
    DevBuf<mahcu::u32> d_ev(static_cast<std::size_t>(kGames) * mahcu::kMaxEventsV72);
    DevBuf<mahcu::i32> d_ev_len(kGames);
    d_states.copy_from(h_states);
    d_tok71.copy_from(h_tok71);

    mahcu::cuda_detail::PacketV72Config cfg{kGames, rules, meta};
    cfg.tables = dev_tables;
    mahcu::cuda_detail::PacketV72PublicViews pviews{
        d_tok71.ptr,
        d_tok72.ptr,
        d_ev.ptr,
        d_ev_len.ptr
    };
    mahcu::cuda_detail::launch_packet_v72_public_state(d_states.ptr, cfg, pviews, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto gpu_state_tok72 = d_tok72.copy_to();
    int state_err = 0;
    for (std::size_t i = 0U; i < ref_tok72.size(); ++i) {
        if (gpu_state_tok72[i] != ref_tok72[i]) {
            if (state_err < 8) {
                const std::size_t g = i / mahcu::kTokenFloatsV72;
                const std::size_t rem = i % mahcu::kTokenFloatsV72;
                ADD_FAILURE() << "Stage2B+ State mismatch g=" << g
                              << " r=" << (rem / mahcu::kTokenWidthV72)
                              << " c=" << (rem % mahcu::kTokenWidthV72) << " got=0x" << std::hex
                              << gpu_state_tok72[i] << " ref=0x" << ref_tok72[i] << std::dec;
            }
            ++state_err;
        }
    }
    EXPECT_EQ(state_err, 0);

    // Public view zero check on GPU State path.
    d_tok71.copy_from(h_tok71_pub);
    mahcu::cuda_detail::launch_packet_v72_public_state(d_states.ptr, cfg, pviews, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto gpu_pub_tok72 = d_tok72.copy_to();
    EXPECT_EQ(gpu_pub_tok72, ref_tok72_pub);
    for (int g = 0; g < kGames; ++g) {
        const auto base = static_cast<std::size_t>(g) * mahcu::kTokenFloatsV72;
        for (int r = 0; r < mahcu::kTokenCountV72; ++r) {
            for (int c = 112; c < mahcu::kTokenWidthV72; ++c) {
                EXPECT_EQ(
                    gpu_pub_tok72[base + static_cast<std::size_t>(r * mahcu::kTokenWidthV72 + c)],
                    0U
                ) << "pub_view non-zero g="
                  << g << " r=" << r << " c=" << c;
            }
        }
    }

    // 2. GPU FastBatch path bit-exact parity across all 8 Stage 2B+ states!
    mahcu::CudaBatch batch(ts.view, ecfg, kGames, 72888ULL, false);
    batch.upload_states_async(h_states.data(), kGames, nullptr);
    DevBuf<mahcu::u16> df_t71(h_tok71.size());
    DevBuf<mahcu::u16> df_t72(ref_tok72.size());
    DevBuf<mahcu::i8> df_desc(static_cast<std::size_t>(kGames) * 125U * 16U);
    mahcu::PacketV72DenseViews dv{};
    dv.tok_v71_bf16 = df_t71.ptr;
    dv.desc_i8 = df_desc.ptr;
    dv.tok_v72_pub_bf16 = df_t72.ptr;
    batch.encode_packet_v72_dense_async(dv, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto gpu_fast_tok72 = df_t72.copy_to();
    int fast_err = 0;
    for (std::size_t i = 0U; i < ref_tok72.size(); ++i) {
        if (gpu_fast_tok72[i] != ref_tok72[i]) {
            if (fast_err < 8) {
                const std::size_t g = i / mahcu::kTokenFloatsV72;
                const std::size_t rem = i % mahcu::kTokenFloatsV72;
                ADD_FAILURE() << "Stage2B+ FastBatch mismatch g=" << g
                              << " r=" << (rem / mahcu::kTokenWidthV72)
                              << " c=" << (rem % mahcu::kTokenWidthV72) << " got=0x" << std::hex
                              << gpu_fast_tok72[i] << " ref=0x" << ref_tok72[i] << std::dec;
            }
            ++fast_err;
        }
    }
    EXPECT_EQ(fast_err, 0);

    // 3. Semantic spot-checks directly on GPU FastBatch output!
    auto g_at = [&](int g, int r, int c) -> float {
        return mahcu::v72_detail::bf16_bits_to_float(
            gpu_fast_tok72
                [static_cast<std::size_t>(g) * mahcu::kTokenFloatsV72 +
                 static_cast<std::size_t>(r * mahcu::kTokenWidthV72 + c)]
        );
    };
    EXPECT_NEAR(g_at(0, 30, 117), 1.0F / 6.0F, 1.0e-2F);
    EXPECT_NEAR(g_at(0, 30, 120), 2.0F / 3.0F, 1.0e-2F);
    EXPECT_GT(g_at(0, 30, 122), g_at(0, 30, 121));
    EXPECT_FLOAT_EQ(g_at(1, 30, 119), 1.0F);
    EXPECT_FLOAT_EQ(g_at(1, 38, 124), 1.0F);
    EXPECT_FLOAT_EQ(g_at(1, 37, 114), 1.0F);
    EXPECT_FLOAT_EQ(g_at(2, 34, 116), 0.5F);
    EXPECT_FLOAT_EQ(g_at(2, 34, 117), 0.25F);
    EXPECT_FLOAT_EQ(g_at(2, 34, 118), 1.0F);
    EXPECT_FLOAT_EQ(g_at(2, 8, 123), 1.0F);
    EXPECT_FLOAT_EQ(g_at(2, 38, 125), 1.0F);
    EXPECT_NEAR(g_at(3, 34, 121), 0.6F, 1.0e-2F);
    EXPECT_FLOAT_EQ(g_at(3, 4, 124), 0.0F);
    EXPECT_FLOAT_EQ(g_at(6, 8, 117), 0.0F);
    EXPECT_FLOAT_EQ(g_at(6, 8, 120), 0.0F);
    for (int r = 0; r < mahcu::kTokenCountV72; ++r) {
        for (int c = 112; c < mahcu::kTokenWidthV72; ++c) {
            EXPECT_FLOAT_EQ(g_at(7, r, c), 0.0F) << "terminated non-zero r=" << r << " c=" << c;
        }
    }
}

}  // namespace
