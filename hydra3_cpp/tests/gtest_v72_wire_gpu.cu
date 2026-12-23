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
#include "mahcu/packet_v73.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/token_wire_v72.hpp"
#include "mahcu/v73_wire_features.hpp"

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

TEST(V72WireGpu, V73WireExtCandFeatReadingTargetsAndS3Equivariance) {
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

    auto set_hand_v73 = [&ts](mahcu::State& s, int p, const std::vector<int>& tiles37) {
        std::memset(s.players.hand[p], 0, sizeof(s.players.hand[p]));
        std::memset(s.players.hand_with_red[p], 0, sizeof(s.players.hand_with_red[p]));
        std::memset(s.players.can_win[p], 0, sizeof(s.players.can_win[p]));
        for (int t : tiles37) {
            ++s.players.hand_with_red[p][t];
            ++s.players.hand[p][mahcu::to_tile_type(t)];
        }
        mahcu::hand_can_win_all(ts.view, s.players.hand_with_red[p], s.players.can_win[p]);
    };
    auto bf_to_f = [](mahcu::u16 b) -> float {
        return mahcu::v72_detail::bf16_bits_to_float(b);
    };
    auto f_to_bf = [](float v) -> mahcu::u16 {
        return mahcu::token_wire_detail::float_to_bfloat16_bits(v);
    };
    auto perm_face34 = [](int f, const int perm[3]) -> int {
        return (f >= 0 && f < 27) ? (perm[f / 9] * 9 + (f % 9)) : f;
    };
    auto perm_tile37 = [](int t, const int perm[3]) -> int {
        if (t >= 0 && t < 27) {
            return perm[t / 9] * 9 + (t % 9);
        }
        if (t >= 34 && t <= 36) {
            return 34 + perm[t - 34];
        }
        return t;
    };
    auto perm_action_id = [&](int act, const int perm[3]) -> int {
        if (act >= 0 && act < mahcu::kTileTypesWithRed) {
            return perm_tile37(act, perm);
        }
        if (act >= mahcu::kTileTypesWithRed && act < mahcu::kActionTsumogiri) {
            return mahcu::kTileTypesWithRed + perm_face34(act - mahcu::kTileTypesWithRed, perm);
        }
        if (act >= mahcu::kActionRiichiDiscardFirst && act < mahcu::kActionRiichiTsumogiri) {
            return mahcu::kActionRiichiDiscardFirst +
                perm_tile37(act - mahcu::kActionRiichiDiscardFirst, perm);
        }
        return act;
    };
    auto permute_state_s3 = [&](const mahcu::State& src, const int perm[3]) -> mahcu::State {
        mahcu::State dst = src;
        if (src.round.target >= 0 && src.round.target < mahcu::kTileTypesWithRed) {
            dst.round.target = static_cast<mahcu::i8>(perm_tile37(src.round.target, perm));
        }
        if (src.round.last_draw >= 0 && src.round.last_draw < mahcu::kTileTypesWithRed) {
            dst.round.last_draw = static_cast<mahcu::i8>(perm_tile37(src.round.last_draw, perm));
        }
        for (int i = 0; i < mahcu::kPhysicalTiles; ++i) {
            if (src.round.deck[i] >= 0 && src.round.deck[i] < mahcu::kTileTypesWithRed) {
                dst.round.deck[i] = static_cast<mahcu::i8>(perm_tile37(src.round.deck[i], perm));
            }
        }
        for (int d = 0; d < mahcu::kMaxDoraIndicators; ++d) {
            if (src.round.dora_indicators[d] >= 0) {
                dst.round.dora_indicators[d] =
                    static_cast<mahcu::i8>(perm_tile37(src.round.dora_indicators[d], perm));
            }
            if (src.round.ura_dora_indicators[d] >= 0) {
                dst.round.ura_dora_indicators[d] =
                    static_cast<mahcu::i8>(perm_tile37(src.round.ura_dora_indicators[d], perm));
            }
        }
        const int rstep = mahcu::clamp_int(
            static_cast<int>(src.round.round_step),
            0,
            mahcu::kActionHistoryLength
        );
        for (int stp = 0; stp < rstep; ++stp) {
            const int act = static_cast<int>(src.round.action_history[1][stp]) & 0x7F;
            dst.round.action_history[1][stp] = static_cast<mahcu::i8>(perm_action_id(act, perm));
        }
        for (int p = 0; p < mahcu::kPlayers; ++p) {
            std::memset(dst.players.hand[p], 0, sizeof(dst.players.hand[p]));
            std::memset(dst.players.hand_with_red[p], 0, sizeof(dst.players.hand_with_red[p]));
            std::memset(dst.players.can_win[p], 0, sizeof(dst.players.can_win[p]));
            std::memset(
                dst.players.legal_action_mask[p],
                0,
                sizeof(dst.players.legal_action_mask[p])
            );
            for (int f = 0; f < mahcu::kTileTypes; ++f) {
                dst.players.hand[p][perm_face34(f, perm)] = src.players.hand[p][f];
                dst.players.can_win[p][perm_face34(f, perm)] = src.players.can_win[p][f];
            }
            for (int t = 0; t < mahcu::kTileTypesWithRed; ++t) {
                dst.players.hand_with_red[p][perm_tile37(t, perm)] =
                    src.players.hand_with_red[p][t];
            }
            for (int a = 0; a < mahcu::kMaxActions; ++a) {
                if (src.players.legal_action_mask[p][a] != 0U) {
                    dst.players.legal_action_mask[p][perm_action_id(a, perm)] =
                        src.players.legal_action_mask[p][a];
                }
            }
            const int dc = static_cast<int>(src.players.discard_counts[p]);
            for (int s = 0; s < dc && s < mahcu::kMaxRiverTiles; ++s) {
                const mahcu::u16 rv = src.players.river[p][s];
                const int rt = mahcu::river_tile(rv);
                if (rt >= 0) {
                    dst.players.river[p][s] = static_cast<mahcu::u16>(
                        (rv & static_cast<mahcu::u16>(~mahcu::kRiverTileMask)) |
                        (static_cast<mahcu::u16>(perm_tile37(rt, perm)) & mahcu::kRiverTileMask)
                    );
                }
            }
            const int mc = static_cast<int>(src.players.meld_counts[p]);
            for (int m = 0; m < mc && m < mahcu::kMaxMelds; ++m) {
                const mahcu::u16 mw = src.players.melds[p][m];
                if (!mahcu::meld_is_empty(mw)) {
                    const int ma = perm_action_id(mahcu::meld_action(mw), perm);
                    dst.players.melds[p][m] = mahcu::meld_make(
                        ma,
                        perm_tile37(mahcu::meld_target_tile(mw), perm),
                        mahcu::meld_src(mw)
                    );
                }
            }
        }
        std::memset(dst.legal_action_mask, 0, sizeof(dst.legal_action_mask));
        for (int a = 0; a < mahcu::kMaxActions; ++a) {
            if (src.legal_action_mask[a] != 0U) {
                dst.legal_action_mask[perm_action_id(a, perm)] = src.legal_action_mask[a];
            }
        }
        return dst;
    };

    // CPU reference for v7.3 tok_ext [39, 16], cand_feat [125, 16], ReadingTarget [3, 8] / [34, 3],
    // and Option S3-C tok_pub sanitization built directly on mahcu/v73_wire_features.hpp.
    auto compute_v73_cpu_ref = [&](const mahcu::State& st,
                                   const mahcu::RuleConfig& rules,
                                   const mahcu::V72EncodeMeta& meta,
                                   int max_events,
                                   bool enable_s3,
                                   std::vector<mahcu::u16>& ref_tok72,
                                   std::vector<mahcu::u16>& ref_ext,
                                   std::vector<mahcu::u16>& ref_cf_dense,
                                   std::vector<float>& ref_ropp,
                                   std::vector<float>& ref_rtile,
                                   std::vector<mahcu::u32>& ref_ev96,
                                   int& ref_ev_len,
                                   std::vector<mahcu::i8>& ref_desc_dense) {
        ref_tok72.assign(mahcu::kTokenFloatsV72, 0U);
        ref_ext.assign(
            static_cast<std::size_t>(mahcu::kTokenCountV72) *
                static_cast<std::size_t>(mahcu::cuda_detail::kV73TokExtCols),
            0U
        );
        ref_cf_dense.assign(
            static_cast<std::size_t>(mahcu::kNumActionsV71) *
                static_cast<std::size_t>(mahcu::cuda_detail::kV73CandFeatCols),
            0U
        );
        ref_ropp.assign(3U * 8U, 0.0F);
        ref_rtile.assign(34U * 3U, 0.0F);
        ref_ev96.assign(static_cast<std::size_t>(max_events), 0U);
        ref_desc_dense.assign(static_cast<std::size_t>(mahcu::kNumActionsV71) * 16U, -1);

        mahcu::ShantenOutV71 sh{};
        mahcu::encode_actor_tokens_v72(ts.view, st, rules, meta, false, ref_tok72.data(), &sh);

        if (max_events == mahcu::kMaxEventsV73) {
            mahcu::PublicEventV72 ev_tmp[mahcu::kMaxEventsV73]{};
            ref_ev_len = mahcu::encode_public_events_v73(st, ev_tmp);
            std::memcpy(
                ref_ev96.data(),
                ev_tmp,
                static_cast<std::size_t>(mahcu::kMaxEventsV73) * sizeof(mahcu::u32)
            );
        } else {
            mahcu::PublicEventV72 ev_tmp[mahcu::kMaxEventsV72]{};
            ref_ev_len = mahcu::encode_public_events_v72(st, ev_tmp);
            std::memcpy(
                ref_ev96.data(),
                ev_tmp,
                static_cast<std::size_t>(mahcu::kMaxEventsV72) * sizeof(mahcu::u32)
            );
        }

        mahcu::i8 comp_desc[mahcu::kNumActionsV71 * 16];
        const int lc =
            mahcu::encode_action_descriptors_v71(st, sh.riichi_tenpai_mask, nullptr, comp_desc);
        for (int k = 0; k < lc; ++k) {
            const int act_id = static_cast<int>(static_cast<mahcu::u8>(comp_desc[k * 16]));
            if (act_id >= 0 && act_id < mahcu::kNumActionsV71) {
                std::memcpy(
                    ref_desc_dense.data() + static_cast<std::size_t>(act_id) * 16U,
                    comp_desc + static_cast<std::size_t>(k) * 16U,
                    16U
                );
            }
        }

        auto put_ext = [&](int r, int c, float v) {
            ref_ext[static_cast<std::size_t>(r * 16 + c)] = f_to_bf(v);
        };
        auto clamp01 = [](float x) {
            return std::min(1.0F, std::max(0.0F, x));
        };
        auto d4 = [&](int dist) {
            return clamp01(static_cast<float>(4 - dist) * 0.25F);
        };
        auto d6 = [&](mahcu::u8 dist) {
            return clamp01(static_cast<float>(6 - static_cast<int>(dist)) / 6.0F);
        };

        const int actor = mahcu::clamp_int(static_cast<int>(st.current_player), 0, 3);
        const int dealer = mahcu::clamp_int(static_cast<int>(st.round.dealer), 0, 3);
        const int round_idx = static_cast<int>(st.round.round);
        const int round_wind = (round_idx / 4) & 3;
        const int rlim = static_cast<int>(st.round.round_limit);
        const int actor_sw = static_cast<int>(st.round.seat_wind[actor]) & 3;
        const int actor_mc =
            mahcu::clamp_int(static_cast<int>(st.players.meld_counts[actor]), 0, 4);
        const bool actor_conc = (st.players.is_hand_concealed[actor] != 0);
        const bool actor_rii = (st.players.riichi[actor] != 0);
        const bool active = (st.terminated == 0 && st.truncated == 0);
        const int target = static_cast<int>(st.round.target);
        const int wall_rem = mahcu::clamp_int(
            static_cast<int>(st.round.next_deck_ix) - static_cast<int>(st.round.last_deck_ix) + 1,
            0,
            70
        );
        const int next_draw_seat = (target >= 0 && st.round.last_player >= 0)
            ? ((static_cast<int>(st.round.last_player) + 1) & 3)
            : ((actor + 1) & 3);
        const int hero_draws_left = (wall_rem + 3 - ((actor - next_draw_seat) & 3)) / 4;
        const int n_dora = mahcu::clamp_int(1 + static_cast<int>(st.round.n_kan_doras), 1, 5);
        const int rstep =
            mahcu::clamp_int(static_cast<int>(st.round.round_step), 0, mahcu::kActionHistoryLength);

        int seen[34] = {};
        mahcu::u32 pub_red_mask = 0U;
        mahcu::u64 dora_mask = 0ULL;
        mahcu::i8 omote_dora[34] = {};
        for (int d = 0; d < n_dora; ++d) {
            const int di = static_cast<int>(st.round.dora_indicators[d]);
            if (di >= 0 && di < mahcu::kTileTypesWithRed) {
                const int dif = mahcu::to_tile_type(di);
                ++seen[dif];
                if (rules.use_red_fives && mahcu::is_red_tile(di) && dif < 27) {
                    pub_red_mask |= 1U << static_cast<mahcu::u32>(dif / 9);
                }
                const int df = mahcu::v72_detail::dora_next_face(dif);
                dora_mask |= 1ULL << static_cast<mahcu::u32>(df);
                ++omote_dora[df];
            }
        }

        int r_idx[4] = {
            static_cast<int>(st.players.discard_counts[0]),
            static_cast<int>(st.players.discard_counts[1]),
            static_cast<int>(st.players.discard_counts[2]),
            static_cast<int>(st.players.discard_counts[3])
        };
        mahcu::u32 passed_done = 0U;
        mahcu::u64 passed_mask[3] = {0ULL, 0ULL, 0ULL};
        mahcu::u64 seen_discs = 0ULL;
        mahcu::u64 post_rii_disc[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        mahcu::u8 seen_call[4] = {};
        mahcu::u8 streak_done[4] = {};
        int pc_tsumo_streak[4] = {};
        int first_pr_slot[4] = {999, 999, 999, 999};
        bool found_hist_rii = false;
        const bool claim_disc_win =
            (target >= 0 && !st.round.kan_declared && st.round.last_player >= 0 &&
             st.round.last_player < 4);
        const int claim_last_p = claim_disc_win ? static_cast<int>(st.round.last_player) : -1;
        const int claim_dist_actor = claim_disc_win ? ((actor - claim_last_p) & 3) : 0;
        for (int stp = rstep - 1; stp >= 0; --stp) {
            const int a = static_cast<int>(st.round.action_history[0][stp]);
            if (a < 0 || a >= 4) {
                continue;
            }
            const int act = static_cast<int>(st.round.action_history[1][stp]) & 0x7F;
            const int tg = static_cast<int>(st.round.action_history[2][stp]);
            const bool is_disc =
                (act >= 0 && act < mahcu::kTileTypesWithRed) || act == mahcu::kActionTsumogiri;
            const bool is_call = (act >= mahcu::kActionPon && act <= mahcu::kActionChiRRed) ||
                mahcu::is_self_kan_action(act);
            if (is_disc) {
                int tile = -1;
                bool is_tsumo = (tg == 1 || act == mahcu::kActionTsumogiri);
                if (r_idx[a] > 0) {
                    --r_idx[a];
                    if (r_idx[a] < mahcu::kMaxRiverTiles) {
                        const mahcu::u16 rv = st.players.river[a][r_idx[a]];
                        tile = mahcu::river_tile(rv);
                        if (tile >= 0) {
                            is_tsumo = mahcu::river_is_tsumogiri(rv);
                        }
                    }
                }
                if (tile < 0 && act >= 0 && act < mahcu::kTileTypesWithRed) {
                    tile = act;
                }
                const bool is_live_claim_disc =
                    claim_disc_win && (stp == rstep - 1) && (a == claim_last_p);
                if (a != actor) {
                    passed_done |= 1U << static_cast<mahcu::u32>((a - actor + 3) & 3);
                }
                if (tile >= 0 && tile < mahcu::kTileTypesWithRed) {
                    const mahcu::u64 fbit = 1ULL
                        << static_cast<mahcu::u32>(mahcu::to_tile_type(tile));
                    for (int o = 0; o < 3; ++o) {
                        if (((passed_done >> static_cast<mahcu::u32>(o)) & 1U) == 0U) {
                            if (is_live_claim_disc) {
                                const int op = (actor + 1 + o) & 3;
                                const int dop = (op - claim_last_p) & 3;
                                if (dop > 0 && dop < claim_dist_actor) {
                                    passed_mask[o] |= fbit;
                                }
                            } else {
                                passed_mask[o] |= fbit;
                            }
                        }
                    }
                    if (!is_live_claim_disc) {
                        seen_discs |= fbit;
                    }
                    if (seen_call[a] == 0U) {
                        if (is_tsumo) {
                            if (streak_done[a] == 0U) {
                                ++pc_tsumo_streak[a];
                            }
                        } else {
                            streak_done[a] = 1U;
                        }
                    }
                }
            } else if (is_call) {
                if (a != actor) {
                    passed_done |= 1U << static_cast<mahcu::u32>((a - actor + 3) & 3);
                }
                seen_call[a] = 1U;
                streak_done[a] = 1U;
            } else if (act == mahcu::kActionRiichi) {
                if (post_rii_disc[a] == 0ULL) {
                    post_rii_disc[a] = seen_discs;
                }
                found_hist_rii = true;
                for (int q = 0; q < 4; ++q) {
                    first_pr_slot[q] = r_idx[q] + ((q == a) ? 1 : 0);
                }
            }
        }
        if (!found_hist_rii) {
            int best_rt = 999;
            int best_off = 4;
            for (int off = 0; off < 4; ++off) {
                const int p = (dealer + off) & 3;
                const int dc = static_cast<int>(st.players.discard_counts[p]);
                for (int s = 0; s < dc && s < mahcu::kMaxRiverTiles; ++s) {
                    if (mahcu::river_is_riichi(st.players.river[p][s])) {
                        if (s < best_rt) {
                            best_rt = s;
                            best_off = off;
                        }
                        break;
                    }
                }
            }
            if (best_rt < 999) {
                for (int off = 0; off < 4; ++off) {
                    const int p = (dealer + off) & 3;
                    first_pr_slot[p] = (off > best_off) ? best_rt : (best_rt + 1);
                }
            }
        }

        int open_mc[4] = {};
        mahcu::u64 own_disc_mask[4] = {};
        int suit_disc_cnt[4][4] = {};
        int riichi_disc_slot[4] = {-1, -1, -1, -1};
        int seat_pr_push[4] = {};
        for (int p = 0; p < 4; ++p) {
            const int mcp = static_cast<int>(st.players.meld_counts[p]);
            for (int m = 0; m < mcp && m < 4; ++m) {
                const mahcu::u16 mw = st.players.melds[p][m];
                if (mahcu::meld_is_empty(mw)) {
                    continue;
                }
                if (!mahcu::meld_is_closed_kan(mw)) {
                    ++open_mc[p];
                }
                const int tf = mahcu::meld_target_type(mw);
                if (mahcu::meld_is_chi(mw)) {
                    const int lo =
                        mahcu::clamp_int(tf - mahcu::chi_index(mahcu::meld_action(mw)), 0, 31);
                    ++seen[lo];
                    ++seen[lo + 1];
                    ++seen[lo + 2];
                } else if (tf >= 0 && tf < 34) {
                    seen[tf] += mahcu::meld_is_kan(mw) ? 4 : 3;
                }
                if (rules.use_red_fives && mahcu::meld_contains_red(mw) && tf >= 0 && tf < 27) {
                    pub_red_mask |= 1U << static_cast<mahcu::u32>(tf / 9);
                }
            }
            if (open_mc[p] == 0) {
                pc_tsumo_streak[p] = 0;
            }
            const int dcp = static_cast<int>(st.players.discard_counts[p]);
            for (int s = 0; s < dcp && s < mahcu::kMaxRiverTiles; ++s) {
                const mahcu::u16 rv = st.players.river[p][s];
                const int tile = mahcu::river_tile(rv);
                if (tile < 0) {
                    continue;
                }
                const int f = mahcu::to_tile_type(tile);
                if (rv != mahcu::kEmptyRiver && !mahcu::river_is_called_away(rv) && tile < 37) {
                    ++seen[f];
                    if (rules.use_red_fives && mahcu::is_red_tile(tile) && f < 27) {
                        pub_red_mask |= 1U << static_cast<mahcu::u32>(f / 9);
                    }
                }
                own_disc_mask[p] |= 1ULL << static_cast<mahcu::u32>(f);
                ++suit_disc_cnt[p][f < 27 ? (f / 9) : 3];
                if (mahcu::river_is_riichi(rv)) {
                    riichi_disc_slot[p] = s;
                }
                if (s >= first_pr_slot[p] && !mahcu::river_is_tsumogiri(rv)) {
                    ++seat_pr_push[p];
                }
            }
        }
        for (int f = 0; f < 34; ++f) {
            seen[f] = mahcu::clamp_int(seen[f] + static_cast<int>(st.players.hand[actor][f]), 0, 4);
        }
        int live_cnt[34];
        int unseen_total = 0;
        for (int f = 0; f < 34; ++f) {
            live_cnt[f] = mahcu::clamp_int(4 - seen[f], 0, 4);
            unseen_total += live_cnt[f];
        }
        int seat_pc_ted[4] = {};
        mahcu::u8 seat_opened[4] = {};
        for (int stp = 0; stp < rstep; ++stp) {
            const int a = static_cast<int>(st.round.action_history[0][stp]);
            if (a < 0 || a >= 4) {
                continue;
            }
            const int act = static_cast<int>(st.round.action_history[1][stp]) & 0x7F;
            const int tg = static_cast<int>(st.round.action_history[2][stp]);
            if (act >= mahcu::kActionPon && act <= mahcu::kActionChiRRed) {
                seat_opened[a] = 1U;
            } else if (seat_opened[a] != 0U && act >= 0 && act < 37 && tg != 1) {
                ++seat_pc_ted[a];
            }
        }

        mahcu::u64 genbutsu_full[3] = {};
        mahcu::v72_detail::ScoreLadderGrades sl_opp[3] = {};
        bool opp_flush_sig[3] = {};
        int opp_n_suits[3] = {};
        mahcu::u8 opp_tmask[3] = {};
        bool opp_has_hon[3] = {};
        int n_opp_threat = 0;
        int n_opp_1m_or_r = 0;
        bool any_opp_1m = false;
        for (int o = 0; o < 3; ++o) {
            const int op = (actor + 1 + o) & 3;
            genbutsu_full[o] = own_disc_mask[op] |
                (st.players.riichi[op] ? post_rii_disc[op] : 0ULL) | passed_mask[o];
            sl_opp[o] = mahcu::v72_detail::compute_score_ladder(
                st.round.score,
                st.round.init_wind,
                dealer,
                static_cast<int>(st.round.kyotaku),
                static_cast<int>(st.round.honba),
                actor,
                op
            );
            const auto ms_op = mahcu::v73_detail::summarize_melds_v73(
                st.players.melds[op],
                static_cast<int>(st.players.meld_counts[op]),
                round_wind,
                static_cast<int>(st.round.seat_wind[op]) & 3,
                omote_dora,
                rules.use_red_fives
            );
            const bool is_r = (st.players.riichi[op] != 0);
            const int omc = open_mc[op];
            if (is_r || omc >= 2) {
                ++n_opp_threat;
            }
            if (is_r || omc >= 1) {
                ++n_opp_1m_or_r;
            }
            if (!is_r && omc == 1) {
                any_opp_1m = true;
            }
            const int ns = __builtin_popcount(ms_op.suit_mask & 7U);
            opp_n_suits[o] = ns;
            opp_has_hon[o] = ms_op.has_honor;
            const int dcp = static_cast<int>(st.players.discard_counts[op]);
            const int sd_tot = suit_disc_cnt[op][0] + suit_disc_cnt[op][1] + suit_disc_cnt[op][2];
            float osr = 0.0F;
            mahcu::u8 tm = 0U;
            if (ns == 1) {
                tm = static_cast<mahcu::u8>(ms_op.suit_mask & 7U);
                const int ts_s =
                    ((ms_op.suit_mask & 1U) != 0U) ? 0 : (((ms_op.suit_mask & 2U) != 0U) ? 1 : 2);
                if (dcp > 0) {
                    osr = static_cast<float>(sd_tot - suit_disc_cnt[op][ts_s]) /
                        static_cast<float>(dcp);
                }
            } else if (ns == 0) {
                const int msd = std::min(
                    suit_disc_cnt[op][0],
                    std::min(suit_disc_cnt[op][1], suit_disc_cnt[op][2])
                );
                tm = static_cast<mahcu::u8>(
                    ((suit_disc_cnt[op][0] == msd) ? 1U : 0U) |
                    ((suit_disc_cnt[op][1] == msd) ? 2U : 0U) |
                    ((suit_disc_cnt[op][2] == msd) ? 4U : 0U)
                );
                if (dcp > 0) {
                    osr = static_cast<float>(sd_tot - msd) / static_cast<float>(dcp);
                }
            }
            opp_tmask[o] = tm;
            const bool flush_s = (omc >= 1 && ns <= 1 && (omc >= 2 || osr >= 0.65F));
            opp_flush_sig[o] = flush_s;
            int min_h = 0;
            if (omc >= 1) {
                const int yf = (flush_s && !ms_op.has_honor && ns == 1)
                    ? 5
                    : (flush_s ? 2 : ((ms_op.yakuhai_han == 0) ? 1 : 0));
                min_h = ms_op.meld_omote_dora + ms_op.meld_aka + ms_op.yakuhai_han + yf;
            } else if (is_r) {
                min_h = 1 + ms_op.meld_omote_dora + ms_op.meld_aka;
            }
            const float spd = is_r
                ? 1.0F
                : ((omc >= 1)
                       ? std::min(
                             0.95F,
                             std::max(
                                 0.0F,
                                 0.22F * static_cast<float>(omc) + 0.03F * static_cast<float>(dcp) +
                                     (pc_tsumo_streak[op] >= 2 ? 0.10F : 0.0F)
                             )
                         )
                       : std::min(
                             0.65F,
                             std::max(0.0F, 0.035F * static_cast<float>(std::max(0, dcp - 4)))
                         ));
            put_ext(35 + o, 0, (!is_r && omc == 1) ? 1.0F : 0.0F);
            put_ext(35 + o, 1, (is_r || omc >= 1) ? 1.0F : 0.0F);
            put_ext(
                35 + o,
                2,
                std::min(1.5F, static_cast<float>(ms_op.meld_omote_dora + ms_op.meld_aka) * 0.125F)
            );
            put_ext(35 + o, 3, std::min(1.5F, static_cast<float>(min_h) * 0.125F));
            put_ext(35 + o, 4, spd);
            if (active) {
                int gh = 0;
                int shc = 0;
                for (int f = 0; f < 34; ++f) {
                    const int hc = static_cast<int>(st.players.hand[actor][f]);
                    if (hc <= 0) {
                        continue;
                    }
                    if (((genbutsu_full[o] >> static_cast<mahcu::u32>(f)) & 1ULL) != 0ULL) {
                        gh += hc;
                        shc += hc;
                    } else if (
                        mahcu::v73_detail::tile_danger_1opp(f, genbutsu_full[o], seen[f]) <= 0.25F
                    ) {
                        shc += hc;
                    }
                }
                put_ext(35 + o, 5, clamp01(static_cast<float>(gh) / 14.0F));
                put_ext(35 + o, 6, clamp01(static_cast<float>(shc) / 14.0F));
            }
            put_ext(35 + o, 7, flush_s ? 1.0F : 0.0F);
            put_ext(
                35 + o,
                8,
                (omc >= 1 && !ms_op.any_outside && ms_op.yakuhai_han == 0) ? 1.0F : 0.0F
            );
            put_ext(35 + o, 9, (omc >= 1 && ms_op.yakuhai_han >= 1) ? 1.0F : 0.0F);
            put_ext(
                35 + o,
                10,
                (is_r && riichi_disc_slot[op] >= 0 && riichi_disc_slot[op] < 6) ? 1.0F : 0.0F
            );
            put_ext(35 + o, 11, (is_r && riichi_disc_slot[op] >= 12) ? 1.0F : 0.0F);
            put_ext(
                35 + o,
                12,
                (op == dealer && (is_r || omc >= 1 || seat_pr_push[op] >= 1)) ? 1.0F : 0.0F
            );
            put_ext(
                35 + o,
                13,
                (sl_opp[o].passed_by_ron >= 7 || sl_opp[o].passed_by_tsumo >= 7) ? 1.0F : 0.0F
            );
            put_ext(
                35 + o,
                14,
                (sl_opp[o].passed_by_ron >= 8 || sl_opp[o].passed_by_tsumo >= 8) ? 1.0F : 0.0F
            );
            put_ext(35 + o, 15, clamp01(static_cast<float>(seat_pc_ted[op]) / 6.0F));
        }

        float max_d1_arr[34] = {};
        for (int f = 0; f < 34; ++f) {
            const mahcu::u64 fbit = 1ULL << static_cast<mahcu::u32>(f);
            const mahcu::u32 sbit = (f < 27) ? (1U << static_cast<mahcu::u32>(f / 9)) : 0U;
            float md1 = 0.0F;
            float sd1 = 0.0F;
            float fd1 = 0.0F;
            for (int o = 0; o < 3; ++o) {
                const int op = (actor + 1 + o) & 3;
                if (!st.players.riichi[op] && open_mc[op] == 0) {
                    continue;
                }
                const float d_o = mahcu::v73_detail::tile_danger_1opp(f, genbutsu_full[o], seen[f]);
                md1 = std::max(md1, d_o);
                sd1 += d_o;
                if (open_mc[op] >= 1 && opp_flush_sig[o] && d_o > 0.0F) {
                    if (opp_n_suits[o] == 1) {
                        if ((f < 27 && ((static_cast<mahcu::u32>(opp_tmask[o]) & sbit) != 0U)) ||
                            (f >= 27 && opp_has_hon[o])) {
                            fd1 = std::max(fd1, d_o);
                        }
                    } else if (opp_n_suits[o] == 0 && opp_has_hon[o]) {
                        if (f >= 27 ||
                            (f < 27 && ((static_cast<mahcu::u32>(opp_tmask[o]) & sbit) != 0U))) {
                            fd1 = std::max(fd1, 0.75F * d_o);
                        }
                    }
                }
            }
            max_d1_arr[f] = md1;
            if (md1 > 0.0F) {
                float dp = 0.0F;
                if ((dora_mask & fbit) != 0ULL) {
                    dp = 1.0F;
                } else if (f < 27) {
                    const int r = f % 9;
                    if ((r > 0 &&
                         ((dora_mask & (1ULL << static_cast<mahcu::u32>(f - 1))) != 0ULL)) ||
                        (r < 8 &&
                         ((dora_mask & (1ULL << static_cast<mahcu::u32>(f + 1))) != 0ULL))) {
                        dp = 0.5F;
                    }
                }
                if (rules.use_red_fives && mahcu::is_five_type(f) &&
                    ((pub_red_mask >> static_cast<mahcu::u32>(f / 9)) & 1U) == 0U && dp < 0.5F) {
                    dp = 0.5F;
                }
                put_ext(f, 3, md1);
                put_ext(f, 4, clamp01(sd1 / 3.0F));
                put_ext(f, 5, fd1);
                put_ext(f, 6, clamp01(md1 * dp));
            }
        }

        int order[4] = {};
        int hero_rank = 0;
        for (int p = 0; p < 4; ++p) {
            const int rk =
                mahcu::v72_detail::seat_rank_exact(st.round.score, st.round.init_wind, p);
            order[rk] = p;
            if (p == actor) {
                hero_rank = rk;
            }
        }
        auto min_pg = [&](int seat_t) {
            const int o = (seat_t - actor + 3) & 3;
            return std::min(sl_opp[o].by_other_ron, sl_opp[o].by_tsumo);
        };
        const int g_ahead = (hero_rank > 0) ? min_pg(order[hero_rank - 1]) : 0;
        const int g_first = (hero_rank > 0) ? min_pg(order[0]) : 0;
        const int g_esc4 = (hero_rank == 3) ? min_pg(order[2]) : 0;
        const int act_pts = static_cast<int>(st.round.score[actor]) * 100;
        const int s4_pts = static_cast<int>(st.round.score[order[3]]) * 100;
        put_ext(38, 2, clamp01(static_cast<float>(n_opp_1m_or_r) / 3.0F));
        put_ext(38, 3, any_opp_1m ? 1.0F : 0.0F);
        put_ext(38, 9, clamp01(static_cast<float>(g_ahead) / 13.0F));
        put_ext(38, 10, clamp01(static_cast<float>(g_first) / 13.0F));
        put_ext(38, 11, clamp01(static_cast<float>(g_esc4) / 13.0F));
        put_ext(
            38,
            12,
            (hero_rank < 3)
                ? std::min(3.0F, std::max(0.0F, static_cast<float>(act_pts - s4_pts) / 16000.0F))
                : 0.0F
        );
        put_ext(38, 13, (round_idx >= rlim && hero_rank == 0) ? 1.0F : 0.0F);
        put_ext(
            38,
            14,
            (round_idx >= rlim && hero_rank < 3 && (act_pts - s4_pts) <= 12000) ? 1.0F : 0.0F
        );
        put_ext(38, 15, clamp01(static_cast<float>(ref_ev_len) / 96.0F));

        if (active) {
            mahcu::i8 h37[37];
            std::memcpy(h37, st.players.hand_with_red[actor], sizeof(h37));
            const mahcu::u16* cur_melds = st.players.melds[actor];
            const bool is_disc = (target < 0 && !st.round.kan_declared);
            const auto ms_h = mahcu::v73_detail::summarize_melds_v73(
                cur_melds,
                actor_mc,
                round_wind,
                actor_sw,
                omote_dora,
                rules.use_red_fives
            );
            const int hero_dora =
                mahcu::v73_detail::count_hand_omote_dora(h37, omote_dora) + ms_h.meld_omote_dora;
            const int hero_aka =
                mahcu::v73_detail::count_hand_aka(h37, rules.use_red_fives) + ms_h.meld_aka;
            mahcu::YakuDist16V73 hero_yd = mahcu::compute_yaku_dist16_v73(
                h37,
                cur_melds,
                actor_mc,
                actor_conc,
                live_cnt,
                round_wind,
                actor_sw
            );
            const int bsh = is_disc ? static_cast<int>(sh.min_d_sh) : static_cast<int>(sh.full_sh);
            mahcu::clamp_yaku_dist_to_shanten_v73(
                hero_yd,
                ts.view,
                h37,
                cur_melds,
                actor_mc,
                bsh > 0 ? bsh : 0
            );
            put_ext(34, 0, d6(hero_yd.yakuhai));
            put_ext(34, 1, d6(hero_yd.tanyao));
            put_ext(34, 2, d6(hero_yd.pinfu));
            put_ext(34, 3, d6(hero_yd.iipeikou));
            put_ext(34, 4, d6(hero_yd.toitoi));
            put_ext(34, 5, d6(hero_yd.sanankou));
            put_ext(34, 6, d6(hero_yd.sanshoku));
            put_ext(34, 7, d6(hero_yd.ittsu));
            put_ext(34, 8, d6(hero_yd.chanta));
            put_ext(34, 9, d6(hero_yd.junchan));
            put_ext(34, 10, d6(hero_yd.honroutou));
            put_ext(34, 11, d6(hero_yd.honitsu));
            put_ext(34, 12, d6(hero_yd.chinitsu));
            put_ext(34, 13, d6(hero_yd.chiitoi));
            put_ext(34, 14, d6(hero_yd.shousangen));
            put_ext(34, 15, d6(hero_yd.kokushi_yakuman));
            put_ext(38, 4, std::min(2.0F, static_cast<float>(hero_dora + hero_aka) * 0.125F));
            put_ext(38, 5, mahcu::open_yaku_readiness_v73(hero_yd));

            mahcu::CandFeatV73Ctx cf_ctx{};
            const auto cert_rules =
                mahcu::agari_cert_rules_from_rule_config(rules, rlim, mahcu::kTargetScore * 100);
            for (int p = 0; p < 4; ++p) {
                cf_ctx.sctx.scores_pts[p] = static_cast<std::int32_t>(st.round.score[p]) * 100;
                cf_ctx.sctx.init_wind[p] = static_cast<std::uint8_t>(st.round.init_wind[p] & 3);
            }
            cf_ctx.sctx.actor = actor;
            cf_ctx.sctx.dealer = dealer;
            cf_ctx.sctx.round_num = round_idx;
            cf_ctx.sctx.honba = static_cast<int>(st.round.honba);
            cf_ctx.sctx.kyotaku = static_cast<int>(st.round.kyotaku);
            cf_ctx.sctx.live_wall = wall_rem;
            cf_ctx.sctx.unseen_total = unseen_total;
            cf_ctx.sctx.cert_rules = cert_rules;
            cf_ctx.round_wind = round_wind;
            cf_ctx.seat_wind = actor_sw;
            cf_ctx.actor_mc = actor_mc;
            cf_ctx.actor_concealed = actor_conc;
            cf_ctx.actor_riichi = actor_rii;
            cf_ctx.permanent_pass_furiten = (st.players.furiten_by_pass[actor] != 0 && actor_rii);
            cf_ctx.riichi_legal = (st.legal_action_mask[mahcu::kActionRiichi] != 0U);
            cf_ctx.use_red_fives = rules.use_red_fives;
            cf_ctx.single_double_yakuman = rules.enable_single_double_yakuman;
            cf_ctx.base_sh = bsh;
            cf_ctx.base_uk = static_cast<int>(sh.max_best_ukeire);
            cf_ctx.target = target;
            cf_ctx.last_player = static_cast<int>(st.round.last_player);
            cf_ctx.last_draw = static_cast<int>(st.round.last_draw);
            cf_ctx.hero_draws_left = hero_draws_left;
            cf_ctx.n_opp_threat = n_opp_threat;
            cf_ctx.own_river_mask = own_disc_mask[actor];
            cf_ctx.riichi_tenpai_mask = sh.riichi_tenpai_mask;
            mahcu::RyukyokuV72In ry_in{};
            for (int p = 0; p < 4; ++p) {
                ry_in.scores_pts[p] = cf_ctx.sctx.scores_pts[p];
                ry_in.init_wind[p] = cf_ctx.sctx.init_wind[p];
            }
            ry_in.actor = actor;
            ry_in.dealer = dealer;
            ry_in.round_num = round_idx;
            ry_in.cert_rules = cert_rules;
            cf_ctx.ryukyoku = mahcu::compute_v72_ryukyoku_swing(ry_in);

            const bool can_tsumo = (st.legal_action_mask[mahcu::kActionTsumo] != 0U);
            const bool can_ron = (st.legal_action_mask[mahcu::kActionRon] != 0U);
            if (can_ron || can_tsumo) {
                int hero_full[34];
                for (int f = 0; f < 34; ++f) {
                    hero_full[f] = static_cast<int>(st.players.hand[actor][f]);
                }
                mahcu::v72_detail::v72_add_melds_face34(cur_melds, actor_mc, hero_full);
                const int win_face = (target >= 0 && target < mahcu::kTileTypesWithRed)
                    ? mahcu::to_tile_type(target)
                    : -1;
                if (!can_tsumo && win_face >= 0 && win_face < 34) {
                    ++hero_full[win_face];
                }
                int num_omote_dora = 0;
                int obs_ura_k = 0;
                for (int d = 0; d < mahcu::kMaxDoraIndicators; ++d) {
                    const int di = static_cast<int>(st.round.dora_indicators[d]);
                    if (di >= 0 && di < mahcu::kTileTypesWithRed) {
                        ++num_omote_dora;
                        if (actor_rii && rules.enable_ura_dora) {
                            const int ui = static_cast<int>(st.round.ura_dora_indicators[d]);
                            if (ui >= 0 && ui < mahcu::kTileTypesWithRed) {
                                obs_ura_k += hero_full[mahcu::v72_detail::dora_next_face(
                                    mahcu::to_tile_type(ui)
                                )];
                            }
                        }
                    }
                }
                int tot_melds = 0;
                for (int p = 0; p < 4; ++p) {
                    tot_melds += static_cast<int>(st.players.meld_counts[p]);
                }
                mahcu::OfferedWinV72In ow_in{};
                for (int p = 0; p < 4; ++p) {
                    ow_in.scores_pts[p] = cf_ctx.sctx.scores_pts[p];
                    ow_in.init_wind[p] = cf_ctx.sctx.init_wind[p];
                }
                ow_in.actor = actor;
                ow_in.dealer = dealer;
                ow_in.round_num = round_idx;
                ow_in.honba = cf_ctx.sctx.honba;
                ow_in.kyotaku = cf_ctx.sctx.kyotaku;
                ow_in.live_wall = wall_rem;
                ow_in.can_ron = can_ron;
                ow_in.can_tsumo = can_tsumo;
                ow_in.ron_target_seat = static_cast<int>(st.round.last_player);
                ow_in.fan_raw = static_cast<int>(st.players.fan[actor][mahcu::kWinCurrentTile]);
                ow_in.fu_raw = static_cast<int>(st.players.fu[actor][mahcu::kWinCurrentTile]);
                ow_in.obs_ura_k = obs_ura_k;
                ow_in.actor_riichi = actor_rii;
                ow_in.actor_ippatsu = (st.players.ippatsu[actor] != 0);
                ow_in.actor_double_riichi = (st.players.double_riichi[actor] != 0);
                ow_in.after_kan = (st.round.can_after_kan != 0);
                ow_in.robbing_kan = (st.round.kan_declared != 0);
                ow_in.is_haitei = (st.round.is_haitei != 0);
                ow_in.pure_first_turn =
                    ((mahcu::kFirstDrawIndex - static_cast<int>(st.round.next_deck_ix)) <= 4) &&
                    (tot_melds == 0);
                ow_in.pao_active =
                    mahcu::v72_detail::v72_pao_active_from_melds(cur_melds, actor_mc, rules);
                ow_in.num_ura_slots = rules.enable_ura_dora ? num_omote_dora : 0;
                ow_in.cert_rules = cert_rules;
                cf_ctx.offered_win =
                    mahcu::compute_v72_offered_win_features(ow_in, live_cnt, hero_full);
            }

            if (!is_disc && target >= 0 && target < mahcu::kTileTypesWithRed) {
                const int tf = mahcu::to_tile_type(target);
                if (mahcu::stage2b_detail::h37_face_cnt(h37, tf) < 4) {
                    h37[target] = static_cast<mahcu::i8>(h37[target] + 1);
                    mahcu::YakuDist16V73 yd_t = mahcu::compute_yaku_dist16_v73(
                        h37,
                        cur_melds,
                        actor_mc,
                        actor_conc,
                        live_cnt,
                        round_wind,
                        actor_sw
                    );
                    mahcu::clamp_yaku_dist_to_shanten_v73(
                        yd_t,
                        ts.view,
                        h37,
                        cur_melds,
                        actor_mc,
                        -1
                    );
                    h37[target] = static_cast<mahcu::i8>(h37[target] - 1);
                    const int d_hon =
                        std::min(static_cast<int>(yd_t.honitsu), static_cast<int>(yd_t.chinitsu));
                    const int d_ss =
                        std::min(static_cast<int>(yd_t.sanshoku), static_cast<int>(yd_t.ittsu));
                    const int d_ch = std::min(
                        static_cast<int>(yd_t.chanta),
                        std::min(static_cast<int>(yd_t.junchan), static_cast<int>(yd_t.honroutou))
                    );
                    const int d_pf =
                        std::min(static_cast<int>(yd_t.pinfu), static_cast<int>(yd_t.iipeikou));
                    const int est_h = hero_dora + static_cast<int>(omote_dora[tf]) + hero_aka +
                        ((rules.use_red_fives && mahcu::is_red_tile(target)) ? 1 : 0) +
                        mahcu::best_likely_yaku_han_v73(yd_t, actor_conc);
                    put_ext(tf, 7, d4(static_cast<int>(yd_t.tanyao)));
                    put_ext(tf, 8, d4(d_hon));
                    put_ext(tf, 9, d4(static_cast<int>(yd_t.toitoi)));
                    put_ext(tf, 10, d4(d_ss));
                    put_ext(tf, 11, d4(d_ch));
                    put_ext(tf, 12, actor_conc ? d4(d_pf) : 0.0F);
                    put_ext(tf, 13, mahcu::open_yaku_readiness_v73(yd_t));
                    put_ext(tf, 14, std::min(1.5F, static_cast<float>(est_h) * 0.125F));
                }
            } else if (is_disc) {
                bool has_ev = false;
                float best_ev = -2.0F;
                float min_ev = 2.0F;
                for (int f = 0; f < 34; ++f) {
                    if (st.players.hand[actor][f] <= 0) {
                        continue;
                    }
                    const int rm_idx =
                        (mahcu::is_five_type(f) && h37[f] <= 0) ? mahcu::to_red(f) : f;
                    if (h37[rm_idx] <= 0) {
                        continue;
                    }
                    h37[rm_idx] = static_cast<mahcu::i8>(h37[rm_idx] - 1);
                    mahcu::YakuDist16V73 yd = mahcu::compute_yaku_dist16_v73(
                        h37,
                        cur_melds,
                        actor_mc,
                        actor_conc,
                        live_cnt,
                        round_wind,
                        actor_sw
                    );
                    const int psh = static_cast<int>(sh.d_min[f]);
                    mahcu::clamp_yaku_dist_to_shanten_v73(
                        yd,
                        ts.view,
                        h37,
                        cur_melds,
                        actor_mc,
                        psh > 0 ? psh : 0
                    );
                    const int d_hon =
                        std::min(static_cast<int>(yd.honitsu), static_cast<int>(yd.chinitsu));
                    const int d_ss =
                        std::min(static_cast<int>(yd.sanshoku), static_cast<int>(yd.ittsu));
                    const int d_ch = std::min(
                        static_cast<int>(yd.chanta),
                        std::min(static_cast<int>(yd.junchan), static_cast<int>(yd.honroutou))
                    );
                    const int d_pf =
                        std::min(static_cast<int>(yd.pinfu), static_cast<int>(yd.iipeikou));
                    const int est_h =
                        std::max(0, hero_dora - static_cast<int>(omote_dora[f])) +
                        std::max(
                            0,
                            hero_aka - ((rules.use_red_fives && mahcu::is_red_tile(rm_idx)) ? 1 : 0)
                        ) +
                        mahcu::best_likely_yaku_han_v73(yd, actor_conc);
                    put_ext(f, 7, d4(static_cast<int>(yd.tanyao)));
                    put_ext(f, 8, d4(d_hon));
                    put_ext(f, 9, d4(static_cast<int>(yd.toitoi)));
                    put_ext(f, 10, d4(d_ss));
                    put_ext(f, 11, d4(d_ch));
                    put_ext(f, 12, actor_conc ? d4(d_pf) : 0.0F);
                    put_ext(f, 13, mahcu::open_yaku_readiness_v73(yd));
                    put_ext(f, 14, std::min(1.5F, static_cast<float>(est_h) * 0.125F));
                    if (actor_conc && !actor_rii &&
                        ((sh.riichi_tenpai_mask >> static_cast<mahcu::u32>(f)) & 1ULL) != 0ULL) {
                        const mahcu::u64 wm =
                            mahcu::v72_detail::v72_wait_mask_13(ts.view, h37, actor_mc);
                        const bool fur_d =
                            (((sh.disc_tenpai_furiten_mask >> static_cast<mahcu::u32>(f)) & 1ULL) !=
                             0ULL);
                        const auto ev = mahcu::compute_v73_dama_riichi_ev(
                            ts.view,
                            h37,
                            cur_melds,
                            actor_mc,
                            true,
                            wm,
                            live_cnt,
                            round_wind,
                            actor_sw,
                            omote_dora,
                            rules.use_red_fives,
                            rules.enable_single_double_yakuman,
                            cf_ctx.sctx,
                            hero_draws_left,
                            fur_d,
                            n_opp_threat
                        );
                        put_ext(f, 0, ev.delta_ev_rii_minus_dama);
                        put_ext(f, 1, ev.p_win_d);
                        put_ext(f, 2, ev.p_win_r);
                        best_ev = has_ev ? std::max(best_ev, ev.delta_ev_rii_minus_dama)
                                         : ev.delta_ev_rii_minus_dama;
                        min_ev = has_ev ? std::min(min_ev, ev.delta_ev_rii_minus_dama)
                                        : ev.delta_ev_rii_minus_dama;
                        has_ev = true;
                    }
                    h37[rm_idx] = static_cast<mahcu::i8>(h37[rm_idx] + 1);
                }
                if (has_ev) {
                    put_ext(38, 0, best_ev);
                    put_ext(38, 1, (min_ev < -0.02F) ? 1.0F : 0.0F);
                }
            }

            mahcu::u16 m_scr[4];
            float best_ce_by_d[34] = {};
            float best_ce = 0.0F;
            float best_ch = 0.0F;
            float best_cda = 0.0F;
            bool any_cl = false;
            for (int act = 0; act < mahcu::kNumActionsV71; ++act) {
                const mahcu::i8* row = ref_desc_dense.data() + static_cast<std::size_t>(act) * 16U;
                if (row[0] < 0) {
                    continue;
                }
                const auto cfo = mahcu::compute_v73_cand_feat_for_action(
                    ts.view,
                    cf_ctx,
                    static_cast<int>(row[0]),
                    static_cast<int>(row[1]),
                    static_cast<int>(row[3]),
                    static_cast<int>(row[4]),
                    h37,
                    cur_melds,
                    m_scr,
                    live_cnt,
                    omote_dora,
                    max_d1_arr,
                    sh,
                    nullptr,
                    nullptr,
                    nullptr
                );
                mahcu::u16* dst_c = ref_cf_dense.data() + static_cast<std::size_t>(act) * 16U;
                dst_c[0] = f_to_bf(cfo.c0_shanten);
                dst_c[1] = f_to_bf(cfo.c1_d_sh);
                dst_c[2] = f_to_bf(cfo.c2_ukeire);
                dst_c[3] = f_to_bf(cfo.c3_d_uk);
                dst_c[4] = f_to_bf(cfo.c4_yaku_ready_all);
                dst_c[5] = f_to_bf(cfo.c5_han_min);
                dst_c[6] = f_to_bf(cfo.c6_dora);
                dst_c[7] = f_to_bf(cfo.c7_aka);
                dst_c[8] = f_to_bf(cfo.c8_exp_win_pts);
                dst_c[9] = f_to_bf(cfo.c9_waits);
                dst_c[10] = f_to_bf(cfo.c10_furiten);
                dst_c[11] = f_to_bf(cfo.c11_best_disc_safety);
                dst_c[12] = f_to_bf(cfo.c12_menzen_kept);
                dst_c[13] = f_to_bf(cfo.c13_reversal_tier);
                dst_c[14] = f_to_bf(cfo.c14_red5_call);
                dst_c[15] = f_to_bf(cfo.c15_signed_dama_vs_rii_ev);
                if (act == mahcu::kActionPon || act == mahcu::kActionPonRed ||
                    act == mahcu::kActionOpenKan || mahcu::is_chi_action(act)) {
                    any_cl = true;
                    best_ce = std::max(best_ce, cfo.c8_exp_win_pts);
                    best_ch = std::max(best_ch, cfo.c5_han_min);
                    best_cda = std::max(
                        best_cda,
                        std::min(
                            2.0F,
                            static_cast<float>(cfo.post_omote_dora + cfo.post_aka_cnt) * 0.125F
                        )
                    );
                    mahcu::u64 bm = cfo.best_disc_mask;
                    while (bm != 0ULL) {
                        const int bd = mahcu::stage2b_detail::ctz64(bm);
                        bm &= (bm - 1ULL);
                        if (bd >= 0 && bd < 34) {
                            best_ce_by_d[bd] = std::max(best_ce_by_d[bd], cfo.c8_exp_win_pts);
                        }
                    }
                }
            }
            if (any_cl) {
                for (int f = 0; f < 34; ++f) {
                    if (best_ce_by_d[f] > 0.0F) {
                        put_ext(f, 15, best_ce_by_d[f]);
                    }
                }
                put_ext(38, 6, best_ce);
                put_ext(38, 7, best_ch);
                put_ext(38, 8, best_cda);
            }
        }

        // ReadingTarget CPU reference decoded directly from encode_priv_tokens_v72 cols 128..143.
        std::vector<mahcu::u16> ref_priv(mahcu::kPrivTokenFloatsV72, 0U);
        mahcu::encode_priv_tokens_v72(ts.view, st, rules, meta, ref_priv.data());
        constexpr int kP = mahcu::kTokenWidthV72;
        for (int o = 0; o < 3; ++o) {
            const int r = 35 + o;
            const auto base = static_cast<std::size_t>(r * mahcu::kPrivTokenWidthV72 + kP);
            const float sh_f = bf_to_f(ref_priv[base + 0U]);
            const int sh_c = mahcu::clamp_int(static_cast<int>(std::rint(sh_f * 7.0F)), 0, 3);
            ref_ropp[static_cast<std::size_t>(o * 8 + 0)] =
                (bf_to_f(ref_priv[base + 2U]) > 0.5F) ? 1.0F : 0.0F;
            ref_ropp[static_cast<std::size_t>(o * 8 + 1 + sh_c)] = 1.0F;
            ref_ropp[static_cast<std::size_t>(o * 8 + 5)] =
                (bf_to_f(ref_priv[base + 10U]) > 0.5F) ? 1.0F : 0.0F;
            ref_ropp[static_cast<std::size_t>(o * 8 + 6)] = bf_to_f(ref_priv[base + 11U]);
            ref_ropp[static_cast<std::size_t>(o * 8 + 7)] = bf_to_f(ref_priv[base + 12U]);
        }
        for (int f = 0; f < 34; ++f) {
            const auto base = static_cast<std::size_t>(f * mahcu::kPrivTokenWidthV72 + kP);
            ref_rtile[static_cast<std::size_t>(f * 3 + 0)] = bf_to_f(ref_priv[base + 12U]);
            ref_rtile[static_cast<std::size_t>(f * 3 + 1)] =
                (bf_to_f(ref_priv[base + 13U]) > 0.5F) ? 1.0F : 0.0F;
            ref_rtile[static_cast<std::size_t>(f * 3 + 2)] =
                (bf_to_f(ref_priv[base + 14U]) > 0.5F) ? 1.0F : 0.0F;
        }

        if (enable_s3) {
            for (int f = 0; f < 27; ++f) {
                ref_tok72[static_cast<std::size_t>(f * mahcu::kTokenWidthV72 + 95)] = 0U;
            }
            for (int rel = 0; rel < 4; ++rel) {
                mahcu::u16* r =
                    ref_tok72.data() + static_cast<std::size_t>((34 + rel) * mahcu::kTokenWidthV72);
                float vals[3] = {bf_to_f(r[45]), bf_to_f(r[46]), bf_to_f(r[47])};
                std::sort(vals, vals + 3);
                r[45] = f_to_bf(vals[0]);
                r[46] = f_to_bf(vals[1]);
                r[47] = f_to_bf(vals[2]);
                for (int m = 0; m < 4; ++m) {
                    if (bf_to_f(r[65 + m * 6]) > 0.0F) {
                        const int s_idx = mahcu::clamp_int(
                            static_cast<int>(std::rint(bf_to_f(r[66 + m * 6]) * 3.0F)),
                            0,
                            3
                        );
                        if (s_idx < 3) {
                            r[66 + m * 6] = 0x3F00U;
                        }
                    }
                }
            }
        }
    };

    constexpr int kGames = 10;
    const mahcu::RuleConfig rules{};
    const mahcu::EngineConfig ecfg{};
    mahcu::V72EncodeMeta meta{};
    std::vector<mahcu::State> h_states(kGames);
    std::mt19937 rng(20261222);

    // Games 0..3: played mid-round states with diverse Riichi/calls.
    for (int g = 0; g < 4; ++g) {
        mahcu::u8 deck_order[mahcu::kPhysicalTiles];
        for (int i = 0; i < mahcu::kPhysicalTiles; ++i) {
            deck_order[i] = static_cast<mahcu::u8>(i);
        }
        std::shuffle(deck_order, deck_order + mahcu::kPhysicalTiles, rng);
        mahcu::PreparedRound prep{};
        mahcu::prepare_round_assets(ts.view, rules, deck_order, prep);
        auto& st = h_states[static_cast<std::size_t>(g)];
        mahcu::reset_with_dealer(ts.view, st, g & 3, prep, ecfg);
        const int steps = 12 + g * 9;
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
            mahcu::step(ts.view, st, leg[rng() % leg.size()], prep, ecfg);
        }
    }
    for (int g = 4; g < kGames; ++g) {
        mahcu::reset_state(h_states[static_cast<std::size_t>(g)]);
        h_states[static_cast<std::size_t>(g)].round.dora_indicators[0] = 27;
        for (int i = 0; i < mahcu::kPhysicalTiles; ++i) {
            h_states[static_cast<std::size_t>(g)].round.deck[i] = static_cast<mahcu::i8>(i % 34);
        }
    }

    // Game 4: 14 disconnected simples -> clamp_yaku_dist_to_shanten_v73 MUST clamp tanyao > 0!
    {
        auto& s = h_states[4];
        s.current_player = 0;
        s.round.dealer = 0;
        set_hand_v73(s, 0, {1, 1, 3, 5, 7, 10, 12, 14, 16, 19, 21, 23, 25, 25});
        for (int f : {1, 3, 5, 7, 10, 12, 14, 16, 19, 21, 23, 25}) {
            s.legal_action_mask[f] = 1;
            s.players.legal_action_mask[0][f] = 1;
        }
    }
    // Game 5: 14-tile concealed tenpai discard (Dama-vs-Riichi EV in tok_ext + cand_feat).
    {
        auto& s = h_states[5];
        s.current_player = 0;
        s.round.dealer = 1;
        s.round.round = 5;
        set_hand_v73(s, 0, {0, 1, 2, 3, 4, 5, 9, 10, 11, 17, 17, 24, 26, 30});
        set_hand_v73(s, 1, {1, 2, 3, 4, 5, 6, 12, 13, 14, 20, 21, 22, 27});
        s.players.riichi[1] = true;
        s.legal_action_mask[30] = 1;
        s.legal_action_mask[mahcu::kActionRiichi] = 1;
        s.players.legal_action_mask[0][30] = 1;
        s.players.legal_action_mask[0][mahcu::kActionRiichi] = 1;
    }
    // Game 6: 13-tile claim turn (Pon + ChiRRed + Pass) -> target delta=+1 in tok_ext[5, 7..14]!
    {
        auto& s = h_states[6];
        s.current_player = 0;
        s.round.dealer = 1;
        s.round.last_player = 3;
        s.round.target = 5;  // 6m
        set_hand_v73(s, 0, {3, 34, 5, 5, 10, 11, 12, 19, 20, 21, 24, 24, 16});
        set_hand_v73(s, 2, {1, 2, 3, 10, 11, 12, 19, 20, 21, 24, 24, 31, 31});
        s.players.river[3][0] = mahcu::river_pack_discard(5, false, false);
        s.players.discard_counts[3] = 1;
        s.legal_action_mask[mahcu::kActionPon] = 1;
        s.legal_action_mask[mahcu::kActionChiRRed] = 1;
        s.legal_action_mask[mahcu::kActionPass] = 1;
        s.players.legal_action_mask[0][mahcu::kActionPon] = 1;
        s.players.legal_action_mask[0][mahcu::kActionChiRRed] = 1;
        s.players.legal_action_mask[0][mahcu::kActionPass] = 1;
    }
    // Game 7: Trap #4 tied honor meld + Traps #1/#2/#3 S3-C stress state.
    {
        auto& s = h_states[7];
        s.current_player = 0;
        s.round.dealer = 0;
        set_hand_v73(s, 0, {0, 1, 2, 4, 5, 11, 12, 13, 19, 20, 21, 27, 27, 30});
        for (int t : {0, 1, 2, 4, 5, 11, 12, 13, 19, 20, 21, 27, 30}) {
            s.legal_action_mask[t] = 1;
            s.players.legal_action_mask[0][t] = 1;
        }
        s.players.melds[1][0] = mahcu::meld_make(mahcu::kActionPon, 31, 0);  // Pon Haku (honor)
        s.players.meld_counts[1] = 1;
        s.players.is_hand_concealed[1] = false;
        const int sou_discs[4] = {18, 20, 24, 26};
        for (int i = 0; i < 4; ++i) {
            s.players.river[1][i] = mahcu::river_pack_discard(sou_discs[i], false, false);
        }
        s.players.discard_counts[1] = 4;
        s.players.melds[2][0] = mahcu::meld_make(mahcu::kActionPon, 13, 0);  // Pon 5p (suited)
        s.players.meld_counts[2] = 1;
        s.players.is_hand_concealed[2] = false;
        s.players.river[2][0] = mahcu::river_pack_discard(0, false, false);
        s.players.river[2][1] = mahcu::river_pack_discard(18, false, false);
        s.players.discard_counts[2] = 2;
        set_hand_v73(s, 3, {1, 2, 3, 4, 5, 6, 12, 13, 14, 20, 21, 22, 32});
    }
    // Game 8: Long round (> 72 events) exercising T=96 event buffer!
    {
        auto& s = h_states[8];
        s.current_player = 0;
        s.round.dealer = 0;
        set_hand_v73(s, 0, {0, 1, 2, 4, 5, 11, 12, 13, 19, 20, 21, 27, 27, 30});
        s.legal_action_mask[30] = 1;
        s.players.legal_action_mask[0][30] = 1;
        for (int stp = 0; stp < 82; ++stp) {
            const int p = stp & 3;
            const int tile = stp % 34;
            s.round.action_history[0][stp] = static_cast<mahcu::i8>(p);
            s.round.action_history[1][stp] = static_cast<mahcu::i8>(tile);
            s.round.action_history[2][stp] = 0;
            const int slot = static_cast<int>(s.players.discard_counts[p]);
            if (slot < mahcu::kMaxRiverTiles) {
                s.players.river[p][slot] = mahcu::river_pack_discard(tile, false, false);
                s.players.discard_counts[p] = static_cast<mahcu::i8>(slot + 1);
            }
        }
        s.round.round_step = 82;
    }
    // Game 9: Terminated state -> hand-private tok_ext & cand_feat must stay strictly 0.
    {
        h_states[9] = h_states[6];
        h_states[9].terminated = true;
    }

    // Build CPU references for all 10 games.
    std::vector<std::vector<mahcu::u16>> ref_tok72(kGames), ref_ext(kGames), ref_cf(kGames);
    std::vector<std::vector<float>> ref_ropp(kGames), ref_rtile(kGames);
    std::vector<std::vector<mahcu::u32>> ref_ev96(kGames);
    std::vector<int> ref_ev_len(kGames, 0);
    std::vector<mahcu::i8> h_desc_dense(static_cast<std::size_t>(kGames) * 125U * 16U, -1);
    std::vector<mahcu::i8> h_desc_compact;
    std::vector<std::uint32_t> h_offsets(kGames, 0U);
    std::vector<std::uint8_t> h_lc(kGames, 0U);
    for (int g = 0; g < kGames; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        std::vector<mahcu::i8> d_g;
        compute_v73_cpu_ref(
            h_states[gu],
            rules,
            meta,
            mahcu::kMaxEventsV73,
            true,
            ref_tok72[gu],
            ref_ext[gu],
            ref_cf[gu],
            ref_ropp[gu],
            ref_rtile[gu],
            ref_ev96[gu],
            ref_ev_len[gu],
            d_g
        );
        std::memcpy(h_desc_dense.data() + gu * 125U * 16U, d_g.data(), 125U * 16U);
        h_offsets[gu] = static_cast<std::uint32_t>(h_desc_compact.size() / 16U);
        std::uint8_t cnt_g = 0U;
        for (int act = 0; act < mahcu::kNumActionsV71; ++act) {
            if (d_g[static_cast<std::size_t>(act) * 16U] >= 0) {
                h_desc_compact.insert(
                    h_desc_compact.end(),
                    d_g.begin() + static_cast<std::ptrdiff_t>(act * 16),
                    d_g.begin() + static_cast<std::ptrdiff_t>((act + 1) * 16)
                );
                ++cnt_g;
            }
        }
        h_lc[gu] = cnt_g;
    }

    // 1. Verify CudaBatch::encode_packet_v72_dense_async (wire v7, max_events=96, enable_s3_equiv=true)
    {
        mahcu::CudaBatch batch(ts.view, ecfg, kGames, 73001ULL, false);
        batch.upload_states_async(h_states.data(), kGames, nullptr);

        DevBuf<mahcu::u16> d_t71(static_cast<std::size_t>(kGames) * mahcu::kTokenFloatsV71);
        DevBuf<mahcu::u16> d_t72(static_cast<std::size_t>(kGames) * mahcu::kTokenFloatsV72);
        DevBuf<mahcu::u16> d_priv(static_cast<std::size_t>(kGames) * mahcu::kPrivTokenFloatsV72);
        DevBuf<mahcu::i8> d_desc(static_cast<std::size_t>(kGames) * 125U * 16U);
        DevBuf<mahcu::u32> d_ev(static_cast<std::size_t>(kGames) * mahcu::kMaxEventsV73);
        DevBuf<mahcu::i32> d_evl(kGames);
        DevBuf<mahcu::u16> d_ext(static_cast<std::size_t>(kGames) * 39U * 16U);
        DevBuf<mahcu::u16> d_cf(static_cast<std::size_t>(kGames) * 125U * 16U);
        DevBuf<float> d_ropp(static_cast<std::size_t>(kGames) * 3U * 8U);
        DevBuf<float> d_rtile(static_cast<std::size_t>(kGames) * 34U * 3U);

        mahcu::PacketV72DenseViews pv{};
        pv.tok_v71_bf16 = d_t71.ptr;
        pv.desc_i8 = d_desc.ptr;
        pv.tok_v72_pub_bf16 = d_t72.ptr;
        pv.tok_v72_priv_bf16 = d_priv.ptr;
        pv.events_u32 = d_ev.ptr;
        pv.event_lens = d_evl.ptr;
        pv.tok_ext_bf16 = d_ext.ptr;
        pv.cand_feat_bf16 = d_cf.ptr;
        pv.reading_opp_f32 = d_ropp.ptr;
        pv.reading_tile_f32 = d_rtile.ptr;
        pv.max_events = mahcu::kMaxEventsV73;
        pv.enable_s3_equiv = true;

        batch.encode_packet_v72_dense_async(pv, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto got_t72 = d_t72.copy_to();
        const auto got_priv = d_priv.copy_to();
        const auto got_ev = d_ev.copy_to();
        const auto got_evl = d_evl.copy_to();
        const auto got_ext = d_ext.copy_to();
        const auto got_cf = d_cf.copy_to();
        const auto got_ropp = d_ropp.copy_to();
        const auto got_rtile = d_rtile.copy_to();

        // Game 8 MUST retain > 72 events (83 = 1 dora + 82 discards)!
        EXPECT_EQ(got_evl[8], 83);

        for (int g = 0; g < kGames; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            EXPECT_EQ(got_evl[gu], ref_ev_len[gu]) << "ev_len g=" << g;
            for (int e = 0; e < mahcu::kMaxEventsV73; ++e) {
                EXPECT_EQ(
                    got_ev[gu * mahcu::kMaxEventsV73 + static_cast<std::size_t>(e)],
                    ref_ev96[gu][static_cast<std::size_t>(e)]
                ) << "ev96 g="
                  << g << " e=" << e;
            }
            for (int i = 0; i < mahcu::kTokenFloatsV72; ++i) {
                const auto iu = static_cast<std::size_t>(i);
                const float gv = bf_to_f(got_t72[gu * mahcu::kTokenFloatsV72 + iu]);
                const float rv = bf_to_f(ref_tok72[gu][iu]);
                ASSERT_TRUE(std::isfinite(gv));
                EXPECT_NEAR(gv, rv, 1.0e-2F) << "tok72_s3 g=" << g << " i=" << i;
                // PrivQ cols 0..127 must inherit S3-C sanitized tok_pub bit-exact!
                const int row = i / mahcu::kTokenWidthV72;
                const int col = i % mahcu::kTokenWidthV72;
                EXPECT_EQ(
                    got_priv
                        [gu * mahcu::kPrivTokenFloatsV72 +
                         static_cast<std::size_t>(row * mahcu::kPrivTokenWidthV72 + col)],
                    got_t72[gu * mahcu::kTokenFloatsV72 + iu]
                ) << "priv s3 copy g="
                  << g << " r=" << row << " c=" << col;
            }
            for (std::size_t i = 0U; i < 39U * 16U; ++i) {
                const float gv = bf_to_f(got_ext[gu * 39U * 16U + i]);
                const float rv = bf_to_f(ref_ext[gu][i]);
                ASSERT_TRUE(std::isfinite(gv));
                EXPECT_NEAR(gv, rv, 1.0e-2F)
                    << "tok_ext g=" << g << " r=" << (i / 16U) << " c=" << (i % 16U);
            }
            for (std::size_t i = 0U; i < 125U * 16U; ++i) {
                const float gv = bf_to_f(got_cf[gu * 125U * 16U + i]);
                const float rv = bf_to_f(ref_cf[gu][i]);
                ASSERT_TRUE(std::isfinite(gv));
                EXPECT_NEAR(gv, rv, 1.0e-2F)
                    << "cand_feat g=" << g << " a=" << (i / 16U) << " c=" << (i % 16U);
            }
            for (int o = 0; o < 3; ++o) {
                float oh_sum = 0.0F;
                for (int c = 0; c < 8; ++c) {
                    const float gv = got_ropp
                        [(gu * 3U + static_cast<std::size_t>(o)) * 8U +
                         static_cast<std::size_t>(c)];
                    const float rv = ref_ropp[gu][static_cast<std::size_t>(o * 8 + c)];
                    ASSERT_TRUE(std::isfinite(gv));
                    EXPECT_NEAR(gv, rv, 1.0e-2F) << "ropp g=" << g << " o=" << o << " c=" << c;
                    if (c >= 1 && c <= 4) {
                        oh_sum += gv;
                    }
                }
                EXPECT_NEAR(oh_sum, 1.0F, 1.0e-5F) << "ropp shanten one-hot g=" << g << " o=" << o;
            }
            for (std::size_t i = 0U; i < 34U * 3U; ++i) {
                const float gv = got_rtile[gu * 34U * 3U + i];
                const float rv = ref_rtile[gu][i];
                ASSERT_TRUE(std::isfinite(gv));
                EXPECT_NEAR(gv, rv, 1.0e-2F) << "rtile g=" << g << " i=" << i;
            }
        }

        // Semantic assertions:
        // - Game 4 (disconnected simples): clamped tanyao distance > 0 => tok_ext[34, 1] < 1.0!
        EXPECT_LT(bf_to_f(got_ext[4U * 39U * 16U + 34U * 16U + 1U]), 0.95F);
        // - Game 6 (13-tile claim turn target=5): offered target delta=+1 populated in tok_ext[5, 14]!
        EXPECT_GT(bf_to_f(got_ext[6U * 39U * 16U + 5U * 16U + 14U]), 0.0F);
        // - Game 7 (S3-C sanitizer): suited col 95 == 0, Hatsu row 32 col 95 == 1.0,
        //   seat 1 honor meld col 66 == 1.0, seat 2 suited meld col 66 == 0.5!
        EXPECT_FLOAT_EQ(bf_to_f(got_t72[7U * mahcu::kTokenFloatsV72 + 19U * 128U + 95U]), 0.0F);
        EXPECT_FLOAT_EQ(bf_to_f(got_t72[7U * mahcu::kTokenFloatsV72 + 32U * 128U + 95U]), 1.0F);
        EXPECT_FLOAT_EQ(bf_to_f(got_t72[7U * mahcu::kTokenFloatsV72 + 35U * 128U + 66U]), 1.0F);
        EXPECT_FLOAT_EQ(bf_to_f(got_t72[7U * mahcu::kTokenFloatsV72 + 36U * 128U + 66U]), 0.5F);
    }

    // 2. Verify standalone launch_packet_v73_public_state (compact cand_feat + sanitize_s3 row 38 guard)
    {
        DevBuf<mahcu::State> d_st(kGames);
        d_st.copy_from(h_states);
        DevBuf<mahcu::i8> d_desc_c(h_desc_compact.size());
        d_desc_c.copy_from(h_desc_compact);
        DevBuf<std::uint32_t> d_off(kGames);
        d_off.copy_from(h_offsets);
        DevBuf<std::uint8_t> d_lc(kGames);
        d_lc.copy_from(h_lc);
        DevBuf<mahcu::u16> d_ext(static_cast<std::size_t>(kGames) * 39U * 16U);
        const std::size_t tc = h_desc_compact.size() / 16U;
        DevBuf<mahcu::u16> d_cf_c(tc * 16U);

        // Seed tok_v72 row 38 cols 91..95 with sentinel values to prove sanitize_s3 never touches them!
        std::vector<mahcu::u16> h_tok_sent(
            static_cast<std::size_t>(kGames) * mahcu::kTokenFloatsV72,
            0U
        );
        for (int g = 0; g < kGames; ++g) {
            const auto base = static_cast<std::size_t>(g) * mahcu::kTokenFloatsV72;
            h_tok_sent[base + 19U * 128U + 95U] = f_to_bf(1.0F);
            h_tok_sent[base + 32U * 128U + 95U] = f_to_bf(1.0F);
            for (int c = 91; c <= 95; ++c) {
                h_tok_sent[base + 38U * 128U + static_cast<std::size_t>(c)] =
                    f_to_bf(0.125F * static_cast<float>(c - 90));
            }
        }
        DevBuf<mahcu::u16> d_tok_sent(h_tok_sent.size());
        d_tok_sent.copy_from(h_tok_sent);

        mahcu::cuda_detail::PacketV73Config v73cfg{};
        v73cfg.games = kGames;
        v73cfg.max_events = mahcu::kMaxEventsV73;
        v73cfg.enable_s3_equiv = true;
        v73cfg.emit_reading_targets = false;
        v73cfg.rules = rules;
        v73cfg.meta = meta;
        v73cfg.tables = dev_tables;

        mahcu::cuda_detail::PacketV73Views v73v{};
        v73v.tok_v72_pub_bf16 = d_tok_sent.ptr;
        v73v.desc_i8 = d_desc_c.ptr;
        v73v.offsets = d_off.ptr;
        v73v.legal_count = d_lc.ptr;
        v73v.out_tok_ext_bf16 = d_ext.ptr;
        v73v.out_cand_feat_bf16 = d_cf_c.ptr;

        mahcu::cuda_detail::launch_packet_v73_public_state(d_st.ptr, v73cfg, v73v, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto got_tok_s = d_tok_sent.copy_to();
        const auto got_ext_s = d_ext.copy_to();
        const auto got_cf_c = d_cf_c.copy_to();

        for (int g = 0; g < kGames; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            const auto base = gu * mahcu::kTokenFloatsV72;
            EXPECT_EQ(got_tok_s[base + 19U * 128U + 95U], 0U);
            EXPECT_EQ(got_tok_s[base + 32U * 128U + 95U], f_to_bf(1.0F));
            for (int c = 91; c <= 95; ++c) {
                EXPECT_EQ(
                    got_tok_s[base + 38U * 128U + static_cast<std::size_t>(c)],
                    f_to_bf(0.125F * static_cast<float>(c - 90))
                ) << "row 38 untouched g="
                  << g << " c=" << c;
            }
            for (std::size_t i = 0U; i < 39U * 16U; ++i) {
                EXPECT_NEAR(
                    bf_to_f(got_ext_s[gu * 39U * 16U + i]),
                    bf_to_f(ref_ext[gu][i]),
                    1.0e-2F
                ) << "state tok_ext g="
                  << g << " i=" << i;
            }
            const std::size_t off = h_offsets[gu];
            const int lc = static_cast<int>(h_lc[gu]);
            for (int k = 0; k < lc; ++k) {
                const int act_id =
                    static_cast<int>(h_desc_compact[(off + static_cast<std::size_t>(k)) * 16U]);
                for (int c = 0; c < 16; ++c) {
                    const float gv = bf_to_f(
                        got_cf_c
                            [(off + static_cast<std::size_t>(k)) * 16U +
                             static_cast<std::size_t>(c)]
                    );
                    const float rv = bf_to_f(ref_cf[gu][static_cast<std::size_t>(act_id * 16 + c)]);
                    EXPECT_NEAR(gv, rv, 1.0e-2F)
                        << "compact cand_feat g=" << g << " k=" << k << " c=" << c;
                }
            }
        }
    }

    // 3. Exact 0.0F S_3 equivariance across ALL 6 suit permutations on Game 6 (claim + red5) & Game 7 (Trap #4)!
    {
        constexpr int kBaseGames = 2;
        constexpr int kTotalPerms = kBaseGames * 6;
        std::vector<mahcu::State> p_states(kTotalPerms);
        const mahcu::State base_pair[kBaseGames] = {h_states[6], h_states[7]};
        for (int bi = 0; bi < kBaseGames; ++bi) {
            for (int pi = 0; pi < 6; ++pi) {
                p_states[static_cast<std::size_t>(bi * 6 + pi)] =
                    permute_state_s3(base_pair[bi], mahcu::kS3SuitPerm[pi]);
            }
        }

        mahcu::CudaBatch batch(ts.view, ecfg, kTotalPerms, 73006ULL, false);
        batch.upload_states_async(p_states.data(), kTotalPerms, nullptr);
        DevBuf<mahcu::u16> d_t71(static_cast<std::size_t>(kTotalPerms) * mahcu::kTokenFloatsV71);
        DevBuf<mahcu::u16> d_t72(static_cast<std::size_t>(kTotalPerms) * mahcu::kTokenFloatsV72);
        DevBuf<mahcu::i8> d_desc(static_cast<std::size_t>(kTotalPerms) * 125U * 16U);
        DevBuf<mahcu::u16> d_ext(static_cast<std::size_t>(kTotalPerms) * 39U * 16U);
        DevBuf<mahcu::u16> d_cf(static_cast<std::size_t>(kTotalPerms) * 125U * 16U);
        DevBuf<float> d_ropp(static_cast<std::size_t>(kTotalPerms) * 3U * 8U);
        DevBuf<float> d_rtile(static_cast<std::size_t>(kTotalPerms) * 34U * 3U);

        mahcu::PacketV72DenseViews pv{};
        pv.tok_v71_bf16 = d_t71.ptr;
        pv.desc_i8 = d_desc.ptr;
        pv.tok_v72_pub_bf16 = d_t72.ptr;
        pv.tok_ext_bf16 = d_ext.ptr;
        pv.cand_feat_bf16 = d_cf.ptr;
        pv.reading_opp_f32 = d_ropp.ptr;
        pv.reading_tile_f32 = d_rtile.ptr;
        pv.max_events = mahcu::kMaxEventsV73;
        pv.enable_s3_equiv = true;

        batch.encode_packet_v72_dense_async(pv, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto t72 = d_t72.copy_to();
        const auto ext = d_ext.copy_to();
        const auto cf = d_cf.copy_to();
        const auto ropp = d_ropp.copy_to();
        const auto rtile = d_rtile.copy_to();

        for (int bi = 0; bi < kBaseGames; ++bi) {
            const auto g0 = static_cast<std::size_t>(bi * 6);
            for (int pi = 1; pi < 6; ++pi) {
                const auto gp = static_cast<std::size_t>(bi * 6 + pi);
                const int* perm = mahcu::kS3SuitPerm[pi];
                for (int r = 0; r < mahcu::kTokenCountV72; ++r) {
                    const int pr = (r < 27) ? perm_face34(r, perm) : r;
                    for (int c = 0; c < mahcu::kTokenWidthV72; ++c) {
                        const float v0 = bf_to_f(
                            t72[g0 * mahcu::kTokenFloatsV72 + static_cast<std::size_t>(r * 128 + c)]
                        );
                        const float vp = bf_to_f(
                            t72[gp * mahcu::kTokenFloatsV72 +
                                static_cast<std::size_t>(pr * 128 + c)]
                        );
                        EXPECT_FLOAT_EQ(vp, v0) << "S3 tok_pub drift bi=" << bi << " pi=" << pi
                                                << " r=" << r << " c=" << c;
                    }
                    for (int c = 0; c < 16; ++c) {
                        const float v0 =
                            bf_to_f(ext[g0 * 39U * 16U + static_cast<std::size_t>(r * 16 + c)]);
                        const float vp =
                            bf_to_f(ext[gp * 39U * 16U + static_cast<std::size_t>(pr * 16 + c)]);
                        EXPECT_FLOAT_EQ(vp, v0) << "S3 tok_ext drift bi=" << bi << " pi=" << pi
                                                << " r=" << r << " c=" << c;
                    }
                }
                for (int act = 0; act < mahcu::kNumActionsV71; ++act) {
                    const int pact = perm_action_id(act, perm);
                    for (int c = 0; c < 16; ++c) {
                        const float v0 =
                            bf_to_f(cf[g0 * 125U * 16U + static_cast<std::size_t>(act * 16 + c)]);
                        const float vp =
                            bf_to_f(cf[gp * 125U * 16U + static_cast<std::size_t>(pact * 16 + c)]);
                        EXPECT_FLOAT_EQ(vp, v0) << "S3 cand_feat drift bi=" << bi << " pi=" << pi
                                                << " act=" << act << " c=" << c;
                    }
                }
                for (std::size_t i = 0U; i < 3U * 8U; ++i) {
                    EXPECT_FLOAT_EQ(ropp[gp * 3U * 8U + i], ropp[g0 * 3U * 8U + i])
                        << "S3 reading_opp drift bi=" << bi << " pi=" << pi << " i=" << i;
                }
                for (int f = 0; f < 34; ++f) {
                    const int pf = perm_face34(f, perm);
                    for (int c = 0; c < 3; ++c) {
                        EXPECT_FLOAT_EQ(
                            rtile[gp * 34U * 3U + static_cast<std::size_t>(pf * 3 + c)],
                            rtile[g0 * 34U * 3U + static_cast<std::size_t>(f * 3 + c)]
                        ) << "S3 reading_tile drift bi="
                          << bi << " pi=" << pi << " f=" << f << " c=" << c;
                    }
                }
            }
        }
    }
}

}  // namespace
