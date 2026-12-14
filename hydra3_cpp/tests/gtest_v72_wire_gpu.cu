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

    constexpr int kGames = 32;
    const mahcu::RuleConfig rules{};
    const mahcu::EngineConfig ecfg{};
    mahcu::V72EncodeMeta meta{};
    meta.lambda_id = 3;
    meta.lambda_val = 10.0F;
    meta.rule_meta.era_year_norm = 0.85F;
    meta.rule_meta.lobby_skill_tier = 1.0F;

    std::vector<mahcu::State> h_states(kGames);
    std::vector<mahcu::u16> h_tok71(static_cast<std::size_t>(kGames) * mahcu::kTokenFloatsV71);
    std::vector<mahcu::u16> ref_tok72(static_cast<std::size_t>(kGames) * mahcu::kTokenFloatsV72);
    std::vector<mahcu::u16> ref_priv72(
        static_cast<std::size_t>(kGames) * mahcu::kPrivTokenFloatsV72
    );
    std::vector<mahcu::u32> ref_ev(static_cast<std::size_t>(kGames) * mahcu::kMaxEventsV72, 0U);
    std::vector<mahcu::i32> ref_ev_len(kGames, 0);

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

        const int steps = 5 + (g * 7) % 45;
        for (int s = 0; s < steps && !h_states[static_cast<std::size_t>(g)].terminated &&
             !h_states[static_cast<std::size_t>(g)].round.terminated_round;
             ++s) {
            std::vector<int> leg;
            for (int a = 0; a < mahcu::kMaxActions; ++a) {
                if (h_states[static_cast<std::size_t>(g)].legal_action_mask[a] != 0U) {
                    leg.push_back(a);
                }
            }
            if (leg.empty()) {
                break;
            }
            const int chosen = leg[rng() % leg.size()];
            mahcu::step(ts.view, h_states[static_cast<std::size_t>(g)], chosen, prep, ecfg);
        }

        const auto gu = static_cast<std::size_t>(g);
        mahcu::encode_actor_tokens_v71(
            ts.view,
            h_states[gu],
            rules,
            false,
            h_tok71.data() + gu * mahcu::kTokenFloatsV71,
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
        mahcu::encode_priv_tokens_v72(
            ts.view,
            h_states[gu],
            rules,
            meta,
            ref_priv72.data() + gu * mahcu::kPrivTokenFloatsV72
        );
        mahcu::PublicEventV72 ev_tmp[mahcu::kMaxEventsV72];
        ref_ev_len[gu] = mahcu::encode_public_events_v72(h_states[gu], ev_tmp);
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
                ADD_FAILURE() << "tok72 mismatch g=" << g << " r=" << (rem / 96U)
                              << " c=" << (rem % 96U) << " got=0x" << std::hex << got_tok72[i]
                              << " ref=0x" << ref_tok72[i] << std::dec;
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
                ADD_FAILURE() << "priv72 mismatch g=" << g << " r=" << (rem / 104U)
                              << " c=" << (rem % 104U) << " got=0x" << std::hex << got_priv72[i]
                              << " ref=0x" << ref_priv72[i] << std::dec;
            }
            ++priv_mismatches;
        }
    }
    EXPECT_EQ(priv_mismatches, 0);
    EXPECT_EQ(got_ev_len, ref_ev_len);
    EXPECT_EQ(got_ev, ref_ev);

    // Exact B1_CD1 row & column conservation on all 32 games!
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
    const float col100 = bf16_f(gpu_priv[35U * mahcu::kPrivTokenWidthV72 + 100U]);
    const float col101 = bf16_f(gpu_priv[35U * mahcu::kPrivTokenWidthV72 + 101U]);
    EXPECT_NEAR(col100, 0.0F, 1.0e-4F);
    EXPECT_NEAR(col101, 3.0F / 8.0F, 1.0e-2F);
}

}  // namespace
