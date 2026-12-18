#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "hydra3/v72/all_actions_qpriv.hpp"
#include "hydra3/v72/event_gru.hpp"
#include "hydra3/v72/v72_config.hpp"
#include "hydra3/v72/v72_gpu_target.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/tables_io.hpp"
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

    void zero() {
        EXPECT_EQ(cudaMemset(ptr, 0, n * sizeof(T)), cudaSuccess);
    }
};

TEST(V72Phase0, ConfigParamBudgetsAndWireContracts) {
    const auto actor = hydra3::v72::v72_actor_54m_config();
    const auto priv = hydra3::v72::v72_priv_qcritic_config();
    const auto fast = hydra3::v72::v72_fast_12m_config();
    const auto mvp14 = hydra3::v72::v72_actor_config_from_name("14m");
    const auto mvp_alias = hydra3::v72::v72_actor_config_from_name("mvp");
    const auto a18 = hydra3::v72::v72_actor_config_from_name("18m");
    const auto a21 = hydra3::v72::v72_actor_config_from_name("21m");
    const auto a27 = hydra3::v72::v72_actor_config_from_name("27m");
    const auto q14 = hydra3::v72::v72_privq_config_from_names("auto", "14m");
    const auto q21 = hydra3::v72::v72_privq_config_from_names("auto", "21m");
    const auto q54 = hydra3::v72::v72_privq_config_from_names("auto", "54m");
    const std::size_t p_actor = hydra3::v72::v72_estimate_param_count(actor);
    const std::size_t p_priv = hydra3::v72::v72_estimate_param_count(priv);
    const std::size_t p_fast = hydra3::v72::v72_estimate_param_count(fast);
    const std::size_t p_14 = hydra3::v72::v72_estimate_param_count(mvp14);
    const std::size_t p_18 = hydra3::v72::v72_estimate_param_count(a18);
    const std::size_t p_21 = hydra3::v72::v72_estimate_param_count(a21);
    const std::size_t p_27 = hydra3::v72::v72_estimate_param_count(a27);
    const std::size_t p_q14 = hydra3::v72::v72_estimate_param_count(q14);
    EXPECT_GT(p_actor, 50'000'000U);
    EXPECT_LT(p_actor, 60'000'000U);
    EXPECT_GT(p_priv, 46'000'000U);
    EXPECT_LT(p_priv, 56'000'000U);
    EXPECT_GT(p_fast, 10'000'000U);
    EXPECT_LT(p_fast, 25'000'000U);
    EXPECT_EQ(mvp14.width, 384);
    EXPECT_EQ(mvp14.depth, 6);
    EXPECT_TRUE(mvp14.enable_attn_res);
    EXPECT_EQ(mvp_alias.width, mvp14.width);
    EXPECT_EQ(mvp_alias.depth, mvp14.depth);
    EXPECT_GT(p_14, 13'000'000U);
    EXPECT_LT(p_14, 14'500'000U);
    EXPECT_GT(p_q14, 13'000'000U);
    EXPECT_LT(p_q14, 14'500'000U);
    EXPECT_GT(p_18, 16'800'000U);
    EXPECT_LT(p_18, 18'500'000U);
    EXPECT_GT(p_21, 20'000'000U);
    EXPECT_LT(p_21, 22'000'000U);
    EXPECT_GT(p_27, 25'800'000U);
    EXPECT_LT(p_27, 27'800'000U);
    EXPECT_EQ(q21.width, 384);
    EXPECT_TRUE(q21.is_priv_qcritic);
    EXPECT_EQ(q54.width, 640);
    EXPECT_EQ(sizeof(mahcu::PublicEventV72), 4U);
    EXPECT_EQ(mahcu::kWireVersionV72, 6);
}

TEST(V72Phase0, EstimateParamCountMatchesAllocatedSlices) {
    // Regression test for V72-11: v72_estimate_param_count must match exact unpadded slice sum
    // from build_layout() across actor, recurrent, fast, and distributional PrivQCritic presets.
    auto q14 = hydra3::v72::v72_privq_config_from_names("auto", "14m");
    auto q14_dist = q14;
    q14_dist.enable_dist_q_rank4 = true;
    const std::array<hydra3::v72::V72ModelConfig, 5> cfgs = {
        hydra3::v72::v72_actor_config_from_name("14m"),
        hydra3::v72::v72_actor_config_from_name("14m_rec"),
        hydra3::v72::v72_fast_12m_config(),
        q14,
        q14_dist,
    };
    for (std::size_t i = 0U; i < cfgs.size(); ++i) {
        hydra3::v72::V72ModelParams params;
        params.allocate_and_init(cfgs[i], 72110ULL + i, false);
        std::size_t actual_numel = 0U;
        for (const auto& s : params.slices) {
            actual_numel += s.numel;
        }
        EXPECT_EQ(hydra3::v72::v72_estimate_param_count(cfgs[i]), actual_numel) << "cfg_idx=" << i;
    }
}

TEST(V72Phase0, ExplicitGpuTargetRequiredAndVerified) {
    const auto exact = hydra3::v72::v72_detect_exact_gpu_target();
    EXPECT_NE(exact, hydra3::v72::V72GpuTarget::Unset);
    hydra3::v72::v72_reset_gpu_target_for_tests();
    EXPECT_THROW((void)hydra3::v72::v72_require_gpu_target(), std::runtime_error);
    EXPECT_THROW(hydra3::v72::v72_select_gpu_target_by_name(""), std::invalid_argument);
    EXPECT_THROW(hydra3::v72::v72_select_gpu_target_by_name("unknown_gpu"), std::invalid_argument);
    const auto wrong = (exact == hydra3::v72::V72GpuTarget::Gh200)
        ? hydra3::v72::V72GpuTarget::Rtx5070
        : hydra3::v72::V72GpuTarget::Gh200;
    EXPECT_THROW(hydra3::v72::v72_select_gpu_target(wrong), std::runtime_error);
    EXPECT_NO_THROW(hydra3::v72::v72_select_gpu_target(exact));
    EXPECT_EQ(hydra3::v72::v72_require_gpu_target(), exact);
}

TEST(V72Phase0, WireV72LosslessExtendsV71AndRyuuiisouGuard) {
    mahcu::TableSet ts{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;
    const mahcu::Tables& tables = ts.view;

    mahcu::State st{};
    const mahcu::RuleConfig rules{};
    mahcu::EngineConfig ecfg{};
    mahcu::PreparedRound prep{};
    mahcu::u8 deck_order[mahcu::kPhysicalTiles];
    for (int i = 0; i < mahcu::kPhysicalTiles; ++i) {
        deck_order[i] = static_cast<mahcu::u8>(i);
    }
    std::mt19937 deck_rng(20261210);
    std::shuffle(deck_order, deck_order + mahcu::kPhysicalTiles, deck_rng);
    mahcu::prepare_round_assets(tables, rules, deck_order, prep);
    mahcu::reset_with_dealer(tables, st, 0, prep, ecfg);

    // Advance 10 deterministic legal turns so rivers & public events populate.
    for (int step_i = 0; step_i < 10 && !st.terminated && !st.round.terminated_round; ++step_i) {
        int chosen = -1;
        for (int a = 0; a < mahcu::kMaxActions; ++a) {
            if (st.legal_action_mask[a] != 0U) {
                chosen = a;
                break;
            }
        }
        ASSERT_GE(chosen, 0);
        mahcu::step(tables, st, chosen, prep, ecfg);
    }

    std::vector<mahcu::u16> tok71(mahcu::kTokenFloatsV71);
    std::vector<mahcu::u16> tok72(mahcu::kTokenFloatsV72);
    std::vector<mahcu::u16> priv72(mahcu::kPrivTokenFloatsV72);
    mahcu::V72EncodeMeta meta{};
    meta.lambda_id = 2;
    meta.lambda_val = 8.5F;

    mahcu::encode_actor_tokens_v71(tables, st, rules, false, tok71.data(), nullptr);
    mahcu::encode_actor_tokens_v72(tables, st, rules, meta, false, tok72.data(), nullptr);
    mahcu::encode_priv_tokens_v72(tables, st, rules, meta, priv72.data());

    // Base cols 0..60 on all 39 rows must match v7.1 bit-for-bit (seat cols 61..63 are extended).
    for (std::size_t r = 0; r < static_cast<std::size_t>(mahcu::kTokenCountV72); ++r) {
        const std::size_t lim =
            (r >= 34U && r <= 37U) ? 61U : static_cast<std::size_t>(mahcu::kTokenWidthV71);
        for (std::size_t c = 0; c < lim; ++c) {
            EXPECT_EQ(
                tok72[r * static_cast<std::size_t>(mahcu::kTokenWidthV72) + c],
                tok71[r * static_cast<std::size_t>(mahcu::kTokenWidthV71) + c]
            ) << "row="
              << r << " col=" << c;
        }
        for (std::size_t c = 0; c < static_cast<std::size_t>(mahcu::kTokenWidthV72); ++c) {
            EXPECT_EQ(
                priv72[r * static_cast<std::size_t>(mahcu::kPrivTokenWidthV72) + c],
                tok72[r * static_cast<std::size_t>(mahcu::kTokenWidthV72) + c]
            );
        }
    }

    // Public events must never contain PASS_call (all kinds in 1..9).
    mahcu::PublicEventV72 evs[mahcu::kMaxEventsV72];
    const int nev = mahcu::encode_public_events_v72(st, evs);
    EXPECT_GT(nev, 0);
    for (int i = 0; i < nev; ++i) {
        EXPECT_GE(evs[i].kind, 1U);
        EXPECT_LE(evs[i].kind, 9U);
    }

    // Baisero & Amato order-invariance: reversing live wall order must yield bit-exact priv72!
    mahcu::State perm_st = st;
    if (perm_st.round.next_deck_ix > perm_st.round.last_deck_ix) {
        std::reverse(
            perm_st.round.deck + perm_st.round.last_deck_ix,
            perm_st.round.deck + perm_st.round.next_deck_ix + 1
        );
    }
    std::vector<mahcu::u16> priv72_perm(mahcu::kPrivTokenFloatsV72);
    mahcu::encode_priv_tokens_v72(tables, perm_st, rules, meta, priv72_perm.data());
    EXPECT_EQ(priv72, priv72_perm);

    // Public Ryuuiisou guard (B-2c): hidden opponent hand must NOT leak into S3 permission,
    // while 6 green tiles in the acting hero's own hand disables full S3 permutation.
    mahcu::State green_st = st;
    for (int p = 0; p < mahcu::kPlayers; ++p) {
        for (int gf : {19, 20, 21, 23, 25, 32}) {
            green_st.players.hand[p][gf] = 0;
        }
    }
    EXPECT_TRUE(mahcu::v72_s3_full_perm_allowed(green_st));
    const int actor_p = static_cast<int>(green_st.current_player) & 3;
    const int hidden_opp = (actor_p + 1) & 3;
    green_st.players.hand[hidden_opp][19] = 3;
    green_st.players.hand[hidden_opp][20] = 3;
    EXPECT_TRUE(mahcu::v72_s3_full_perm_allowed(green_st));
    green_st.players.hand[actor_p][19] = 3;
    green_st.players.hand[actor_p][20] = 3;
    EXPECT_FALSE(mahcu::v72_s3_full_perm_allowed(green_st));
}

TEST(V72Phase0, EventGruIncrementalStepParityAndCentralFdGradcheck) {
    using namespace hydra3::v72;
    constexpr std::size_t B = 4U;
    constexpr std::size_t T = 14U;
    constexpr std::size_t D = 128U;
    constexpr std::size_t K = 5U;

    std::mt19937 rng(20261210);
    std::normal_distribution<float> nd(0.0F, 0.12F);
    auto rand_vec = [&](std::size_t n) {
        std::vector<float> v(n);
        for (float& x : v) {
            x = nd(rng);
        }
        return v;
    };

    std::vector<float> h_emb = rand_vec(static_cast<std::size_t>(kEventEmbTotalRows) * D);
    std::vector<float> h_dw1_w = rand_vec(K * D);
    std::vector<float> h_dw1_b = rand_vec(D);
    std::vector<float> h_dw2_w = rand_vec(K * D);
    std::vector<float> h_dw2_b = rand_vec(D);
    std::vector<float> h_wx = rand_vec(3U * D * D);
    std::vector<float> h_wh = rand_vec(3U * D * D);
    std::vector<float> h_bx = rand_vec(3U * D);
    std::vector<float> h_bh = rand_vec(3U * D);

    std::vector<std::uint32_t> h_ev(B * T, 0U);
    std::vector<std::int32_t> h_len = {14, 9, 5, 11};
    for (std::size_t b = 0U; b < B; ++b) {
        const auto lb = static_cast<std::size_t>(h_len[b]);
        for (std::size_t t = 0U; t < lb; ++t) {
            const std::uint32_t rs = static_cast<std::uint32_t>((b + t) % 4U);
            const std::uint32_t kd = static_cast<std::uint32_t>(1U + ((b * 3U + t) % 9U));
            const std::uint32_t t37 = static_cast<std::uint32_t>((b * 7U + t * 5U) % 37U);
            const std::uint32_t pr = static_cast<std::uint32_t>(t >= 6U ? 1U : 0U);
            const std::uint32_t tb = static_cast<std::uint32_t>((t / 3U) & 7U);
            std::uint32_t meld_lo = 0U;
            if (kd == mahcu::kPubEvChi && t37 < 27U) {
                const std::uint32_t suit_base = (t37 / 9U) * 9U;
                const std::uint32_t r = t37 % 9U;
                const std::uint32_t off = static_cast<std::uint32_t>((b + t) % 3U);
                meld_lo =
                    suit_base + ((r >= off && (r - off) <= 6U) ? (r - off) : (r <= 6U ? r : 6U));
            }
            h_ev[b * T + t] =
                rs | (kd << 2U) | (t37 << 6U) | (pr << 12U) | (tb << 13U) | (meld_lo << 16U);
        }
    }

    DevBuf<float> d_emb(h_emb.size()), d_dw1_w(h_dw1_w.size()), d_dw1_b(h_dw1_b.size());
    DevBuf<float> d_dw2_w(h_dw2_w.size()), d_dw2_b(h_dw2_b.size());
    DevBuf<float> d_wx(h_wx.size()), d_wh(h_wh.size()), d_bx(h_bx.size()), d_bh(h_bh.size());
    d_emb.copy_from(h_emb);
    d_dw1_w.copy_from(h_dw1_w);
    d_dw1_b.copy_from(h_dw1_b);
    d_dw2_w.copy_from(h_dw2_w);
    d_dw2_b.copy_from(h_dw2_b);
    d_wx.copy_from(h_wx);
    d_wh.copy_from(h_wh);
    d_bx.copy_from(h_bx);
    d_bh.copy_from(h_bh);

    DevBuf<std::uint32_t> d_ev(h_ev.size());
    DevBuf<std::int32_t> d_len(h_len.size());
    d_ev.copy_from(h_ev);
    d_len.copy_from(h_len);

    const std::size_t out_n = B * 39U * 2U * D;
    const std::size_t seq_n = B * T * D;
    DevBuf<float> d_out(out_n), d_x0(seq_n), d_c1(seq_n), d_c2(seq_n), d_h(seq_n);
    DevBuf<float> d_gates(seq_n * 3U);

    cublasHandle_t cublas = nullptr;
    ASSERT_EQ(cublasCreate(&cublas), CUBLAS_STATUS_SUCCESS);

    EventGruConfig cfg{
        static_cast<int>(B),
        static_cast<int>(T),
        static_cast<int>(D),
        static_cast<int>(K),
        false
    };
    DevBuf<float> d_ws(v72_event_gru_workspace_floats(cfg, true));
    const EventGruWorkspace ws = bind_event_gru_workspace(d_ws.ptr, cfg, true);
    DevBuf<float> d_sws(v72_event_gru_step_workspace_floats(cfg));
    const EventGruStepWorkspace sws = bind_event_gru_step_workspace(d_sws.ptr, cfg);

    EventGruWeights w{
        d_emb.ptr,
        d_dw1_w.ptr,
        d_dw1_b.ptr,
        d_dw2_w.ptr,
        d_dw2_b.ptr,
        d_wx.ptr,
        d_wh.ptr,
        d_bx.ptr,
        d_bh.ptr
    };
    EventGruFwdViews
        fv{d_ev.ptr, d_len.ptr, d_out.ptr, d_x0.ptr, d_c1.ptr, d_c2.ptr, d_h.ptr, d_gates.ptr};
    launch_v72_event_gru_fwd(cublas, cfg, w, fv, ws, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const std::vector<float> h_out_full = d_out.copy_to();

    // 1. Verify O(1) incremental step matches full-sequence forward!
    DevBuf<float> s_r1(B * K * D), s_r2(B * K * D), s_h(B * D);
    DevBuf<float> s_tsum(B * 39U * D), s_tlast(B * 39U * D);
    DevBuf<std::int32_t> s_step(B), s_tcnt(B * 39U);
    DevBuf<std::uint32_t> s_ev_one(B);
    DevBuf<std::uint8_t> s_act(B);
    for (std::size_t t = 0U; t < T; ++t) {
        std::vector<std::uint32_t> ev1(B, 0U);
        std::vector<std::uint8_t> act1(B, 0U);
        for (std::size_t b = 0U; b < B; ++b) {
            if (t < static_cast<std::size_t>(h_len[b])) {
                ev1[b] = h_ev[b * T + t];
                act1[b] = 1U;
            }
        }
        s_ev_one.copy_from(ev1);
        s_act.copy_from(act1);
        EventGruStepViews sv{
            s_ev_one.ptr,
            s_act.ptr,
            s_r1.ptr,
            s_r2.ptr,
            s_step.ptr,
            s_h.ptr,
            s_tsum.ptr,
            s_tcnt.ptr,
            s_tlast.ptr
        };
        launch_v72_event_gru_step(cublas, cfg, w, sv, sws, nullptr);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto h_tsum = s_tsum.copy_to();
    const auto h_tlast = s_tlast.copy_to();
    const auto h_tcnt = s_tcnt.copy_to();
    float max_step_diff = 0.0F;
    for (std::size_t b = 0U; b < B; ++b) {
        for (std::size_t tok = 0U; tok < 39U; ++tok) {
            const int cnt = h_tcnt[b * 39U + tok];
            const float inv = (cnt > 1) ? (1.0F / static_cast<float>(cnt)) : 1.0F;
            for (std::size_t d = 0U; d < D; ++d) {
                const float mean_v = h_tsum[(b * 39U + tok) * D + d] * inv;
                const float last_v = h_tlast[(b * 39U + tok) * D + d];
                const float ref_m = h_out_full[(b * 39U + tok) * 2U * D + d];
                const float ref_l = h_out_full[(b * 39U + tok) * 2U * D + D + d];
                max_step_diff = std::max(max_step_diff, std::fabs(mean_v - ref_m));
                max_step_diff = std::max(max_step_diff, std::fabs(last_v - ref_l));
            }
        }
    }
    EXPECT_LT(max_step_diff, 1.0e-5F);

    // 2. Exact FP64 CPU forward reference + FP64 central-FD gradcheck on ALL parameter groups!
    auto eval_fwd_fp64 = [&](std::vector<double>& out_fp64) {
        out_fp64.assign(out_n, 0.0);
        auto sig64 = [](double x) {
            return 1.0 / (1.0 + std::exp(-x));
        };
        auto silu64 = [&](double x) {
            return x * sig64(x);
        };
        auto t37_face = [](std::uint32_t t37) -> int {
            if (t37 < 34U) {
                return static_cast<int>(t37);
            }
            if (t37 == 34U) {
                return 4;
            }
            if (t37 == 35U) {
                return 13;
            }
            if (t37 == 36U) {
                return 22;
            }
            return -1;
        };
        for (std::size_t b = 0U; b < B; ++b) {
            const std::size_t lb = static_cast<std::size_t>(h_len[b]);
            std::vector<double> r1(K * D, 0.0);
            std::vector<double> r2(K * D, 0.0);
            std::array<double, D> h{};
            std::array<int, 39U> cnt{};
            for (std::size_t t = 0U; t < lb; ++t) {
                const std::uint32_t ev = h_ev[b * T + t];
                const int rs = static_cast<int>(ev & 3U);
                const int kd = static_cast<int>((ev >> 2U) & 15U);
                const int t37 = static_cast<int>((ev >> 6U) & 63U);
                const int pr = static_cast<int>((ev >> 12U) & 1U);
                const int tb = static_cast<int>((ev >> 13U) & 7U);
                const int meld_lo = static_cast<int>((ev >> 16U) & 63U);
                int cg = 0;
                if (kd == static_cast<int>(mahcu::kPubEvChi)) {
                    const int f_chi = t37_face(static_cast<std::uint32_t>(t37));
                    const int diff = f_chi - meld_lo;
                    if (f_chi >= 0 && f_chi < 27 && meld_lo >= 0 && meld_lo < 27 && diff >= 0 &&
                        diff <= 2) {
                        cg = diff + 1;
                    }
                }
                const std::size_t slot = t % K;
                std::array<double, D> c2{};
                for (std::size_t d = 0U; d < D; ++d) {
                    const double x0 = (kd == 0)
                        ? 0.0
                        : (static_cast<double>(h_emb[(0U + static_cast<std::size_t>(rs)) * D + d]) +
                           static_cast<double>(h_emb[(4U + static_cast<std::size_t>(kd)) * D + d]) +
                           static_cast<double>(
                               h_emb[(14U + static_cast<std::size_t>(t37)) * D + d]
                           ) +
                           static_cast<double>(
                               h_emb[(52U + static_cast<std::size_t>(tb)) * D + d]
                           ) +
                           static_cast<double>(
                               h_emb[(60U + static_cast<std::size_t>(pr)) * D + d]
                           ) +
                           static_cast<double>(
                               h_emb[(62U + static_cast<std::size_t>(cg)) * D + d]
                           ));
                    r1[slot * D + d] = x0;
                    double p1 = static_cast<double>(h_dw1_b[d]);
                    for (std::size_t k = 0U; k < K; ++k) {
                        const std::size_t src = (t + k + 1U) % K;
                        p1 += static_cast<double>(h_dw1_w[k * D + d]) * r1[src * D + d];
                    }
                    const double c1 = silu64(p1);
                    r2[slot * D + d] = c1;
                    double p2 = static_cast<double>(h_dw2_b[d]);
                    for (std::size_t k = 0U; k < K; ++k) {
                        const std::size_t src = (t + k + 1U) % K;
                        p2 += static_cast<double>(h_dw2_w[k * D + d]) * r2[src * D + d];
                    }
                    c2[d] = silu64(p2);
                }
                std::array<double, D> h_new{};
                for (std::size_t d = 0U; d < D; ++d) {
                    double rx = static_cast<double>(h_bx[d]);
                    double zx = static_cast<double>(h_bx[D + d]);
                    double nx = static_cast<double>(h_bx[2U * D + d]);
                    double rh = static_cast<double>(h_bh[d]);
                    double zh = static_cast<double>(h_bh[D + d]);
                    double nh = static_cast<double>(h_bh[2U * D + d]);
                    for (std::size_t k = 0U; k < D; ++k) {
                        const std::size_t row = k * 3U * D + d;
                        rx += c2[k] * static_cast<double>(h_wx[row]);
                        zx += c2[k] * static_cast<double>(h_wx[row + D]);
                        nx += c2[k] * static_cast<double>(h_wx[row + 2U * D]);
                        rh += h[k] * static_cast<double>(h_wh[row]);
                        zh += h[k] * static_cast<double>(h_wh[row + D]);
                        nh += h[k] * static_cast<double>(h_wh[row + 2U * D]);
                    }
                    const double rg = sig64(rx + rh);
                    const double zg = sig64(zx + zh);
                    const double ng = std::tanh(nx + rg * nh);
                    h_new[d] = (1.0 - zg) * ng + zg * h[d];
                }
                h = h_new;
                if (kd != 0) {
                    const int face = t37_face(static_cast<std::uint32_t>(t37));
                    auto acc_tok = [&](int tok) {
                        cnt[static_cast<std::size_t>(tok)] += 1;
                        const std::size_t base = (b * 39U + static_cast<std::size_t>(tok)) * 2U * D;
                        for (std::size_t d = 0U; d < D; ++d) {
                            out_fp64[base + d] += h[d];
                            out_fp64[base + D + d] = h[d];
                        }
                    };
                    if (face >= 0) {
                        acc_tok(face);
                    }
                    if (kd <= 8) {
                        acc_tok(34 + rs);
                    }
                    acc_tok(38);
                }
            }
            for (std::size_t tok = 0U; tok < 39U; ++tok) {
                if (cnt[tok] > 1) {
                    const double inv = 1.0 / static_cast<double>(cnt[tok]);
                    const std::size_t base = (b * 39U + tok) * 2U * D;
                    for (std::size_t d = 0U; d < D; ++d) {
                        out_fp64[base + d] *= inv;
                    }
                }
            }
        }
    };

    std::vector<double> ref_out64;
    eval_fwd_fp64(ref_out64);
    double max_fwd_diff = 0.0;
    for (std::size_t i = 0U; i < out_n; ++i) {
        max_fwd_diff =
            std::max(max_fwd_diff, std::fabs(static_cast<double>(h_out_full[i]) - ref_out64[i]));
    }
    EXPECT_LT(max_fwd_diff, 1.0e-5);

    std::normal_distribution<float> nd_out(0.0F, 1.0F);
    std::vector<float> h_dout(out_n);
    for (float& x : h_dout) {
        x = nd_out(rng);
    }
    DevBuf<float> d_dout(out_n);
    d_dout.copy_from(h_dout);

    DevBuf<float> g_emb(h_emb.size()), g_dw1_w(h_dw1_w.size()), g_dw1_b(h_dw1_b.size());
    DevBuf<float> g_dw2_w(h_dw2_w.size()), g_dw2_b(h_dw2_b.size());
    DevBuf<float> g_wx(h_wx.size()), g_wh(h_wh.size()), g_bx(h_bx.size()), g_bh(h_bh.size());
    EventGruGradViews gv{
        d_ev.ptr,
        d_len.ptr,
        d_dout.ptr,
        d_x0.ptr,
        d_c1.ptr,
        d_c2.ptr,
        d_h.ptr,
        d_gates.ptr,
        g_emb.ptr,
        g_dw1_w.ptr,
        g_dw1_b.ptr,
        g_dw2_w.ptr,
        g_dw2_b.ptr,
        g_wx.ptr,
        g_wh.ptr,
        g_bx.ptr,
        g_bh.ptr
    };
    launch_v72_event_gru_bwd(cublas, cfg, w, gv, ws, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    cublasDestroy(cublas);

    std::vector<double> tmp_out64;
    auto eval_loss_fp64 = [&]() -> double {
        eval_fwd_fp64(tmp_out64);
        double s = 0.0;
        for (std::size_t i = 0U; i < out_n; ++i) {
            s += tmp_out64[i] * static_cast<double>(h_dout[i]);
        }
        return s;
    };

    auto check_param = [&](std::vector<float>& hp, const DevBuf<float>& dg, const char* name) {
        const auto ag = dg.copy_to();
        const double eps = 1.0e-5;
        for (int probe = 0; probe < 8; ++probe) {
            const std::size_t idx = (static_cast<std::size_t>(probe) * 131U + 17U) % hp.size();
            const float orig = hp[idx];
            const float eps_f = 5.0e-4F;
            const float hp_p = orig + eps_f;
            const float hp_m = orig - eps_f;
            hp[idx] = hp_p;
            const double lp = eval_loss_fp64();
            hp[idx] = hp_m;
            const double lm = eval_loss_fp64();
            hp[idx] = orig;
            const double fd = (lp - lm) / (static_cast<double>(hp_p) - static_cast<double>(hp_m));
            const double an = static_cast<double>(ag[idx]);
            const double denom = std::max(1.0e-4, std::max(std::fabs(fd), std::fabs(an)));
            EXPECT_LT(std::fabs(fd - an) / denom, 1.0e-3)
                << name << "[" << idx << "] fd=" << fd << " an=" << an;
            (void)eps;
        }
    };

    check_param(h_emb, g_emb, "emb");
    check_param(h_dw1_w, g_dw1_w, "dw1_w");
    check_param(h_dw1_b, g_dw1_b, "dw1_b");
    check_param(h_dw2_w, g_dw2_w, "dw2_w");
    check_param(h_dw2_b, g_dw2_b, "dw2_b");
    check_param(h_wx, g_wx, "gru_wx");
    check_param(h_wh, g_wh, "gru_wh");
    check_param(h_bx, g_bx, "gru_bx");
    check_param(h_bh, g_bh, "gru_bh");
}

TEST(V72Phase0, AllActionsQPrivCentralFdGradcheck) {
    using namespace hydra3::v72;
    constexpr std::size_t B = 8U;
    std::vector<std::uint8_t> h_lc = {14, 7, 2, 1, 18, 9, 4, 11};
    std::vector<std::uint32_t> h_off(B);
    std::uint32_t total = 0U;
    for (std::size_t b = 0U; b < B; ++b) {
        h_off[b] = total;
        total += h_lc[b];
    }

    std::mt19937 rng(7777);
    std::normal_distribution<float> nd(0.0F, 0.5F);
    std::vector<float> h_logits(total), h_old_lp(total), h_q(total), h_adv(B);
    std::vector<std::uint8_t> h_chosen(B);
    for (std::size_t b = 0U; b < B; ++b) {
        h_chosen[b] = static_cast<std::uint8_t>(b % h_lc[b]);
        h_adv[b] = (b % 2U == 0U) ? 0.65F : -0.80F;
        float mx = -1e9F;
        const std::size_t base = h_off[b];
        for (std::size_t a = 0U; a < h_lc[b]; ++a) {
            const float v = nd(rng);
            h_logits[base + a] = v + 0.05F * nd(rng);
            h_old_lp[base + a] = v;
            h_q[base + a] = nd(rng) * 2.0F;
            mx = std::max(mx, v);
        }
        float se = 0.0F;
        for (std::size_t a = 0U; a < h_lc[b]; ++a) {
            se += std::exp(h_old_lp[base + a] - mx);
        }
        const float lz = mx + std::log(se);
        for (std::size_t a = 0U; a < h_lc[b]; ++a) {
            h_old_lp[base + a] -= lz;
        }
    }

    DevBuf<std::uint32_t> d_off(B);
    DevBuf<std::uint8_t> d_lc(B), d_ch(B);
    DevBuf<float> d_logits(total), d_old_lp(total), d_q(total), d_adv(B), d_dlogits(total),
        d_loss(2);
    d_off.copy_from(h_off);
    d_lc.copy_from(h_lc);
    d_ch.copy_from(h_chosen);
    d_logits.copy_from(h_logits);
    d_old_lp.copy_from(h_old_lp);
    d_q.copy_from(h_q);
    d_adv.copy_from(h_adv);

    AllActionsQPrivConfig
        cfg{static_cast<int>(B), 0.5F, 5.0F, 0.20F, 0.28F, 2.0F, 1.0F / static_cast<float>(B)};
    AllActionsQPrivViews v{
        d_off.ptr,
        d_lc.ptr,
        d_ch.ptr,
        d_logits.ptr,
        d_old_lp.ptr,
        d_q.ptr,
        d_adv.ptr,
        d_dlogits.ptr,
        d_loss.ptr
    };
    launch_v72_all_actions_qpriv_loss(cfg, v, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto an = d_dlogits.copy_to();

    auto eval_total_loss = [&]() -> double {
        d_loss.zero();
        launch_v72_all_actions_qpriv_loss(cfg, v, nullptr);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto ls = d_loss.copy_to();
        return static_cast<double>(cfg.alpha_q) * static_cast<double>(ls[0]) +
            static_cast<double>(1.0F - cfg.alpha_q) * static_cast<double>(ls[1]);
    };

    const float eps = 2.0e-3F;
    for (std::size_t i = 0; i < total; ++i) {
        const float orig = h_logits[i];
        h_logits[i] = orig + eps;
        d_logits.copy_from(h_logits);
        const double lp = eval_total_loss();
        h_logits[i] = orig - eps;
        d_logits.copy_from(h_logits);
        const double lm = eval_total_loss();
        h_logits[i] = orig;
        d_logits.copy_from(h_logits);
        const double fd = (lp - lm) / (2.0 * static_cast<double>(eps));
        const double denom =
            std::max(1.0e-3, std::max(std::fabs(fd), std::fabs(static_cast<double>(an[i]))));
        EXPECT_LT(std::fabs(fd - static_cast<double>(an[i])) / denom, 1.5e-2)
            << "row=" << i << " fd=" << fd << " an=" << an[i];
    }
}

TEST(V72Phase0, DrControlVariateExactZeroBiasAndGradcheck) {
    using namespace hydra3::v72;
    // Frontier §4.2 exact zero-extra-forward DR proof:
    // For ANY arbitrary WRONG/ADVERSARIAL critic C(a) != Q_true(a) and ANY c = alpha_q in [0, 1],
    // E_{A ~ pi}[ dL_dr / dz ] == exact true policy gradient -pi_k * (Q_true[k] - E[Q_true]).
    constexpr std::size_t kA = 5U;
    const std::vector<float> logits = {0.9F, -0.4F, 0.2F, 1.3F, -0.7F};
    const std::vector<float> q_true = {0.42F, -0.85F, 0.15F, 0.77F, -0.31F};
    // Deliberately adversarial/inverted critic C != Q_true!
    const std::vector<float> q_bad = {-0.90F, 1.25F, -0.60F, -0.50F, 0.95F};

    double mx = logits[0];
    for (float x : logits) {
        mx = std::max(mx, static_cast<double>(x));
    }
    double se = 0.0;
    for (float x : logits) {
        se += std::exp(static_cast<double>(x) - mx);
    }
    const double lz = mx + std::log(se);
    std::vector<float> old_lp(kA);
    std::vector<double> pi(kA);
    double v_true = 0.0;
    double v_bad = 0.0;
    for (std::size_t a = 0U; a < kA; ++a) {
        old_lp[a] = static_cast<float>(static_cast<double>(logits[a]) - lz);
        pi[a] = std::exp(static_cast<double>(old_lp[a]));
        v_true += pi[a] * static_cast<double>(q_true[a]);
        v_bad += pi[a] * static_cast<double>(q_bad[a]);
    }

    // Batch B=kA rows, row r simulates choosing action A=r with true return adv_td = Q_true[r] - V_bad.
    std::vector<std::uint32_t> h_off(kA);
    std::vector<std::uint8_t> h_lc(kA, static_cast<std::uint8_t>(kA));
    std::vector<std::uint8_t> h_ch(kA);
    std::vector<float> h_logits(kA * kA);
    std::vector<float> h_old_lp(kA * kA);
    std::vector<float> h_q(kA * kA);
    std::vector<float> h_adv(kA);
    for (std::size_t r = 0U; r < kA; ++r) {
        h_off[r] = static_cast<std::uint32_t>(r * kA);
        h_ch[r] = static_cast<std::uint8_t>(r);
        h_adv[r] = static_cast<float>(static_cast<double>(q_true[r]) - v_bad);
        for (std::size_t a = 0U; a < kA; ++a) {
            h_logits[r * kA + a] = logits[a];
            h_old_lp[r * kA + a] = old_lp[a];
            h_q[r * kA + a] = q_bad[a];
        }
    }

    DevBuf<std::uint32_t> d_off(kA);
    DevBuf<std::uint8_t> d_lc(kA), d_ch(kA);
    DevBuf<float> d_logits(kA * kA), d_old_lp(kA * kA), d_q(kA * kA), d_adv(kA), d_dlogits(kA * kA),
        d_loss(2);
    d_off.copy_from(h_off);
    d_lc.copy_from(h_lc);
    d_ch.copy_from(h_ch);
    d_logits.copy_from(h_logits);
    d_old_lp.copy_from(h_old_lp);
    d_q.copy_from(h_q);
    d_adv.copy_from(h_adv);

    AllActionsQPrivViews v{
        d_off.ptr,
        d_lc.ptr,
        d_ch.ptr,
        d_logits.ptr,
        d_old_lp.ptr,
        d_q.ptr,
        d_adv.ptr,
        d_dlogits.ptr,
        d_loss.ptr
    };

    for (const float alpha_c : {0.0F, 0.35F, 0.50F, 1.0F}) {
        AllActionsQPrivConfig
            cfg{static_cast<int>(kA), alpha_c, 10.0F, 0.20F, 0.28F, 2.0F, 1.0F, true};
        launch_v72_all_actions_qpriv_loss(cfg, v, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto g = d_dlogits.copy_to();
        for (std::size_t k = 0U; k < kA; ++k) {
            double eg = 0.0;
            for (std::size_t r = 0U; r < kA; ++r) {
                eg += pi[r] * static_cast<double>(g[r * kA + k]);
            }
            const double exact = -pi[k] * (static_cast<double>(q_true[k]) - v_true);
            EXPECT_NEAR(eg, exact, 1.0e-5) << "alpha_c=" << alpha_c << " k=" << k;
        }
    }

    // Also verify legacy blend (dr_control_variate=false) IS biased under adversarial Q_bad!
    AllActionsQPrivConfig
        cfg_legacy{static_cast<int>(kA), 0.50F, 10.0F, 0.20F, 0.28F, 2.0F, 1.0F, false};
    launch_v72_all_actions_qpriv_loss(cfg_legacy, v, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto gl = d_dlogits.copy_to();
    double max_bias = 0.0;
    for (std::size_t k = 0U; k < kA; ++k) {
        double eg = 0.0;
        for (std::size_t r = 0U; r < kA; ++r) {
            eg += pi[r] * static_cast<double>(gl[r * kA + k]);
        }
        const double exact = -pi[k] * (static_cast<double>(q_true[k]) - v_true);
        max_bias = std::max(max_bias, std::fabs(eg - exact));
    }
    EXPECT_GT(max_bias, 0.10);

    // Off-policy clipped adversarial opposite-sign test:
    // Shift current logits strongly away from old_lp so ratios span [0.4, 2.3], triggering
    // lower clip, upper clip, AND dual-clip while q_bad has opposite sign from adv_td!
    // Exact coupled-clipping DR control variate MUST satisfy:
    //   E_{A ~ pi_old}[grad(L_DAPO + L_CV)] == E_{A ~ pi_old}[grad(L_DAPO)] for ALL alpha_c!
    const std::vector<float> logits_off = {1.75F, -1.25F, 0.70F, 0.45F, -0.05F};
    std::vector<float> h_logits_off(kA * kA);
    for (std::size_t r = 0U; r < kA; ++r) {
        for (std::size_t a = 0U; a < kA; ++a) {
            h_logits_off[r * kA + a] = logits_off[a];
        }
    }
    d_logits.copy_from(h_logits_off);
    AllActionsQPrivConfig
        cfg_dapo0{static_cast<int>(kA), 0.0F, 10.0F, 0.04F, 0.06F, 1.5F, 1.0F, true};
    launch_v72_all_actions_qpriv_loss(cfg_dapo0, v, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto g_base = d_dlogits.copy_to();
    std::array<double, kA> e_base{};
    for (std::size_t k = 0U; k < kA; ++k) {
        for (std::size_t r = 0U; r < kA; ++r) {
            e_base[k] += pi[r] * static_cast<double>(g_base[r * kA + k]);
        }
    }
    for (const float alpha_c : {0.35F, 0.70F, 1.0F}) {
        AllActionsQPrivConfig
            cfg_off{static_cast<int>(kA), alpha_c, 10.0F, 0.04F, 0.06F, 1.5F, 1.0F, true};
        launch_v72_all_actions_qpriv_loss(cfg_off, v, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto g_off = d_dlogits.copy_to();
        for (std::size_t k = 0U; k < kA; ++k) {
            double eg = 0.0;
            for (std::size_t r = 0U; r < kA; ++r) {
                eg += pi[r] * static_cast<double>(g_off[r * kA + k]);
            }
            EXPECT_NEAR(eg, e_base[k], 1.0e-5)
                << "off-policy clipped DR bias at alpha_c=" << alpha_c << " k=" << k;
        }
    }
    // Verify analytical VJP of coupled-clipping DR matches central finite differences off-policy!
    {
        AllActionsQPrivConfig
            cfg_fd{static_cast<int>(kA), 0.50F, 10.0F, 0.04F, 0.06F, 1.5F, 1.0F, true};
        d_logits.copy_from(h_logits_off);
        launch_v72_all_actions_qpriv_loss(cfg_fd, v, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto an_off = d_dlogits.copy_to();
        auto eval_dr = [&]() -> double {
            d_loss.zero();
            launch_v72_all_actions_qpriv_loss(cfg_fd, v, nullptr);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto ls = d_loss.copy_to();
            return static_cast<double>(cfg_fd.alpha_q) * static_cast<double>(ls[0]) +
                static_cast<double>(ls[1]);
        };
        const float eps = 5.0e-3F;
        for (std::size_t i = 0U; i < kA * kA; ++i) {
            const float orig = h_logits_off[i];
            h_logits_off[i] = orig + eps;
            d_logits.copy_from(h_logits_off);
            const double lp = eval_dr();
            h_logits_off[i] = orig - eps;
            d_logits.copy_from(h_logits_off);
            const double lm = eval_dr();
            h_logits_off[i] = orig;
            d_logits.copy_from(h_logits_off);
            const double fd = (lp - lm) / (2.0 * static_cast<double>(eps));
            const double denom = std::max(
                2.0e-3,
                std::max(std::fabs(fd), std::fabs(static_cast<double>(an_off[i])))
            );
            EXPECT_LT(std::fabs(fd - static_cast<double>(an_off[i])) / denom, 2.0e-2)
                << "off-policy DR FD mismatch i=" << i << " fd=" << fd << " an=" << an_off[i];
        }
    }
}

TEST(V72Phase0, FrontierChiGeometryDisambiguation) {
    using namespace hydra3::v72;
    // Same called tile 5m (face=4, kind=3=kPubEvChi) in three distinct sequences:
    //   batch 0: 345m (meld_lo=2 -> chi_geom=3)
    //   batch 1: 456m (meld_lo=3 -> chi_geom=2)
    //   batch 2: 567m (meld_lo=4 -> chi_geom=1)
    constexpr std::size_t B = 3U;
    constexpr std::size_t T = 4U;
    constexpr std::size_t D = static_cast<std::size_t>(kV72EventDim);
    constexpr std::size_t K = static_cast<std::size_t>(kV72EventConvKernel);

    std::mt19937 rng(72601);
    std::normal_distribution<float> nd(0.0F, 0.2F);
    auto rand_vec = [&](std::size_t n) {
        std::vector<float> v(n);
        for (float& x : v) {
            x = nd(rng);
        }
        return v;
    };
    const std::vector<float> h_emb = rand_vec(static_cast<std::size_t>(kEventEmbTotalRows) * D);
    const std::vector<float> h_dw1_w = rand_vec(K * D);
    const std::vector<float> h_dw1_b = rand_vec(D);
    const std::vector<float> h_dw2_w = rand_vec(K * D);
    const std::vector<float> h_dw2_b = rand_vec(D);
    const std::vector<float> h_wx = rand_vec(3U * D * D);
    const std::vector<float> h_wh = rand_vec(3U * D * D);
    const std::vector<float> h_bx = rand_vec(3U * D);
    const std::vector<float> h_bh = rand_vec(3U * D);

    std::vector<std::uint32_t> h_ev(B * T, 0U);
    const std::uint32_t meld_los[3] = {2U, 3U, 4U};
    for (std::size_t b = 0U; b < B; ++b) {
        // rel_seat=1, kind=3 (kPubEvChi), tile37=4 (5m), post_rii=0, turn_b=1, meld_lo in {2,3,4}
        h_ev[b * T + 0U] =
            1U | (mahcu::kPubEvChi << 2U) | (4U << 6U) | (1U << 13U) | (meld_los[b] << 16U);
    }
    const std::vector<std::int32_t> h_len = {1, 1, 1};

    DevBuf<float> d_emb(h_emb.size()), d_dw1_w(h_dw1_w.size()), d_dw1_b(h_dw1_b.size());
    DevBuf<float> d_dw2_w(h_dw2_w.size()), d_dw2_b(h_dw2_b.size());
    DevBuf<float> d_wx(h_wx.size()), d_wh(h_wh.size()), d_bx(h_bx.size()), d_bh(h_bh.size());
    d_emb.copy_from(h_emb);
    d_dw1_w.copy_from(h_dw1_w);
    d_dw1_b.copy_from(h_dw1_b);
    d_dw2_w.copy_from(h_dw2_w);
    d_dw2_b.copy_from(h_dw2_b);
    d_wx.copy_from(h_wx);
    d_wh.copy_from(h_wh);
    d_bx.copy_from(h_bx);
    d_bh.copy_from(h_bh);
    DevBuf<std::uint32_t> d_ev(h_ev.size());
    DevBuf<std::int32_t> d_len(h_len.size());
    d_ev.copy_from(h_ev);
    d_len.copy_from(h_len);

    const std::size_t out_n = B * 39U * 2U * D;
    const std::size_t seq_n = B * T * D;
    DevBuf<float> d_out(out_n), d_x0(seq_n), d_c1(seq_n), d_c2(seq_n), d_h(seq_n),
        d_gates(seq_n * 3U);

    cublasHandle_t cublas = nullptr;
    ASSERT_EQ(cublasCreate(&cublas), CUBLAS_STATUS_SUCCESS);
    EventGruConfig cfg{
        static_cast<int>(B),
        static_cast<int>(T),
        static_cast<int>(D),
        static_cast<int>(K),
        false
    };
    DevBuf<float> d_ws(v72_event_gru_workspace_floats(cfg, true));
    const EventGruWorkspace ws = bind_event_gru_workspace(d_ws.ptr, cfg, true);
    EventGruWeights w{
        d_emb.ptr,
        d_dw1_w.ptr,
        d_dw1_b.ptr,
        d_dw2_w.ptr,
        d_dw2_b.ptr,
        d_wx.ptr,
        d_wh.ptr,
        d_bx.ptr,
        d_bh.ptr
    };
    EventGruFwdViews
        fv{d_ev.ptr, d_len.ptr, d_out.ptr, d_x0.ptr, d_c1.ptr, d_c2.ptr, d_h.ptr, d_gates.ptr};
    launch_v72_event_gru_fwd(cublas, cfg, w, fv, ws, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto out = d_out.copy_to();

    auto diff_l1 = [&](const std::vector<float>& vec, std::size_t b0, std::size_t b1) {
        double s = 0.0;
        const std::size_t stride = 39U * 2U * D;
        for (std::size_t i = 0U; i < stride; ++i) {
            s += std::fabs(static_cast<double>(vec[b0 * stride + i] - vec[b1 * stride + i]));
        }
        return s;
    };
    EXPECT_GT(diff_l1(out, 0U, 1U), 0.1);
    EXPECT_GT(diff_l1(out, 1U, 2U), 0.1);
    EXPECT_GT(diff_l1(out, 0U, 2U), 0.1);

    // Backward: verify chi_geom rows 63, 64, 65 all receive non-zero gradients on kPubEvChi!
    std::vector<float> h_dout(out_n, 0.1F);
    DevBuf<float> d_dout(out_n);
    d_dout.copy_from(h_dout);
    DevBuf<float> g_emb(h_emb.size()), g_dw1_w(h_dw1_w.size()), g_dw1_b(h_dw1_b.size());
    DevBuf<float> g_dw2_w(h_dw2_w.size()), g_dw2_b(h_dw2_b.size());
    DevBuf<float> g_wx(h_wx.size()), g_wh(h_wh.size()), g_bx(h_bx.size()), g_bh(h_bh.size());
    EventGruGradViews gv{
        d_ev.ptr,
        d_len.ptr,
        d_dout.ptr,
        d_x0.ptr,
        d_c1.ptr,
        d_c2.ptr,
        d_h.ptr,
        d_gates.ptr,
        g_emb.ptr,
        g_dw1_w.ptr,
        g_dw1_b.ptr,
        g_dw2_w.ptr,
        g_dw2_b.ptr,
        g_wx.ptr,
        g_wh.ptr,
        g_bx.ptr,
        g_bh.ptr
    };
    launch_v72_event_gru_bwd(cublas, cfg, w, gv, ws, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto ge = g_emb.copy_to();
    for (std::size_t row : {63U, 64U, 65U}) {
        double gn = 0.0;
        for (std::size_t d = 0U; d < D; ++d) {
            gn += std::fabs(static_cast<double>(ge[row * D + d]));
        }
        EXPECT_GT(gn, 1.0e-3) << "chi_geom row " << row;
    }

    // Negative check: kPubEvPon (4U) MUST NOT activate chi_geom rows 63..65 regardless of meld_lo!
    std::vector<std::uint32_t> h_ev_pon(B * T, 0U);
    for (std::size_t b = 0U; b < B; ++b) {
        h_ev_pon[b * T + 0U] =
            1U | (mahcu::kPubEvPon << 2U) | (4U << 6U) | (1U << 13U) | (meld_los[b] << 16U);
    }
    d_ev.copy_from(h_ev_pon);
    g_emb.zero();
    launch_v72_event_gru_fwd(cublas, cfg, w, fv, ws, nullptr);
    launch_v72_event_gru_bwd(cublas, cfg, w, gv, ws, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    cublasDestroy(cublas);

    const auto out_pon = d_out.copy_to();
    EXPECT_EQ(diff_l1(out_pon, 0U, 1U), 0.0);
    EXPECT_EQ(diff_l1(out_pon, 1U, 2U), 0.0);
    const auto ge_pon = g_emb.copy_to();
    for (std::size_t row : {63U, 64U, 65U}) {
        double gn = 0.0;
        for (std::size_t d = 0U; d < D; ++d) {
            gn += std::fabs(static_cast<double>(ge_pon[row * D + d]));
        }
        EXPECT_EQ(gn, 0.0) << "Pon must not write chi_geom row " << row;
    }
}

TEST(V72Phase0, P0WireHasAka5MeldAndGpuKokushiPrivQParity) {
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

    mahcu::State st{};
    mahcu::reset_state(st);
    st.current_player = 0;
    st.round.dealer = 0;
    st.round.next_deck_ix = 50;
    st.round.last_deck_ix = 14;
    st.round.dora_indicators[0] = 31;
    st.round.deck[mahcu::kFirstDoraIndicatorIndex] = 31;
    for (int i = 0; i <= 50; ++i) {
        if (i != mahcu::kFirstDoraIndicatorIndex) {
            st.round.deck[i] = static_cast<mahcu::i8>(i % 34);
        }
    }
    for (int p = 0; p < 4; ++p) {
        st.round.score[p] = 250;
        st.round.seat_wind[p] = static_cast<mahcu::i8>(p);
        st.players.is_hand_concealed[p] = (p != 3);
    }

    // Hero (seat 0): holds 1m (face 0) and 9m (face 8) so hero_deal_in reflects Kokushi waits.
    for (int f : {0, 8, 1, 2, 3, 10, 11, 12, 19, 20, 21, 23, 24, 25}) {
        st.players.hand[0][f] += 1;
        st.players.hand_with_red[0][f] += 1;
    }
    // Seat 1 (rel 0): 13-wait Kokushi Musou (all 13 orphans, closed hand).
    for (int f : {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33}) {
        st.players.hand[1][f] += 1;
        st.players.hand_with_red[1][f] += 1;
        st.players.can_win[1][f] = true;
    }
    // Seat 2 (rel 1): 1-wait Kokushi Musou (pair of 1m, missing 9m = face 8, closed hand).
    for (int f : {0, 0, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33}) {
        st.players.hand[2][f] += 1;
        st.players.hand_with_red[2][f] += 1;
    }
    st.players.can_win[2][8] = true;
    // Seat 3 (rel 2): 4 melds testing has_aka5 where the called target tile is BLACK:
    //   m0: PonRed on black 5m (4) -> has_aka5 = 1
    //   m1: ChiLRed on black 3m (2) -> has_aka5 = 1
    //   m2: OpenKan on black 5p (13) -> has_aka5 = 1
    //   m3: plain Pon on black 5s (22) -> has_aka5 = 0
    st.players.melds[3][0] = mahcu::meld_make(mahcu::kActionPonRed, 4, 1);
    st.players.melds[3][1] = mahcu::meld_make(mahcu::kActionChiLRed, 2, 3);
    st.players.melds[3][2] = mahcu::meld_make(mahcu::kActionOpenKan, 13, 2);
    st.players.melds[3][3] = mahcu::meld_make(mahcu::kActionPon, 22, 1);
    st.players.meld_counts[3] = 4;
    st.players.n_kan[3] = 1;
    st.players.hand[3][30] = 1;
    st.players.hand_with_red[3][30] = 1;
    st.players.can_win[3][30] = true;

    const mahcu::RuleConfig rules{};
    mahcu::V72EncodeMeta meta{};
    std::vector<mahcu::u16> h_tok71(mahcu::kTokenFloatsV71);
    std::vector<mahcu::u16> ref_tok72(mahcu::kTokenFloatsV72);
    std::vector<mahcu::u16> ref_priv72(mahcu::kPrivTokenFloatsV72);
    mahcu::encode_actor_tokens_v71(ts.view, st, rules, false, h_tok71.data(), nullptr);
    mahcu::encode_actor_tokens_v72(ts.view, st, rules, meta, false, ref_tok72.data(), nullptr);
    mahcu::encode_priv_tokens_v72(ts.view, st, rules, meta, ref_priv72.data());

    // Seat 3 is rel=3 -> row 34 + 3 = 37; meld m has_aka5 is col 65 + m*6 + 3.
    const mahcu::u16 bf1 = mahcu::token_wire_detail::float_to_bfloat16_bits(1.0F);
    const mahcu::u16 bf0 = mahcu::token_wire_detail::float_to_bfloat16_bits(0.0F);
    EXPECT_EQ(ref_tok72[37U * mahcu::kTokenWidthV72 + (65U + 0U * 6U + 3U)], bf1);
    EXPECT_EQ(ref_tok72[37U * mahcu::kTokenWidthV72 + (65U + 1U * 6U + 3U)], bf1);
    EXPECT_EQ(ref_tok72[37U * mahcu::kTokenWidthV72 + (65U + 2U * 6U + 3U)], bf1);
    EXPECT_EQ(ref_tok72[37U * mahcu::kTokenWidthV72 + (65U + 3U * 6U + 3U)], bf0);
    // New public cols: Seat 3 has 4 open melds (1 ChiL => chi_pos_mean = 1/3), Match col 100 = 1.0, col 105 = 0.25.
    EXPECT_EQ(
        ref_tok72[37U * mahcu::kTokenWidthV72 + 110U],
        mahcu::token_wire_detail::float_to_bfloat16_bits(1.0F / 3.0F)
    );
    EXPECT_EQ(ref_tok72[38U * mahcu::kTokenWidthV72 + 100U], bf1);
    EXPECT_EQ(
        ref_tok72[38U * mahcu::kTokenWidthV72 + 105U],
        mahcu::token_wire_detail::float_to_bfloat16_bits(0.25F)
    );

    // Verify GPU State path AND GPU Fast path match CPU ref bit-for-bit (has_aka5 + Kokushi PrivQ)!
    DevBuf<mahcu::State> d_st(1);
    DevBuf<mahcu::u16> d_t71(h_tok71.size()), d_t72(ref_tok72.size()), d_p72(ref_priv72.size());
    d_st.copy_from({st});
    d_t71.copy_from(h_tok71);
    mahcu::cuda_detail::PacketV72Config pcfg{1, rules, meta};
    pcfg.tables = dev_tables;
    mahcu::cuda_detail::launch_packet_v72_public_state(
        d_st.ptr,
        pcfg,
        {d_t71.ptr, d_t72.ptr, nullptr, nullptr},
        nullptr
    );
    mahcu::cuda_detail::launch_packet_v72_priv_state(
        d_st.ptr,
        dev_tables,
        pcfg,
        {d_t72.ptr, d_p72.ptr, nullptr, nullptr, nullptr},
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(d_t72.copy_to(), ref_tok72);
    EXPECT_EQ(d_p72.copy_to(), ref_priv72);

    // Check Kokushi waits & tenpai flags directly on priv72 (shifted to cols 128..143):
    constexpr std::size_t kPrivBase = static_cast<std::size_t>(mahcu::kTokenWidthV72);
    EXPECT_EQ(
        ref_priv72[35U * mahcu::kPrivTokenWidthV72 + kPrivBase + 2U],
        bf1
    );  // seat 1 tenpai == 1
    EXPECT_EQ(
        ref_priv72[36U * mahcu::kPrivTokenWidthV72 + kPrivBase + 2U],
        bf1
    );  // seat 2 tenpai == 1
    EXPECT_EQ(
        ref_priv72[35U * mahcu::kPrivTokenWidthV72 + kPrivBase + 10U],
        bf1
    );  // seat 1 dama tenpai == 1
    EXPECT_EQ(
        ref_priv72[36U * mahcu::kPrivTokenWidthV72 + kPrivBase + 10U],
        bf1
    );  // seat 2 dama tenpai == 1
    EXPECT_EQ(
        ref_priv72[0U * mahcu::kPrivTokenWidthV72 + kPrivBase + 4U],
        bf1
    );  // seat 1 waits on 1m
    EXPECT_EQ(
        ref_priv72[33U * mahcu::kPrivTokenWidthV72 + kPrivBase + 4U],
        bf1
    );  // seat 1 waits on Chun
    EXPECT_EQ(
        ref_priv72[0U * mahcu::kPrivTokenWidthV72 + kPrivBase + 8U],
        bf1
    );  // seat 1 nonfuriten danger 1m
    EXPECT_EQ(
        ref_priv72[0U * mahcu::kPrivTokenWidthV72 + kPrivBase + 14U],
        bf1
    );  // dama wait on 1m
    EXPECT_EQ(
        ref_priv72[8U * mahcu::kPrivTokenWidthV72 + kPrivBase + 5U],
        bf1
    );  // seat 2 waits on 9m
    EXPECT_EQ(
        ref_priv72[0U * mahcu::kPrivTokenWidthV72 + kPrivBase + 5U],
        bf0
    );  // seat 2 does NOT wait on 1m
    EXPECT_EQ(
        ref_priv72[38U * mahcu::kPrivTokenWidthV72 + kPrivBase + 11U],
        mahcu::token_wire_detail::float_to_bfloat16_bits(2.0F / 3.0F)
    );

    // Also verify GPU Fast path (`CudaBatch::encode_packet_v72_dense_async`) matches bit-exact!
    mahcu::EngineConfig ecfg{};
    mahcu::CudaBatch batch(ts.view, ecfg, 1, 72655ULL, false);
    batch.upload_states_async(&st, 1, nullptr);
    DevBuf<mahcu::u16> df_t71(h_tok71.size()), df_t72(ref_tok72.size()), df_p72(ref_priv72.size());
    DevBuf<mahcu::i8> df_desc(125U * 16U);
    mahcu::PacketV72DenseViews dv{};
    dv.tok_v71_bf16 = df_t71.ptr;
    dv.desc_i8 = df_desc.ptr;
    dv.tok_v72_pub_bf16 = df_t72.ptr;
    dv.tok_v72_priv_bf16 = df_p72.ptr;
    batch.encode_packet_v72_dense_async(dv, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(df_t72.copy_to(), ref_tok72);
    EXPECT_EQ(df_p72.copy_to(), ref_priv72);

    // W-01 Chankan 3-byte OOB regression check: p=3 (last player) with kan_declared=1 and red 5m
    // in hand_with_red[3] -> CPU extract_belief_targets_v71 must read hand_with_red[3] (37 bytes),
    // never OOB past hand[3] (34 bytes)!
    // Exact 13-tile hand with red 5m (slot 34): {0m, 6m, 234p, 234s, 678s, EE} -> waits on 4m & 7m!
    mahcu::State chk = st;
    chk.round.kan_declared = 1;
    chk.round.last_player = 3;
    chk.players.meld_counts[3] = 0;
    std::fill(std::begin(chk.players.hand[3]), std::end(chk.players.hand[3]), 0);
    std::fill(std::begin(chk.players.hand_with_red[3]), std::end(chk.players.hand_with_red[3]), 0);
    for (int f : {5, 10, 11, 12, 19, 20, 21, 23, 24, 25, 27, 27}) {
        chk.players.hand[3][f] += 1;
        chk.players.hand_with_red[3][f] += 1;
    }
    chk.players.hand[3][4] = 1;
    chk.players.hand_with_red[3][34] = 1;
    mahcu::BeliefTargetsV71 bel_chk{};
    mahcu::extract_belief_targets_v71(chk, bel_chk, &ts.view);
    EXPECT_EQ(bel_chk.b2a_tenpai[2], 1U);
    EXPECT_NE(bel_chk.b2b_waits[2] & (1ULL << 3U), 0ULL);  // 4m
    EXPECT_NE(bel_chk.b2b_waits[2] & (1ULL << 6U), 0ULL);  // 7m
}

}  // namespace
