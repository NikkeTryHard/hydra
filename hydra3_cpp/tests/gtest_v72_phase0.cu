#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "hydra3/v72/all_actions_qpriv.hpp"
#include "hydra3/v72/event_gru.hpp"
#include "hydra3/v72/v72_config.hpp"
#include "hydra3/v72/v72_gpu_target.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_wave4_ops.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire.hpp"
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
        // [P1-2c]: ls[0] already includes w_q (cfg.alpha_q).
        return static_cast<double>(ls[0]) +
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
            // [P1-2c]: ls[0] already includes w_q (cfg_fd.alpha_q).
            return static_cast<double>(ls[0]) + static_cast<double>(ls[1]);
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

TEST(V72Phase0, P04QBoost4SeatZeroRetCorruptionAndOppCvScaleZero) {
    using namespace hydra3::v72;
    constexpr int kT = 8;
    constexpr int kB = 4;
    constexpr std::size_t kTB = static_cast<std::size_t>(kT) * static_cast<std::size_t>(kB);

    std::mt19937 rng(72041);
    std::normal_distribution<float> nd(0.0F, 0.8F);
    std::vector<std::uint8_t> h_act(kTB);
    std::vector<std::uint8_t> h_valid(kTB, 1U);
    std::vector<std::uint8_t> h_term(kTB, 0U);
    std::vector<std::uint8_t> h_kyoku(kTB, 0U);
    std::vector<std::uint8_t> h_trk4(kTB * 4U, 0U);
    std::vector<float> h_rew4(kTB * 4U, 0.0F);
    std::vector<float> h_vexp(kTB, 0.0F);
    std::vector<float> h_qch(kTB, 0.0F);
    std::vector<float> h_ve4(kTB * 4U, 0.0F);
    std::vector<float> h_qc4(kTB * 4U, 0.0F);
    std::vector<float> h_cv4(kTB * 4U, 0.0F);
    std::vector<float> h_boot_rk4(static_cast<std::size_t>(kB) * 16U, 0.25F);

    for (int t = 0; t < kT; ++t) {
        for (int g = 0; g < kB; ++g) {
            const std::size_t i = static_cast<std::size_t>(t * kB + g);
            h_act[i] = static_cast<std::uint8_t>((t + g) & 3);
            if (t == 4 && g == 1) {
                h_term[i] = 1U;
                h_kyoku[i] = 1U;
            }
            for (int p = 0; p < 4; ++p) {
                h_trk4[i * 4U + static_cast<std::size_t>(p)] = static_cast<std::uint8_t>(p);
                h_rew4[i * 4U + static_cast<std::size_t>(p)] = 0.2F * nd(rng);
                h_ve4[i * 4U + static_cast<std::size_t>(p)] = nd(rng);
                h_qc4[i * 4U + static_cast<std::size_t>(p)] =
                    h_ve4[i * 4U + static_cast<std::size_t>(p)] + 1.5F * nd(rng);
                h_cv4[i * 4U + static_cast<std::size_t>(p)] = 0.3F * nd(rng);
            }
            h_vexp[i] = h_ve4[i * 4U];
            h_qch[i] = h_qc4[i * 4U];
        }
    }

    DevBuf<std::uint8_t> d_act(kTB), d_valid(kTB), d_term(kTB), d_kyoku(kTB), d_trk4(kTB * 4U);
    DevBuf<float> d_rew4(kTB * 4U), d_vexp(kTB), d_qch(kTB), d_ve4(kTB * 4U), d_qc4(kTB * 4U);
    DevBuf<float> d_cv4(kTB * 4U), d_boot(static_cast<std::size_t>(kB) * 16U);
    DevBuf<float> d_adv_base(kTB), d_ret_base(kTB), d_adv_s0(kTB), d_ret_s0(kTB);
    DevBuf<float> d_adv_raw(kTB), d_ocv_unit(kTB), d_adv_s65(kTB), d_ret_s65(kTB);
    DevBuf<float> d_adv_ch(kTB), d_ret_ch(kTB), d_adv_both(kTB), d_ret_both(kTB);
    DevBuf<float> d_ocv_both(kTB);
    d_act.copy_from(h_act);
    d_valid.copy_from(h_valid);
    d_term.copy_from(h_term);
    d_kyoku.copy_from(h_kyoku);
    d_trk4.copy_from(h_trk4);
    d_rew4.copy_from(h_rew4);
    d_vexp.copy_from(h_vexp);
    d_qch.copy_from(h_qch);
    d_ve4.copy_from(h_ve4);
    d_qc4.copy_from(h_qc4);
    d_cv4.copy_from(h_cv4);
    d_boot.copy_from(h_boot_rk4);

    auto make_views =
        [&](float* adv_o, float* ret_o, const float* cv4_opt, float* adv_raw_o, float* ocv_unit_o) {
            RlSeatGaeV72Views vw{};
            vw.actor_seat_tb = d_act.ptr;
            vw.valid_tb = d_valid.ptr;
            vw.rewards4_tb = d_rew4.ptr;
            vw.term_done_tb = d_term.ptr;
            vw.kyoku_done_tb = d_kyoku.ptr;
            vw.term_rank4_abs_tb = d_trk4.ptr;
            vw.v_exp_tb = d_vexp.ptr;
            vw.boot_rank4_abs_b = d_boot.ptr;
            vw.adv_out_tb = adv_o;
            vw.ret_out_tb = ret_o;
            vw.q_chosen_tb = d_qch.ptr;
            vw.v_exp4_rel_tb = d_ve4.ptr;
            vw.q_chosen4_rel_tb = d_qc4.ptr;
            vw.chance_cv4_tb = cv4_opt;
            vw.adv_raw_out_tb = adv_raw_o;
            vw.opp_cv_unit_out_tb = ocv_unit_o;
            return vw;
        };

    RlSeatGaeV72Config cfg_base{};
    cfg_base.horizon = kT;
    cfg_base.games = kB;
    cfg_base.gamma = 0.995F;
    cfg_base.gae_lambda = 0.95F;
    cfg_base.use_q_boost = true;
    cfg_base.qboost_4seat = false;
    cfg_base.opp_cv_scale = 0.0F;
    launch_v72_gae_4seat_semimdp(
        cfg_base,
        make_views(d_adv_base.ptr, d_ret_base.ptr, nullptr, nullptr, nullptr),
        nullptr
    );
    launch_v72_gae_4seat_semimdp(
        cfg_base,
        make_views(d_adv_ch.ptr, d_ret_ch.ptr, d_cv4.ptr, nullptr, nullptr),
        nullptr
    );

    RlSeatGaeV72Config cfg_s0 = cfg_base;
    cfg_s0.qboost_4seat = true;
    cfg_s0.opp_cv_scale = 0.0F;
    launch_v72_gae_4seat_semimdp(
        cfg_s0,
        make_views(d_adv_s0.ptr, d_ret_s0.ptr, nullptr, d_adv_raw.ptr, d_ocv_unit.ptr),
        nullptr
    );

    RlSeatGaeV72Config cfg_s65 = cfg_s0;
    cfg_s65.opp_cv_scale = 0.65F;
    launch_v72_gae_4seat_semimdp(
        cfg_s65,
        make_views(d_adv_s65.ptr, d_ret_s65.ptr, nullptr, nullptr, nullptr),
        nullptr
    );
    launch_v72_gae_4seat_semimdp(
        cfg_s65,
        make_views(d_adv_both.ptr, d_ret_both.ptr, d_cv4.ptr, nullptr, d_ocv_both.ptr),
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto adv_base = d_adv_base.copy_to();
    const auto ret_base = d_ret_base.copy_to();
    const auto adv_s0 = d_adv_s0.copy_to();
    const auto ret_s0 = d_ret_s0.copy_to();
    const auto adv_raw = d_adv_raw.copy_to();
    const auto ocv_unit = d_ocv_unit.copy_to();
    const auto adv_s65 = d_adv_s65.copy_to();
    const auto ret_s65 = d_ret_s65.copy_to();
    const auto adv_ch = d_adv_ch.copy_to();
    const auto adv_both = d_adv_both.copy_to();
    const auto ret_both = d_ret_both.copy_to();
    const auto ocv_both = d_ocv_both.copy_to();

    double ocv_l1 = 0.0;
    for (std::size_t i = 0U; i < kTB; ++i) {
        // [P0-4]: ret_out_tb MUST remain 100% bit-exact invariant across all qboost_4seat settings!
        EXPECT_FLOAT_EQ(ret_s0[i], ret_base[i]) << "i=" << i;
        EXPECT_FLOAT_EQ(ret_s65[i], ret_base[i]) << "i=" << i;
        EXPECT_FLOAT_EQ(ret_both[i], ret_base[i]) << "i=" << i;
        // opp_cv_scale == 0.0F MUST leave adv_out_tb bit-identical to qboost_4seat == false!
        EXPECT_FLOAT_EQ(adv_s0[i], adv_base[i]) << "i=" << i;
        EXPECT_FLOAT_EQ(adv_raw[i], adv_base[i]) << "i=" << i;
        // opp_cv_unit_out_tb MUST be uncontaminated by chance_cv4_tb and linearly scale adv_out!
        EXPECT_FLOAT_EQ(ocv_both[i], ocv_unit[i]) << "i=" << i;
        EXPECT_NEAR(adv_s65[i], adv_base[i] + 0.65F * ocv_unit[i], 1.0e-5F) << "i=" << i;
        EXPECT_NEAR(adv_both[i], adv_ch[i] + 0.65F * ocv_unit[i], 1.0e-5F) << "i=" << i;
        ocv_l1 += std::fabs(static_cast<double>(ocv_unit[i]));
    }
    EXPECT_GT(ocv_l1, 1.0);
}

TEST(V72Phase0, P11CertBottomWinMaskExemptionAndFwdKlAndDamaKl) {
    using namespace hydra3::v72;
    const std::uint16_t bf1 = mahcu::token_wire_detail::float_to_bfloat16_bits(1.0F);

    // Part A: [P1-1] CertBottom Tsumo (tok[38, 114]) and still_4th_ends (tok[38, 116]) exempt
    // win_bit (0x80U) in launch_v72_logsoftmax_sample while normal wins stay win-masked.
    {
        constexpr int kB = 4;
        constexpr int kK = 3;
        constexpr std::size_t kTC = static_cast<std::size_t>(kB * kK);
        const std::vector<std::uint32_t> h_off = {0U, 3U, 6U, 9U};
        const std::vector<std::uint8_t> h_lc(kB, static_cast<std::uint8_t>(kK));
        const std::vector<float> h_logits(kTC, 0.0F);
        std::vector<std::int8_t> h_desc(kTC * 16U, 0);
        for (int b = 0; b < kB; ++b) {
            const std::size_t base = static_cast<std::size_t>(b * kK) * 16U;
            h_desc[base + 1U] = static_cast<std::int8_t>(
                (b == 2) ? mahcu::token_wire_detail::kKindRon : mahcu::token_wire_detail::kKindTsumo
            );
            h_desc[base + 16U + 1U] =
                static_cast<std::int8_t>(mahcu::token_wire_detail::kKindDiscard);
            h_desc[base + 32U + 1U] =
                static_cast<std::int8_t>(mahcu::token_wire_detail::kKindDiscard);
        }
        std::vector<std::uint16_t> h_tok(
            static_cast<std::size_t>(kB) * static_cast<std::size_t>(kV72PublicWireFloats),
            0U
        );
        const std::size_t stride = static_cast<std::size_t>(kV72PublicWireFloats);
        const std::size_t m38 = 38U * static_cast<std::size_t>(kV72PublicWireWidth);
        h_tok[1U * stride + m38 + 114U] = bf1;  // CertBottom Tsumo
        h_tok[2U * stride + m38 + 116U] = bf1;  // still_4th_ends
        h_tok[3U * stride + m38 + 114U] = bf1;  // tested with tok_pub_bf16_opt == nullptr

        DevBuf<std::uint32_t> d_off(kB);
        DevBuf<std::uint8_t> d_lc(kB), d_cw(kB);
        DevBuf<float> d_logits(kTC);
        DevBuf<std::int8_t> d_desc(kTC * 16U);
        DevBuf<std::uint16_t> d_tok(h_tok.size());
        d_off.copy_from(h_off);
        d_lc.copy_from(h_lc);
        d_logits.copy_from(h_logits);
        d_desc.copy_from(h_desc);
        d_tok.copy_from(h_tok);

        RlSampleV72Views sv{};
        sv.logits = d_logits.ptr;
        sv.desc_i8 = d_desc.ptr;
        sv.offsets = d_off.ptr;
        sv.legal_count = d_lc.ptr;
        sv.cat_win_out = d_cw.ptr;
        sv.tok_pub_bf16_opt = reinterpret_cast<const __nv_bfloat16*>(d_tok.ptr);
        launch_v72_logsoftmax_sample({kB, 0.0F, 0ULL, 1ULL, 0U}, sv, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto cw = d_cw.copy_to();
        EXPECT_NE(cw[0] & 0x80U, 0U);
        EXPECT_EQ(cw[1] & 0x80U, 0U);
        EXPECT_EQ(cw[2] & 0x80U, 0U);
        EXPECT_EQ(cw[3] & 0x80U, 0U);

        sv.tok_pub_bf16_opt = nullptr;
        launch_v72_logsoftmax_sample({kB, 0.0F, 0ULL, 1ULL, 0U}, sv, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto cw_legacy = d_cw.copy_to();
        EXPECT_NE(cw_legacy[3] & 0x80U, 0U);
    }

    // Part B: Win-masked Forward-KL KL(U || pi) exact analytical gradient + win-mask check.
    {
        constexpr int kB = 3;
        constexpr int kK = 4;
        constexpr std::size_t kTC = static_cast<std::size_t>(kB * kK);
        const std::vector<std::uint32_t> h_off = {0U, 4U, 8U};
        const std::vector<std::uint8_t> h_lc(kB, static_cast<std::uint8_t>(kK));
        const std::vector<std::uint8_t> h_cw = {0U, 0x81U, 0x82U};
        const std::vector<float> h_logits =
            {1.1F, -0.3F, 0.4F, -0.8F, 0.7F, 0.2F, -0.5F, 0.9F, -0.6F, 1.3F, 0.1F, -0.2F};
        std::vector<std::uint16_t> h_tok(
            static_cast<std::size_t>(kB) * static_cast<std::size_t>(kV72PublicWireFloats),
            0U
        );
        // Game 2 has win_bit=0x80U AND tok[38, 114]=1 -> defense-in-depth unmasks Forward-KL!
        h_tok
            [2U * static_cast<std::size_t>(kV72PublicWireFloats) +
             38U * static_cast<std::size_t>(kV72PublicWireWidth) + 114U] = bf1;

        DevBuf<std::uint32_t> d_off(kB);
        DevBuf<std::uint8_t> d_lc(kB), d_cw(kB);
        DevBuf<float> d_logits(kTC), d_dl(kTC);
        DevBuf<std::uint16_t> d_tok(h_tok.size());
        d_off.copy_from(h_off);
        d_lc.copy_from(h_lc);
        d_cw.copy_from(h_cw);
        d_logits.copy_from(h_logits);
        d_tok.copy_from(h_tok);

        RlRegV72Config rc{};
        rc.batch = kB;
        rc.kl_ema_beta = 0.0F;
        rc.kl_bc_beta = 0.0F;
        rc.kl_old_beta = 0.0F;
        rc.kl_unif_beta = 0.0F;
        rc.ent_alpha0 = 0.0F;
        rc.ent_alpha1 = 0.0F;
        rc.ent_alpha2 = 0.0F;
        rc.ent_alpha3 = 0.0F;
        rc.kl_unif_fwd_w[0] = 0.012F;
        rc.kl_unif_fwd_w[1] = 0.020F;
        rc.kl_unif_fwd_w[2] = 0.030F;
        rc.loss_scale = 0.5F;

        RlRegV72Views rv{};
        rv.offsets = d_off.ptr;
        rv.legal_count = d_lc.ptr;
        rv.cat_win = d_cw.ptr;
        rv.logits = d_logits.ptr;
        rv.d_logits_io = d_dl.ptr;
        rv.tok_pub_bf16_opt = reinterpret_cast<const __nv_bfloat16*>(d_tok.ptr);
        launch_v72_rl_reg_loss_bwd(rc, rv, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto dl = d_dl.copy_to();

        auto check_game = [&](int g, float eff_w) {
            const std::size_t base = static_cast<std::size_t>(g * kK);
            double mx = h_logits[base];
            for (int a = 1; a < kK; ++a) {
                mx =
                    std::max(mx, static_cast<double>(h_logits[base + static_cast<std::size_t>(a)]));
            }
            double se = 0.0;
            for (int a = 0; a < kK; ++a) {
                se += std::exp(
                    static_cast<double>(h_logits[base + static_cast<std::size_t>(a)]) - mx
                );
            }
            for (int a = 0; a < kK; ++a) {
                const double p =
                    std::exp(
                        static_cast<double>(h_logits[base + static_cast<std::size_t>(a)]) - mx
                    ) /
                    se;
                const double exp_g =
                    static_cast<double>(eff_w) * (p - 1.0 / static_cast<double>(kK)) * 0.5;
                EXPECT_NEAR(dl[base + static_cast<std::size_t>(a)], exp_g, 1.0e-6)
                    << "g=" << g << " a=" << a;
            }
        };
        check_game(0, 0.012F);
        check_game(1, 0.0F);
        check_game(2, 0.030F);
    }

    // Part C: Conditional Tenpai Dama-vs-Riichi KL (two-sided + one-sided dama_yaku_live FD check).
    {
        constexpr int kK = 5;
        const std::vector<std::uint32_t> h_off = {0U};
        const std::vector<std::uint8_t> h_lc = {static_cast<std::uint8_t>(kK)};
        const std::vector<std::uint8_t> h_cw = {1U};
        std::vector<std::int8_t> h_desc(static_cast<std::size_t>(kK) * 16U, 0);
        auto set_desc = [&](int a, int kind, int face, int decl_rii) {
            const std::size_t row = static_cast<std::size_t>(a) * 16U;
            h_desc[row + 1U] = static_cast<std::int8_t>(kind);
            h_desc[row + 3U] = static_cast<std::int8_t>(face);
            h_desc[row + 6U] = static_cast<std::int8_t>(decl_rii);
        };
        set_desc(0, mahcu::token_wire_detail::kKindRiichiDiscard, 5, 1);
        set_desc(1, mahcu::token_wire_detail::kKindDiscard, 5, 0);
        set_desc(2, mahcu::token_wire_detail::kKindRiichiDiscard, 10, 1);
        set_desc(3, mahcu::token_wire_detail::kKindTsumogiri, 10, 0);
        set_desc(4, mahcu::token_wire_detail::kKindDiscard, 20, 0);  // junk fold

        std::vector<std::uint16_t> h_tok(static_cast<std::size_t>(kV72PublicWireFloats), 0U);
        // Only face 5 has dama_yaku_live >= 0.5; face 10 has 0.0.
        h_tok[5U * static_cast<std::size_t>(kV72PublicWireWidth) + 112U] = bf1;

        std::vector<float> h_logits = {1.2F, -0.5F, 0.8F, 0.1F, -0.9F};
        DevBuf<std::uint32_t> d_off(1);
        DevBuf<std::uint8_t> d_lc(1), d_cw(1);
        DevBuf<std::int8_t> d_desc(h_desc.size());
        DevBuf<std::uint16_t> d_tok(h_tok.size());
        DevBuf<float> d_logits(kK), d_dl(kK);
        d_off.copy_from(h_off);
        d_lc.copy_from(h_lc);
        d_cw.copy_from(h_cw);
        d_desc.copy_from(h_desc);
        d_tok.copy_from(h_tok);
        d_logits.copy_from(h_logits);

        auto eval_rd_loss_host =
            [&](const std::vector<float>& z, bool one_sided, float p_t, float beta) {
                const auto lse2 = [](double a, double b) {
                    const double m = std::max(a, b);
                    return m + std::log(std::exp(a - m) + std::exp(b - m));
                };
                const double zd = one_sided ? static_cast<double>(z[1]) : lse2(z[1], z[3]);
                const double zr = one_sided ? static_cast<double>(z[0]) : lse2(z[0], z[2]);
                const double zdr = lse2(zd, zr);
                const double lpd = zd - zdr;
                const double lpr = zr - zdr;
                const double pt = static_cast<double>(p_t);
                const double loss = one_sided ? std::max(0.0, std::log(std::max(pt, 1.0e-6)) - lpd)
                                              : -(pt * lpd + (1.0 - pt) * lpr);
                return static_cast<double>(beta) * loss;
            };

        for (const bool one_sided : {false, true}) {
            RlRegV72Config rc{};
            rc.batch = 1;
            rc.kl_ema_beta = 0.0F;
            rc.kl_bc_beta = 0.0F;
            rc.ent_alpha0 = 0.0F;
            rc.ent_alpha1 = 0.0F;
            rc.ent_alpha2 = 0.0F;
            rc.ent_alpha3 = 0.0F;
            rc.kl_riichi_dama_beta = 0.25F;
            rc.p_dama_target = 0.35F;
            rc.kl_riichi_dama_one_sided = one_sided;
            rc.loss_scale = 1.0F;

            d_dl.zero();
            RlRegV72Views rv{};
            rv.offsets = d_off.ptr;
            rv.legal_count = d_lc.ptr;
            rv.cat_win = d_cw.ptr;
            rv.logits = d_logits.ptr;
            rv.d_logits_io = d_dl.ptr;
            rv.desc_i8_opt = d_desc.ptr;
            rv.tok_pub_bf16_opt = reinterpret_cast<const __nv_bfloat16*>(d_tok.ptr);
            launch_v72_rl_reg_loss_bwd(rc, rv, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto an = d_dl.copy_to();
            EXPECT_FLOAT_EQ(an[4], 0.0F);
            if (one_sided) {
                EXPECT_FLOAT_EQ(an[2], 0.0F);
                EXPECT_FLOAT_EQ(an[3], 0.0F);
            }
            const float eps = 1.0e-3F;
            for (int a = 0; a < kK; ++a) {
                auto zp = h_logits;
                auto zm = h_logits;
                zp[static_cast<std::size_t>(a)] += eps;
                zm[static_cast<std::size_t>(a)] -= eps;
                const double fd = (eval_rd_loss_host(zp, one_sided, 0.35F, 0.25F) -
                                   eval_rd_loss_host(zm, one_sided, 0.35F, 0.25F)) /
                    (2.0 * static_cast<double>(eps));
                EXPECT_NEAR(an[static_cast<std::size_t>(a)], fd, 1.0e-4)
                    << "one_sided=" << one_sided << " a=" << a;
            }
        }
        // One-sided ReLU deadzone: when p_D > p_t (z[1] >> z[0]), all grads MUST be exact 0.0F!
        std::vector<float> h_dead = {0.0F, 2.0F, 0.8F, 0.1F, -0.9F};
        d_logits.copy_from(h_dead);
        d_dl.zero();
        RlRegV72Config rc_dead{};
        rc_dead.batch = 1;
        rc_dead.kl_ema_beta = 0.0F;
        rc_dead.kl_bc_beta = 0.0F;
        rc_dead.ent_alpha0 = 0.0F;
        rc_dead.ent_alpha1 = 0.0F;
        rc_dead.ent_alpha2 = 0.0F;
        rc_dead.ent_alpha3 = 0.0F;
        rc_dead.kl_riichi_dama_beta = 0.25F;
        rc_dead.p_dama_target = 0.35F;
        rc_dead.kl_riichi_dama_one_sided = true;
        rc_dead.loss_scale = 1.0F;
        RlRegV72Views rv_dead{};
        rv_dead.offsets = d_off.ptr;
        rv_dead.legal_count = d_lc.ptr;
        rv_dead.cat_win = d_cw.ptr;
        rv_dead.logits = d_logits.ptr;
        rv_dead.d_logits_io = d_dl.ptr;
        rv_dead.desc_i8_opt = d_desc.ptr;
        rv_dead.tok_pub_bf16_opt = reinterpret_cast<const __nv_bfloat16*>(d_tok.ptr);
        launch_v72_rl_reg_loss_bwd(rc_dead, rv_dead, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto dead_g = d_dl.copy_to();
        for (int a = 0; a < kK; ++a) {
            EXPECT_FLOAT_EQ(dead_g[static_cast<std::size_t>(a)], 0.0F);
        }
    }
}

TEST(V72Phase0, P12cDrPGateZeroBiasAndP14CriticEvHeroMask) {
    using namespace hydra3::v72;
    // Part A: [P1-2c] loss_out[0] * w_q + dr_p_gate_p0 exact zero bias & FD check.
    {
        constexpr std::size_t kA = 4U;
        const std::vector<float> logits = {1.5F, 0.2F, -1.2F, -2.4F};
        const std::vector<float> q_true = {0.3F, -0.7F, 0.9F, -0.4F};
        const std::vector<float> q_bad = {-0.8F, 1.1F, -0.5F, 1.3F};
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
        std::vector<std::uint32_t> h_off(kA);
        std::vector<std::uint8_t> h_lc(kA, static_cast<std::uint8_t>(kA));
        std::vector<std::uint8_t> h_ch(kA);
        std::vector<std::uint8_t> h_cw(kA, 2U);
        std::vector<float> h_logits(kA * kA), h_old_lp(kA * kA), h_q(kA * kA), h_adv(kA);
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
        DevBuf<std::uint8_t> d_lc(kA), d_ch(kA), d_cw(kA);
        DevBuf<float> d_logits(kA * kA), d_old_lp(kA * kA), d_q(kA * kA), d_adv(kA),
            d_dlogits(kA * kA), d_loss(2);
        d_off.copy_from(h_off);
        d_lc.copy_from(h_lc);
        d_ch.copy_from(h_ch);
        d_cw.copy_from(h_cw);
        d_logits.copy_from(h_logits);
        d_old_lp.copy_from(h_old_lp);
        d_q.copy_from(h_q);
        d_adv.copy_from(h_adv);

        AllActionsQPrivConfig cfg{};
        cfg.batch = static_cast<int>(kA);
        cfg.alpha_q = 1.0F;
        cfg.adv_clip = 10.0F;
        cfg.dr_control_variate = true;
        cfg.adaptive_cstar = true;
        cfg.cstar_cat[2] = 0.60F;
        cfg.dr_p_gate_p0 = 0.25F;
        AllActionsQPrivViews vw{};
        vw.offsets = d_off.ptr;
        vw.legal_count = d_lc.ptr;
        vw.chosen_idx = d_ch.ptr;
        vw.logits = d_logits.ptr;
        vw.old_logp = d_old_lp.ptr;
        vw.q_priv = d_q.ptr;
        vw.adv_td_chosen = d_adv.ptr;
        vw.d_logits = d_dlogits.ptr;
        vw.loss_out = d_loss.ptr;
        vw.cat_win = d_cw.ptr;

        launch_v72_all_actions_qpriv_loss(cfg, vw, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto g = d_dlogits.copy_to();
        for (std::size_t k = 0U; k < kA; ++k) {
            double eg = 0.0;
            for (std::size_t r = 0U; r < kA; ++r) {
                eg += pi[r] * static_cast<double>(g[r * kA + k]);
            }
            const double exact = -pi[k] * (static_cast<double>(q_true[k]) - v_true);
            EXPECT_NEAR(eg, exact, 1.0e-5) << "dr_p_gate_p0 bias k=" << k;
        }
        // Central FD check of weighted loss_out[0] + loss_out[1] under adaptive_cstar + dr_p_gate!
        auto eval_tot = [&]() -> double {
            d_loss.zero();
            launch_v72_all_actions_qpriv_loss(cfg, vw, nullptr);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto ls = d_loss.copy_to();
            return static_cast<double>(ls[0]) + static_cast<double>(ls[1]);
        };
        const float eps = 2.0e-3F;
        for (std::size_t i = 0U; i < kA * kA; ++i) {
            const float orig = h_logits[i];
            h_logits[i] = orig + eps;
            d_logits.copy_from(h_logits);
            const double lp = eval_tot();
            h_logits[i] = orig - eps;
            d_logits.copy_from(h_logits);
            const double lm = eval_tot();
            h_logits[i] = orig;
            d_logits.copy_from(h_logits);
            const double fd = (lp - lm) / (2.0 * static_cast<double>(eps));
            EXPECT_NEAR(g[i], fd, 5.0e-3) << "i=" << i;
        }
    }

    // Part B: [P1-4] launch_v72_critic_ev_stats skips non-hero rows when hero_mask_opt != nullptr.
    {
        constexpr int kN = 4;
        const std::vector<float> h_pred = {1.0F, 999.0F, 3.0F, -999.0F};
        const std::vector<float> h_tgt = {1.0F, 0.0F, 3.0F, 0.0F};
        const std::vector<std::uint8_t> h_val = {1U, 1U, 1U, 1U};
        const std::vector<std::uint8_t> h_hero = {1U, 0U, 1U, 0U};
        DevBuf<float> d_pred(kN), d_tgt(kN);
        DevBuf<std::uint8_t> d_val(kN), d_hero(kN);
        DevBuf<double> d_st(6);
        d_pred.copy_from(h_pred);
        d_tgt.copy_from(h_tgt);
        d_val.copy_from(h_val);
        d_hero.copy_from(h_hero);
        launch_v72_critic_ev_stats(
            kN,
            d_pred.ptr,
            d_tgt.ptr,
            d_val.ptr,
            d_st.ptr,
            nullptr,
            d_hero.ptr
        );
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto st = d_st.copy_to();
        EXPECT_DOUBLE_EQ(st[5], 2.0);
        EXPECT_DOUBLE_EQ(st[0], 4.0);
        EXPECT_DOUBLE_EQ(st[3], 0.0);
        EXPECT_DOUBLE_EQ(st[4], 0.0);
    }
}

TEST(V72Phase0, Wave4bHbspoV2BoundDrZeroBiasAndAbc2TvMask) {
    using namespace hydra3::v72;
    using Bf16 = __nv_bfloat16;

    // Part A: h_BSPO_v2 C^1 log-compressed d_h_dr exact <= 3|x| logit-grad bound on BOTH x > 0
    // and x < 0, C^1 continuity across r == r_max, non-zero bounded restoring gradient for
    // r > r_max, central FD check against loss_out, and exact r == 1.0 PPO equivalence.
    {
        const std::array<float, 2> x_vals = {1.7F, -1.7F};
        const std::array<float, 13> ratios = {
            0.05F,
            0.50F,
            0.85F,
            1.00F,
            1.08F,
            1.25F,
            1.60F,
            1.999F,
            2.000F,
            2.001F,
            2.05F,
            3.00F,
            8.00F
        };
        DevBuf<std::uint32_t> d_off(1U);
        DevBuf<std::uint8_t> d_lc(1U), d_ch(1U);
        DevBuf<float> d_logits(2U), d_old_lp(2U), d_q(2U), d_adv(1U), d_dl(2U), d_loss(2U);
        d_off.copy_from({0U});
        d_lc.copy_from({2U});
        d_ch.copy_from({0U});
        d_q.copy_from({0.0F, 0.0F});

        for (float x : x_vals) {
            d_adv.copy_from({x});
            float g_lp_1999 = 0.0F;
            float g_lp_2000 = 0.0F;
            float g_lp_2001 = 0.0F;
            for (float r_tgt : ratios) {
                // Use normalized p_old = [0.10, 0.90] so p_cur = r_tgt * 0.10 stays in (0, 1)
                // across all r_tgt in [0.05, 8.00]. Softmax VJP gives dL/dz_0 = (1 - p_cur) * dL/d(log pi_0).
                const float p_old0 = 0.10F;
                const float p_cur0 = r_tgt * p_old0;
                const float z0 = std::log(p_cur0);
                const float z1 = std::log(1.0F - p_cur0);
                const float old_lp0 = std::log(p_old0);
                const float old_lp1 = std::log(1.0F - p_old0);
                std::vector<float> h_z = {z0, z1};
                d_logits.copy_from(h_z);
                d_old_lp.copy_from({old_lp0, old_lp1});

                AllActionsQPrivConfig cfg{};
                cfg.batch = 1;
                cfg.alpha_q = 0.0F;
                cfg.clip_lo = 0.06F;
                cfg.clip_hi = 0.10F;
                cfg.dual_clip = 2.0F;
                cfg.dr_control_variate = false;
                cfg.use_hbspo = true;
                cfg.hbspo_eps_mult = 1.4F;
                cfg.hbspo_r_max = 2.0F;

                AllActionsQPrivViews vw{};
                vw.offsets = d_off.ptr;
                vw.legal_count = d_lc.ptr;
                vw.chosen_idx = d_ch.ptr;
                vw.logits = d_logits.ptr;
                vw.old_logp = d_old_lp.ptr;
                vw.q_priv = d_q.ptr;
                vw.adv_td_chosen = d_adv.ptr;
                vw.d_logits = d_dl.ptr;
                vw.loss_out = d_loss.ptr;

                d_loss.zero();
                launch_v72_all_actions_qpriv_loss(cfg, vw, nullptr);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                const auto g = d_dl.copy_to();

                // Recover exact dL/d(log pi_0) = dL/dz_0 / (1 - p_cur0).
                const float g_logp0 = g[0] / (1.0F - p_cur0);
                EXPECT_LE(std::fabs(g_logp0), 3.0F * std::fabs(x) + 1.0e-3F)
                    << "h_BSPO_v2 violated <= 3|x| bound for x=" << x << " r=" << r_tgt;
                if (std::fabs(r_tgt - 1.999F) < 1.0e-5F) {
                    g_lp_1999 = g_logp0;
                } else if (std::fabs(r_tgt - 2.000F) < 1.0e-5F) {
                    g_lp_2000 = g_logp0;
                } else if (std::fabs(r_tgt - 2.001F) < 1.0e-5F) {
                    g_lp_2001 = g_logp0;
                }
                if (r_tgt > 2.0005F) {
                    // C^1 log compression preserves smooth, non-zero, bounded restoring pullback
                    // dL/d(log pi) = -r_max * dh/dr_tilde = (0.5 if x>0 else 1.5) * r_max * |x|.
                    const float exp_g_lp =
                        ((x >= 0.0F) ? 0.5F : 1.5F) * cfg.hbspo_r_max * std::fabs(x);
                    EXPECT_GT(g_logp0, 0.0F)
                        << "restoring grad vanished for x=" << x << " r=" << r_tgt;
                    EXPECT_NEAR(g_logp0, exp_g_lp, 1.0e-4F)
                        << "C^1 pullback mismatch for x=" << x << " r=" << r_tgt;
                    EXPECT_NEAR(g[0], (1.0F - p_cur0) * exp_g_lp, 1.0e-4F);
                    EXPECT_NEAR(g[1], -g[0], 1.0e-5F);
                } else if (std::fabs(r_tgt - 1.0F) < 1.0e-5F) {
                    EXPECT_NEAR(g_logp0, -x, 1.0e-5F);
                }
                {
                    const float eps = 1.0e-3F;
                    d_logits.copy_from({z0 + eps, z1});
                    d_loss.zero();
                    launch_v72_all_actions_qpriv_loss(cfg, vw, nullptr);
                    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                    const float lp = d_loss.copy_to()[1];
                    d_logits.copy_from({z0 - eps, z1});
                    d_loss.zero();
                    launch_v72_all_actions_qpriv_loss(cfg, vw, nullptr);
                    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                    const float lm = d_loss.copy_to()[1];
                    const double fd = (static_cast<double>(lp) - static_cast<double>(lm)) /
                        (2.0 * static_cast<double>(eps));
                    EXPECT_NEAR(g[0], fd, 5.0e-3) << "FD mismatch x=" << x << " r=" << r_tgt;
                }
            }
            // C^1 continuity across r == r_max = 2.0 (zero cliff between 1.999, 2.000, and 2.001).
            EXPECT_NEAR(g_lp_2000, g_lp_1999, 5.0e-3F) << "C^1 left jump at r_max for x=" << x;
            EXPECT_NEAR(g_lp_2001, g_lp_2000, 1.0e-4F) << "C^1 right jump at r_max for x=" << x;
        }
    }

    // Part B: Exact off-policy DR-CV zero-bias cancellation under use_hbspo = true!
    {
        constexpr std::size_t kA = 4U;
        const std::vector<float> old_z = {1.1F, 0.2F, -0.8F, -1.7F};
        const std::vector<float> cur_z = {1.45F, -0.05F, -0.35F, -1.95F};  // r != 1 across actions
        const std::vector<float> q_true = {0.45F, -0.60F, 0.85F, -0.30F};
        const std::vector<float> q_bad = {-1.1F, 0.95F, -0.40F, 1.25F};

        double mx_o = old_z[0];
        for (float v : old_z) {
            mx_o = std::max(mx_o, static_cast<double>(v));
        }
        double se_o = 0.0;
        for (float v : old_z) {
            se_o += std::exp(static_cast<double>(v) - mx_o);
        }
        const double lz_o = mx_o + std::log(se_o);
        std::vector<float> old_lp(kA);
        std::vector<double> pi_old(kA);
        double v_bad = 0.0;
        for (std::size_t a = 0U; a < kA; ++a) {
            old_lp[a] = static_cast<float>(static_cast<double>(old_z[a]) - lz_o);
            pi_old[a] = std::exp(static_cast<double>(old_lp[a]));
            v_bad += pi_old[a] * static_cast<double>(q_bad[a]);
        }

        std::vector<std::uint32_t> h_off(kA);
        std::vector<std::uint8_t> h_lc(kA, static_cast<std::uint8_t>(kA));
        std::vector<std::uint8_t> h_ch(kA);
        std::vector<float> h_z(kA * kA), h_olp(kA * kA), h_q(kA * kA), h_adv(kA);
        for (std::size_t r = 0U; r < kA; ++r) {
            h_off[r] = static_cast<std::uint32_t>(r * kA);
            h_ch[r] = static_cast<std::uint8_t>(r);
            h_adv[r] = static_cast<float>(static_cast<double>(q_true[r]) - v_bad);
            for (std::size_t a = 0U; a < kA; ++a) {
                h_z[r * kA + a] = cur_z[a];
                h_olp[r * kA + a] = old_lp[a];
                h_q[r * kA + a] = q_bad[a];
            }
        }
        DevBuf<std::uint32_t> d_off(kA);
        DevBuf<std::uint8_t> d_lc(kA), d_ch(kA);
        DevBuf<float> d_z(kA * kA), d_olp(kA * kA), d_q(kA * kA), d_adv(kA), d_dl(kA * kA);
        d_off.copy_from(h_off);
        d_lc.copy_from(h_lc);
        d_ch.copy_from(h_ch);
        d_z.copy_from(h_z);
        d_olp.copy_from(h_olp);
        d_q.copy_from(h_q);
        d_adv.copy_from(h_adv);

        auto run_dr = [&](float alpha_q) -> std::vector<double> {
            AllActionsQPrivConfig cfg{};
            cfg.batch = static_cast<int>(kA);
            cfg.alpha_q = alpha_q;
            cfg.adv_clip = 5.0F;
            cfg.clip_lo = 0.06F;
            cfg.clip_hi = 0.10F;
            cfg.dr_control_variate = true;
            cfg.use_hbspo = true;
            cfg.hbspo_eps_mult = 1.4F;
            cfg.hbspo_r_max = 2.0F;
            AllActionsQPrivViews vw{};
            vw.offsets = d_off.ptr;
            vw.legal_count = d_lc.ptr;
            vw.chosen_idx = d_ch.ptr;
            vw.logits = d_z.ptr;
            vw.old_logp = d_olp.ptr;
            vw.q_priv = d_q.ptr;
            vw.adv_td_chosen = d_adv.ptr;
            vw.d_logits = d_dl.ptr;
            launch_v72_all_actions_qpriv_loss(cfg, vw, nullptr);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto g = d_dl.copy_to();
            std::vector<double> eg(kA, 0.0);
            for (std::size_t k = 0U; k < kA; ++k) {
                for (std::size_t r = 0U; r < kA; ++r) {
                    eg[k] += pi_old[r] * static_cast<double>(g[r * kA + k]);
                }
            }
            return eg;
        };

        const auto eg_base = run_dr(0.0F);
        const auto eg_dr = run_dr(1.0F);
        for (std::size_t k = 0U; k < kA; ++k) {
            EXPECT_NEAR(eg_dr[k], eg_base[k], 1.0e-5) << "h_BSPO_v2 DR zero-bias failed k=" << k;
        }
    }

    // Part C: ABC-2 TV-lane & non-hero strict zero-mask check + ABC-1b distill FD gradcheck.
    {
        constexpr int kB = 4;
        std::vector<float> h_src(static_cast<std::size_t>(kB) * 16U, 0.0F);
        std::vector<Bf16> h_priv(static_cast<std::size_t>(kB) * 16U);
        // Row 0 & Row 3: valid hero rows; Row 1: zeroed TV held-out lane; Row 2: non-hero row.
        for (int s = 0; s < 4; ++s) {
            h_src[static_cast<std::size_t>(0 * 16 + s * 4 + (s & 3))] = 1.0F;
            h_src[static_cast<std::size_t>(2 * 16 + s * 4 + 0)] = 1.0F;
            h_src[static_cast<std::size_t>(3 * 16 + s * 4 + 1)] = 1.0F;
        }
        const std::array<float, 4> p_ref = {0.40F, 0.30F, 0.20F, 0.10F};
        for (int b = 0; b < kB; ++b) {
            for (int s = 0; s < 4; ++s) {
                for (int r = 0; r < 4; ++r) {
                    h_priv[static_cast<std::size_t>(b * 16 + s * 4 + r)] =
                        __float2bfloat16_rn(p_ref[static_cast<std::size_t>(r)]);
                }
            }
        }
        DevBuf<float> d_src(h_src.size()), d_dst(h_src.size());
        DevBuf<Bf16> d_priv(h_priv.size());
        DevBuf<std::uint8_t> d_hero(static_cast<std::size_t>(kB));
        d_src.copy_from(h_src);
        d_priv.copy_from(h_priv);
        d_hero.copy_from({1U, 1U, 0U, 1U});

        launch_v72_blend_actor_vh_rank4(
            {d_src.ptr, d_priv.ptr, d_hero.ptr, d_dst.ptr, kB, 0.5F},
            nullptr
        );
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto out = d_dst.copy_to();
        for (int k = 0; k < 16; ++k) {
            // Row 1 (TV held-out, src sum == 0) & Row 2 (non-hero) MUST stay exact 0.0F!
            EXPECT_FLOAT_EQ(out[static_cast<std::size_t>(1 * 16 + k)], 0.0F);
            EXPECT_FLOAT_EQ(out[static_cast<std::size_t>(2 * 16 + k)], 0.0F);
        }
        // Row 0 seat 0: 0.5 * [1,0,0,0] + 0.5 * [0.4,0.3,0.2,0.1] = [0.7, 0.15, 0.10, 0.05]
        EXPECT_NEAR(out[0], 0.70F, 5.0e-3F);
        EXPECT_NEAR(out[1], 0.15F, 5.0e-3F);
        EXPECT_NEAR(out[2], 0.10F, 5.0e-3F);
        EXPECT_NEAR(out[3], 0.05F, 5.0e-3F);

        // ABC-1b distill kernel central FD check + non-hero zeroing.
        constexpr std::size_t kTC = 6U;
        DevBuf<std::uint32_t> d_off(2U);
        DevBuf<std::uint8_t> d_lc(2U), d_hm(2U);
        DevBuf<float> d_olp(kTC), d_z(kTC * 4U), d_dz(kTC * 4U), d_l2(2U);
        DevBuf<Bf16> d_qp_p(kTC * 4U);
        d_off.copy_from({0U, 4U});
        d_lc.copy_from({4U, 2U});
        d_hm.copy_from({1U, 0U});
        d_olp.copy_from({-0.3F, -1.6F, -3.5F, -5.0F, -0.7F, -0.7F});
        std::vector<float> h_z(kTC * 4U);
        std::vector<Bf16> h_qp_p(kTC * 4U);
        for (std::size_t i = 0U; i < kTC * 4U; ++i) {
            h_z[i] = 0.25F * std::sin(static_cast<float>(i) * 0.7F);
            h_qp_p[i] = __float2bfloat16_rn(p_ref[i & 3U]);
        }
        d_z.copy_from(h_z);
        d_qp_p.copy_from(h_qp_p);

        RlQPubRank4DistillBwdArgs qa{};
        qa.offsets = d_off.ptr;
        qa.legal_count = d_lc.ptr;
        qa.hero_mask = d_hm.ptr;
        qa.old_logp = d_olp.ptr;
        qa.actor_q_pub_logits = d_z.ptr;
        qa.priv_q_rk4_probs_bf16 = d_qp_p.ptr;
        qa.d_q_pub_out = d_dz.ptr;
        qa.loss_out2 = d_l2.ptr;
        qa.batch = 2;
        qa.weight = 0.25F;
        qa.p0 = 0.05F;
        qa.loss_scale = 0.5F;
        d_l2.zero();
        launch_v72_q_pub_rank4_distill_bwd(qa, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto dz = d_dz.copy_to();
        for (std::size_t i = 16U; i < kTC * 4U; ++i) {
            EXPECT_FLOAT_EQ(dz[i], 0.0F);
        }
        const float eps = 2.0e-3F;
        for (std::size_t i = 0U; i < 16U; ++i) {
            const float orig = h_z[i];
            h_z[i] = orig + eps;
            d_z.copy_from(h_z);
            d_l2.zero();
            launch_v72_q_pub_rank4_distill_bwd(qa, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const float lp = d_l2.copy_to()[0];
            h_z[i] = orig - eps;
            d_z.copy_from(h_z);
            d_l2.zero();
            launch_v72_q_pub_rank4_distill_bwd(qa, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const float lm = d_l2.copy_to()[0];
            h_z[i] = orig;
            d_z.copy_from(h_z);
            const double fd = (static_cast<double>(lp) - static_cast<double>(lm)) /
                (2.0 * static_cast<double>(eps));
            EXPECT_NEAR(dz[i], fd, 1.0e-3) << "Q_pub FD mismatch i=" << i;
        }
    }

    // Part D: Smooth GPA Eq. 12 displacement algebra + nonfinite freeze + primal x recovery.
    {
        constexpr std::size_t kN = 8U;
        const float mu_x = 0.9866F;
        const float mu_y = 0.65F;
        const std::vector<float> x0 = {1.0F, -2.0F, 0.5F, 3.0F, -1.5F, 0.25F, 4.0F, -0.75F};
        const std::vector<float> z0 = {0.4F, -1.2F, 0.9F, 2.1F, -0.8F, 0.60F, 3.2F, -1.10F};
        std::vector<float> y0(kN);
        std::vector<float> y_in(kN);
        const std::vector<float> d_in =
            {0.10F, -0.05F, 0.08F, -0.12F, 0.03F, -0.04F, 0.07F, -0.02F};
        for (std::size_t i = 0U; i < kN; ++i) {
            y0[i] = mu_y * x0[i] + (1.0F - mu_y) * z0[i];
            y_in[i] = y0[i] + d_in[i];
        }
        DevBuf<float> d_y(kN), d_z(kN), d_yold(kN), d_xrec(kN);
        DevBuf<std::uint32_t> d_nf(1U);
        d_y.copy_from(y_in);
        d_z.copy_from(z0);
        d_yold.copy_from(y0);
        d_nf.copy_from({0U});

        RlSmoothGpaEq12Args ga{};
        ga.y_f32 = d_y.ptr;
        ga.z_f32 = d_z.ptr;
        ga.y_old_f32 = d_yold.ptr;
        ga.nonfinite_dev_opt = d_nf.ptr;
        ga.total_numel = kN;
        ga.muon_numel = kN;
        ga.mu_x = mu_x;
        ga.mu_y = mu_y;
        ga.lr_muon = 1.0e-3F;
        ga.muon_wd = 0.01F;
        ga.use_muon = true;
        launch_v72_smooth_gpa_eq12(ga, nullptr);
        launch_v72_recover_gpa_primal_x({d_y.ptr, d_z.ptr, d_xrec.ptr, kN, mu_y}, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto z1 = d_z.copy_to();
        const auto y1 = d_y.copy_to();
        const auto x1 = d_xrec.copy_to();
        for (std::size_t i = 0U; i < kN; ++i) {
            const float dz = d_in[i] - ga.lr_muon * ga.muon_wd * z0[i];
            const float z_exp = z0[i] + dz;
            const float x_exp = mu_x * x0[i] + (1.0F - mu_x) * z_exp;
            const float y_exp = mu_y * x_exp + (1.0F - mu_y) * z_exp;
            EXPECT_NEAR(z1[i], z_exp, 1.0e-5F);
            EXPECT_NEAR(y1[i], y_exp, 1.0e-5F);
            EXPECT_NEAR(x1[i], x_exp, 1.0e-5F);
        }

        // Verify nonfinite freeze leaves both y and z bit-identical!
        d_nf.copy_from({1U});
        d_yold.copy_from(y1);
        launch_v72_smooth_gpa_eq12(ga, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto z2 = d_z.copy_to();
        const auto y2 = d_y.copy_to();
        for (std::size_t i = 0U; i < kN; ++i) {
            EXPECT_FLOAT_EQ(z2[i], z1[i]);
            EXPECT_FLOAT_EQ(y2[i], y1[i]);
        }
    }
}

}  // namespace
