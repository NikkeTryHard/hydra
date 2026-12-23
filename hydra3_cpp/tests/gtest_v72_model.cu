#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "hydra3/kernels/v8_attn.cuh"
#include "hydra3/kernels/v8_heads_opt.cuh"
#include "hydra3/v72/arch/gh200_opt.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_wave4_ops.hpp"
#include "v72_test_tmp.hpp"

namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using namespace hydra3::v72;

template <typename T>
class DevArr {
public:
    explicit DevArr(Sz n) : n_(n) {
        if (n_ > 0U) {
            EXPECT_EQ(cudaMalloc(&p_, n_ * sizeof(T)), cudaSuccess);
            EXPECT_EQ(cudaMemset(p_, 0, n_ * sizeof(T)), cudaSuccess);
        }
    }

    ~DevArr() {
        if (p_ != nullptr)
            (void)cudaFree(p_);
    }

    DevArr(const DevArr&) = delete;
    DevArr& operator=(const DevArr&) = delete;

    void upload(const std::vector<T>& h) {
        ASSERT_EQ(h.size(), n_);
        if (n_ > 0U) {
            ASSERT_EQ(
                cudaMemcpy(p_, h.data(), n_ * sizeof(T), cudaMemcpyHostToDevice),
                cudaSuccess
            );
        }
    }

    std::vector<T> download() const {
        std::vector<T> h(n_);
        if (n_ > 0U) {
            EXPECT_EQ(
                cudaMemcpy(h.data(), p_, n_ * sizeof(T), cudaMemcpyDeviceToHost),
                cudaSuccess
            );
        }
        return h;
    }

    T* get() const noexcept {
        return p_;
    }

private:
    Sz n_ = 0U;
    T* p_ = nullptr;
};

struct SyntheticBatch {
    int B = 8;
    int T_ev = 16;
    int TC = 0;
    std::vector<Bf16> tokens;
    std::vector<std::int8_t> desc;
    std::vector<std::uint32_t> offsets;
    std::vector<std::uint8_t> lcs;
    std::vector<std::uint32_t> events;
    std::vector<std::int32_t> ev_lens;
    std::vector<float> teacher_logits;
    std::vector<float> q_targets;
    std::vector<std::uint8_t> rank4;
    std::vector<float> hlgauss;
    std::vector<float> row_sums;
    std::vector<float> col_sums;
    std::vector<float> b1_counts;
    std::vector<float> b2_wait;
    std::vector<float> b2_danger;

    static SyntheticBatch make(int b_sz, int wire_w, std::uint32_t seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0F, 0.35F);
        SyntheticBatch sb;
        sb.B = b_sz;
        sb.tokens.resize(static_cast<Sz>(b_sz) * 39U * static_cast<Sz>(wire_w));
        for (auto& x : sb.tokens)
            x = __float2bfloat16(nd(rng));

        sb.offsets.resize(static_cast<Sz>(b_sz));
        sb.lcs.resize(static_cast<Sz>(b_sz));
        for (int b = 0; b < b_sz; ++b) {
            sb.offsets[static_cast<Sz>(b)] = static_cast<std::uint32_t>(sb.desc.size() / 16U);
            const int lc = 6 + (b % 5);
            sb.lcs[static_cast<Sz>(b)] = static_cast<std::uint8_t>(lc);
            for (int k = 0; k < lc; ++k) {
                std::int8_t row[16];
                for (int j = 0; j < 16; ++j)
                    row[j] = -1;
                row[0] = static_cast<std::int8_t>(k);
                row[1] = static_cast<std::int8_t>((b + k) % 13);
                row[2] = static_cast<std::int8_t>(k % 4);
                row[3] = static_cast<std::int8_t>((b * 3 + k) % 34);
                row[4] = static_cast<std::int8_t>(k & 1);
                row[7] = static_cast<std::int8_t>((k * 2) % 34);
                row[11] = 0;
                sb.desc.insert(sb.desc.end(), row, row + 16);
                sb.teacher_logits.push_back((k == (b % lc)) ? 3.5F : -1.2F);
                sb.q_targets.push_back((k == (b % lc)) ? 0.8F : -0.4F);
            }
        }
        sb.TC = static_cast<int>(sb.desc.size() / 16U);

        sb.events.resize(static_cast<Sz>(b_sz) * static_cast<Sz>(sb.T_ev), 0U);
        sb.ev_lens.resize(static_cast<Sz>(b_sz), 10);
        for (int b = 0; b < b_sz; ++b) {
            for (int t = 0; t < 10; ++t) {
                const std::uint32_t seat = static_cast<std::uint32_t>(t % 4);
                const std::uint32_t kind = static_cast<std::uint32_t>(1 + (t % 6));
                const std::uint32_t tile = static_cast<std::uint32_t>((b * 5 + t * 3) % 34);
                sb.events[static_cast<Sz>(b * sb.T_ev + t)] =
                    seat | (kind << 2U) | (tile << 6U) | (static_cast<std::uint32_t>(t) << 16U);
            }
        }

        sb.rank4.resize(static_cast<Sz>(b_sz) * 4U);
        sb.hlgauss.resize(static_cast<Sz>(b_sz));
        for (int b = 0; b < b_sz; ++b) {
            for (int s = 0; s < 4; ++s) {
                sb.rank4[static_cast<Sz>(b * 4 + s)] = static_cast<std::uint8_t>((b + s) % 4);
            }
            sb.hlgauss[static_cast<Sz>(b)] = static_cast<float>((b % 5) * 4000 - 8000);
        }

        // Valid doubly-consistent B1_CD1 counts: 39 tiles in opp hands (13 each) + 35 wall = 74
        sb.row_sums.resize(static_cast<Sz>(b_sz) * 4U, 0.0F);
        sb.col_sums.resize(static_cast<Sz>(b_sz) * 37U, 0.0F);
        sb.b1_counts.resize(static_cast<Sz>(b_sz) * 148U, 0.0F);
        for (int b = 0; b < b_sz; ++b) {
            for (int f = 0; f < 37; ++f) {
                const int cap = (f >= 34) ? 1 : 2;
                const int z = (f + b) % 4;
                sb.b1_counts[static_cast<Sz>(b * 148 + z * 37 + f)] = static_cast<float>(cap);
                sb.row_sums[static_cast<Sz>(b * 4 + z)] += static_cast<float>(cap);
                sb.col_sums[static_cast<Sz>(b * 37 + f)] += static_cast<float>(cap);
            }
        }

        sb.b2_wait.resize(static_cast<Sz>(b_sz) * 102U, 0.0F);
        sb.b2_danger.resize(static_cast<Sz>(b_sz) * 102U, 0.0F);
        for (int b = 0; b < b_sz; ++b) {
            sb.b2_wait[static_cast<Sz>(b * 102 + (b % 3) * 34 + (b * 7) % 34)] = 1.0F;
            sb.b2_danger[static_cast<Sz>(b * 102 + ((b + 1) % 3) * 34 + (b * 5) % 34)] = 1.0F;
        }
        return sb;
    }
};

TEST(V72Model, Actor54MForwardBackwardOverfitAndSafetensorsRoundtrip) {
    const auto cfg = v72_actor_54m_config();
    V72ModelParams model;
    model.allocate_and_init(cfg, 72001ULL, true);
    EXPECT_GT(model.total_numel, 48000000U);
    EXPECT_LT(model.total_numel, 56000000U);
    std::printf(
        "[v7.2-54M Actor] exact param count = %zu (muon=%zu, adamw=%zu)\n",
        model.total_numel,
        model.muon_numel,
        model.adamw_numel
    );

    const auto sb = SyntheticBatch::make(8, cfg.wire_width, 72002U);
    V72ModelWorkspace ws;
    ws.allocate(cfg, sb.B, sb.TC);
    V72OptState opt;
    opt.allocate(model);

    DevArr<Bf16> d_tok(sb.tokens.size());
    DevArr<std::int8_t> d_desc(sb.desc.size());
    DevArr<std::uint32_t> d_off(sb.offsets.size()), d_ev(sb.events.size());
    DevArr<std::uint8_t> d_lc(sb.lcs.size()), d_rk4(sb.rank4.size());
    DevArr<std::int32_t> d_evl(sb.ev_lens.size());
    DevArr<float> d_tlog(sb.teacher_logits.size()), d_hlg(sb.hlgauss.size());
    DevArr<float> d_rs(sb.row_sums.size()), d_cs(sb.col_sums.size()), d_b1(sb.b1_counts.size());
    DevArr<float> d_b2w(sb.b2_wait.size()), d_b2d(sb.b2_danger.size()), d_loss(7);

    d_tok.upload(sb.tokens);
    d_desc.upload(sb.desc);
    d_off.upload(sb.offsets);
    d_lc.upload(sb.lcs);
    d_ev.upload(sb.events);
    d_evl.upload(sb.ev_lens);
    d_tlog.upload(sb.teacher_logits);
    d_rk4.upload(sb.rank4);
    d_hlg.upload(sb.hlgauss);
    d_rs.upload(sb.row_sums);
    d_cs.upload(sb.col_sums);
    d_b1.upload(sb.b1_counts);
    d_b2w.upload(sb.b2_wait);
    d_b2d.upload(sb.b2_danger);

    V72ForwardInput fin{};
    fin.batch = sb.B;
    fin.total_cands = sb.TC;
    fin.tokens_bf16 = d_tok.get();
    fin.desc_i8 = d_desc.get();
    fin.offsets = d_off.get();
    fin.legal_count = d_lc.get();
    fin.events_u32 = d_ev.get();
    fin.event_lens = d_evl.get();
    fin.event_seq_len = sb.T_ev;
    fin.cd1_row_sums_4 = d_rs.get();
    fin.cd1_col_sums_37 = d_cs.get();

    V72LossTargets tgt{};
    tgt.teacher_logits = d_tlog.get();
    tgt.distill_temp = 1.5F;
    tgt.distill_weight = 1.0F;
    tgt.rank4_targets = d_rk4.get();
    tgt.rank4_weight = 0.5F;
    tgt.hlgauss_targets = d_hlg.get();
    tgt.hlgauss_weight = 0.25F;
    tgt.b1_target_counts = d_b1.get();
    tgt.b1_weight = 0.2F;
    tgt.b2_wait_targets = d_b2w.get();
    tgt.b2_wait_weight = 0.2F;
    tgt.b2_danger_targets = d_b2d.get();
    tgt.b2_danger_weight = 0.2F;

    float first_kl = 0.0F;
    float last_kl = 0.0F;
    float first_rk4 = 0.0F;
    float last_rk4 = 0.0F;
    for (int step = 1; step <= 18; ++step) {
        model.zero_grad(nullptr);
        ASSERT_EQ(cudaMemset(d_loss.get(), 0, 7U * sizeof(float)), cudaSuccess);
        V72ForwardOutput fout{};
        v72_model_forward(model, ws, fin, fout, true, nullptr);
        v72_model_backward_and_loss(model, ws, fin, tgt, d_loss.get(), nullptr);

        V72OptConfig ocfg{};
        ocfg.lr_muon = 3.0e-3F;
        ocfg.lr_adamw = 3.0e-3F;
        ocfg.step_idx = step;
        v72_model_optimizer_step(model, opt, ws, ocfg, nullptr);
        model.update_ema(0.99F, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto losses = d_loss.download();
        for (int i = 0; i < 7; ++i) {
            ASSERT_TRUE(std::isfinite(losses[static_cast<Sz>(i)])) << "nonfinite loss slot " << i;
        }
        if (step == 1) {
            first_kl = losses[0];
            first_rk4 = losses[2];
        }
        last_kl = losses[0];
        last_rk4 = losses[2];
    }
    std::printf(
        "[v7.2-54M overfit 12 steps] kl: %.4f -> %.4f | rk4: %.4f -> %.4f\n",
        first_kl,
        last_kl,
        first_rk4,
        last_rk4
    );
    EXPECT_LT(last_kl, first_kl * 0.5F);
    EXPECT_LT(last_rk4, first_rk4 * 0.6F);

    // Safetensors save & reload bit-exact check (sync deterministic RTN BF16 mirror before compare)
    const std::string ckpt_path = hydra3::v72::test_util::tmp_path("test_v72_54m.safetensors");
    model.save_safetensors(ckpt_path, false);
    model.sync_bf16_from_f32(nullptr);
    V72ModelParams reloaded;
    reloaded.allocate_and_init(cfg, 99999ULL, false);
    reloaded.load_safetensors(ckpt_path, false);

    V72ForwardOutput out_a{}, out_b{};
    v72_model_forward(model, ws, fin, out_a, false, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<float> logits_a(static_cast<Sz>(sb.TC));
    ASSERT_EQ(
        cudaMemcpy(
            logits_a.data(),
            out_a.action_logits,
            static_cast<Sz>(sb.TC) * 4U,
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    v72_model_forward(reloaded, ws, fin, out_b, false, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<float> logits_b(static_cast<Sz>(sb.TC));
    ASSERT_EQ(
        cudaMemcpy(
            logits_b.data(),
            out_b.action_logits,
            static_cast<Sz>(sb.TC) * 4U,
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    for (Sz i = 0U; i < logits_a.size(); ++i) {
        EXPECT_FLOAT_EQ(logits_a[i], logits_b[i]);
    }
    std::filesystem::remove(ckpt_path);
}

TEST(V72Model, PrivQCriticAndFast12MOverfit) {
    // 1. Privileged Q-Critic (wire_width=104, zero-init Q-head, linear Q outputs)
    const auto qcfg = v72_priv_qcritic_config();
    V72ModelParams qmodel;
    qmodel.allocate_and_init(qcfg, 72010ULL, false);
    std::printf("[v7.2-PrivQCritic] exact param count = %zu\n", qmodel.total_numel);

    const auto sb = SyntheticBatch::make(6, qcfg.wire_width, 72011U);
    V72ModelWorkspace ws;
    ws.allocate(qcfg, sb.B, sb.TC);
    V72OptState opt;
    opt.allocate(qmodel);

    DevArr<Bf16> d_tok(sb.tokens.size());
    DevArr<std::int8_t> d_desc(sb.desc.size());
    DevArr<std::uint32_t> d_off(sb.offsets.size());
    DevArr<std::uint8_t> d_lc(sb.lcs.size()), d_rk4(sb.rank4.size());
    DevArr<float> d_qt(sb.q_targets.size()), d_loss(7);
    d_tok.upload(sb.tokens);
    d_desc.upload(sb.desc);
    d_off.upload(sb.offsets);
    d_lc.upload(sb.lcs);
    d_rk4.upload(sb.rank4);
    d_qt.upload(sb.q_targets);

    V72ForwardInput fin{};
    fin.batch = sb.B;
    fin.total_cands = sb.TC;
    fin.tokens_bf16 = d_tok.get();
    fin.desc_i8 = d_desc.get();
    fin.offsets = d_off.get();
    fin.legal_count = d_lc.get();

    V72LossTargets tgt{};
    tgt.q_targets = d_qt.get();
    tgt.q_weight = 1.0F;
    tgt.rank4_targets = d_rk4.get();
    tgt.rank4_weight = 0.5F;
    tgt.hlgauss_weight = 0.0F;

    float q0 = 0.0F, q1 = 0.0F;
    for (int step = 1; step <= 10; ++step) {
        qmodel.zero_grad(nullptr);
        ASSERT_EQ(cudaMemset(d_loss.get(), 0, 7U * sizeof(float)), cudaSuccess);
        V72ForwardOutput fout{};
        v72_model_forward(qmodel, ws, fin, fout, true, nullptr);
        if (step == 1) {
            // Verify zero-init Q-head emits exact 0.0 at init!
            std::vector<float> init_q(static_cast<Sz>(sb.TC));
            ASSERT_EQ(
                cudaMemcpy(
                    init_q.data(),
                    fout.action_logits,
                    static_cast<Sz>(sb.TC) * 4U,
                    cudaMemcpyDeviceToHost
                ),
                cudaSuccess
            );
            for (float v : init_q) {
                EXPECT_NEAR(v, 0.0F, 1.0e-6F);
            }
        }
        v72_model_backward_and_loss(qmodel, ws, fin, tgt, d_loss.get(), nullptr);
        V72OptConfig ocfg{};
        ocfg.lr_muon = 3.0e-3F;
        ocfg.lr_adamw = 3.0e-3F;
        ocfg.step_idx = step;
        v72_model_optimizer_step(qmodel, opt, ws, ocfg, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto ls = d_loss.download();
        if (step == 1)
            q0 = ls[1];
        q1 = ls[1];
    }
    std::printf("[v7.2-PrivQCritic overfit 10 steps] q_mse: %.4f -> %.4f\n", q0, q1);
    EXPECT_LT(q1, q0 * 0.5F);

    // 2. v7.2-Fast 12M (AttnRes-free, W=384, D=6)
    const auto fcfg = v72_fast_12m_config();
    V72ModelParams fmodel;
    fmodel.allocate_and_init(fcfg, 72020ULL, false);
    std::printf("[v7.2-Fast 12M] exact param count = %zu\n", fmodel.total_numel);
    EXPECT_GT(fmodel.total_numel, 11000000U);
    EXPECT_LT(fmodel.total_numel, 16000000U);
}

TEST(V72Model, MinimalViable14MAndScaleUpPresets) {
    // Minimal-viable 14M Actor (AttnRes=true, W=384, D=6) + compact PrivQCritic + 21M scale-up
    const auto cfg14 = v72_actor_config_from_name("14m");
    const auto qcfg14 = v72_privq_config_from_names("auto", "14m");
    const auto cfg21 = v72_actor_config_from_name("21m");
    V72ModelParams m14;
    V72ModelParams q14;
    V72ModelParams m21;
    m14.allocate_and_init(cfg14, 72021ULL, true);
    q14.allocate_and_init(qcfg14, 72022ULL, false);
    m21.allocate_and_init(cfg21, 72023ULL, false);
    std::printf(
        "[v7.2 Presets] 14m=%zu privq14m=%zu 21m=%zu\n",
        m14.total_numel,
        q14.total_numel,
        m21.total_numel
    );
    EXPECT_GT(m14.total_numel, 13000000U);
    EXPECT_LT(m14.total_numel, 14500000U);
    EXPECT_GT(q14.total_numel, 13000000U);
    EXPECT_LT(q14.total_numel, 14500000U);
    EXPECT_GT(m21.total_numel, 20000000U);
    EXPECT_LT(m21.total_numel, 22000000U);

    // Verify 14m (W=384, D=6, AttnRes=true) full fwd + bwd + Muon/AdamW step
    const auto sb14 = SyntheticBatch::make(6, cfg14.wire_width, 72025U);
    V72ModelWorkspace ws14;
    ws14.allocate(cfg14, sb14.B, sb14.TC);
    V72OptState opt14;
    opt14.allocate(m14);

    DevArr<Bf16> d_tok14(sb14.tokens.size());
    DevArr<std::int8_t> d_desc14(sb14.desc.size());
    DevArr<std::uint32_t> d_off14(sb14.offsets.size());
    DevArr<std::uint8_t> d_lc14(sb14.lcs.size()), d_rk14(sb14.rank4.size());
    DevArr<float> d_tlog14(sb14.q_targets.size()), d_loss14(7);
    d_tok14.upload(sb14.tokens);
    d_desc14.upload(sb14.desc);
    d_off14.upload(sb14.offsets);
    d_lc14.upload(sb14.lcs);
    d_rk14.upload(sb14.rank4);
    d_tlog14.upload(sb14.q_targets);

    V72ForwardInput fin14{};
    fin14.batch = sb14.B;
    fin14.total_cands = sb14.TC;
    fin14.tokens_bf16 = d_tok14.get();
    fin14.desc_i8 = d_desc14.get();
    fin14.offsets = d_off14.get();
    fin14.legal_count = d_lc14.get();

    V72LossTargets tgt14{};
    tgt14.teacher_logits = d_tlog14.get();
    tgt14.distill_temp = 1.5F;
    tgt14.distill_weight = 1.0F;
    tgt14.rank4_targets = d_rk14.get();
    tgt14.rank4_weight = 0.25F;
    tgt14.hlgauss_weight = 0.0F;

    float p0 = 0.0F;
    float p1 = 0.0F;
    for (int step = 1; step <= 6; ++step) {
        m14.zero_grad(nullptr);
        ASSERT_EQ(cudaMemset(d_loss14.get(), 0, 7U * sizeof(float)), cudaSuccess);
        V72ForwardOutput fout14{};
        v72_model_forward(m14, ws14, fin14, fout14, true, nullptr);
        v72_model_backward_and_loss(m14, ws14, fin14, tgt14, d_loss14.get(), nullptr);
        V72OptConfig ocfg14{};
        ocfg14.lr_muon = 3.0e-3F;
        ocfg14.lr_adamw = 1.0e-3F;
        ocfg14.step_idx = step;
        v72_model_optimizer_step(m14, opt14, ws14, ocfg14, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto ls = d_loss14.download();
        if (step == 1) {
            p0 = ls[0];
        }
        p1 = ls[0];
    }
    EXPECT_TRUE(std::isfinite(p0));
    EXPECT_TRUE(std::isfinite(p1));
    EXPECT_LT(p1, p0);
}

TEST(V72Model, CritiqueA1BeliefHeadsNonZeroInitAndGradFlowAndB4EmaLoadSync) {
    const auto cfg = v72_actor_config_from_name("14m");
    V72ModelParams m;
    m.allocate_and_init(cfg, 72101ULL, true);

    auto slice_l2 = [&](const char* name, const float* base_ptr) -> double {
        for (const auto& sl : m.slices) {
            if (sl.name == name) {
                std::vector<float> h(sl.numel);
                EXPECT_EQ(
                    cudaMemcpy(
                        h.data(),
                        base_ptr + sl.offset,
                        sl.numel * sizeof(float),
                        cudaMemcpyDeviceToHost
                    ),
                    cudaSuccess
                );
                double ss = 0.0;
                for (float v : h) {
                    ss += static_cast<double>(v) * static_cast<double>(v);
                }
                return std::sqrt(ss);
            }
        }
        ADD_FAILURE() << "missing slice " << name;
        return -1.0;
    };

    // Critique A1: all 5 belief projection weights MUST be non-zero initialized, while bias params stay 0
    EXPECT_GT(slice_l2("belief.w_b1_seat", m.master_f32), 0.1);
    EXPECT_GT(slice_l2("belief.w_b1_tile", m.master_f32), 0.1);
    EXPECT_GT(slice_l2("belief.w_b1_red5", m.master_f32), 0.1);
    EXPECT_GT(slice_l2("belief.w_b2_wait", m.master_f32), 0.01);
    EXPECT_GT(slice_l2("belief.w_b2_danger", m.master_f32), 0.01);
    EXPECT_EQ(slice_l2("belief.b1_bias", m.master_f32), 0.0);
    EXPECT_EQ(slice_l2("belief.b_b2_wait", m.master_f32), 0.0);
    EXPECT_EQ(slice_l2("belief.b_b2_danger", m.master_f32), 0.0);
    EXPECT_EQ(slice_l2("scorer.b_out", m.master_f32), 0.0);
    EXPECT_EQ(slice_l2("critic.b_rank4", m.master_f32), 0.0);
    EXPECT_EQ(slice_l2("critic.b_hlgauss", m.master_f32), 0.0);

    // Forward + backward: B1 outputs vary across states AND all 5 belief weights receive non-zero gradients
    const auto sb = SyntheticBatch::make(4, cfg.wire_width, 72102U);
    V72ModelWorkspace ws;
    ws.allocate(cfg, sb.B, sb.TC);

    DevArr<Bf16> d_tok(sb.tokens.size());
    DevArr<std::int8_t> d_desc(sb.desc.size());
    DevArr<std::uint32_t> d_off(sb.offsets.size()), d_ev(sb.events.size());
    DevArr<std::uint8_t> d_lc(sb.lcs.size());
    DevArr<std::int32_t> d_evl(sb.ev_lens.size());
    DevArr<float> d_rs(sb.row_sums.size()), d_cs(sb.col_sums.size()), d_b1(sb.b1_counts.size());
    DevArr<float> d_b2w(sb.b2_wait.size()), d_b2d(sb.b2_danger.size()), d_loss(7);
    d_tok.upload(sb.tokens);
    d_desc.upload(sb.desc);
    d_off.upload(sb.offsets);
    d_lc.upload(sb.lcs);
    d_ev.upload(sb.events);
    d_evl.upload(sb.ev_lens);
    d_rs.upload(sb.row_sums);
    d_cs.upload(sb.col_sums);
    d_b1.upload(sb.b1_counts);
    d_b2w.upload(sb.b2_wait);
    d_b2d.upload(sb.b2_danger);

    V72ForwardInput fin{};
    fin.batch = sb.B;
    fin.total_cands = sb.TC;
    fin.tokens_bf16 = d_tok.get();
    fin.desc_i8 = d_desc.get();
    fin.offsets = d_off.get();
    fin.legal_count = d_lc.get();
    fin.events_u32 = d_ev.get();
    fin.event_lens = d_evl.get();
    fin.event_seq_len = sb.T_ev;
    fin.cd1_row_sums_4 = d_rs.get();
    fin.cd1_col_sums_37 = d_cs.get();

    V72LossTargets tgt{};
    tgt.b1_target_counts = d_b1.get();
    tgt.b1_weight = 1.0F;
    tgt.b2_wait_targets = d_b2w.get();
    tgt.b2_wait_weight = 1.0F;
    tgt.b2_danger_targets = d_b2d.get();
    tgt.b2_danger_weight = 1.0F;

    m.zero_grad(nullptr);
    V72ForwardOutput fout{};
    v72_model_forward(m, ws, fin, fout, true, nullptr);
    v72_model_backward_and_loss(m, ws, fin, tgt, d_loss.get(), nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> h_b1_out(static_cast<Sz>(sb.B) * 148U);
    ASSERT_EQ(
        cudaMemcpy(
            h_b1_out.data(),
            fout.b1_probs,
            h_b1_out.size() * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    double state_diff = 0.0;
    for (Sz i = 0U; i < 148U; ++i) {
        state_diff += std::fabs(static_cast<double>(h_b1_out[i] - h_b1_out[148U + i]));
    }
    EXPECT_GT(state_diff, 1.0e-3);

    EXPECT_GT(slice_l2("belief.w_b1_seat", m.grad_f32), 1.0e-5);
    EXPECT_GT(slice_l2("belief.w_b1_tile", m.grad_f32), 1.0e-5);
    EXPECT_GT(slice_l2("belief.w_b1_red5", m.grad_f32), 1.0e-5);
    EXPECT_GT(slice_l2("belief.w_b2_wait", m.grad_f32), 1.0e-5);
    EXPECT_GT(slice_l2("belief.w_b2_danger", m.grad_f32), 1.0e-5);

    // Critique B4: load_safetensors(..., false) into an EMA-enabled model MUST sync ema_f32 = master_f32
    const std::string ckpt = hydra3::v72::test_util::tmp_path("test_v72_b4_ema_sync.safetensors");
    m.save_safetensors(ckpt, false);
    V72ModelParams m2;
    m2.allocate_and_init(cfg, 99999ULL, true);
    m2.load_safetensors(ckpt, false);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> h_master(m2.total_numel), h_ema(m2.total_numel);
    ASSERT_EQ(
        cudaMemcpy(h_master.data(), m2.master_f32, m2.total_numel * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(h_ema.data(), m2.ema_f32, m2.total_numel * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    float max_ema_diff = 0.0F;
    for (Sz i = 0U; i < m2.total_numel; ++i) {
        max_ema_diff = std::max(max_ema_diff, std::fabs(h_master[i] - h_ema[i]));
    }
    EXPECT_EQ(max_ema_diff, 0.0F);
    std::filesystem::remove(ckpt);
}

TEST(V72Model, FrontierDistQRank4RepricingAndRecurrent14MRec) {
    // 1. Distributional per-action 4-rank PrivQCritic: soft-CE overfit + exact zero-retrain reprice
    V72ModelConfig qcfg = v72_privq_config_from_names("14m", "14m");
    qcfg.enable_dist_q_rank4 = true;
    V72ModelParams qm;
    qm.allocate_and_init(qcfg, 72501ULL, false);
    const auto sbq = SyntheticBatch::make(4, qcfg.wire_width, 72502U);
    V72ModelWorkspace wsq;
    wsq.allocate(qcfg, sbq.B, sbq.TC);
    V72OptState optq;
    optq.allocate(qm);

    DevArr<Bf16> d_tok(sbq.tokens.size());
    DevArr<std::int8_t> d_desc(sbq.desc.size());
    DevArr<std::uint32_t> d_off(sbq.offsets.size());
    DevArr<std::uint8_t> d_lc(sbq.lcs.size());
    DevArr<float> d_qrk4_tgt(static_cast<Sz>(sbq.TC) * 4U), d_qrk4_mask(static_cast<Sz>(sbq.TC)),
        d_loss(7U);
    d_tok.upload(sbq.tokens);
    d_desc.upload(sbq.desc);
    d_off.upload(sbq.offsets);
    d_lc.upload(sbq.lcs);
    std::vector<float> h_qtgt(static_cast<Sz>(sbq.TC) * 4U, 0.0F);
    std::vector<float> h_qmask(static_cast<Sz>(sbq.TC), 1.0F);
    for (int c = 0; c < sbq.TC; ++c) {
        // Alternate between sharp 2nd-place distribution and sharp 4th-place distribution
        if ((c & 1) == 0) {
            h_qtgt[static_cast<Sz>(c) * 4U + 1U] = 0.85F;
            h_qtgt[static_cast<Sz>(c) * 4U + 0U] = 0.15F;
        } else {
            h_qtgt[static_cast<Sz>(c) * 4U + 3U] = 0.90F;
            h_qtgt[static_cast<Sz>(c) * 4U + 2U] = 0.10F;
        }
    }
    d_qrk4_tgt.upload(h_qtgt);
    d_qrk4_mask.upload(h_qmask);

    V72ForwardInput finq{};
    finq.batch = sbq.B;
    finq.total_cands = sbq.TC;
    finq.tokens_bf16 = d_tok.get();
    finq.desc_i8 = d_desc.get();
    finq.offsets = d_off.get();
    finq.legal_count = d_lc.get();
    finq.q_payoff = v72_payoff_vec(V72UtilityMode::TenhouUma, 8.5F);

    V72LossTargets tgtq{};
    tgtq.q_rank4_soft_targets = d_qrk4_tgt.get();
    tgtq.q_rank4_mask = d_qrk4_mask.get();
    tgtq.q_rank4_weight = 1.0F;
    tgtq.rank4_weight = 0.0F;
    tgtq.hlgauss_weight = 0.0F;

    float l0 = 0.0F;
    float l1 = 0.0F;
    for (int step = 1; step <= 8; ++step) {
        qm.zero_grad(nullptr);
        ASSERT_EQ(cudaMemset(d_loss.get(), 0, 7U * sizeof(float)), cudaSuccess);
        V72ForwardOutput fout{};
        v72_model_forward(qm, wsq, finq, fout, true, nullptr);
        v72_model_backward_and_loss(qm, wsq, finq, tgtq, d_loss.get(), nullptr);
        V72OptConfig oc{};
        oc.lr_muon = 3.0e-3F;
        oc.lr_adamw = 3.0e-3F;
        oc.step_idx = step;
        v72_model_optimizer_step(qm, optq, wsq, oc, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto ls = d_loss.download();
        if (step == 1) {
            l0 = ls[1];
        }
        l1 = ls[1];
    }
    EXPECT_LT(l1, l0 * 0.6F);

    // Zero-retrain exact repricing: Tenhou(8.5) vs ArenaPlackettLuce {+1,+0.6,0,-1.2}
    V72ForwardOutput fout_ten{}, fout_ar{};
    finq.q_payoff = v72_payoff_vec(V72UtilityMode::TenhouUma, 8.5F);
    v72_model_forward(qm, wsq, finq, fout_ten, false, nullptr);
    std::vector<float> q_ten(static_cast<Sz>(sbq.TC));
    std::vector<float> z_rk4(static_cast<Sz>(sbq.TC) * 4U);
    ASSERT_EQ(
        cudaMemcpy(q_ten.data(), fout_ten.action_logits, q_ten.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(
            z_rk4.data(),
            fout_ten.q_rank4_logits,
            z_rk4.size() * 4U,
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );

    finq.q_payoff = v72_payoff_vec(V72UtilityMode::ArenaPlackettLuce, 8.5F);
    v72_model_forward(qm, wsq, finq, fout_ar, false, nullptr);
    std::vector<float> q_ar(static_cast<Sz>(sbq.TC));
    ASSERT_EQ(
        cudaMemcpy(q_ar.data(), fout_ar.action_logits, q_ar.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );

    // Verify exact repricing formula Q_u = sum_r softmax(z)_r * u_r for BOTH objectives!
    const auto pv_ar = v72_payoff_vec(V72UtilityMode::ArenaPlackettLuce, 8.5F);
    double max_reprice_err = 0.0;
    double mean_ar_minus_ten = 0.0;
    for (int c = 0; c < sbq.TC; ++c) {
        const float* z = z_rk4.data() + static_cast<Sz>(c) * 4U;
        const float mx = std::max({z[0], z[1], z[2], z[3]});
        float p[4];
        float s = 0.0F;
        for (int r = 0; r < 4; ++r) {
            p[r] = std::exp(z[r] - mx);
            s += p[r];
        }
        double exp_ar = 0.0;
        for (int r = 0; r < 4; ++r) {
            exp_ar += (p[r] / s) * pv_ar.u[r];
        }
        max_reprice_err = std::max(max_reprice_err, std::fabs(exp_ar - q_ar[static_cast<Sz>(c)]));
        mean_ar_minus_ten +=
            static_cast<double>(q_ar[static_cast<Sz>(c)] - q_ten[static_cast<Sz>(c)]);
    }
    EXPECT_LT(max_reprice_err, 1.0e-5);
    // Both 2nd (+0.6 vs +0.5) and 4th (-1.2 vs -1.4167) are strictly higher in Arena mode!
    EXPECT_GT(mean_ar_minus_ten / static_cast<double>(sbq.TC), 0.05);

    // 2. FLOP-matched 9-layer Recurrent `14m_rec` (2 + 3*2 + 1 = 9 effective layers, ~13.7M params)
    const auto rcfg = v72_actor_config_from_name("14m_rec");
    EXPECT_EQ(rcfg.depth, 6);
    EXPECT_EQ(rcfg.effective_depth(), 9);
    V72ModelParams rm;
    rm.allocate_and_init(rcfg, 72510ULL, true);
    EXPECT_GT(rm.total_numel, 13000000U);
    EXPECT_LT(rm.total_numel, 14500000U);

    const auto sbr = SyntheticBatch::make(4, rcfg.wire_width, 72511U);
    V72ModelWorkspace wsr;
    wsr.allocate(rcfg, sbr.B, sbr.TC);
    V72OptState optr;
    optr.allocate(rm);

    DevArr<Bf16> dr_tok(sbr.tokens.size());
    DevArr<std::int8_t> dr_desc(sbr.desc.size());
    DevArr<std::uint32_t> dr_off(sbr.offsets.size());
    DevArr<std::uint8_t> dr_lc(sbr.lcs.size()), dr_rk(sbr.rank4.size());
    DevArr<float> dr_tlog(sbr.q_targets.size()), dr_loss(7);
    dr_tok.upload(sbr.tokens);
    dr_desc.upload(sbr.desc);
    dr_off.upload(sbr.offsets);
    dr_lc.upload(sbr.lcs);
    dr_rk.upload(sbr.rank4);
    dr_tlog.upload(sbr.q_targets);

    V72ForwardInput finr{};
    finr.batch = sbr.B;
    finr.total_cands = sbr.TC;
    finr.tokens_bf16 = dr_tok.get();
    finr.desc_i8 = dr_desc.get();
    finr.offsets = dr_off.get();
    finr.legal_count = dr_lc.get();

    V72LossTargets tgtr{};
    tgtr.teacher_logits = dr_tlog.get();
    tgtr.distill_temp = 1.5F;
    tgtr.distill_weight = 1.0F;
    tgtr.rank4_targets = dr_rk.get();
    tgtr.rank4_weight = 0.25F;
    tgtr.hlgauss_weight = 0.0F;

    float r0 = 0.0F;
    float r1 = 0.0F;
    for (int step = 1; step <= 6; ++step) {
        rm.zero_grad(nullptr);
        ASSERT_EQ(cudaMemset(dr_loss.get(), 0, 7U * sizeof(float)), cudaSuccess);
        V72ForwardOutput foutr{};
        v72_model_forward(rm, wsr, finr, foutr, true, nullptr);
        v72_model_backward_and_loss(rm, wsr, finr, tgtr, dr_loss.get(), nullptr);
        V72OptConfig ocr{};
        ocr.lr_muon = 3.0e-3F;
        ocr.lr_adamw = 1.0e-3F;
        ocr.step_idx = step;
        v72_model_optimizer_step(rm, optr, wsr, ocr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto ls = dr_loss.download();
        if (step == 1) {
            r0 = ls[0];
        }
        r1 = ls[0];
    }
    EXPECT_TRUE(std::isfinite(r0));
    EXPECT_TRUE(std::isfinite(r1));
    EXPECT_LT(r1, r0);
    std::printf(
        "[Frontier DistQRank4 + 14m_rec(eff=9)] distq_ce=%.4f->%.4f reprice_err=%.2e | "
        "14m_rec=%zu kl=%.4f->%.4f\n",
        l0,
        l1,
        max_reprice_err,
        rm.total_numel,
        r0,
        r1
    );
}

TEST(V72Model, EventStrideParityAndInitPrivQFromActor) {
    const V72ModelConfig acfg = v72_actor_config_from_name("14m");
    V72ModelConfig qcfg = v72_privq_config_from_names("auto", "14m");
    qcfg.enable_dist_q_rank4 = true;

    V72ModelParams actor;
    actor.allocate_and_init(acfg, 72801ULL, true);
    V72ModelParams privq;
    privq.allocate_and_init(qcfg, 72802ULL, true);

    const int B = 8;
    const auto sb = SyntheticBatch::make(B, kV72PublicWireWidth, 72803U);
    std::vector<std::uint32_t> ev72(static_cast<Sz>(B) * 72U, 0U);
    std::vector<std::int32_t> evl = {12, 8, 15, 5, 11, 9, 14, 7};
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < evl[static_cast<Sz>(b)]; ++t) {
            const std::uint32_t rs = static_cast<std::uint32_t>((b + t) & 3);
            const std::uint32_t kd = static_cast<std::uint32_t>(1 + ((b * 3 + t) % 8));
            const std::uint32_t t37 = static_cast<std::uint32_t>((b * 7 + t * 5) % 37);
            const std::uint32_t pr = static_cast<std::uint32_t>((t > 6) ? 1 : 0);
            const std::uint32_t tb = static_cast<std::uint32_t>(t % 8);
            ev72[static_cast<Sz>(b) * 72U + static_cast<Sz>(t)] =
                rs | (kd << 2U) | (t37 << 6U) | (pr << 12U) | (tb << 13U);
        }
    }

    V72ModelWorkspace ws_a;
    ws_a.allocate(acfg, B, sb.TC);
    DevArr<Bf16> d_tok(sb.tokens.size());
    DevArr<std::int8_t> d_desc(sb.desc.size());
    DevArr<std::uint32_t> d_off(sb.offsets.size()), d_ev(ev72.size());
    DevArr<std::uint8_t> d_lc(sb.lcs.size()), d_rk(sb.rank4.size());
    DevArr<std::int32_t> d_evl(evl.size());
    DevArr<float> d_tlog(sb.teacher_logits.size());
    d_tok.upload(sb.tokens);
    d_desc.upload(sb.desc);
    d_off.upload(sb.offsets);
    d_lc.upload(sb.lcs);
    d_rk.upload(sb.rank4);
    d_ev.upload(ev72);
    d_evl.upload(evl);
    d_tlog.upload(sb.teacher_logits);

    V72ForwardInput fin15{};
    fin15.batch = B;
    fin15.total_cands = sb.TC;
    fin15.tokens_bf16 = d_tok.get();
    fin15.desc_i8 = d_desc.get();
    fin15.offsets = d_off.get();
    fin15.legal_count = d_lc.get();
    fin15.events_u32 = d_ev.get();
    fin15.event_lens = d_evl.get();
    fin15.event_seq_len = 15;
    fin15.event_stride = 72;

    V72ForwardInput fin72 = fin15;
    fin72.event_seq_len = 72;

    V72LossTargets tgt{};
    tgt.teacher_logits = d_tlog.get();
    tgt.distill_temp = 1.5F;
    tgt.distill_weight = 1.0F;
    tgt.rank4_targets = d_rk.get();
    tgt.rank4_weight = 0.25F;

    actor.zero_grad(nullptr);
    V72ForwardOutput fout15{};
    v72_model_forward(actor, ws_a, fin15, fout15, true, nullptr);
    std::vector<float> eg15(static_cast<Sz>(B) * 39U * 2U * static_cast<Sz>(acfg.event_dim));
    ASSERT_EQ(
        cudaMemcpy(eg15.data(), ws_a.eg_tokens_2d_f32, eg15.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    std::vector<float> log15(static_cast<Sz>(sb.TC)), rk15(static_cast<Sz>(B) * 16U);
    ASSERT_EQ(
        cudaMemcpy(log15.data(), fout15.action_logits, log15.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(rk15.data(), fout15.rank4_logits, rk15.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    v72_model_backward_and_loss(actor, ws_a, fin15, tgt, nullptr, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<float> grad15(actor.total_numel);
    ASSERT_EQ(
        cudaMemcpy(grad15.data(), actor.grad_f32, grad15.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );

    actor.zero_grad(nullptr);
    V72ForwardOutput fout72{};
    v72_model_forward(actor, ws_a, fin72, fout72, true, nullptr);
    std::vector<float> eg72(static_cast<Sz>(B) * 39U * 2U * static_cast<Sz>(acfg.event_dim));
    ASSERT_EQ(
        cudaMemcpy(eg72.data(), ws_a.eg_tokens_2d_f32, eg72.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    float max_eg_out_diff = 0.0F;
    for (Sz i = 0U; i < eg15.size(); ++i) {
        max_eg_out_diff = std::max(max_eg_out_diff, std::fabs(eg15[i] - eg72[i]));
    }
    std::vector<float> log72(static_cast<Sz>(sb.TC)), rk72(static_cast<Sz>(B) * 16U);
    ASSERT_EQ(
        cudaMemcpy(log72.data(), fout72.action_logits, log72.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(rk72.data(), fout72.rank4_logits, rk72.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    v72_model_backward_and_loss(actor, ws_a, fin72, tgt, nullptr, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<float> grad72(actor.total_numel);
    ASSERT_EQ(
        cudaMemcpy(grad72.data(), actor.grad_f32, grad72.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );

    float max_ldiff = 0.0F;
    for (Sz i = 0U; i < log15.size(); ++i) {
        max_ldiff = std::max(max_ldiff, std::fabs(log15[i] - log72[i]));
    }
    float max_rkdiff = 0.0F;
    for (Sz i = 0U; i < rk15.size(); ++i) {
        max_rkdiff = std::max(max_rkdiff, std::fabs(rk15[i] - rk72[i]));
    }
    float max_eg_gdiff = 0.0F;
    for (const auto& s : actor.slices) {
        if (s.name.rfind("event_gru.", 0U) == 0U) {
            for (Sz i = 0U; i < s.numel; ++i) {
                max_eg_gdiff =
                    std::max(max_eg_gdiff, std::fabs(grad15[s.offset + i] - grad72[s.offset + i]));
            }
        }
    }
    // Event-GRU FP32 output parity across T=15 vs T=72 (TF32 GEMM tile rounding <= 5e-4F),
    // plus downstream BF16 6-layer logit/rank4/grad parity with Kaiming-init Event-GRU scale.
    EXPECT_LT(max_eg_out_diff, 5.0e-4F);
    EXPECT_LT(max_ldiff, 2.0e-2F);
    EXPECT_LT(max_rkdiff, 2.0e-3F);
    EXPECT_LT(max_eg_gdiff, 1.0e-3F);

    // 2. init_privq_from_actor: exact public rank4 match with non-zero privileged cols 96..103
    privq.init_privq_from_actor(actor, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<Bf16> priv_tok(static_cast<Sz>(B) * 39U * static_cast<Sz>(kV72PrivWireWidth));
    for (int r = 0; r < B * 39; ++r) {
        for (int c = 0; c < kV72PublicWireWidth; ++c) {
            priv_tok[static_cast<Sz>(r) * kV72PrivWireWidth + static_cast<Sz>(c)] =
                sb.tokens[static_cast<Sz>(r) * kV72PublicWireWidth + static_cast<Sz>(c)];
        }
        for (int c = kV72PublicWireWidth; c < kV72PrivWireWidth; ++c) {
            priv_tok[static_cast<Sz>(r) * kV72PrivWireWidth + static_cast<Sz>(c)] =
                __float2bfloat16(1.75F);
        }
    }
    DevArr<Bf16> d_ptok(priv_tok.size());
    d_ptok.upload(priv_tok);
    V72ModelWorkspace ws_q;
    ws_q.allocate(qcfg, B, sb.TC, true);
    V72ForwardInput finq = fin15;
    finq.tokens_bf16 = d_ptok.get();
    V72ForwardOutput foutq{};
    v72_model_forward(privq, ws_q, finq, foutq, false, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<float> q_rk4(static_cast<Sz>(B) * 16U), q_act_rk4(static_cast<Sz>(sb.TC) * 4U);
    ASSERT_EQ(
        cudaMemcpy(q_rk4.data(), foutq.rank4_logits, q_rk4.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(
            q_act_rk4.data(),
            foutq.q_rank4_logits,
            q_act_rk4.size() * 4U,
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    float max_warm_rkdiff = 0.0F;
    for (Sz i = 0U; i < rk15.size(); ++i) {
        max_warm_rkdiff = std::max(max_warm_rkdiff, std::fabs(rk15[i] - q_rk4[i]));
    }
    EXPECT_LT(max_warm_rkdiff, 2.0e-3F);
    for (float z : q_act_rk4) {
        EXPECT_NEAR(z, 0.0F, 1.0e-6F);
    }
}

TEST(V72Model, Gh200IsolatedKernelParityWithCommon) {
    EXPECT_EQ(gh200::v72_gh200_cublas_ws_bytes(), std::size_t{128U} << 20U);
    EXPECT_EQ(gh200::v72_gh200_backbone_chunk_batch(512, 1024), 512);
    EXPECT_EQ(gh200::v72_gh200_backbone_chunk_batch(2048, 1024), 1024);
    EXPECT_EQ(gh200::v72_gh200_backbone_chunk_batch(2048, 2048), 1024);
    EXPECT_EQ(gh200::v72_gh200_infer_chunk_batch(2048, 1024), 1024);

    // 1. BlockAttnRes + RMSNorm Fwd & Bwd + Persistent RMSNorm Bwd parity vs common/ (W=384 half-warp!)
    constexpr int kB = 12;  // Tests full 8-item tiles + partial 4-item tail!
    constexpr int kS = 39;
    constexpr int kH = 6;
    constexpr int kD = 64;
    constexpr int kW = kH * kD;  // 384
    constexpr int kR = kB * kS;
    constexpr int kNs = 3;
    std::mt19937 rng(72090U);
    std::uniform_real_distribution<float> dist(-0.7F, 0.7F);
    auto mk_bf16 = [&](Sz n) {
        std::vector<Bf16> v(n);
        for (Sz i = 0U; i < n; ++i) {
            v[i] = __float2bfloat16(dist(rng));
        }
        return v;
    };
    auto max_abs_bf16 = [](const std::vector<Bf16>& a, const std::vector<Bf16>& b) {
        float m = 0.0F;
        for (Sz i = 0U; i < a.size(); ++i) {
            m = std::max(m, std::fabs(__bfloat162float(a[i]) - __bfloat162float(b[i])));
        }
        return m;
    };
    auto max_abs_f32 = [](const std::vector<float>& a, const std::vector<float>& b) {
        float m = 0.0F;
        for (Sz i = 0U; i < a.size(); ++i) {
            m = std::max(m, std::fabs(a[i] - b[i]));
        }
        return m;
    };

    DevArr<Bf16> d_s0(kR * kW), d_s1(kR * kW), d_s2(kR * kW);
    DevArr<Bf16> d_q(kW), d_g(kW), d_dy(kR * kW);
    d_s0.upload(mk_bf16(kR * kW));
    d_s1.upload(mk_bf16(kR * kW));
    d_s2.upload(mk_bf16(kR * kW));
    d_q.upload(mk_bf16(kW));
    d_g.upload(mk_bf16(kW));
    d_dy.upload(mk_bf16(kR * kW));

    DevArr<Bf16> ref_ar(kR * kW), ref_ln(kR * kW), gh_ar(kR * kW), gh_ln(kR * kW);
    DevArr<float> ref_a(kR * kNs), ref_r(kR * kNs), ref_lr(kR);
    DevArr<float> gh_a(kR * kNs), gh_r(kR * kNs), gh_lr(kR);

    BlockAttnResV72FwdViews rfv{};
    rfv.sources_bf16[0] = d_s0.get();
    rfv.sources_bf16[1] = d_s1.get();
    rfv.sources_bf16[2] = d_s2.get();
    rfv.query_bf16 = d_q.get();
    rfv.out_bf16 = ref_ar.get();
    rfv.alpha_out = ref_a.get();
    rfv.rstd_out = ref_r.get();
    launch_v72_block_attnres_fwd({kR, kW, kNs, 1.0e-5F}, rfv, nullptr);
    launch_v72_rmsnorm_fwd(
        {kR, kW, 1.0e-5F},
        {ref_ar.get(), d_g.get(), ref_ln.get(), ref_lr.get()},
        nullptr
    );

    gh200::BlockAttnResRmsNormFwdGh200Views gfv{};
    gfv.sources_bf16[0] = d_s0.get();
    gfv.sources_bf16[1] = d_s1.get();
    gfv.sources_bf16[2] = d_s2.get();
    gfv.query_bf16 = d_q.get();
    gfv.rms_gamma_bf16 = d_g.get();
    gfv.ar_out_opt = gh_ar.get();
    gfv.alpha_out = gh_a.get();
    gfv.rstd_out = gh_r.get();
    gfv.ln_out_bf16 = gh_ln.get();
    gfv.ln_rstd_out = gh_lr.get();
    ASSERT_TRUE(
        gh200::try_launch_v72_block_attnres_rmsnorm_fwd_gh200({kR, kW, kNs, 1.0e-5F}, gfv, nullptr)
    );

    DevArr<Bf16> ref_dx(kR * kW), gh_dx(kR * kW);
    DevArr<float> ref_dg(kW), gh_dg(kW);
    launch_v72_rmsnorm_bwd(
        {kR, kW, 1.0e-5F},
        {d_dy.get(), ref_ar.get(), d_g.get(), ref_lr.get(), ref_dx.get(), ref_dg.get()},
        nullptr
    );
    ASSERT_TRUE(
        gh200::try_launch_v72_rmsnorm_bwd_gh200(
            {kR, kW, 1.0e-5F},
            {d_dy.get(), gh_ar.get(), d_g.get(), gh_lr.get(), gh_dx.get(), gh_dg.get()},
            nullptr
        )
    );

    // BlockAttnRes Bwd BF16 parity (W=384 half-warp!)
    DevArr<Bf16> ref_ds0(kR * kW), ref_ds1(kR * kW), ref_ds2(kR * kW);
    DevArr<Bf16> gh_ds0(kR * kW), gh_ds1(kR * kW), gh_ds2(kR * kW);
    DevArr<float> ref_dq_ar(kW), gh_dq_ar(kW);
    BlockAttnResV72BwdBf16Views rbv{};
    rbv.sources_bf16[0] = d_s0.get();
    rbv.sources_bf16[1] = d_s1.get();
    rbv.sources_bf16[2] = d_s2.get();
    rbv.d_sources_bf16_io[0] = ref_ds0.get();
    rbv.d_sources_bf16_io[1] = ref_ds1.get();
    rbv.d_sources_bf16_io[2] = ref_ds2.get();
    rbv.query_bf16 = d_q.get();
    rbv.d_out_bf16 = ref_dx.get();
    rbv.alpha = ref_a.get();
    rbv.rstd = ref_r.get();
    rbv.d_query_f32_io = ref_dq_ar.get();
    launch_v72_block_attnres_bwd_bf16({kR, kW, kNs, 1.0e-5F}, rbv, nullptr);

    BlockAttnResV72BwdBf16Views gbv = rbv;
    gbv.d_sources_bf16_io[0] = gh_ds0.get();
    gbv.d_sources_bf16_io[1] = gh_ds1.get();
    gbv.d_sources_bf16_io[2] = gh_ds2.get();
    gbv.d_query_f32_io = gh_dq_ar.get();
    ASSERT_TRUE(
        gh200::try_launch_v72_block_attnres_bwd_bf16_gh200(
            {kR, kW, kNs, 1.0e-5F},
            gbv,
            {nullptr, true},
            nullptr
        )
    );

    // 2. Fused QK-RMSNorm + Direct-Graph G1 Attention Fwd & DF1b Bwd parity vs common/
    DevArr<Bf16> d_qgkv(kR * 4 * kW), d_gq(kW), d_gk(kW), d_bg(kH * 16), d_dog(kR * kW);
    d_qgkv.upload(mk_bf16(kR * 4 * kW));
    d_gq.upload(mk_bf16(kW));
    d_gk.upload(mk_bf16(kW));
    d_bg.upload(mk_bf16(kH * 16));
    d_dog.upload(mk_bf16(kR * kW));

    DevArr<Bf16> ref_qn(kR * kW), ref_kn(kR * kW), ref_araw(kR * kW), ref_og(kR * kW);
    DevArr<Bf16> ref_bsh(kB * kH * kS * kS), gh_og(kR * kW);
    DevArr<float> ref_rsq(kR * kH), ref_rsk(kR * kH), ref_lse(kB * kH * kS);
    DevArr<float> gh_rsq(kR * kH), gh_rsk(kR * kH), gh_lse(kB * kH * kS);
    launch_v72_qk_rmsnorm_fwd(
        {kR, kH, kD, 1.0e-5F},
        {d_qgkv.get(),
         d_gq.get(),
         d_gk.get(),
         ref_qn.get(),
         ref_kn.get(),
         ref_rsq.get(),
         ref_rsk.get()},
        nullptr
    );
    hydra3::kernels::v8::launch_v8_smolgen_bias_fwd(
        {kB, kH, kS, 0},
        {nullptr, nullptr, d_bg.get(), ref_bsh.get()},
        nullptr
    );
    launch_v72_attn_g1_graph_fwd(
        {kB, kS, kH, kD},
        {ref_qn.get(),
         ref_kn.get(),
         d_qgkv.get(),
         ref_bsh.get(),
         ref_araw.get(),
         ref_og.get(),
         ref_lse.get()},
        nullptr
    );
    ASSERT_TRUE(
        gh200::try_launch_v72_attn_g1_fused_qk_graph_fwd_gh200(
            {kB, kS, kH, kD, 1.0e-5F},
            {d_qgkv.get(),
             d_gq.get(),
             d_gk.get(),
             d_bg.get(),
             nullptr,
             gh_og.get(),
             gh_lse.get(),
             gh_rsq.get(),
             gh_rsk.get()},
            nullptr
        )
    );

    DevArr<Bf16> ref_dqn(kR * kW), ref_dkn(kR * kW), ref_dqgkv(kR * 4 * kW), gh_dqgkv(kR * 4 * kW);
    DevArr<float> ref_dbsh(kB * kH * kS * kS), ref_dbg(kH * 16), gh_dbg(kH * 16);
    DevArr<float> ref_dgq(kW), ref_dgk(kW), gh_dgq(kW), gh_dgk(kW);
    launch_v72_attn_g1_graph_bwd(
        {kB, kS, kH, kD},
        {ref_qn.get(),
         ref_kn.get(),
         d_qgkv.get(),
         ref_bsh.get(),
         ref_araw.get(),
         ref_lse.get(),
         d_dog.get(),
         ref_dqn.get(),
         ref_dkn.get(),
         ref_dqgkv.get(),
         ref_dbsh.get()},
        nullptr
    );
    hydra3::kernels::v8::launch_v8_smolgen_bias_bwd(
        {kB, kH, kS, 0},
        {ref_dbsh.get(), nullptr, nullptr, nullptr, nullptr, ref_dbg.get()},
        nullptr
    );
    launch_v72_qk_rmsnorm_bwd(
        {kR, kH, kD, 1.0e-5F},
        {ref_dqn.get(),
         ref_dkn.get(),
         d_qgkv.get(),
         d_gq.get(),
         d_gk.get(),
         ref_rsq.get(),
         ref_rsk.get(),
         ref_dqgkv.get(),
         ref_dgq.get(),
         ref_dgk.get()},
        nullptr
    );
    ASSERT_TRUE(
        gh200::try_launch_v72_attn_g1_fused_qk_graph_bwd_gh200(
            {kB, kS, kH, kD, 1.0e-5F},
            {d_qgkv.get(),
             d_gq.get(),
             d_gk.get(),
             d_bg.get(),
             nullptr,
             gh_lse.get(),
             gh_rsq.get(),
             gh_rsk.get(),
             d_dog.get(),
             gh_dqgkv.get(),
             gh_dgq.get(),
             gh_dgk.get(),
             gh_dbg.get()},
            nullptr
        )
    );

    // 3. PMA-4 Fwd & Bwd parity vs common/
    DevArr<Bf16> d_seeds(4 * kW), ref_pma(kB * 4 * kW), gh_pma(kB * 4 * kW), d_dpma(kB * 4 * kW);
    DevArr<float> ref_pw(kB * 4 * kS), gh_pw(kB * 4 * kS);
    DevArr<float> ref_denc(kR * kW), gh_denc(kR * kW), ref_dseeds(4 * kW), gh_dseeds(4 * kW);
    d_seeds.upload(mk_bf16(4 * kW));
    d_dpma.upload(mk_bf16(kB * 4 * kW));
    launch_v72_pma4_pool_fwd(
        {kB, kS, kW, 4},
        {ref_ln.get(), d_seeds.get(), ref_pma.get(), ref_pw.get()},
        nullptr
    );
    ASSERT_TRUE(
        gh200::try_launch_v72_pma4_pool_fwd_gh200(
            {kB, kS, kW, 4},
            {ref_ln.get(), d_seeds.get(), gh_pma.get(), gh_pw.get()},
            nullptr
        )
    );
    launch_v72_pma4_pool_bwd(
        {kB, kS, kW, 4},
        {ref_ln.get(), d_seeds.get(), ref_pw.get(), d_dpma.get(), ref_denc.get(), ref_dseeds.get()},
        nullptr
    );
    ASSERT_TRUE(
        gh200::try_launch_v72_pma4_pool_bwd_gh200(
            {kB, kS, kW, 4},
            {ref_ln.get(),
             d_seeds.get(),
             gh_pw.get(),
             d_dpma.get(),
             gh_denc.get(),
             gh_dseeds.get()},
            nullptr
        )
    );

    // 4. Vectorized EditScorer Bwd parity vs common/
    constexpr int kLc = 5;
    constexpr int kTc = kB * kLc;
    std::vector<std::uint32_t> h_off(kB);
    std::vector<std::uint8_t> h_lc(kB, static_cast<std::uint8_t>(kLc));
    for (int i = 0; i < kB; ++i) {
        h_off[static_cast<Sz>(i)] = static_cast<std::uint32_t>(i * kLc);
    }
    std::vector<std::int8_t> h_desc(kTc * kV72ActionDescWidth, -1);
    for (int c = 0; c < kTc; ++c) {
        auto* row = &h_desc[static_cast<Sz>(c) * kV72ActionDescWidth];
        row[1] = static_cast<std::int8_t>(c % kV72ActionKindCount);
        row[2] = static_cast<std::int8_t>(c % kV72SeatTokens);
        row[3] = static_cast<std::int8_t>((c * 7) % kV72TileFaces);
        row[4] = static_cast<std::int8_t>(c & 1);
        row[5] = static_cast<std::int8_t>((c >> 1) & 1);
        row[6] = 0;
        row[7] = static_cast<std::int8_t>((c * 3) % kV72TileFaces);
        row[11] = static_cast<std::int8_t>(c & 1);
        row[15] = 1;
    }
    DevArr<std::uint32_t> d_off(kB);
    DevArr<std::uint8_t> d_lc(kB);
    DevArr<std::int8_t> d_desc(kTc * kV72ActionDescWidth);
    DevArr<Bf16> d_hpre(kTc * kW), d_dhact(kTc * kW);
    d_off.upload(h_off);
    d_lc.upload(h_lc);
    d_desc.upload(h_desc);
    d_hpre.upload(mk_bf16(kTc * kW));
    d_dhact.upload(mk_bf16(kTc * kW));
    DevArr<float> ref_dtp(kB * 34 * kW), gh_dtp(kB * 34 * kW);
    DevArr<float> ref_dte(kB * 34 * kW), gh_dte(kB * 34 * kW);
    DevArr<float> ref_dsp(kB * 4 * kW), gh_dsp(kB * 4 * kW);
    DevArr<float> ref_dgp(kB * kW), gh_dgp(kB * kW);
    DevArr<float> ref_dkind(13 * kW), gh_dkind(13 * kW);
    DevArr<float> ref_dscal(14 * kW), gh_dscal(14 * kW);
    DevArr<float> ref_dnp(kW), gh_dnp(kW), ref_dns(kW), gh_dns(kW);
    DevArr<float> ref_dec(4 * kW), gh_dec(4 * kW), ref_der(kW), gh_der(kW);
    DevArr<float> ref_dbs(kW), gh_dbs(kW);
    EditScorerV72BwdViews ref_ebv{};
    ref_ebv.desc_i8 = d_desc.get();
    ref_ebv.offsets = d_off.get();
    ref_ebv.legal_count = d_lc.get();
    ref_ebv.h_pre = d_hpre.get();
    ref_ebv.d_h_act = d_dhact.get();
    ref_ebv.d_tile_prim_f32_io = ref_dtp.get();
    ref_ebv.d_tile_edit_f32_io = ref_dte.get();
    ref_ebv.d_seat_proj_f32_io = ref_dsp.get();
    ref_ebv.d_glob_proj_f32_io = ref_dgp.get();
    ref_ebv.d_kind_emb_f32_io = ref_dkind.get();
    ref_ebv.d_scal_emb_f32_io = ref_dscal.get();
    ref_ebv.d_null_prim_f32_io = ref_dnp.get();
    ref_ebv.d_null_seat_f32_io = ref_dns.get();
    ref_ebv.d_edit_cnt_emb_f32_io = ref_dec.get();
    ref_ebv.d_edit_red_emb_f32_io = ref_der.get();
    ref_ebv.d_b_scorer_f32_io = ref_dbs.get();
    launch_v72_edit_scorer_bwd({kB, kW}, ref_ebv, nullptr);

    EditScorerV72BwdViews gh_ebv{};
    gh_ebv.desc_i8 = d_desc.get();
    gh_ebv.offsets = d_off.get();
    gh_ebv.legal_count = d_lc.get();
    gh_ebv.h_pre = d_hpre.get();
    gh_ebv.d_h_act = d_dhact.get();
    gh_ebv.d_tile_prim_f32_io = gh_dtp.get();
    gh_ebv.d_tile_edit_f32_io = gh_dte.get();
    gh_ebv.d_seat_proj_f32_io = gh_dsp.get();
    gh_ebv.d_glob_proj_f32_io = gh_dgp.get();
    gh_ebv.d_kind_emb_f32_io = gh_dkind.get();
    gh_ebv.d_scal_emb_f32_io = gh_dscal.get();
    gh_ebv.d_null_prim_f32_io = gh_dnp.get();
    gh_ebv.d_null_seat_f32_io = gh_dns.get();
    gh_ebv.d_edit_cnt_emb_f32_io = gh_dec.get();
    gh_ebv.d_edit_red_emb_f32_io = gh_der.get();
    gh_ebv.d_b_scorer_f32_io = gh_dbs.get();
    ASSERT_TRUE(gh200::try_launch_v72_edit_scorer_bwd_gh200({kB, kW}, gh_ebv, nullptr));

    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_LT(max_abs_bf16(ref_ln.download(), gh_ln.download()), 2.0e-2F);
    EXPECT_LT(max_abs_bf16(ref_dx.download(), gh_dx.download()), 2.0e-2F);
    EXPECT_LT(max_abs_f32(ref_dg.download(), gh_dg.download()), 5.0e-2F);
    EXPECT_LT(max_abs_bf16(ref_ds0.download(), gh_ds0.download()), 2.0e-2F);
    EXPECT_LT(max_abs_bf16(ref_ds2.download(), gh_ds2.download()), 2.0e-2F);
    EXPECT_LT(max_abs_f32(ref_dq_ar.download(), gh_dq_ar.download()), 5.0e-2F);

    EXPECT_LT(max_abs_bf16(ref_og.download(), gh_og.download()), 3.0e-2F);
    EXPECT_LT(max_abs_f32(ref_lse.download(), gh_lse.download()), 3.0e-2F);
    EXPECT_LT(max_abs_bf16(ref_dqgkv.download(), gh_dqgkv.download()), 4.0e-2F);
    EXPECT_LT(max_abs_f32(ref_dgq.download(), gh_dgq.download()), 1.0e-1F);
    EXPECT_LT(max_abs_f32(ref_dgk.download(), gh_dgk.download()), 1.0e-1F);
    EXPECT_LT(max_abs_f32(ref_dbg.download(), gh_dbg.download()), 1.5e-1F);

    EXPECT_LT(max_abs_bf16(ref_pma.download(), gh_pma.download()), 2.0e-2F);
    EXPECT_LT(max_abs_f32(ref_denc.download(), gh_denc.download()), 3.0e-2F);
    EXPECT_LT(max_abs_f32(ref_dseeds.download(), gh_dseeds.download()), 8.0e-2F);

    EXPECT_LT(max_abs_f32(ref_dtp.download(), gh_dtp.download()), 1.0e-3F);
    EXPECT_LT(max_abs_f32(ref_dgp.download(), gh_dgp.download()), 1.0e-3F);
    EXPECT_LT(max_abs_f32(ref_dkind.download(), gh_dkind.download()), 2.0e-3F);
    EXPECT_LT(max_abs_f32(ref_dbs.download(), gh_dbs.download()), 2.0e-3F);

    // 5. Event-GRU N=8 Transposed m16n8k16 Fwd & Bwd parity vs common/ (kB=12: full 8 + tail 4!)
    constexpr int kEvT = 18;
    constexpr int kEvD = 128;
    auto mk_f32 = [&](Sz n, float s = 0.25F) {
        std::vector<float> v(n);
        for (Sz i = 0U; i < n; ++i) {
            v[i] = dist(rng) * s;
        }
        return v;
    };
    std::vector<std::uint32_t> h_ev(kB * kEvT, 0U);
    std::vector<std::int32_t> h_evl(kB, 0);
    for (int bi = 0; bi < kB; ++bi) {
        const int len = 5 + (bi % (kEvT - 5));
        h_evl[static_cast<Sz>(bi)] = len;
        for (int ti = 0; ti < len; ++ti) {
            const std::uint32_t rs = static_cast<std::uint32_t>((bi + ti) & 3);
            const std::uint32_t kd = static_cast<std::uint32_t>(1 + ((bi * 3 + ti) % 8));
            const std::uint32_t t37 = static_cast<std::uint32_t>((bi * 7 + ti * 5) % 37);
            const std::uint32_t pr = static_cast<std::uint32_t>(ti & 1);
            const std::uint32_t tb = static_cast<std::uint32_t>(ti & 7);
            const std::uint32_t cg = static_cast<std::uint32_t>(ti & 3);
            h_ev[static_cast<Sz>(bi) * kEvT + static_cast<Sz>(ti)] =
                rs | (kd << 2U) | (t37 << 6U) | (pr << 12U) | (tb << 13U) | (cg << 16U);
        }
    }
    DevArr<std::uint32_t> d_ev(kB * kEvT);
    DevArr<std::int32_t> d_evl(kB);
    d_ev.upload(h_ev);
    d_evl.upload(h_evl);
    DevArr<float> d_emb(kEventEmbTotalRows * kEvD), d_dw1w(5 * kEvD), d_dw1b(kEvD);
    DevArr<float> d_dw2w(5 * kEvD), d_dw2b(kEvD), d_gwx(kEvD * 3 * kEvD), d_gwh(kEvD * 3 * kEvD);
    DevArr<float> d_gbx(3 * kEvD), d_gbh(3 * kEvD), d_dout_ev(kB * kS * 2 * kEvD);
    d_emb.upload(mk_f32(kEventEmbTotalRows * kEvD));
    d_dw1w.upload(mk_f32(5 * kEvD));
    d_dw1b.upload(mk_f32(kEvD));
    d_dw2w.upload(mk_f32(5 * kEvD));
    d_dw2b.upload(mk_f32(kEvD));
    d_gwx.upload(mk_f32(kEvD * 3 * kEvD));
    d_gwh.upload(mk_f32(kEvD * 3 * kEvD));
    d_gbx.upload(mk_f32(3 * kEvD));
    d_gbh.upload(mk_f32(3 * kEvD));
    d_dout_ev.upload(mk_f32(kB * kS * 2 * kEvD));

    const EventGruConfig ecfg{kB, kEvT, kEvD, 5, false, kEvT};
    const EventGruWeights ew{
        d_emb.get(),
        d_dw1w.get(),
        d_dw1b.get(),
        d_dw2w.get(),
        d_dw2b.get(),
        d_gwx.get(),
        d_gwh.get(),
        d_gbx.get(),
        d_gbh.get()
    };
    const Sz ews_n = v72_event_gru_workspace_floats(ecfg, true);
    DevArr<float> d_ews_ref(ews_n), d_ews_gh(ews_n);
    DevArr<float> ref_ev_out(kB * kS * 2 * kEvD), gh_ev_out(kB * kS * 2 * kEvD);
    DevArr<float> ref_cx0(kEvT * kB * kEvD), ref_cc1(kEvT * kB * kEvD), ref_cc2(kEvT * kB * kEvD);
    DevArr<float> ref_ch(kEvT * kB * kEvD), ref_cg(kEvT * kB * 3 * kEvD);
    DevArr<float> gh_cx0(kEvT * kB * kEvD), gh_cc1(kEvT * kB * kEvD), gh_cc2(kEvT * kB * kEvD);
    DevArr<float> gh_ch(kEvT * kB * kEvD), gh_cg(kEvT * kB * 3 * kEvD);

    cublasHandle_t blas = nullptr;
    ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
    launch_v72_event_gru_fwd(
        blas,
        ecfg,
        ew,
        {d_ev.get(),
         d_evl.get(),
         ref_ev_out.get(),
         ref_cx0.get(),
         ref_cc1.get(),
         ref_cc2.get(),
         ref_ch.get(),
         ref_cg.get()},
        bind_event_gru_workspace(d_ews_ref.get(), ecfg, true),
        nullptr
    );
    gh200::launch_v72_event_gru_fwd_gh200(
        blas,
        ecfg,
        ew,
        {d_ev.get(),
         d_evl.get(),
         gh_ev_out.get(),
         gh_cx0.get(),
         gh_cc1.get(),
         gh_cc2.get(),
         gh_ch.get(),
         gh_cg.get()},
        bind_event_gru_workspace(d_ews_gh.get(), ecfg, true),
        nullptr
    );

    DevArr<float> ref_demb(kEventEmbTotalRows * kEvD), gh_demb(kEventEmbTotalRows * kEvD);
    DevArr<float> ref_ddw1w(5 * kEvD), gh_ddw1w(5 * kEvD), ref_ddw1b(kEvD), gh_ddw1b(kEvD);
    DevArr<float> ref_ddw2w(5 * kEvD), gh_ddw2w(5 * kEvD), ref_ddw2b(kEvD), gh_ddw2b(kEvD);
    DevArr<float> ref_dgwx(kEvD * 3 * kEvD), gh_dgwx(kEvD * 3 * kEvD);
    DevArr<float> ref_dgwh(kEvD * 3 * kEvD), gh_dgwh(kEvD * 3 * kEvD);
    DevArr<float> ref_dgbx(3 * kEvD), gh_dgbx(3 * kEvD), ref_dgbh(3 * kEvD), gh_dgbh(3 * kEvD);
    launch_v72_event_gru_bwd(
        blas,
        ecfg,
        ew,
        {d_ev.get(),
         d_evl.get(),
         d_dout_ev.get(),
         ref_cx0.get(),
         ref_cc1.get(),
         ref_cc2.get(),
         ref_ch.get(),
         ref_cg.get(),
         ref_demb.get(),
         ref_ddw1w.get(),
         ref_ddw1b.get(),
         ref_ddw2w.get(),
         ref_ddw2b.get(),
         ref_dgwx.get(),
         ref_dgwh.get(),
         ref_dgbx.get(),
         ref_dgbh.get()},
        bind_event_gru_workspace(d_ews_ref.get(), ecfg, true),
        nullptr
    );
    gh200::launch_v72_event_gru_bwd_gh200(
        blas,
        ecfg,
        ew,
        {d_ev.get(),
         d_evl.get(),
         d_dout_ev.get(),
         gh_cx0.get(),
         gh_cc1.get(),
         gh_cc2.get(),
         gh_ch.get(),
         gh_cg.get(),
         gh_demb.get(),
         gh_ddw1w.get(),
         gh_ddw1b.get(),
         gh_ddw2w.get(),
         gh_ddw2b.get(),
         gh_dgwx.get(),
         gh_dgwh.get(),
         gh_dgbx.get(),
         gh_dgbh.get()},
        bind_event_gru_workspace(d_ews_gh.get(), ecfg, true),
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    (void)cublasDestroy(blas);

    EXPECT_LT(max_abs_f32(ref_ev_out.download(), gh_ev_out.download()), 3.0e-2F);
    EXPECT_LT(max_abs_f32(ref_demb.download(), gh_demb.download()), 8.0e-2F);
    EXPECT_LT(max_abs_f32(ref_dgwh.download(), gh_dgwh.download()), 8.0e-2F);
    EXPECT_LT(max_abs_f32(ref_dgwx.download(), gh_dgwx.download()), 8.0e-2F);
    EXPECT_LT(max_abs_f32(ref_dgbx.download(), gh_dgbx.download()), 8.0e-2F);
    EXPECT_LT(max_abs_f32(ref_dgbh.download(), gh_dgbh.download()), 8.0e-2F);
}

TEST(V72Model, P0B1Norm90FdGradcheckEventGruInitAdamWMaskNonfiniteAndAtomicCkpt) {
    const auto cfg = v72_actor_config_from_name("14m");
    V72ModelParams m;
    m.allocate_and_init(cfg, 72910ULL, true);

    auto download_slice = [&](const std::string& name, const float* base) -> std::vector<float> {
        for (const auto& sl : m.slices) {
            if (sl.name == name) {
                std::vector<float> h(sl.numel);
                EXPECT_EQ(
                    cudaMemcpy(
                        h.data(),
                        base + sl.offset,
                        sl.numel * sizeof(float),
                        cudaMemcpyDeviceToHost
                    ),
                    cudaSuccess
                );
                return h;
            }
        }
        ADD_FAILURE() << "missing slice " << name;
        return {};
    };
    auto vec_std = [](const std::vector<float>& v) -> double {
        double mean = 0.0;
        for (float x : v) {
            mean += static_cast<double>(x);
        }
        mean /= static_cast<double>(v.size());
        double var = 0.0;
        for (float x : v) {
            const double d = static_cast<double>(x) - mean;
            var += d * d;
        }
        return std::sqrt(var / static_cast<double>(v.size()));
    };

    // 1. Event-GRU scratch init: Causal-Dirac dw1/dw2 (k=0..3 ~ N(0, 0.08), newest tap k=4 ~
    //    +sqrt(2) + N(0, 0.08)) and gru_wx/wh ~ 1/sqrt(128) ≈ 0.0884.
    auto check_dw_causal_dirac = [&](const std::string& name) {
        const auto w = download_slice(name, m.master_f32);
        const Sz k_taps = static_cast<Sz>(cfg.event_conv_k);
        const Sz d_e = static_cast<Sz>(cfg.event_dim);
        ASSERT_EQ(w.size(), k_taps * d_e) << name;
        const Sz hist_n = (k_taps - 1U) * d_e;
        std::vector<float> hist(w.begin(), w.begin() + static_cast<std::ptrdiff_t>(hist_n));
        std::vector<float> tap_last(w.begin() + static_cast<std::ptrdiff_t>(hist_n), w.end());
        double hist_mean = 0.0;
        for (float x : hist) {
            hist_mean += static_cast<double>(x);
        }
        hist_mean /= static_cast<double>(hist.size());
        double tap_mean = 0.0;
        for (float x : tap_last) {
            tap_mean += static_cast<double>(x);
        }
        tap_mean /= static_cast<double>(tap_last.size());
        EXPECT_NEAR(hist_mean, 0.0, 0.03) << name;
        EXPECT_GT(vec_std(hist), 0.055) << name;
        EXPECT_LT(vec_std(hist), 0.105) << name;
        EXPECT_NEAR(tap_mean, std::sqrt(2.0), 0.05) << name;
        EXPECT_GT(vec_std(tap_last), 0.055) << name;
        EXPECT_LT(vec_std(tap_last), 0.105) << name;
    };
    check_dw_causal_dirac("event_gru.dw1_w");
    check_dw_causal_dirac("event_gru.dw2_w");
    const double wx_std = vec_std(download_slice("event_gru.gru_wx", m.master_f32));
    const double wh_std = vec_std(download_slice("event_gru.gru_wh", m.master_f32));
    EXPECT_GT(wx_std, 0.080);
    EXPECT_LT(wx_std, 0.097);
    EXPECT_GT(wh_std, 0.080);
    EXPECT_LT(wh_std, 0.097);

    // 2. B1_CD1 / 90.0F normalization + exact central-FD gradcheck on belief.b1_bias + healthy EG std.
    const auto sb = SyntheticBatch::make(4, cfg.wire_width, 72911U);
    V72ModelWorkspace ws;
    ws.allocate(cfg, sb.B, sb.TC);
    V72OptState opt;
    opt.allocate(m);

    DevArr<Bf16> d_tok(sb.tokens.size());
    DevArr<std::int8_t> d_desc(sb.desc.size());
    DevArr<std::uint32_t> d_off(sb.offsets.size()), d_ev(sb.events.size());
    DevArr<std::uint8_t> d_lc(sb.lcs.size());
    DevArr<std::int32_t> d_evl(sb.ev_lens.size());
    DevArr<float> d_rs(sb.row_sums.size()), d_cs(sb.col_sums.size()), d_b1(sb.b1_counts.size());
    DevArr<float> d_loss(7U);
    d_tok.upload(sb.tokens);
    d_desc.upload(sb.desc);
    d_off.upload(sb.offsets);
    d_lc.upload(sb.lcs);
    d_ev.upload(sb.events);
    d_evl.upload(sb.ev_lens);
    d_rs.upload(sb.row_sums);
    d_cs.upload(sb.col_sums);
    d_b1.upload(sb.b1_counts);

    V72ForwardInput fin{};
    fin.batch = sb.B;
    fin.total_cands = sb.TC;
    fin.tokens_bf16 = d_tok.get();
    fin.desc_i8 = d_desc.get();
    fin.offsets = d_off.get();
    fin.legal_count = d_lc.get();
    fin.events_u32 = d_ev.get();
    fin.event_lens = d_evl.get();
    fin.event_seq_len = sb.T_ev;
    fin.cd1_row_sums_4 = d_rs.get();
    fin.cd1_col_sums_37 = d_cs.get();

    V72LossTargets tgt{};
    tgt.distill_weight = 0.0F;
    tgt.rank4_weight = 0.0F;
    tgt.hlgauss_weight = 0.0F;
    tgt.b1_target_counts = d_b1.get();
    tgt.b1_weight = 1.0F;
    tgt.b2_wait_weight = 0.0F;
    tgt.b2_danger_weight = 0.0F;

    m.zero_grad(nullptr);
    ASSERT_EQ(cudaMemset(d_loss.get(), 0, 7U * sizeof(float)), cudaSuccess);
    V72ForwardOutput fout{};
    v72_model_forward(m, ws, fin, fout, true, nullptr);
    v72_model_backward_and_loss(m, ws, fin, tgt, d_loss.get(), nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    // Verify healthy Event-GRU activation std at scratch init (was ~0.002 before fix!)
    std::vector<float> h_eg_out(static_cast<Sz>(sb.B) * 39U * 2U * static_cast<Sz>(cfg.event_dim));
    ASSERT_EQ(
        cudaMemcpy(
            h_eg_out.data(),
            ws.eg_tokens_2d_f32,
            h_eg_out.size() * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    const double eg_out_std = vec_std(h_eg_out);
    EXPECT_GT(eg_out_std, 0.02);
    EXPECT_LT(eg_out_std, 2.0);

    // Verify B1 loss slot 4 is normalized (/ 90.0F -> O(0.5-1.5), NOT ~47-100!) and matches exact FD.
    const auto ls0 = d_loss.download();
    EXPECT_GT(ls0[4], 0.05F);
    EXPECT_LT(ls0[4], 3.0F);
    const auto g_b1_bias = download_slice("belief.b1_bias", m.grad_f32);
    auto eval_b1_loss = [&]() -> double {
        EXPECT_EQ(cudaMemset(d_loss.get(), 0, 7U * sizeof(float)), cudaSuccess);
        V72ForwardOutput fo{};
        v72_model_forward(m, ws, fin, fo, true, nullptr);
        v72_model_backward_and_loss(m, ws, fin, tgt, d_loss.get(), nullptr);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return static_cast<double>(d_loss.download()[4]);
    };
    const float fd_eps = 5.0e-2F;
    for (Sz idx : {0U, 5U, 38U, 75U, 112U, 146U}) {
        float orig = 0.0F;
        ASSERT_EQ(
            cudaMemcpy(&orig, m.f32.b1_bias + idx, sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        const float plus = orig + fd_eps;
        const float minus = orig - fd_eps;
        ASSERT_EQ(
            cudaMemcpy(m.f32.b1_bias + idx, &plus, sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        m.sync_bf16_from_f32(nullptr);
        const double lp = eval_b1_loss();
        ASSERT_EQ(
            cudaMemcpy(m.f32.b1_bias + idx, &minus, sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        m.sync_bf16_from_f32(nullptr);
        const double lm = eval_b1_loss();
        ASSERT_EQ(
            cudaMemcpy(m.f32.b1_bias + idx, &orig, sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        m.sync_bf16_from_f32(nullptr);
        const double fd = (lp - lm) / (2.0 * static_cast<double>(fd_eps));
        const double an = static_cast<double>(g_b1_bias[idx]);
        // At fd_eps = 5e-2 on an O(1) FP32 loss, 1-ULP loss rounding induces ~2e-6 FD floor
        // (e.g. GH200 gh149: fd=9.53e-6 vs an=7.39e-6); use 2e-3 denom floor for small grads.
        const double denom = std::max(2.0e-3, std::max(std::fabs(fd), std::fabs(an)));
        EXPECT_LT(std::fabs(fd - an) / denom, 2.0e-2)
            << "b1_bias[" << idx << "] fd=" << fd << " an=" << an;
    }

    // 3. Region-B AdamW: nonfinite MUST skip m/v/w/bf16 completely, and elem_flags excludes pad & norm/bias WD.
    V72OptConfig ocfg{};
    ocfg.lr_muon = 1.0e-3F;
    ocfg.lr_adamw = 1.0e-3F;
    ocfg.adam_wd = 0.05F;
    ocfg.step_idx = 1;
    // Run one finite step so adam_m / adam_v are non-zero.
    m.zero_grad(nullptr);
    v72_model_forward(m, ws, fin, fout, true, nullptr);
    v72_model_backward_and_loss(m, ws, fin, tgt, nullptr, nullptr);
    v72_model_optimizer_step(m, opt, ws, ocfg, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> pre_w(m.adamw_numel), pre_m(m.adamw_numel), pre_v(m.adamw_numel);
    ASSERT_EQ(
        cudaMemcpy(
            pre_w.data(),
            m.master_f32 + m.muon_numel,
            m.adamw_numel * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(
            pre_m.data(),
            opt.adam_m_f32,
            m.adamw_numel * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(
            pre_v.data(),
            opt.adam_v_f32,
            m.adamw_numel * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );

    // Inject NaN into a gradient element and step -> Region-B w, m, v MUST stay bit-exact!
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    ASSERT_EQ(
        cudaMemcpy(m.grad_f32 + m.muon_numel, &qnan, sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ocfg.step_idx = 2;
    v72_model_optimizer_step(m, opt, ws, ocfg, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> post_w(m.adamw_numel), post_m(m.adamw_numel), post_v(m.adamw_numel);
    ASSERT_EQ(
        cudaMemcpy(
            post_w.data(),
            m.master_f32 + m.muon_numel,
            m.adamw_numel * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(
            post_m.data(),
            opt.adam_m_f32,
            m.adamw_numel * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(
            post_v.data(),
            opt.adam_v_f32,
            m.adamw_numel * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    EXPECT_EQ(pre_w, post_w);
    EXPECT_EQ(pre_m, post_m);
    EXPECT_EQ(pre_v, post_v);

    // Direct masked Cautious-AdamW phi + zero-WD unit check: 1 warp (128 floats = 32 float4s),
    // only 8 real elements (4 with allow_wd=1, 4 with allow_wd=0) + 120 padding elements!
    {
        constexpr Sz kN = 128U;
        std::vector<float> hw(kN, 0.0F), hm(kN, 0.0F), hv(kN, 0.0F), hg(kN, 0.0F);
        std::vector<std::uint8_t> h_live(kN / 4U, 0U), h_wd(kN / 4U, 0U);
        for (Sz i = 0U; i < 8U; ++i) {
            hw[i] = 2.0F;
            hg[i] = 1.0F;
        }
        h_live[0] = 0x0FU;  // lanes 0..3: live=1, wd=1
        h_wd[0] = 0x0FU;
        h_live[1] = 0x0FU;  // lanes 4..7: live=1, wd=0 (RMSNorm gamma / bias)
        h_wd[1] = 0x00U;
        DevArr<float> dw(kN), dm(kN), dv(kN), dg(kN);
        DevArr<std::uint8_t> d_live(kN / 4U), d_wd(kN / 4U);
        DevArr<std::uint32_t> dnf(1U);
        dw.upload(hw);
        dm.upload(hm);
        dv.upload(hv);
        dg.upload(hg);
        d_live.upload(h_live);
        d_wd.upload(h_wd);

        hydra3::kernels::v8::CautiousAdamWConfig ac{};
        ac.padded_numel = kN;
        ac.lr = 0.1F;
        ac.beta1 = 0.9F;
        ac.beta2 = 0.95F;
        ac.eps = 0.0F;
        ac.weight_decay = 0.5F;
        ac.max_grad_norm = 0.0F;
        ac.cautious_wd = true;
        ac.cautious_mask = true;
        hydra3::kernels::v8::CautiousAdamWViews av{};
        av.param_f32 = dw.get();
        av.m_f32 = dm.get();
        av.v_f32 = dv.get();
        av.grad_f32 = dg.get();
        av.bc1_inv = 1.0F / (1.0F - ac.beta1);
        av.bc2_inv = 1.0F / (1.0F - ac.beta2);
        av.nonfinite_dev_opt = dnf.get();
        av.live_mask4_opt = d_live.get();
        av.wd_mask4_opt = d_wd.get();
        hydra3::kernels::v8::launch_v8_cautious_adamw_vec4(ac, av, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got_w = dw.download();
        // All 8 valid elements agree -> phi MUST be 1.0 (NOT 4.0 from 120 pad floats!):
        //   allow_wd=1: 2.0 - 0.1*1.0 - 0.1*0.5*2.0 = 1.8
        //   allow_wd=0: 2.0 - 0.1*1.0 - 0.0         = 1.9
        for (Sz i = 0U; i < 4U; ++i) {
            EXPECT_NEAR(got_w[i], 1.8F, 1.0e-5F);
        }
        for (Sz i = 4U; i < 8U; ++i) {
            EXPECT_NEAR(got_w[i], 1.9F, 1.0e-5F);
        }
        for (Sz i = 8U; i < kN; ++i) {
            EXPECT_EQ(got_w[i], 0.0F);
        }

        // Verify V72ModelParams exposes exact Region-B live/wd masks (1D norms/biases/attnres.q/pma_seeds -> wd=0).
        ASSERT_NE(m.adam_live_lane_mask4, nullptr);
        ASSERT_NE(m.adam_wd_lane_mask4, nullptr);
        const Sz an4 = m.adamw_numel / 4U;
        std::vector<std::uint8_t> mlive(an4), mwd(an4);
        ASSERT_EQ(
            cudaMemcpy(mlive.data(), m.adam_live_lane_mask4, an4, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(mwd.data(), m.adam_wd_lane_mask4, an4, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        auto check_mask = [&](const std::string& name, bool exp_wd) {
            for (const auto& sl : m.slices) {
                if (sl.name == name) {
                    const Sz rel = sl.offset - m.muon_numel;
                    const unsigned int bit = 1U << static_cast<unsigned int>(rel & 3U);
                    EXPECT_NE(mlive[rel >> 2U] & bit, 0U) << name;
                    EXPECT_EQ((mwd[rel >> 2U] & bit) != 0U, exp_wd) << name;
                    return;
                }
            }
            ADD_FAILURE() << "missing slice " << name;
        };
        check_mask("stem.w", true);
        check_mask("stem.gamma", false);
        check_mask("final_norm.gamma", false);
        check_mask("attnres.q.0", false);
        check_mask("critic.pma_seeds", false);
        check_mask("critic.alpha_sb1", false);
        check_mask("scorer.b_out", false);
        check_mask("belief.b1_bias", false);
        check_mask("belief.w_b1_seat", true);

        // Verify Region-B AdamW applies 5.0x LR multiplier exclusively to event_gru.dw1_w & dw2_w.
        V72ModelParams m_dw;
        m_dw.allocate_and_init(cfg, 72919ULL, false);
        V72OptState opt_dw;
        opt_dw.allocate(m_dw);
        ASSERT_EQ(cudaMemset(m_dw.master_f32, 0, m_dw.total_numel * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMemset(m_dw.grad_f32, 0, m_dw.total_numel * sizeof(float)), cudaSuccess);
        auto slice_off = [&](const std::string& name) -> Sz {
            for (const auto& sl : m_dw.slices) {
                if (sl.name == name) {
                    return sl.offset;
                }
            }
            ADD_FAILURE() << "missing slice " << name;
            return 0U;
        };
        const Sz off_dw1w = slice_off("event_gru.dw1_w");
        const Sz off_dw2w = slice_off("event_gru.dw2_w");
        const Sz off_dw1b = slice_off("event_gru.dw1_b");
        const Sz off_dw2b = slice_off("event_gru.dw2_b");
        const Sz off_gru_wx = slice_off("event_gru.gru_wx");
        const Sz off_stem_w = slice_off("stem.w");
        const float init_val = 2.0F;
        const float grad_val = 1.0F;
        for (Sz off : {off_dw1w, off_dw2w, off_dw1b, off_dw2b, off_gru_wx, off_stem_w}) {
            ASSERT_EQ(
                cudaMemcpy(m_dw.master_f32 + off, &init_val, sizeof(float), cudaMemcpyHostToDevice),
                cudaSuccess
            );
            ASSERT_EQ(
                cudaMemcpy(m_dw.grad_f32 + off, &grad_val, sizeof(float), cudaMemcpyHostToDevice),
                cudaSuccess
            );
        }
        V72OptConfig oc_dw{};
        oc_dw.lr_muon = 1.0e-3F;
        oc_dw.lr_adamw = 1.0e-3F;
        oc_dw.adam_wd = 0.1F;
        oc_dw.max_grad_norm = 0.0F;
        oc_dw.cautious_wd = false;
        oc_dw.cautious_mask = false;
        oc_dw.step_idx = 1;
        v72_model_optimizer_step(m_dw, opt_dw, ws, oc_dw, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        auto read_f32 = [&](Sz off) -> float {
            float v = 0.0F;
            EXPECT_EQ(
                cudaMemcpy(&v, m_dw.master_f32 + off, sizeof(float), cudaMemcpyDeviceToHost),
                cudaSuccess
            );
            return v;
        };
        // dw1_w & dw2_w: lr=5e-3, wd=0.1 => 2.0 - 5e-3*1.0 - 5e-3*0.1*2.0 = 1.994.
        EXPECT_NEAR(read_f32(off_dw1w), 1.994F, 1.0e-5F);
        EXPECT_NEAR(read_f32(off_dw2w), 1.994F, 1.0e-5F);
        // stem.w & gru_wx: lr=1e-3, wd=0.1 => 2.0 - 1e-3*1.0 - 1e-3*0.1*2.0 = 1.9988.
        EXPECT_NEAR(read_f32(off_stem_w), 1.9988F, 1.0e-5F);
        EXPECT_NEAR(read_f32(off_gru_wx), 1.9988F, 1.0e-5F);
        // dw1_b & dw2_b: lr=1e-3, wd=0.0 => 2.0 - 1e-3*1.0 = 1.999.
        EXPECT_NEAR(read_f32(off_dw1b), 1.999F, 1.0e-5F);
        EXPECT_NEAR(read_f32(off_dw2b), 1.999F, 1.0e-5F);
    }

    // 4. Atomic checkpointing + __metadata__ + exact shape & dtype validation!
    const std::string ckpt = hydra3::v72::test_util::tmp_path("test_v72_p0_meta.safetensors");
    const std::string tmp_ckpt = ckpt + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    const std::map<std::string, std::string> meta = {
        {"git_sha", "deadbeef"},
        {"arch", "14m"},
        {"note", "quoted \"meta\"\nline2"},
    };
    m.save_safetensors(ckpt, false, &meta);
    EXPECT_FALSE(std::filesystem::exists(tmp_ckpt));
    EXPECT_TRUE(std::filesystem::exists(ckpt));

    // Verify header contains __metadata__ and reloads cleanly into fresh model.
    std::ifstream ifs(ckpt, std::ios::binary);
    ASSERT_TRUE(ifs.good());
    std::uint64_t hlen = 0ULL;
    ifs.read(reinterpret_cast<char*>(&hlen), 8);
    std::string hstr(static_cast<Sz>(hlen), '\0');
    ifs.read(hstr.data(), static_cast<std::streamsize>(hlen));
    std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    ifs.close();
    EXPECT_NE(hstr.find("\"__metadata__\":"), std::string::npos);
    EXPECT_NE(hstr.find("\"git_sha\":\"deadbeef\""), std::string::npos);
    EXPECT_NE(hstr.find("\"wire_version\":\"6\""), std::string::npos);
    EXPECT_NE(hstr.find("\"wire_features_v2\":\"true\""), std::string::npos);

    V72ModelParams m_re;
    m_re.allocate_and_init(cfg, 12345ULL, false);
    EXPECT_NO_THROW(m_re.load_safetensors(ckpt, false));

    // Helper to rewrite header with modified JSON string (same tensor payload bytes).
    auto write_tampered = [&](const std::string& dst, std::string mod_hdr) {
        while ((mod_hdr.size() % 8U) != 0U) {
            mod_hdr.push_back(' ');
        }
        const std::uint64_t nh = static_cast<std::uint64_t>(mod_hdr.size());
        std::ofstream ofs(dst, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(ofs.good());
        ofs.write(reinterpret_cast<const char*>(&nh), 8);
        ofs.write(mod_hdr.data(), static_cast<std::streamsize>(mod_hdr.size()));
        ofs.write(body.data(), static_cast<std::streamsize>(body.size()));
    };

    // Transposed shape [128, 384] instead of [384, 128] on stem.w (IDENTICAL byte size!) -> MUST throw!
    const std::string bad_shape_ckpt =
        hydra3::v72::test_util::tmp_path("test_v72_p0_bad_shape.safetensors");
    {
        std::string sh_hdr = hstr;
        const std::string old_s = "\"stem.w\":{\"dtype\":\"F32\",\"shape\":[384,128]";
        const std::string new_s = "\"stem.w\":{\"dtype\":\"F32\",\"shape\":[128,384]";
        const Sz p = sh_hdr.find(old_s);
        ASSERT_NE(p, std::string::npos);
        sh_hdr.replace(p, old_s.size(), new_s);
        write_tampered(bad_shape_ckpt, sh_hdr);
        EXPECT_THROW(m_re.load_safetensors(bad_shape_ckpt, false), std::runtime_error);
    }

    // Wrong dtype "BF16" instead of "F32" on stem.w -> MUST throw!
    const std::string bad_dtype_ckpt =
        hydra3::v72::test_util::tmp_path("test_v72_p0_bad_dtype.safetensors");
    {
        std::string dt_hdr = hstr;
        const Sz p = dt_hdr.find("\"stem.w\":{\"dtype\":\"F32\"");
        ASSERT_NE(p, std::string::npos);
        dt_hdr.replace(p, 23U, "\"stem.w\":{\"dtype\":\"BF16\"");
        write_tampered(bad_dtype_ckpt, dt_hdr);
        EXPECT_THROW(m_re.load_safetensors(bad_dtype_ckpt, false), std::runtime_error);
    }

    std::filesystem::remove(ckpt);
    std::filesystem::remove(bad_shape_ckpt);
    std::filesystem::remove(bad_dtype_ckpt);
}

TEST(V72Model, Audit2RecLoopEmbNoAttnResPerLaneLambdaSafeClampedStPionAndHyperball) {
    // 0. Verify FP32 NS default (bf16_ns == false) on both MuonV72Config and V72OptConfig.
    EXPECT_FALSE(MuonV72Config{}.bf16_ns);
    EXPECT_FALSE(V72OptConfig{}.bf16_ns);

    // 1. A-02: Recurrent loop_emb FD gradcheck with enable_attn_res == false & rec_loops == 2!
    {
        V72ModelConfig rcfg = v72_fast_12m_config();
        rcfg.depth = 4;
        rcfg.rec_core_start = 1;
        rcfg.rec_core_len = 2;
        rcfg.rec_loops = 2;  // effective_depth = 6, enable_attn_res = false!
        V72ModelParams rm;
        rm.allocate_and_init(rcfg, 72950ULL, false);
        const auto sb = SyntheticBatch::make(2, rcfg.wire_width, 72951U);
        V72ModelWorkspace ws;
        ws.allocate(rcfg, sb.B, sb.TC, false);
        V72ModelWorkspace ws_inf;
        ws_inf.allocate(rcfg, sb.B, sb.TC, true);  // also verify infer_only ar_out non-null!

        DevArr<Bf16> d_tok(sb.tokens.size());
        DevArr<std::int8_t> d_desc(sb.desc.size());
        DevArr<std::uint32_t> d_off(sb.offsets.size());
        DevArr<std::uint8_t> d_lc(sb.lcs.size()), d_rk(sb.rank4.size());
        DevArr<float> d_tlog(sb.teacher_logits.size()), d_loss(7U);
        d_tok.upload(sb.tokens);
        d_desc.upload(sb.desc);
        d_off.upload(sb.offsets);
        d_lc.upload(sb.lcs);
        d_rk.upload(sb.rank4);
        d_tlog.upload(sb.teacher_logits);

        V72ForwardInput fin{};
        fin.batch = sb.B;
        fin.total_cands = sb.TC;
        fin.tokens_bf16 = d_tok.get();
        fin.desc_i8 = d_desc.get();
        fin.offsets = d_off.get();
        fin.legal_count = d_lc.get();
        V72LossTargets tgt{};
        tgt.teacher_logits = d_tlog.get();
        tgt.distill_weight = 1.0F;
        tgt.rank4_targets = d_rk.get();
        tgt.rank4_weight = 0.5F;
        tgt.hlgauss_weight = 0.0F;

        // Verify inference_only forward matches training forward cleanly (zero null deref!).
        V72ForwardOutput fout_inf{};
        v72_model_forward(rm, ws_inf, fin, fout_inf, false, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        // Give loop_emb[1] non-zero initial values for non-degenerate FD check.
        std::vector<float> le1(static_cast<Sz>(rcfg.width), 0.1F);
        ASSERT_EQ(
            cudaMemcpy(rm.f32.loop_emb[1], le1.data(), le1.size() * 4U, cudaMemcpyHostToDevice),
            cudaSuccess
        );
        rm.sync_bf16_from_f32(nullptr);
        rm.zero_grad(nullptr);
        ASSERT_EQ(cudaMemset(d_loss.get(), 0, 7U * 4U), cudaSuccess);
        V72ForwardOutput fout{};
        v72_model_forward(rm, ws, fin, fout, true, nullptr);
        v72_model_backward_and_loss(rm, ws, fin, tgt, d_loss.get(), nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<float> an_g(static_cast<Sz>(rcfg.width));
        ASSERT_EQ(
            cudaMemcpy(an_g.data(), rm.grad.loop_emb[1], an_g.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        // Directional central FD along the normalized analytical gradient direction (maximizes
        // signal-to-BF16-quantization-noise across all 384 channels cleanly above BF16 ULP floor).
        double gnorm = 0.0;
        for (float x : an_g) {
            gnorm += static_cast<double>(x) * static_cast<double>(x);
        }
        gnorm = std::sqrt(gnorm);
        ASSERT_GT(gnorm, 1.0e-3);
        std::vector<float> dir(static_cast<Sz>(rcfg.width), 0.0F);
        for (Sz j = 0U; j < dir.size(); ++j) {
            dir[j] = static_cast<float>(static_cast<double>(an_g[j]) / gnorm);
        }
        const double an_dot = gnorm;
        auto eval_dir = [&](float delta) -> double {
            std::vector<float> pert(dir.size());
            for (Sz j = 0U; j < dir.size(); ++j) {
                pert[j] = le1[j] + delta * dir[j];
            }
            EXPECT_EQ(
                cudaMemcpy(
                    rm.f32.loop_emb[1],
                    pert.data(),
                    pert.size() * 4U,
                    cudaMemcpyHostToDevice
                ),
                cudaSuccess
            );
            rm.sync_bf16_from_f32(nullptr);
            EXPECT_EQ(cudaMemset(d_loss.get(), 0, 7U * 4U), cudaSuccess);
            V72ForwardOutput fo{};
            v72_model_forward(rm, ws, fin, fo, true, nullptr);
            v72_model_backward_and_loss(rm, ws, fin, tgt, d_loss.get(), nullptr);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto ls = d_loss.download();
            return static_cast<double>(ls[0]) + static_cast<double>(ls[2]);
        };
        const float eps_d = 0.15F;
        const double l_p = eval_dir(eps_d);
        const double l_m = eval_dir(-eps_d);
        const double fd_dot = (l_p - l_m) / (2.0 * eps_d);
        const double denom = std::max(1.0e-3, std::max(std::fabs(fd_dot), std::fabs(an_dot)));
        // BF16 3-layer backward quantization noise is ~10-15% (vs >85% / 10x error if residual skip
        // branch is dropped when !enable_attn_res).
        EXPECT_GT(fd_dot, 0.0);
        EXPECT_LT(std::fabs(fd_dot - an_dot) / denom, 0.20)
            << "loop_emb directional FD=" << fd_dot << " an=" << an_dot;
    }

    // 2. R-01 Per-lane q_lane_lambda_opt repricing + 2C safe_clamped_st boundary guard!
    {
        V72ModelConfig qcfg = v72_privq_config_from_names("fast12m", "fast12m");
        qcfg.enable_dist_q_rank4 = true;
        V72ModelParams qm;
        qm.allocate_and_init(qcfg, 72960ULL, false, true);
        const auto sb = SyntheticBatch::make(3, qcfg.wire_width, 72961U);
        V72ModelWorkspace ws;
        ws.allocate(qcfg, sb.B, sb.TC, false, true);

        // Make w_q_rank4 non-zero so q_rank4_logits vary across ranks.
        std::vector<float> h_wqr(4U * static_cast<Sz>(qcfg.width), 0.15F);
        for (Sz i = 0U; i < h_wqr.size(); ++i) {
            h_wqr[i] = ((i % 7U) == 0U ? 0.25F : -0.10F) *
                static_cast<float>((i / static_cast<Sz>(qcfg.width)) + 1U);
        }
        ASSERT_EQ(
            cudaMemcpy(qm.f32.w_q_rank4, h_wqr.data(), h_wqr.size() * 4U, cudaMemcpyHostToDevice),
            cudaSuccess
        );
        qm.sync_bf16_from_f32(nullptr);

        DevArr<Bf16> d_tok(sb.tokens.size());
        DevArr<std::int8_t> d_desc(sb.desc.size());
        DevArr<std::uint32_t> d_off(sb.offsets.size());
        DevArr<std::uint8_t> d_lc(sb.lcs.size());
        const std::vector<float> h_lam = {2.5F, 8.5F, 12.0F};
        DevArr<float> d_lam(3U);
        d_tok.upload(sb.tokens);
        d_desc.upload(sb.desc);
        d_off.upload(sb.offsets);
        d_lc.upload(sb.lcs);
        d_lam.upload(h_lam);

        V72ForwardInput fin{};
        fin.batch = sb.B;
        fin.total_cands = sb.TC;
        fin.tokens_bf16 = d_tok.get();
        fin.desc_i8 = d_desc.get();
        fin.offsets = d_off.get();
        fin.legal_count = d_lc.get();
        fin.q_lane_lambda_opt = d_lam.get();
        fin.q_utility_mode = V72UtilityMode::TenhouUma;
        V72ForwardOutput fout{};
        v72_model_forward(qm, ws, fin, fout, true, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<float> q_out(static_cast<Sz>(sb.TC)), z_out(static_cast<Sz>(sb.TC) * 4U);
        ASSERT_EQ(
            cudaMemcpy(q_out.data(), fout.action_logits, q_out.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                z_out.data(),
                fout.q_rank4_logits,
                z_out.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        for (int b = 0; b < sb.B; ++b) {
            const auto pv = v72_payoff_vec(V72UtilityMode::TenhouUma, h_lam[static_cast<Sz>(b)]);
            const int off = static_cast<int>(sb.offsets[static_cast<Sz>(b)]);
            const int lc = static_cast<int>(sb.lcs[static_cast<Sz>(b)]);
            for (int k = 0; k < lc; ++k) {
                const int c = off + k;
                const float* z = z_out.data() + static_cast<Sz>(c) * 4U;
                const float mx = std::max({z[0], z[1], z[2], z[3]});
                float p[4];
                float se = 0.0F;
                for (int r = 0; r < 4; ++r) {
                    p[r] = std::exp(z[r] - mx);
                    se += p[r];
                }
                double ref = 0.0;
                for (int r = 0; r < 4; ++r) {
                    ref += (p[r] / se) * pv.u[r];
                }
                EXPECT_NEAR(q_out[static_cast<Sz>(c)], ref, 1.0e-5);
            }
        }

        // 2C safe_clamped_st: overwrite ws.q_rank4_logits with extreme vertices:
        //   cand 0: z = [10, 0, 0, 0] (q_u ≈ +1.0 = u_max), target = +2.0 (overshoot high!) -> |g| < 1e-3!
        //   cand 1: z = [0, 0, 0, 12] (q_u ≈ u_min), target = +0.5 (saddle escape!) -> |g| > 1e-2!
        std::vector<float> z_test(static_cast<Sz>(sb.TC) * 4U, 0.0F);
        z_test[0] = 10.0F;
        z_test[4 + 3] = 12.0F;
        ASSERT_EQ(
            cudaMemcpy(
                ws.q_rank4_logits,
                z_test.data(),
                z_test.size() * 4U,
                cudaMemcpyHostToDevice
            ),
            cudaSuccess
        );
        std::vector<float> qt(static_cast<Sz>(sb.TC), 0.0F), qm_mask(static_cast<Sz>(sb.TC), 0.0F);
        qt[0] = 2.0F;
        qm_mask[0] = 1.0F;
        qt[1] = 0.5F;
        qm_mask[1] = 1.0F;
        DevArr<float> d_qt(qt.size()), d_qm(qm_mask.size());
        d_qt.upload(qt);
        d_qm.upload(qm_mask);

        V72LossTargets lt{};
        lt.q_targets = d_qt.get();
        lt.q_mask = d_qm.get();
        lt.q_weight = 1.0F;
        lt.rank4_weight = 0.0F;
        lt.hlgauss_weight = 0.0F;
        lt.fix_qmse_jacobian = true;
        lt.q_lane_lambda_opt = d_lam.get();
        lt.q_utility_mode = V72UtilityMode::TenhouUma;
        qm.zero_grad(nullptr);
        v72_model_backward_and_loss(qm, ws, fin, lt, nullptr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<float> dq(static_cast<Sz>(sb.TC) * 4U);
        ASSERT_EQ(
            cudaMemcpy(dq.data(), ws.d_q_rank4_f32, dq.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        float max_g0 = 0.0F;
        float max_g1 = 0.0F;
        for (int r = 0; r < 4; ++r) {
            max_g0 = std::max(max_g0, std::fabs(dq[static_cast<Sz>(r)]));
            max_g1 = std::max(max_g1, std::fabs(dq[4U + static_cast<Sz>(r)]));
        }
        EXPECT_LT(max_g0, 1.0e-3F);  // clamped target + sat_out gate stops runaway!
        EXPECT_GT(max_g1, 1.0e-2F);  // saddle escape remains fully active!
    }

    // 3. Per-Head Pion(2,3) + Whole-Matrix Pion(3,2) + col_slices w_o + Hyperball + Muown!
    {
        const auto cfg = v72_actor_config_from_name("14m");
        V72ModelParams m;
        m.allocate_and_init(cfg, 72970ULL, false);
        V72ModelWorkspace ws;
        const auto sb = SyntheticBatch::make(4, cfg.wire_width, 72971U);
        ws.allocate(cfg, sb.B, sb.TC);
        V72OptState opt;
        opt.allocate(m);

        // Snapshot initial per-head radii for layers.0.w_qgkv (row-sliced 4*H) and layers.0.w_o (col-sliced H)
        // plus whole-matrix layers.0.w_down!
        std::vector<float> h_radii(m.hyperball_radii_count);
        ASSERT_EQ(
            cudaMemcpy(
                h_radii.data(),
                m.hyperball_radii_f32,
                h_radii.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );

        DevArr<Bf16> d_tok(sb.tokens.size());
        DevArr<std::int8_t> d_desc(sb.desc.size());
        DevArr<std::uint32_t> d_off(sb.offsets.size());
        DevArr<std::uint8_t> d_lc(sb.lcs.size()), d_rk(sb.rank4.size());
        DevArr<float> d_tlog(sb.teacher_logits.size());
        d_tok.upload(sb.tokens);
        d_desc.upload(sb.desc);
        d_off.upload(sb.offsets);
        d_lc.upload(sb.lcs);
        d_rk.upload(sb.rank4);
        d_tlog.upload(sb.teacher_logits);

        V72ForwardInput fin{};
        fin.batch = sb.B;
        fin.total_cands = sb.TC;
        fin.tokens_bf16 = d_tok.get();
        fin.desc_i8 = d_desc.get();
        fin.offsets = d_off.get();
        fin.legal_count = d_lc.get();
        V72LossTargets tgt{};
        tgt.teacher_logits = d_tlog.get();
        tgt.distill_weight = 1.0F;
        tgt.rank4_targets = d_rk.get();
        tgt.rank4_weight = 0.5F;
        tgt.hlgauss_weight = 0.0F;

        for (int step = 1; step <= 3; ++step) {
            m.zero_grad(nullptr);
            V72ForwardOutput fout{};
            v72_model_forward(m, ws, fin, fout, true, nullptr);
            v72_model_backward_and_loss(m, ws, fin, tgt, nullptr, nullptr);
            V72OptConfig oc{};
            oc.lr_muon = 0.02F;
            oc.lr_adamw = 1.0e-3F;
            oc.bf16_ns = false;
            oc.per_head_pion = true;
            oc.enable_hyperball = true;
            oc.step_idx = step;
            v72_model_optimizer_step(m, opt, ws, oc, nullptr);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<float> h_w(m.total_numel);
        ASSERT_EQ(
            cudaMemcpy(h_w.data(), m.master_f32, m.total_numel * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        for (float v : h_w) {
            ASSERT_TRUE(std::isfinite(v));
        }

        // Verify Hyperball preserved EXACT per-head Frobenius radii on w_qgkv (row) and w_o (col)!
        const int H = cfg.heads;
        const int W = cfg.width;
        const int hd = W / H;
        const Sz wu = static_cast<Sz>(W);
        const Sz hdu = static_cast<Sz>(hd);
        // sp 0 = layers.0.w_qgkv (row-sliced 4*H x [hd, W])
        const auto& sp_qgkv = m.muon_specs[0];
        for (int sl = 0; sl < 4 * H; ++sl) {
            double ss = 0.0;
            const Sz base = sp_qgkv.offset + static_cast<Sz>(sl) * hdu * wu;
            for (Sz k = 0U; k < hdu * wu; ++k) {
                ss += static_cast<double>(h_w[base + k]) * static_cast<double>(h_w[base + k]);
            }
            const double exp_r =
                static_cast<double>(h_radii[sp_qgkv.radius_off_perhead + static_cast<Sz>(sl)]);
            EXPECT_NEAR(std::sqrt(ss), exp_r, exp_r * 1.0e-4) << "w_qgkv head slice " << sl;
        }
        // sp 1 = layers.0.w_o (col-sliced H x [W, hd])
        const auto& sp_wo = m.muon_specs[1];
        for (int h = 0; h < H; ++h) {
            double ss = 0.0;
            for (int r = 0; r < W; ++r) {
                for (int c = 0; c < hd; ++c) {
                    const float v =
                        h_w[sp_wo.offset + static_cast<Sz>(r) * wu + static_cast<Sz>(h * hd + c)];
                    ss += static_cast<double>(v) * static_cast<double>(v);
                }
            }
            const double exp_r =
                static_cast<double>(h_radii[sp_wo.radius_off_perhead + static_cast<Sz>(h)]);
            EXPECT_NEAR(std::sqrt(ss), exp_r, exp_r * 1.0e-4) << "w_o col head slice " << h;
        }
        // critic.w_sb1 stays on per-row unit sphere (Muown + L2 proj)
        const Sz sb1_off = static_cast<Sz>(m.f32.w_sb1 - m.master_f32);
        for (int r = 0; r < W; ++r) {
            double ss = 0.0;
            for (int c = 0; c < W; ++c) {
                const float v = h_w[sb1_off + static_cast<Sz>(r) * wu + static_cast<Sz>(c)];
                ss += static_cast<double>(v) * static_cast<double>(v);
            }
            EXPECT_NEAR(std::sqrt(ss), 1.0, 1.0e-3) << "w_sb1 row " << r;
        }
    }
}

TEST(V72Model, LegacyWire96And104ZeroInitBackwardCompatBitExact) {
    constexpr int B = 4;

    // 1. Legacy v4 [W, 96] Public Actor -> [W, 128] Public Actor zero-init backward compatibility.
    {
        V72ModelConfig leg_cfg = v72_actor_14m_config();
        leg_cfg.wire_width = 96;
        V72ModelConfig new_cfg = v72_actor_14m_config();
        ASSERT_EQ(new_cfg.wire_width, 128);

        V72ModelParams m_leg, m_new;
        m_leg.allocate_and_init(leg_cfg, 72991ULL, true);
        m_new.allocate_and_init(new_cfg, 99991ULL, true);

        const std::string leg_path =
            hydra3::v72::test_util::tmp_path("test_v72_legacy_actor_w96.safetensors");
        m_leg.save_safetensors(leg_path, false);
        ASSERT_NO_THROW(m_new.load_safetensors(leg_path, false));

        // Verify stem.w layout: cols 0..95 verbatim, cols 96..127 exact 0.0F!
        const int W = new_cfg.width;
        std::vector<float> h_leg_stem(static_cast<Sz>(W) * 96U);
        std::vector<float> h_new_stem(static_cast<Sz>(W) * 128U);
        ASSERT_EQ(
            cudaMemcpy(
                h_leg_stem.data(),
                m_leg.f32.w_stem,
                h_leg_stem.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                h_new_stem.data(),
                m_new.f32.w_stem,
                h_new_stem.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        for (int r = 0; r < W; ++r) {
            for (int c = 0; c < 96; ++c) {
                EXPECT_FLOAT_EQ(
                    h_new_stem[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)],
                    h_leg_stem[static_cast<Sz>(r) * 96U + static_cast<Sz>(c)]
                );
            }
            for (int c = 96; c < 128; ++c) {
                EXPECT_FLOAT_EQ(h_new_stem[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)], 0.0F);
            }
        }

        const auto sb96 = SyntheticBatch::make(B, 96, 72992U);
        std::vector<Bf16> tok128_zero(static_cast<Sz>(B) * 39U * 128U, __float2bfloat16(0.0F));
        std::vector<Bf16> tok128_pert(static_cast<Sz>(B) * 39U * 128U, __float2bfloat16(0.0F));
        for (int r = 0; r < B * 39; ++r) {
            for (int c = 0; c < 96; ++c) {
                const Bf16 v = sb96.tokens[static_cast<Sz>(r) * 96U + static_cast<Sz>(c)];
                tok128_zero[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)] = v;
                tok128_pert[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)] = v;
            }
            for (int c = 96; c < 128; ++c) {
                const float pv = ((r + c) & 1) ? 3.75F : -2.5F;
                tok128_pert[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)] = __float2bfloat16(pv);
            }
        }

        DevArr<Bf16> d_t96(sb96.tokens.size()), d_t128_z(tok128_zero.size()),
            d_t128_p(tok128_pert.size());
        DevArr<std::int8_t> d_desc(sb96.desc.size());
        DevArr<std::uint32_t> d_off(sb96.offsets.size()), d_ev(sb96.events.size());
        DevArr<std::uint8_t> d_lc(sb96.lcs.size());
        DevArr<std::int32_t> d_evl(sb96.ev_lens.size());
        d_t96.upload(sb96.tokens);
        d_t128_z.upload(tok128_zero);
        d_t128_p.upload(tok128_pert);
        d_desc.upload(sb96.desc);
        d_off.upload(sb96.offsets);
        d_lc.upload(sb96.lcs);
        d_ev.upload(sb96.events);
        d_evl.upload(sb96.ev_lens);

        V72ModelWorkspace ws_leg, ws_new;
        ws_leg.allocate(leg_cfg, B, sb96.TC, true);
        ws_new.allocate(new_cfg, B, sb96.TC, true);

        V72ForwardInput fin{};
        fin.batch = B;
        fin.total_cands = sb96.TC;
        fin.desc_i8 = d_desc.get();
        fin.offsets = d_off.get();
        fin.legal_count = d_lc.get();
        fin.events_u32 = d_ev.get();
        fin.event_lens = d_evl.get();
        fin.event_seq_len = sb96.T_ev;
        fin.event_stride = sb96.T_ev;

        V72ForwardOutput out_leg{}, out_z{}, out_p{};
        fin.tokens_bf16 = d_t96.get();
        v72_model_forward(m_leg, ws_leg, fin, out_leg, false, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> leg_lg(static_cast<Sz>(sb96.TC)), leg_rk(static_cast<Sz>(B) * 16U);
        ASSERT_EQ(
            cudaMemcpy(
                leg_lg.data(),
                out_leg.action_logits,
                leg_lg.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                leg_rk.data(),
                out_leg.rank4_logits,
                leg_rk.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );

        fin.tokens_bf16 = d_t128_z.get();
        v72_model_forward(m_new, ws_new, fin, out_z, false, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> z_lg(static_cast<Sz>(sb96.TC)), z_rk(static_cast<Sz>(B) * 16U);
        ASSERT_EQ(
            cudaMemcpy(z_lg.data(), out_z.action_logits, z_lg.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(z_rk.data(), out_z.rank4_logits, z_rk.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );

        fin.tokens_bf16 = d_t128_p.get();
        v72_model_forward(m_new, ws_new, fin, out_p, false, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> p_lg(static_cast<Sz>(sb96.TC)), p_rk(static_cast<Sz>(B) * 16U);
        ASSERT_EQ(
            cudaMemcpy(p_lg.data(), out_p.action_logits, p_lg.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(p_rk.data(), out_p.rank4_logits, p_rk.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );

        float max_pert_lg = 0.0F;
        float max_pert_rk = 0.0F;
        float max_leg_lg = 0.0F;
        float max_leg_rk = 0.0F;
        for (Sz i = 0U; i < z_lg.size(); ++i) {
            max_pert_lg = std::max(max_pert_lg, std::fabs(z_lg[i] - p_lg[i]));
            max_leg_lg = std::max(max_leg_lg, std::fabs(leg_lg[i] - p_lg[i]));
        }
        for (Sz i = 0U; i < z_rk.size(); ++i) {
            max_pert_rk = std::max(max_pert_rk, std::fabs(z_rk[i] - p_rk[i]));
            max_leg_rk = std::max(max_leg_rk, std::fabs(leg_rk[i] - p_rk[i]));
        }
        EXPECT_FLOAT_EQ(max_pert_lg, 0.0F);
        EXPECT_FLOAT_EQ(max_pert_rk, 0.0F);
        EXPECT_FLOAT_EQ(max_leg_lg, 0.0F);
        EXPECT_FLOAT_EQ(max_leg_rk, 0.0F);
        std::filesystem::remove(leg_path);
    }

    // 2. Legacy v4 [W, 104] PrivQCritic -> [W, 144] PrivQCritic zero-init backward compatibility.
    {
        V72ModelConfig leg_qcfg = v72_priv_qcritic_14m_config();
        leg_qcfg.wire_width = 104;
        leg_qcfg.enable_dist_q_rank4 = true;
        V72ModelConfig new_qcfg = v72_priv_qcritic_14m_config();
        new_qcfg.enable_dist_q_rank4 = true;
        ASSERT_EQ(new_qcfg.wire_width, 144);

        V72ModelParams q_leg, q_new;
        q_leg.allocate_and_init(leg_qcfg, 72995ULL, true);
        q_new.allocate_and_init(new_qcfg, 99995ULL, true);

        const std::string leg_qpath =
            hydra3::v72::test_util::tmp_path("test_v72_legacy_privq_w104.safetensors");
        q_leg.save_safetensors(leg_qpath, false);
        ASSERT_NO_THROW(q_new.load_safetensors(leg_qpath, false));

        // Verify stem.w layout: 0..95 -> 0..95, 96..103 -> 128..135, 96..127 & 136..143 == 0.0F!
        const int W = new_qcfg.width;
        std::vector<float> h_leg_stem(static_cast<Sz>(W) * 104U);
        std::vector<float> h_new_stem(static_cast<Sz>(W) * 144U);
        ASSERT_EQ(
            cudaMemcpy(
                h_leg_stem.data(),
                q_leg.f32.w_stem,
                h_leg_stem.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                h_new_stem.data(),
                q_new.f32.w_stem,
                h_new_stem.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        for (int r = 0; r < W; ++r) {
            for (int c = 0; c < 96; ++c) {
                EXPECT_FLOAT_EQ(
                    h_new_stem[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)],
                    h_leg_stem[static_cast<Sz>(r) * 104U + static_cast<Sz>(c)]
                );
            }
            for (int c = 96; c < 128; ++c) {
                EXPECT_FLOAT_EQ(h_new_stem[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)], 0.0F);
            }
            for (int c = 0; c < 8; ++c) {
                EXPECT_FLOAT_EQ(
                    h_new_stem[static_cast<Sz>(r) * 144U + static_cast<Sz>(128 + c)],
                    h_leg_stem[static_cast<Sz>(r) * 104U + static_cast<Sz>(96 + c)]
                );
            }
            for (int c = 136; c < 144; ++c) {
                EXPECT_FLOAT_EQ(h_new_stem[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)], 0.0F);
            }
        }

        const auto sb104 = SyntheticBatch::make(B, 104, 72996U);
        std::vector<Bf16> tok144_zero(static_cast<Sz>(B) * 39U * 144U, __float2bfloat16(0.0F));
        std::vector<Bf16> tok144_pert(static_cast<Sz>(B) * 39U * 144U, __float2bfloat16(0.0F));
        for (int r = 0; r < B * 39; ++r) {
            for (int c = 0; c < 96; ++c) {
                const Bf16 v = sb104.tokens[static_cast<Sz>(r) * 104U + static_cast<Sz>(c)];
                tok144_zero[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)] = v;
                tok144_pert[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)] = v;
            }
            for (int c = 0; c < 8; ++c) {
                const Bf16 v = sb104.tokens[static_cast<Sz>(r) * 104U + static_cast<Sz>(96 + c)];
                tok144_zero[static_cast<Sz>(r) * 144U + static_cast<Sz>(128 + c)] = v;
                tok144_pert[static_cast<Sz>(r) * 144U + static_cast<Sz>(128 + c)] = v;
            }
            for (int c = 96; c < 128; ++c) {
                tok144_pert[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)] =
                    __float2bfloat16(((r + c) & 1) ? 4.0F : -3.25F);
            }
            for (int c = 136; c < 144; ++c) {
                tok144_pert[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)] =
                    __float2bfloat16(((r + c) & 1) ? -2.75F : 3.5F);
            }
        }

        DevArr<Bf16> d_t104(sb104.tokens.size()), d_t144_z(tok144_zero.size()),
            d_t144_p(tok144_pert.size());
        DevArr<std::int8_t> d_desc(sb104.desc.size());
        DevArr<std::uint32_t> d_off(sb104.offsets.size()), d_ev(sb104.events.size());
        DevArr<std::uint8_t> d_lc(sb104.lcs.size());
        DevArr<std::int32_t> d_evl(sb104.ev_lens.size());
        d_t104.upload(sb104.tokens);
        d_t144_z.upload(tok144_zero);
        d_t144_p.upload(tok144_pert);
        d_desc.upload(sb104.desc);
        d_off.upload(sb104.offsets);
        d_lc.upload(sb104.lcs);
        d_ev.upload(sb104.events);
        d_evl.upload(sb104.ev_lens);

        V72ModelWorkspace ws_leg, ws_new;
        ws_leg.allocate(leg_qcfg, B, sb104.TC, true);
        ws_new.allocate(new_qcfg, B, sb104.TC, true);

        V72ForwardInput fin{};
        fin.batch = B;
        fin.total_cands = sb104.TC;
        fin.desc_i8 = d_desc.get();
        fin.offsets = d_off.get();
        fin.legal_count = d_lc.get();
        fin.events_u32 = d_ev.get();
        fin.event_lens = d_evl.get();
        fin.event_seq_len = sb104.T_ev;
        fin.event_stride = sb104.T_ev;

        V72ForwardOutput out_leg{}, out_z{}, out_p{};
        fin.tokens_bf16 = d_t104.get();
        v72_model_forward(q_leg, ws_leg, fin, out_leg, false, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> leg_rk(static_cast<Sz>(B) * 16U);
        ASSERT_EQ(
            cudaMemcpy(
                leg_rk.data(),
                out_leg.rank4_logits,
                leg_rk.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );

        fin.tokens_bf16 = d_t144_z.get();
        v72_model_forward(q_new, ws_new, fin, out_z, false, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> z_rk(static_cast<Sz>(B) * 16U);
        ASSERT_EQ(
            cudaMemcpy(z_rk.data(), out_z.rank4_logits, z_rk.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );

        fin.tokens_bf16 = d_t144_p.get();
        v72_model_forward(q_new, ws_new, fin, out_p, false, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> p_rk(static_cast<Sz>(B) * 16U);
        ASSERT_EQ(
            cudaMemcpy(p_rk.data(), out_p.rank4_logits, p_rk.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );

        float max_pert_rk = 0.0F;
        float max_leg_rk = 0.0F;
        for (Sz i = 0U; i < z_rk.size(); ++i) {
            max_pert_rk = std::max(max_pert_rk, std::fabs(z_rk[i] - p_rk[i]));
            max_leg_rk = std::max(max_leg_rk, std::fabs(leg_rk[i] - p_rk[i]));
        }
        EXPECT_FLOAT_EQ(max_pert_rk, 0.0F);
        EXPECT_FLOAT_EQ(max_leg_rk, 0.0F);
        std::filesystem::remove(leg_qpath);
    }
}

TEST(V72Model, LegacyWire112And128ZeroInitBackwardCompatBitExact) {
    constexpr int B = 4;

    // 1. Legacy v5 [W, 112] Public Actor -> v6 [W, 128] Public Actor zero-init compatibility.
    {
        V72ModelConfig leg_cfg = v72_actor_14m_config();
        leg_cfg.wire_width = 112;
        V72ModelConfig new_cfg = v72_actor_14m_config();
        ASSERT_EQ(new_cfg.wire_width, 128);

        V72ModelParams m_leg, m_new;
        m_leg.allocate_and_init(leg_cfg, 73101ULL, true);
        m_new.allocate_and_init(new_cfg, 93101ULL, true);

        const std::string leg_path =
            hydra3::v72::test_util::tmp_path("test_v72_legacy_actor_w112.safetensors");
        m_leg.save_safetensors(leg_path, false);
        ASSERT_NO_THROW(m_new.load_safetensors(leg_path, false));

        const int W = new_cfg.width;
        std::vector<float> h_leg_stem(static_cast<Sz>(W) * 112U);
        std::vector<float> h_new_stem(static_cast<Sz>(W) * 128U);
        ASSERT_EQ(
            cudaMemcpy(
                h_leg_stem.data(),
                m_leg.f32.w_stem,
                h_leg_stem.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                h_new_stem.data(),
                m_new.f32.w_stem,
                h_new_stem.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        for (int r = 0; r < W; ++r) {
            for (int c = 0; c < 112; ++c) {
                EXPECT_FLOAT_EQ(
                    h_new_stem[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)],
                    h_leg_stem[static_cast<Sz>(r) * 112U + static_cast<Sz>(c)]
                );
            }
            for (int c = 112; c < 128; ++c) {
                EXPECT_FLOAT_EQ(h_new_stem[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)], 0.0F);
            }
        }

        const auto sb112 = SyntheticBatch::make(B, 112, 73102U);
        std::vector<Bf16> tok128_zero(static_cast<Sz>(B) * 39U * 128U, __float2bfloat16(0.0F));
        std::vector<Bf16> tok128_pert(static_cast<Sz>(B) * 39U * 128U, __float2bfloat16(0.0F));
        for (int r = 0; r < B * 39; ++r) {
            for (int c = 0; c < 112; ++c) {
                const Bf16 v = sb112.tokens[static_cast<Sz>(r) * 112U + static_cast<Sz>(c)];
                tok128_zero[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)] = v;
                tok128_pert[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)] = v;
            }
            for (int c = 112; c < 128; ++c) {
                tok128_pert[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)] =
                    __float2bfloat16(((r + c) & 1) ? 4.5F : -3.25F);
            }
        }

        DevArr<Bf16> d_t112(sb112.tokens.size()), d_t128_z(tok128_zero.size()),
            d_t128_p(tok128_pert.size());
        DevArr<std::int8_t> d_desc(sb112.desc.size());
        DevArr<std::uint32_t> d_off(sb112.offsets.size()), d_ev(sb112.events.size());
        DevArr<std::uint8_t> d_lc(sb112.lcs.size());
        DevArr<std::int32_t> d_evl(sb112.ev_lens.size());
        d_t112.upload(sb112.tokens);
        d_t128_z.upload(tok128_zero);
        d_t128_p.upload(tok128_pert);
        d_desc.upload(sb112.desc);
        d_off.upload(sb112.offsets);
        d_lc.upload(sb112.lcs);
        d_ev.upload(sb112.events);
        d_evl.upload(sb112.ev_lens);

        V72ModelWorkspace ws_leg, ws_new;
        ws_leg.allocate(leg_cfg, B, sb112.TC, true);
        ws_new.allocate(new_cfg, B, sb112.TC, true);

        V72ForwardInput fin{};
        fin.batch = B;
        fin.total_cands = sb112.TC;
        fin.desc_i8 = d_desc.get();
        fin.offsets = d_off.get();
        fin.legal_count = d_lc.get();
        fin.events_u32 = d_ev.get();
        fin.event_lens = d_evl.get();
        fin.event_seq_len = sb112.T_ev;
        fin.event_stride = sb112.T_ev;

        V72ForwardOutput out_leg{}, out_z{}, out_p{};
        fin.tokens_bf16 = d_t112.get();
        v72_model_forward(m_leg, ws_leg, fin, out_leg, false, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> leg_lg(static_cast<Sz>(sb112.TC)), leg_rk(static_cast<Sz>(B) * 16U);
        ASSERT_EQ(
            cudaMemcpy(
                leg_lg.data(),
                out_leg.action_logits,
                leg_lg.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                leg_rk.data(),
                out_leg.rank4_logits,
                leg_rk.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );

        fin.tokens_bf16 = d_t128_z.get();
        v72_model_forward(m_new, ws_new, fin, out_z, false, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> z_lg(static_cast<Sz>(sb112.TC)), z_rk(static_cast<Sz>(B) * 16U);
        ASSERT_EQ(
            cudaMemcpy(z_lg.data(), out_z.action_logits, z_lg.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(z_rk.data(), out_z.rank4_logits, z_rk.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );

        fin.tokens_bf16 = d_t128_p.get();
        v72_model_forward(m_new, ws_new, fin, out_p, false, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> p_lg(static_cast<Sz>(sb112.TC)), p_rk(static_cast<Sz>(B) * 16U);
        ASSERT_EQ(
            cudaMemcpy(p_lg.data(), out_p.action_logits, p_lg.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(p_rk.data(), out_p.rank4_logits, p_rk.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );

        float max_pert_lg = 0.0F;
        float max_pert_rk = 0.0F;
        float max_leg_lg = 0.0F;
        float max_leg_rk = 0.0F;
        for (Sz i = 0U; i < z_lg.size(); ++i) {
            max_pert_lg = std::max(max_pert_lg, std::fabs(z_lg[i] - p_lg[i]));
            max_leg_lg = std::max(max_leg_lg, std::fabs(leg_lg[i] - p_lg[i]));
        }
        for (Sz i = 0U; i < z_rk.size(); ++i) {
            max_pert_rk = std::max(max_pert_rk, std::fabs(z_rk[i] - p_rk[i]));
            max_leg_rk = std::max(max_leg_rk, std::fabs(leg_rk[i] - p_rk[i]));
        }
        EXPECT_FLOAT_EQ(max_pert_lg, 0.0F);
        EXPECT_FLOAT_EQ(max_pert_rk, 0.0F);
        EXPECT_FLOAT_EQ(max_leg_lg, 0.0F);
        EXPECT_FLOAT_EQ(max_leg_rk, 0.0F);
        std::filesystem::remove(leg_path);
    }

    // 2. Legacy v5 [W, 128] PrivQCritic -> v6 [W, 144] PrivQCritic zero-init compatibility
    //    (shifts old priv cols 112..127 -> 128..143 while new public cols 112..127 stay 0.0F).
    {
        V72ModelConfig leg_qcfg = v72_priv_qcritic_14m_config();
        leg_qcfg.wire_width = 128;
        leg_qcfg.enable_dist_q_rank4 = true;
        V72ModelConfig new_qcfg = v72_priv_qcritic_14m_config();
        new_qcfg.enable_dist_q_rank4 = true;
        ASSERT_EQ(new_qcfg.wire_width, 144);

        V72ModelParams q_leg, q_new;
        q_leg.allocate_and_init(leg_qcfg, 73105ULL, true);
        q_new.allocate_and_init(new_qcfg, 93105ULL, true);

        const std::string leg_qpath =
            hydra3::v72::test_util::tmp_path("test_v72_legacy_privq_w128.safetensors");
        q_leg.save_safetensors(leg_qpath, false);
        ASSERT_NO_THROW(q_new.load_safetensors(leg_qpath, false));

        const int W = new_qcfg.width;
        std::vector<float> h_leg_stem(static_cast<Sz>(W) * 128U);
        std::vector<float> h_new_stem(static_cast<Sz>(W) * 144U);
        ASSERT_EQ(
            cudaMemcpy(
                h_leg_stem.data(),
                q_leg.f32.w_stem,
                h_leg_stem.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                h_new_stem.data(),
                q_new.f32.w_stem,
                h_new_stem.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        for (int r = 0; r < W; ++r) {
            for (int c = 0; c < 112; ++c) {
                EXPECT_FLOAT_EQ(
                    h_new_stem[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)],
                    h_leg_stem[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)]
                );
            }
            for (int c = 112; c < 128; ++c) {
                EXPECT_FLOAT_EQ(h_new_stem[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)], 0.0F);
            }
            for (int c = 0; c < 16; ++c) {
                EXPECT_FLOAT_EQ(
                    h_new_stem[static_cast<Sz>(r) * 144U + static_cast<Sz>(128 + c)],
                    h_leg_stem[static_cast<Sz>(r) * 128U + static_cast<Sz>(112 + c)]
                );
            }
        }

        const auto sb128 = SyntheticBatch::make(B, 128, 73106U);
        std::vector<Bf16> tok144_zero(static_cast<Sz>(B) * 39U * 144U, __float2bfloat16(0.0F));
        std::vector<Bf16> tok144_pert(static_cast<Sz>(B) * 39U * 144U, __float2bfloat16(0.0F));
        for (int r = 0; r < B * 39; ++r) {
            for (int c = 0; c < 112; ++c) {
                const Bf16 v = sb128.tokens[static_cast<Sz>(r) * 128U + static_cast<Sz>(c)];
                tok144_zero[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)] = v;
                tok144_pert[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)] = v;
            }
            for (int c = 0; c < 16; ++c) {
                const Bf16 v = sb128.tokens[static_cast<Sz>(r) * 128U + static_cast<Sz>(112 + c)];
                tok144_zero[static_cast<Sz>(r) * 144U + static_cast<Sz>(128 + c)] = v;
                tok144_pert[static_cast<Sz>(r) * 144U + static_cast<Sz>(128 + c)] = v;
            }
            for (int c = 112; c < 128; ++c) {
                tok144_pert[static_cast<Sz>(r) * 144U + static_cast<Sz>(c)] =
                    __float2bfloat16(((r + c) & 1) ? 4.25F : -3.75F);
            }
        }

        DevArr<Bf16> d_t128(sb128.tokens.size()), d_t144_z(tok144_zero.size()),
            d_t144_p(tok144_pert.size());
        DevArr<std::int8_t> d_desc(sb128.desc.size());
        DevArr<std::uint32_t> d_off(sb128.offsets.size()), d_ev(sb128.events.size());
        DevArr<std::uint8_t> d_lc(sb128.lcs.size());
        DevArr<std::int32_t> d_evl(sb128.ev_lens.size());
        d_t128.upload(sb128.tokens);
        d_t144_z.upload(tok144_zero);
        d_t144_p.upload(tok144_pert);
        d_desc.upload(sb128.desc);
        d_off.upload(sb128.offsets);
        d_lc.upload(sb128.lcs);
        d_ev.upload(sb128.events);
        d_evl.upload(sb128.ev_lens);

        V72ModelWorkspace ws_leg, ws_new;
        ws_leg.allocate(leg_qcfg, B, sb128.TC, true);
        ws_new.allocate(new_qcfg, B, sb128.TC, true);

        V72ForwardInput fin{};
        fin.batch = B;
        fin.total_cands = sb128.TC;
        fin.desc_i8 = d_desc.get();
        fin.offsets = d_off.get();
        fin.legal_count = d_lc.get();
        fin.events_u32 = d_ev.get();
        fin.event_lens = d_evl.get();
        fin.event_seq_len = sb128.T_ev;
        fin.event_stride = sb128.T_ev;

        V72ForwardOutput out_leg{}, out_z{}, out_p{};
        fin.tokens_bf16 = d_t128.get();
        v72_model_forward(q_leg, ws_leg, fin, out_leg, false, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> leg_rk(static_cast<Sz>(B) * 16U);
        ASSERT_EQ(
            cudaMemcpy(
                leg_rk.data(),
                out_leg.rank4_logits,
                leg_rk.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );

        fin.tokens_bf16 = d_t144_z.get();
        v72_model_forward(q_new, ws_new, fin, out_z, false, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> z_rk(static_cast<Sz>(B) * 16U);
        ASSERT_EQ(
            cudaMemcpy(z_rk.data(), out_z.rank4_logits, z_rk.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );

        fin.tokens_bf16 = d_t144_p.get();
        v72_model_forward(q_new, ws_new, fin, out_p, false, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> p_rk(static_cast<Sz>(B) * 16U);
        ASSERT_EQ(
            cudaMemcpy(p_rk.data(), out_p.rank4_logits, p_rk.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );

        float max_pert_rk = 0.0F;
        float max_leg_rk = 0.0F;
        for (Sz i = 0U; i < z_rk.size(); ++i) {
            max_pert_rk = std::max(max_pert_rk, std::fabs(z_rk[i] - p_rk[i]));
            max_leg_rk = std::max(max_leg_rk, std::fabs(leg_rk[i] - p_rk[i]));
        }
        EXPECT_FLOAT_EQ(max_pert_rk, 0.0F);
        EXPECT_FLOAT_EQ(max_leg_rk, 0.0F);

        // Safety check: a v6 [W, 128] Actor checkpoint must NOT silently load as v5 [W, 128] PrivQ!
        V72ModelParams act_v6;
        act_v6.allocate_and_init(v72_actor_14m_config(), 73109ULL, false);
        const std::string act_v6_path =
            hydra3::v72::test_util::tmp_path("test_v72_actor_v6_reject_privq.safetensors");
        act_v6.save_safetensors(act_v6_path, false);
        V72ModelParams q_plain;
        q_plain.allocate_and_init(v72_priv_qcritic_14m_config(), 73110ULL, false);
        EXPECT_THROW(q_plain.load_safetensors(act_v6_path, false), std::runtime_error);
        std::filesystem::remove(act_v6_path);
        std::filesystem::remove(leg_qpath);
    }
}

TEST(V72Model, Gh200BlockAttnResRmsNormBwdParity) {
    // Direct parity coverage for fused zero-ar_out BlockAttnRes + RMSNorm backward across
    // ns=1..4 with and without loop_emb / last_skip_src_opt.
    constexpr int kR = 4 * 39;
    constexpr int kW = 384;
    constexpr float kEps = 1.0e-5F;
    std::mt19937 rng(72993U);
    std::normal_distribution<float> nd(0.0F, 0.5F);
    auto mk_bf16 = [&](Sz n) {
        std::vector<Bf16> v(n);
        for (auto& x : v) {
            x = __float2bfloat16(nd(rng));
        }
        return v;
    };
    auto max_abs_f32 = [](const std::vector<float>& a, const std::vector<float>& b) {
        float mx = 0.0F;
        for (Sz i = 0U; i < a.size(); ++i) {
            mx = std::max(mx, std::fabs(a[i] - b[i]));
        }
        return mx;
    };
    auto max_abs_bf16 = [](const std::vector<Bf16>& a, const std::vector<Bf16>& b) {
        float mx = 0.0F;
        for (Sz i = 0U; i < a.size(); ++i) {
            mx = std::max(mx, std::fabs(__bfloat162float(a[i]) - __bfloat162float(b[i])));
        }
        return mx;
    };

    for (int ns = 1; ns <= 4; ++ns) {
        std::array<std::unique_ptr<DevArr<Bf16>>, 4> d_src;
        std::array<std::unique_ptr<DevArr<Bf16>>, 4> ref_ds;
        std::array<std::unique_ptr<DevArr<Bf16>>, 4> gh_ds;
        for (int s = 0; s < ns; ++s) {
            d_src[static_cast<Sz>(s)] = std::make_unique<DevArr<Bf16>>(static_cast<Sz>(kR * kW));
            d_src[static_cast<Sz>(s)]->upload(mk_bf16(static_cast<Sz>(kR * kW)));
            ref_ds[static_cast<Sz>(s)] = std::make_unique<DevArr<Bf16>>(static_cast<Sz>(kR * kW));
            gh_ds[static_cast<Sz>(s)] = std::make_unique<DevArr<Bf16>>(static_cast<Sz>(kR * kW));
        }
        DevArr<Bf16> d_q(kW), d_g(kW), d_dy(kR * kW), d_skip(kR * kW);
        d_q.upload(mk_bf16(kW));
        d_g.upload(mk_bf16(kW));
        d_dy.upload(mk_bf16(kR * kW));
        d_skip.upload(mk_bf16(kR * kW));

        DevArr<Bf16> ref_ar(kR * kW), ref_ln(kR * kW), ref_dx(kR * kW);
        DevArr<float> ref_a(static_cast<Sz>(kR * ns)), ref_r(static_cast<Sz>(kR * ns));
        DevArr<float> ref_lr(kR), ref_dg(kW), ref_dq(kW);
        DevArr<float> gh_dg(kW), gh_dq(kW);

        BlockAttnResV72FwdViews rfv{};
        for (int s = 0; s < ns; ++s) {
            rfv.sources_bf16[s] = d_src[static_cast<Sz>(s)]->get();
        }
        rfv.query_bf16 = d_q.get();
        rfv.out_bf16 = ref_ar.get();
        rfv.alpha_out = ref_a.get();
        rfv.rstd_out = ref_r.get();
        launch_v72_block_attnres_fwd({kR, kW, ns, kEps}, rfv, nullptr);
        launch_v72_rmsnorm_fwd(
            {kR, kW, kEps},
            {ref_ar.get(), d_g.get(), ref_ln.get(), ref_lr.get()},
            nullptr
        );

        // Seed last source's reference grad with d_skip so reference matches last_skip_src_opt.
        const auto h_skip = d_skip.download();
        ref_ds[static_cast<Sz>(ns - 1)]->upload(h_skip);
        launch_v72_rmsnorm_bwd(
            {kR, kW, kEps},
            {d_dy.get(), ref_ar.get(), d_g.get(), ref_lr.get(), ref_dx.get(), ref_dg.get()},
            nullptr
        );
        BlockAttnResV72BwdBf16Views rbv{};
        for (int s = 0; s < ns; ++s) {
            rbv.sources_bf16[s] = d_src[static_cast<Sz>(s)]->get();
            rbv.d_sources_bf16_io[s] = ref_ds[static_cast<Sz>(s)]->get();
        }
        rbv.query_bf16 = d_q.get();
        rbv.d_out_bf16 = ref_dx.get();
        rbv.alpha = ref_a.get();
        rbv.rstd = ref_r.get();
        rbv.d_query_f32_io = ref_dq.get();
        launch_v72_block_attnres_bwd_bf16({kR, kW, ns, kEps}, rbv, nullptr);

        gh200::BlockAttnResRmsNormBwdGh200Views gbv{};
        for (int s = 0; s < ns; ++s) {
            gbv.sources_bf16[s] = d_src[static_cast<Sz>(s)]->get();
            gbv.d_sources_bf16_io[s] = gh_ds[static_cast<Sz>(s)]->get();
        }
        gbv.query_bf16 = d_q.get();
        gbv.rms_gamma_bf16 = d_g.get();
        gbv.d_ln_out_bf16 = d_dy.get();
        gbv.alpha = ref_a.get();
        gbv.rstd_src = ref_r.get();
        gbv.ln_rstd = ref_lr.get();
        gbv.d_query_f32_io = gh_dq.get();
        gbv.d_rms_gamma_f32_io = gh_dg.get();
        ASSERT_TRUE(
            gh200::try_launch_v72_block_attnres_rmsnorm_bwd_gh200(
                {kR, kW, ns, kEps},
                gbv,
                {d_skip.get(), false},
                nullptr
            )
        );
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        for (int s = 0; s < ns; ++s) {
            EXPECT_LT(
                max_abs_bf16(
                    ref_ds[static_cast<Sz>(s)]->download(),
                    gh_ds[static_cast<Sz>(s)]->download()
                ),
                8.0e-2F
            ) << "ns="
              << ns << " src=" << s;
        }
        EXPECT_LT(max_abs_f32(ref_dg.download(), gh_dg.download()), 8.0e-2F) << "ns=" << ns;
        if (ns > 1) {
            EXPECT_LT(max_abs_f32(ref_dq.download(), gh_dq.download()), 8.0e-2F) << "ns=" << ns;
        }
    }
}

TEST(V72Model, Mini5mWireV7Directed24EdgeAndS3C) {
    // 1. Verify all 7.3-Mini presets match exact v72_estimate_param_count() across slices.
    for (const char* preset : {"4m", "5m", "5m_clean", "6m"}) {
        V72ModelConfig c = v72_actor_config_from_name(preset);
        c.directed_graph_bias = true;
        c.enable_s3_equiv = true;
        c.enable_cand_direct = true;
        c.enable_cand_target = true;
        c.enable_reading_heads = true;
        V72ModelParams m;
        m.allocate_and_init(c, 73501ULL, true);
        Sz sum_numel = 0U;
        for (const auto& sl : m.slices) {
            sum_numel += sl.numel;
        }
        EXPECT_EQ(sum_numel, v72_estimate_param_count(c)) << "preset=" << preset;
        EXPECT_EQ(c.width, 256);
        EXPECT_EQ(c.wire_version, 7);
        EXPECT_EQ(c.effective_max_events(), kV73MaxEvents);
        EXPECT_EQ(c.graph_edge_types(), kV73GraphEdgeTypesDirected);
    }

    // 2. Full 5m Actor with wire v7, 96-event GRU, 24-edge directed b_graph, S3-C, M4b, M4c, Reading.
    V72ModelConfig cfg = v72_actor_config_from_name("5m");
    cfg.directed_graph_bias = true;
    cfg.enable_s3_equiv = true;
    cfg.enable_cand_direct = true;
    cfg.enable_cand_target = true;
    cfg.enable_reading_heads = true;

    V72ModelParams model;
    model.allocate_and_init(cfg, 73502ULL, true);

    auto find_slice = [&](const std::string& name) -> const V72TensorSlice* {
        for (const auto& sl : model.slices) {
            if (sl.name == name) {
                return &sl;
            }
        }
        return nullptr;
    };
    auto slice_l2 = [&](const std::string& name, const float* base) -> double {
        const auto* sl = find_slice(name);
        if (sl == nullptr) {
            ADD_FAILURE() << "missing slice " << name;
            return -1.0;
        }
        std::vector<float> h(sl->numel);
        EXPECT_EQ(
            cudaMemcpy(
                h.data(),
                base + sl->offset,
                sl->numel * sizeof(float),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        double ss = 0.0;
        for (float v : h) {
            EXPECT_TRUE(std::isfinite(v)) << name;
            ss += static_cast<double>(v) * static_cast<double>(v);
        }
        return std::sqrt(ss);
    };

    // Exact TPU safetensors key names & shapes + zero-init invariant on all new v7.3/7.4 keys.
    ASSERT_NE(find_slice("scorer.w_hero_seat"), nullptr);
    EXPECT_EQ(find_slice("scorer.w_hero_seat")->shape, (std::vector<Sz>{256U, 256U}));
    ASSERT_NE(find_slice("stem.w_ext"), nullptr);
    EXPECT_EQ(find_slice("stem.w_ext")->shape, (std::vector<Sz>{256U, 16U}));
    ASSERT_NE(find_slice("layers.0.b_graph"), nullptr);
    EXPECT_EQ(find_slice("layers.0.b_graph")->shape, (std::vector<Sz>{4U, 24U}));
    ASSERT_NE(find_slice("scorer.chi_geom_emb"), nullptr);
    EXPECT_EQ(find_slice("scorer.chi_geom_emb")->shape, (std::vector<Sz>{3U, 256U}));
    ASSERT_NE(find_slice("scorer.w_cand_feat"), nullptr);
    EXPECT_EQ(find_slice("scorer.w_cand_feat")->shape, (std::vector<Sz>{256U, 16U}));
    ASSERT_NE(find_slice("scorer.w_cand_direct"), nullptr);
    EXPECT_EQ(find_slice("scorer.w_cand_direct")->shape, (std::vector<Sz>{13U, 16U}));
    ASSERT_NE(find_slice("cand_target.w"), nullptr);
    EXPECT_EQ(find_slice("cand_target.w")->shape, (std::vector<Sz>{4U, 256U}));
    ASSERT_NE(find_slice("cand_target.b"), nullptr);
    EXPECT_EQ(find_slice("cand_target.b")->shape, (std::vector<Sz>{4U}));
    ASSERT_NE(find_slice("reading.w_opp_seat"), nullptr);
    EXPECT_EQ(find_slice("reading.w_opp_seat")->shape, (std::vector<Sz>{8U, 256U}));
    ASSERT_NE(find_slice("reading.b_opp_seat"), nullptr);
    EXPECT_EQ(find_slice("reading.b_opp_seat")->shape, (std::vector<Sz>{8U}));
    ASSERT_NE(find_slice("reading.w_tile_dpts"), nullptr);
    EXPECT_EQ(find_slice("reading.w_tile_dpts")->shape, (std::vector<Sz>{3U, 256U}));
    ASSERT_NE(find_slice("reading.b_tile_dpts"), nullptr);
    EXPECT_EQ(find_slice("reading.b_tile_dpts")->shape, (std::vector<Sz>{3U}));

    for (const char* zkey :
         {"scorer.w_hero_seat",
          "stem.w_ext",
          "scorer.chi_geom_emb",
          "scorer.w_cand_feat",
          "scorer.w_cand_direct",
          "cand_target.w",
          "cand_target.b",
          "reading.w_opp_seat",
          "reading.b_opp_seat",
          "reading.w_tile_dpts",
          "reading.b_tile_dpts"}) {
        EXPECT_EQ(slice_l2(zkey, model.master_f32), 0.0) << zkey;
    }

    // Build wire v7 synthetic batch with 96 events, tok_ext, cand_feat, and Chi-L/M/R descriptors.
    auto sb = SyntheticBatch::make(4, cfg.wire_width, 73503U);
    for (int c = 0; c < sb.TC; ++c) {
        if ((c % 3) == 0) {
            auto* row = &sb.desc[static_cast<Sz>(c) * 16U];
            row[1] = 4;  // Chi
            const int mode = (c / 3) % 3;
            const int pri = 4;  // 5m
            row[3] = static_cast<std::int8_t>(pri);
            if (mode == 0) {
                row[7] = static_cast<std::int8_t>(pri + 1);
                row[8] = static_cast<std::int8_t>(pri + 2);
            } else if (mode == 1) {
                row[7] = static_cast<std::int8_t>(pri - 1);
                row[8] = static_cast<std::int8_t>(pri + 1);
            } else {
                row[7] = static_cast<std::int8_t>(pri - 2);
                row[8] = static_cast<std::int8_t>(pri - 1);
            }
            row[9] = -1;
            row[10] = -1;
        }
    }
    std::mt19937 rng(73504U);
    std::normal_distribution<float> nd(0.0F, 0.4F);
    std::vector<Bf16> h_tok_ext(static_cast<Sz>(sb.B) * 39U * 16U);
    for (auto& x : h_tok_ext) {
        x = __float2bfloat16(nd(rng));
    }
    std::vector<Bf16> h_cand_feat(static_cast<Sz>(sb.TC) * 16U);
    for (auto& x : h_cand_feat) {
        x = __float2bfloat16(nd(rng));
    }
    std::vector<std::uint32_t> h_ev96(static_cast<Sz>(sb.B) * 96U, 0U);
    std::vector<std::int32_t> h_evl96(static_cast<Sz>(sb.B), 84);
    for (int b = 0; b < sb.B; ++b) {
        for (int t = 0; t < 84; ++t) {
            const std::uint32_t seat = static_cast<std::uint32_t>((b + t) & 3);
            const std::uint32_t kind = static_cast<std::uint32_t>(1 + (t % 8));
            const std::uint32_t tile = static_cast<std::uint32_t>((b * 5 + t * 3) % 37);
            h_ev96[static_cast<Sz>(b) * 96U + static_cast<Sz>(t)] =
                seat | (kind << 2U) | (tile << 6U);
        }
    }
    std::vector<float> h_ct_tgt(static_cast<Sz>(sb.TC) * 4U, 0.0F);
    std::vector<float> h_ct_mask(static_cast<Sz>(sb.TC), 1.0F);
    for (int c = 0; c < sb.TC; ++c) {
        h_ct_tgt[static_cast<Sz>(c) * 4U + 0U] = (c & 1) ? 1.0F : 0.0F;
        h_ct_tgt[static_cast<Sz>(c) * 4U + 1U] = ((c % 3) == 0) ? 1.0F : 0.0F;
        h_ct_tgt[static_cast<Sz>(c) * 4U + 2U] = ((c % 4) == 0) ? 1.0F : 0.0F;
        h_ct_tgt[static_cast<Sz>(c) * 4U + 3U] = static_cast<float>((c % 5) - 2) * 0.7F;
    }
    std::vector<float> h_rd_opp(static_cast<Sz>(sb.B) * 3U * 8U, 0.0F);
    for (int r = 0; r < sb.B * 3; ++r) {
        auto* row = &h_rd_opp[static_cast<Sz>(r) * 8U];
        row[0] = (r & 1) ? 1.0F : 0.0F;
        row[1 + (r % 4)] = 1.0F;
        row[5] = ((r % 3) == 0) ? 1.0F : 0.0F;
        row[6] = 0.35F;
        row[7] = 0.20F;
    }
    std::vector<float> h_rd_tile(static_cast<Sz>(sb.B) * 34U * 3U, 0.0F);
    for (int r = 0; r < sb.B * 34; ++r) {
        auto* row = &h_rd_tile[static_cast<Sz>(r) * 3U];
        row[0] = ((r % 5) == 0) ? 0.6F : 0.05F;
        row[1] = ((r % 7) == 0) ? 1.0F : 0.0F;
        row[2] = ((r % 11) == 0) ? 1.0F : 0.0F;
    }

    V72ModelWorkspace ws;
    ws.allocate(cfg, sb.B, sb.TC);
    V72OptState opt;
    opt.allocate(model);

    DevArr<Bf16> d_tok(sb.tokens.size()), d_ext(h_tok_ext.size()), d_cf(h_cand_feat.size());
    DevArr<std::int8_t> d_desc(sb.desc.size());
    DevArr<std::uint32_t> d_off(sb.offsets.size()), d_ev(h_ev96.size());
    DevArr<std::uint8_t> d_lc(sb.lcs.size()), d_rk(sb.rank4.size());
    DevArr<std::int32_t> d_evl(h_evl96.size());
    DevArr<float> d_tlog(sb.teacher_logits.size()), d_hlg(sb.hlgauss.size());
    DevArr<float> d_rs(sb.row_sums.size()), d_cs(sb.col_sums.size()), d_b1(sb.b1_counts.size());
    DevArr<float> d_b2w(sb.b2_wait.size()), d_b2d(sb.b2_danger.size());
    DevArr<float> d_ct(h_ct_tgt.size()), d_ctm(h_ct_mask.size());
    DevArr<float> d_ropp(h_rd_opp.size()), d_rtile(h_rd_tile.size()), d_loss(7U);

    d_tok.upload(sb.tokens);
    d_ext.upload(h_tok_ext);
    d_cf.upload(h_cand_feat);
    d_desc.upload(sb.desc);
    d_off.upload(sb.offsets);
    d_lc.upload(sb.lcs);
    d_ev.upload(h_ev96);
    d_evl.upload(h_evl96);
    d_tlog.upload(sb.teacher_logits);
    d_rk.upload(sb.rank4);
    d_hlg.upload(sb.hlgauss);
    d_rs.upload(sb.row_sums);
    d_cs.upload(sb.col_sums);
    d_b1.upload(sb.b1_counts);
    d_b2w.upload(sb.b2_wait);
    d_b2d.upload(sb.b2_danger);
    d_ct.upload(h_ct_tgt);
    d_ctm.upload(h_ct_mask);
    d_ropp.upload(h_rd_opp);
    d_rtile.upload(h_rd_tile);

    V72ForwardInput fin{};
    fin.batch = sb.B;
    fin.total_cands = sb.TC;
    fin.tokens_bf16 = d_tok.get();
    fin.tok_ext_bf16 = d_ext.get();
    fin.cand_feat_bf16 = d_cf.get();
    fin.desc_i8 = d_desc.get();
    fin.offsets = d_off.get();
    fin.legal_count = d_lc.get();
    fin.events_u32 = d_ev.get();
    fin.event_lens = d_evl.get();
    fin.event_seq_len = 96;
    fin.event_stride = 96;
    fin.cd1_row_sums_4 = d_rs.get();
    fin.cd1_col_sums_37 = d_cs.get();

    V72LossTargets tgt{};
    tgt.teacher_logits = d_tlog.get();
    tgt.distill_temp = 1.5F;
    tgt.distill_weight = 1.0F;
    tgt.rank4_targets = d_rk.get();
    tgt.rank4_weight = 0.5F;
    tgt.hlgauss_targets = d_hlg.get();
    tgt.hlgauss_weight = 0.25F;
    tgt.b1_target_counts = d_b1.get();
    tgt.b1_weight = 0.2F;
    tgt.b2_wait_targets = d_b2w.get();
    tgt.b2_wait_weight = 0.1F;
    tgt.b2_danger_targets = d_b2d.get();
    tgt.b2_danger_weight = 0.1F;
    tgt.b2_pos_weight = 4.0F;
    tgt.cand_target_targets = d_ct.get();
    tgt.cand_target_mask = d_ctm.get();
    tgt.cand_target_weight = 0.25F;
    tgt.read_opp_targets = d_ropp.get();
    tgt.read_tile_targets = d_rtile.get();
    tgt.read_target_weight = 0.25F;

    for (int step = 1; step <= 3; ++step) {
        model.zero_grad(nullptr);
        ASSERT_EQ(cudaMemset(d_loss.get(), 0, 7U * sizeof(float)), cudaSuccess);
        V72ForwardOutput fout{};
        v72_model_forward(model, ws, fin, fout, true, nullptr);
        ASSERT_NE(fout.cand_target_logits, nullptr);
        ASSERT_NE(fout.read_opp_logits, nullptr);
        ASSERT_NE(fout.read_tile_logits, nullptr);
        v72_model_backward_and_loss(model, ws, fin, tgt, d_loss.get(), nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        if (step == 1) {
            for (const char* gkey :
                 {"stem.w_ext",
                  "layers.0.b_graph",
                  "scorer.w_hero_seat",
                  "scorer.chi_geom_emb",
                  "scorer.w_cand_feat",
                  "scorer.w_cand_direct",
                  "cand_target.w",
                  "cand_target.b",
                  "reading.w_opp_seat",
                  "reading.b_opp_seat",
                  "reading.w_tile_dpts",
                  "reading.b_tile_dpts"}) {
                EXPECT_GT(slice_l2(gkey, model.grad_f32), 1.0e-6) << gkey;
            }
            // Verify directed 24-edge upper edges (16..23) receive non-zero gradients!
            const auto* bg_sl = find_slice("layers.0.b_graph");
            ASSERT_NE(bg_sl, nullptr);
            std::vector<float> h_dbg(bg_sl->numel);
            ASSERT_EQ(
                cudaMemcpy(
                    h_dbg.data(),
                    model.grad_f32 + bg_sl->offset,
                    bg_sl->numel * 4U,
                    cudaMemcpyDeviceToHost
                ),
                cudaSuccess
            );
            double upper_ss = 0.0;
            for (int h = 0; h < cfg.heads; ++h) {
                for (int e = 16; e < 24; ++e) {
                    const double v = static_cast<double>(h_dbg[static_cast<Sz>(h * 24 + e)]);
                    upper_ss += v * v;
                }
            }
            EXPECT_GT(std::sqrt(upper_ss), 1.0e-6);
        }

        V72OptConfig oc{};
        oc.lr_muon = 1.0e-3F;
        oc.lr_adamw = 1.0e-3F;
        oc.v73_new_layer_lr_mult = 4.5F;
        oc.step_idx = step;
        v72_model_optimizer_step(model, opt, ws, oc, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto ls = d_loss.download();
        for (int i = 0; i < 7; ++i) {
            ASSERT_TRUE(std::isfinite(ls[static_cast<Sz>(i)]));
        }
    }

    // 3. Verify S3-C exact 3-suit symmetry on master_f32 AND weight_bf16 after optimizer updates!
    auto check_s3_tied = [&]() {
        const auto check_rows3xN = [&](const std::string& name, int row_off, int br, int cols) {
            const auto* sl = find_slice(name);
            ASSERT_NE(sl, nullptr);
            std::vector<float> hf(sl->numel);
            std::vector<Bf16> hb(sl->numel);
            ASSERT_EQ(
                cudaMemcpy(
                    hf.data(),
                    model.master_f32 + sl->offset,
                    sl->numel * 4U,
                    cudaMemcpyDeviceToHost
                ),
                cudaSuccess
            );
            ASSERT_EQ(
                cudaMemcpy(
                    hb.data(),
                    model.weight_bf16 + sl->offset,
                    sl->numel * 2U,
                    cudaMemcpyDeviceToHost
                ),
                cudaSuccess
            );
            for (int r = 0; r < br; ++r) {
                for (int c = 0; c < cols; ++c) {
                    const Sz i0 = static_cast<Sz>((row_off + r) * cols + c);
                    const Sz i1 = static_cast<Sz>((row_off + br + r) * cols + c);
                    const Sz i2 = static_cast<Sz>((row_off + 2 * br + r) * cols + c);
                    EXPECT_FLOAT_EQ(hf[i0], hf[i1]) << name;
                    EXPECT_FLOAT_EQ(hf[i0], hf[i2]) << name;
                    EXPECT_FLOAT_EQ(__bfloat162float(hb[i0]), __bfloat162float(hb[i1])) << name;
                    EXPECT_FLOAT_EQ(__bfloat162float(hb[i0]), __bfloat162float(hb[i2])) << name;
                }
            }
        };
        check_rows3xN("stem.pos_emb", 0, 9, cfg.width);
        check_rows3xN("event_gru.emb_table", 14, 9, cfg.event_dim);
        check_rows3xN("event_gru.emb_table", 48, 1, cfg.event_dim);
        check_rows3xN("belief.w_b1_red5", 0, kV72BeliefRank, cfg.width);
        const auto* b1b = find_slice("belief.b1_bias");
        ASSERT_NE(b1b, nullptr);
        std::vector<float> hf(b1b->numel);
        ASSERT_EQ(
            cudaMemcpy(
                hf.data(),
                model.master_f32 + b1b->offset,
                b1b->numel * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        for (int z = 0; z < 4; ++z) {
            for (int r = 0; r < 9; ++r) {
                EXPECT_FLOAT_EQ(
                    hf[static_cast<Sz>(z * 37 + r)],
                    hf[static_cast<Sz>(z * 37 + 9 + r)]
                );
                EXPECT_FLOAT_EQ(
                    hf[static_cast<Sz>(z * 37 + r)],
                    hf[static_cast<Sz>(z * 37 + 18 + r)]
                );
            }
            EXPECT_FLOAT_EQ(hf[static_cast<Sz>(z * 37 + 34)], hf[static_cast<Sz>(z * 37 + 35)]);
            EXPECT_FLOAT_EQ(hf[static_cast<Sz>(z * 37 + 34)], hf[static_cast<Sz>(z * 37 + 36)]);
        }
    };
    check_s3_tied();

    // Perturb suit 0 of stem.pos_emb & re-project explicitly via v72_project_s3_equiv().
    const float pert = 1.25F;
    ASSERT_EQ(
        cudaMemcpy(model.f32.pos_emb, &pert, sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    v72_project_s3_equiv(model, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    check_s3_tied();

    // 4. Safetensors v7 roundtrip (verifies wire_version="7" and bit-exact logits).
    const std::string ckpt = hydra3::v72::test_util::tmp_path("test_v72_5m_v7.safetensors");
    model.save_safetensors(ckpt, false);
    model.sync_bf16_from_f32(nullptr);
    V72ModelParams re;
    re.allocate_and_init(cfg, 99123ULL, false);
    ASSERT_NO_THROW(re.load_safetensors(ckpt, false));
    V72ForwardOutput oa{}, ob{};
    v72_model_forward(model, ws, fin, oa, false, nullptr);
    std::vector<float> la(static_cast<Sz>(sb.TC)), lb(static_cast<Sz>(sb.TC));
    ASSERT_EQ(
        cudaMemcpy(la.data(), oa.action_logits, la.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    v72_model_forward(re, ws, fin, ob, false, nullptr);
    ASSERT_EQ(
        cudaMemcpy(lb.data(), ob.action_logits, lb.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    for (Sz i = 0U; i < la.size(); ++i) {
        EXPECT_FLOAT_EQ(la[i], lb[i]);
    }
    std::filesystem::remove(ckpt);
}

TEST(V72Model, CandDirectCandTargetReadingTargetAndB2PosWeightFdGradcheck) {
    V72ModelConfig cfg = v72_actor_config_from_name("4m");
    cfg.enable_cand_direct = true;
    cfg.enable_cand_target = true;
    cfg.enable_reading_heads = true;
    V72ModelParams m;
    m.allocate_and_init(cfg, 73601ULL, false);

    // Seed non-zero weights on w_cand_direct, cand_target.w/b, reading.* for non-degenerate FD.
    std::mt19937 rng(73602U);
    std::normal_distribution<float> nd(0.0F, 0.25F);
    auto seed_buf = [&](float* dev_ptr, Sz n) {
        std::vector<float> h(n);
        for (auto& x : h) {
            x = nd(rng);
        }
        ASSERT_EQ(cudaMemcpy(dev_ptr, h.data(), n * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    };
    seed_buf(m.f32.w_cand_direct, 13U * 16U);
    seed_buf(m.f32.w_cand_target, 4U * static_cast<Sz>(cfg.width));
    seed_buf(m.f32.b_cand_target, 4U);
    seed_buf(m.f32.w_read_opp, 8U * static_cast<Sz>(cfg.width));
    seed_buf(m.f32.b_read_opp, 8U);
    seed_buf(m.f32.w_read_tile, 3U * static_cast<Sz>(cfg.width));
    seed_buf(m.f32.b_read_tile, 3U);
    m.sync_bf16_from_f32(nullptr);

    const auto sb = SyntheticBatch::make(3, cfg.wire_width, 73603U);
    std::vector<Bf16> h_cf(static_cast<Sz>(sb.TC) * 16U);
    for (auto& x : h_cf) {
        x = __float2bfloat16(nd(rng));
    }
    V72ModelWorkspace ws;
    ws.allocate(cfg, sb.B, sb.TC);

    DevArr<Bf16> d_tok(sb.tokens.size()), d_cf(h_cf.size());
    DevArr<std::int8_t> d_desc(sb.desc.size());
    DevArr<std::uint32_t> d_off(sb.offsets.size());
    DevArr<std::uint8_t> d_lc(sb.lcs.size());
    DevArr<float> d_tlog(sb.teacher_logits.size()), d_b2w(sb.b2_wait.size()), d_loss(7U);
    d_tok.upload(sb.tokens);
    d_cf.upload(h_cf);
    d_desc.upload(sb.desc);
    d_off.upload(sb.offsets);
    d_lc.upload(sb.lcs);
    d_tlog.upload(sb.teacher_logits);
    d_b2w.upload(sb.b2_wait);

    V72ForwardInput fin{};
    fin.batch = sb.B;
    fin.total_cands = sb.TC;
    fin.tokens_bf16 = d_tok.get();
    fin.cand_feat_bf16 = d_cf.get();
    fin.desc_i8 = d_desc.get();
    fin.offsets = d_off.get();
    fin.legal_count = d_lc.get();

    // 1. CandDirect exact FP32 FD gradcheck via distill KL loss (slot 0).
    {
        V72LossTargets tgt{};
        tgt.teacher_logits = d_tlog.get();
        tgt.distill_temp = 1.5F;
        tgt.distill_weight = 1.0F;
        tgt.rank4_weight = 0.0F;
        tgt.hlgauss_weight = 0.0F;
        tgt.b1_weight = 0.0F;
        tgt.b2_wait_weight = 0.0F;
        tgt.b2_danger_weight = 0.0F;

        m.zero_grad(nullptr);
        ASSERT_EQ(cudaMemset(d_loss.get(), 0, 7U * 4U), cudaSuccess);
        V72ForwardOutput fo{};
        v72_model_forward(m, ws, fin, fo, true, nullptr);
        v72_model_backward_and_loss(m, ws, fin, tgt, d_loss.get(), nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<float> g_cd(13U * 16U);
        ASSERT_EQ(
            cudaMemcpy(g_cd.data(), m.grad.w_cand_direct, g_cd.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        const int kind0 = static_cast<int>(sb.desc[1]);
        const Sz idx = static_cast<Sz>(kind0 * 16 + 3);
        float orig = 0.0F;
        ASSERT_EQ(
            cudaMemcpy(&orig, m.f32.w_cand_direct + idx, 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        const float eps = 1.0e-2F;
        auto eval_kl = [&](float val) -> double {
            EXPECT_EQ(
                cudaMemcpy(m.f32.w_cand_direct + idx, &val, 4U, cudaMemcpyHostToDevice),
                cudaSuccess
            );
            EXPECT_EQ(cudaMemset(d_loss.get(), 0, 7U * 4U), cudaSuccess);
            V72ForwardOutput f_tmp{};
            v72_model_forward(m, ws, fin, f_tmp, true, nullptr);
            v72_model_backward_and_loss(m, ws, fin, tgt, d_loss.get(), nullptr);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return static_cast<double>(d_loss.download()[0]);
        };
        const double fd = (eval_kl(orig + eps) - eval_kl(orig - eps)) / (2.0 * eps);
        ASSERT_EQ(
            cudaMemcpy(m.f32.w_cand_direct + idx, &orig, 4U, cudaMemcpyHostToDevice),
            cudaSuccess
        );
        const double an = static_cast<double>(g_cd[idx]);
        EXPECT_NEAR(an, fd, std::max(1.0e-3, 1.0e-2 * std::fabs(fd)));
    }

    // 2. B2 pos_weight=4.0 exact FD gradcheck on belief.b_b2_wait.
    {
        V72LossTargets tgt{};
        tgt.distill_weight = 0.0F;
        tgt.rank4_weight = 0.0F;
        tgt.hlgauss_weight = 0.0F;
        tgt.b1_weight = 0.0F;
        tgt.b2_wait_targets = d_b2w.get();
        tgt.b2_wait_weight = 1.0F;
        tgt.b2_danger_weight = 0.0F;
        tgt.b2_pos_weight = 4.0F;

        m.zero_grad(nullptr);
        ASSERT_EQ(cudaMemset(d_loss.get(), 0, 7U * 4U), cudaSuccess);
        V72ForwardOutput fo{};
        v72_model_forward(m, ws, fin, fo, true, nullptr);
        v72_model_backward_and_loss(m, ws, fin, tgt, d_loss.get(), nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        float g_b0 = 0.0F;
        ASSERT_EQ(cudaMemcpy(&g_b0, m.grad.b_b2_wait, 4U, cudaMemcpyDeviceToHost), cudaSuccess);
        float orig = 0.0F;
        ASSERT_EQ(cudaMemcpy(&orig, m.f32.b_b2_wait, 4U, cudaMemcpyDeviceToHost), cudaSuccess);
        const float eps = 1.0e-2F;
        auto eval_b2 = [&](float val) -> double {
            EXPECT_EQ(cudaMemcpy(m.f32.b_b2_wait, &val, 4U, cudaMemcpyHostToDevice), cudaSuccess);
            EXPECT_EQ(cudaMemset(d_loss.get(), 0, 7U * 4U), cudaSuccess);
            V72ForwardOutput f_tmp{};
            v72_model_forward(m, ws, fin, f_tmp, true, nullptr);
            v72_model_backward_and_loss(m, ws, fin, tgt, d_loss.get(), nullptr);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return static_cast<double>(d_loss.download()[5]);
        };
        const double fd = (eval_b2(orig + eps) - eval_b2(orig - eps)) / (2.0 * eps);
        ASSERT_EQ(cudaMemcpy(m.f32.b_b2_wait, &orig, 4U, cudaMemcpyHostToDevice), cudaSuccess);
        EXPECT_NEAR(static_cast<double>(g_b0), fd, std::max(1.0e-4, 5.0e-3 * std::fabs(fd)));
    }

    // 3. CandTarget & ReadingTarget exact analytical vs CPU-reference loss FD check.
    {
        std::vector<float> h_ct(static_cast<Sz>(sb.TC) * 4U, 0.0F);
        for (int c = 0; c < sb.TC; ++c) {
            h_ct[static_cast<Sz>(c) * 4U + 0U] = (c & 1) ? 1.0F : 0.0F;
            h_ct[static_cast<Sz>(c) * 4U + 1U] = ((c % 3) == 0) ? 1.0F : 0.0F;
            h_ct[static_cast<Sz>(c) * 4U + 2U] = ((c % 4) == 0) ? 1.0F : 0.0F;
            h_ct[static_cast<Sz>(c) * 4U + 3U] = (c & 1) ? 2.2F : -0.3F;  // tests >1 & <1 Huber!
        }
        std::vector<float> h_ropp(static_cast<Sz>(sb.B) * 3U * 8U, 0.0F);
        for (int r = 0; r < sb.B * 3; ++r) {
            auto* row = &h_ropp[static_cast<Sz>(r) * 8U];
            row[0] = (r & 1) ? 1.0F : 0.0F;
            row[1 + (r % 4)] = 1.0F;
            row[5] = ((r % 2) == 0) ? 1.0F : 0.0F;
            row[6] = 0.8F;
            row[7] = 0.05F;
        }
        std::vector<float> h_rtile(static_cast<Sz>(sb.B) * 34U * 3U, 0.0F);
        for (int r = 0; r < sb.B * 34; ++r) {
            auto* row = &h_rtile[static_cast<Sz>(r) * 3U];
            row[0] = ((r % 4) == 0) ? 0.9F : 0.1F;
            row[1] = ((r % 5) == 0) ? 1.0F : 0.0F;
            row[2] = ((r % 7) == 0) ? 1.0F : 0.0F;
        }
        DevArr<float> d_ct(h_ct.size()), d_ropp(h_ropp.size()), d_rtile(h_rtile.size());
        d_ct.upload(h_ct);
        d_ropp.upload(h_ropp);
        d_rtile.upload(h_rtile);

        V72LossTargets tgt{};
        tgt.distill_weight = 0.0F;
        tgt.rank4_weight = 0.0F;
        tgt.hlgauss_weight = 0.0F;
        tgt.b1_weight = 0.0F;
        tgt.b2_wait_weight = 0.0F;
        tgt.b2_danger_weight = 0.0F;
        tgt.cand_target_targets = d_ct.get();
        tgt.cand_target_weight = 1.0F;
        tgt.read_opp_targets = d_ropp.get();
        tgt.read_tile_targets = d_rtile.get();
        tgt.read_target_weight = 1.0F;

        m.zero_grad(nullptr);
        V72ForwardOutput fo{};
        v72_model_forward(m, ws, fin, fo, true, nullptr);
        v72_model_backward_and_loss(m, ws, fin, tgt, nullptr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<float> ct_out(h_ct.size()), ro_out(h_ropp.size()), rt_out(h_rtile.size());
        ASSERT_EQ(
            cudaMemcpy(
                ct_out.data(),
                fo.cand_target_logits,
                ct_out.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                ro_out.data(),
                fo.read_opp_logits,
                ro_out.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                rt_out.data(),
                fo.read_tile_logits,
                rt_out.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );

        std::vector<float> g_ctb(4U), g_rob(8U), g_rtb(3U);
        ASSERT_EQ(
            cudaMemcpy(g_ctb.data(), m.grad.b_cand_target, 16U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(g_rob.data(), m.grad.b_read_opp, 32U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(g_rtb.data(), m.grad.b_read_tile, 12U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );

        // Exact analytical CPU verification for cand_target.b[0..3]
        double ref_ctb[4] = {};
        for (int c = 0; c < sb.TC; ++c) {
            const double sc = 0.25 / static_cast<double>(sb.TC);
            for (int k = 0; k < 3; ++k) {
                const double x = ct_out[static_cast<Sz>(c * 4 + k)];
                const double y = h_ct[static_cast<Sz>(c * 4 + k)];
                ref_ctb[k] += sc * ((1.0 / (1.0 + std::exp(-x))) - y);
            }
            const double d3 = ct_out[static_cast<Sz>(c * 4 + 3)] - h_ct[static_cast<Sz>(c * 4 + 3)];
            ref_ctb[3] += sc * (std::fabs(d3) > 1.0 ? std::copysign(1.0, d3) : d3);
        }
        for (int k = 0; k < 4; ++k) {
            EXPECT_NEAR(g_ctb[static_cast<Sz>(k)], ref_ctb[k], 1.0e-5)
                << "cand_target.b[" << k << "]";
        }

        // Exact analytical CPU verification for reading.b_opp_seat[0..7] & b_tile_dpts[0..2]
        double ref_rob[8] = {};
        const double sc_o = 1.0 / (8.0 * static_cast<double>(sb.B * 3));
        for (int r = 0; r < sb.B * 3; ++r) {
            const float* x = ro_out.data() + static_cast<Sz>(r * 8);
            const float* y = h_ropp.data() + static_cast<Sz>(r * 8);
            ref_rob[0] += sc_o * ((1.0 / (1.0 + std::exp(-x[0]))) - y[0]);
            const double mx = std::max({x[1], x[2], x[3], x[4]});
            double es[4];
            double esum = 0.0;
            for (int k = 0; k < 4; ++k) {
                es[k] = std::exp(x[1 + k] - mx);
                esum += es[k];
            }
            for (int k = 0; k < 4; ++k) {
                ref_rob[1 + k] += 0.25 * sc_o * (es[k] / esum - y[1 + k]);
            }
            ref_rob[5] += sc_o * ((1.0 / (1.0 + std::exp(-x[5]))) - y[5]);
            const double d6 = x[6] - y[6];
            const double d7 = x[7] - y[7];
            ref_rob[6] += 2.0 * sc_o * (std::fabs(d6) > 0.25 ? std::copysign(0.25, d6) : d6);
            ref_rob[7] += 2.0 * sc_o * (std::fabs(d7) > 0.25 ? std::copysign(0.25, d7) : d7);
        }
        for (int k = 0; k < 8; ++k) {
            EXPECT_NEAR(g_rob[static_cast<Sz>(k)], ref_rob[k], 1.0e-5) << "read_opp.b[" << k << "]";
        }

        double ref_rtb[3] = {};
        const double sc_t = 1.0 / (8.0 * static_cast<double>(sb.B * 34));
        for (int r = 0; r < sb.B * 34; ++r) {
            const float* x = rt_out.data() + static_cast<Sz>(r * 3);
            const float* y = h_rtile.data() + static_cast<Sz>(r * 3);
            const double wd = (y[1] > 0.5F || y[2] > 0.5F) ? 4.0 : 1.0;
            const double d0 = x[0] - y[0];
            ref_rtb[0] += 4.0 * wd * sc_t * (std::fabs(d0) > 0.25 ? std::copysign(0.25, d0) : d0);
            const double p1 = 1.0 / (1.0 + std::exp(-x[1]));
            const double p2 = 1.0 / (1.0 + std::exp(-x[2]));
            ref_rtb[1] += 0.5 * sc_t * (p1 * (1.0 + 3.0 * y[1]) - 4.0 * y[1]);
            ref_rtb[2] += 0.5 * sc_t * (p2 * (1.0 + 3.0 * y[2]) - 4.0 * y[2]);
        }
        for (int k = 0; k < 3; ++k) {
            EXPECT_NEAR(g_rtb[static_cast<Sz>(k)], ref_rtb[k], 1.0e-5)
                << "read_tile.b[" << k << "]";
        }
    }
}

TEST(V72Model, L2InitV73LrMultAndHuberQMse) {
    // 1. L2-Init snapshot/save/load + exact decay on Muon (non-sphere) & Region-B (WD lanes only)
    {
        const V72ModelConfig cfg = v72_actor_config_from_name("5m");
        V72ModelParams m;
        m.allocate_and_init(cfg, 73701ULL, false);
        m.snapshot_init_f32(nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_NE(m.init_f32, nullptr);

        const std::string init_path = hydra3::v72::test_util::tmp_path("test_v72_init.safetensors");
        m.save_init_safetensors(init_path);

        V72ModelParams m2;
        m2.allocate_and_init(cfg, 73702ULL, false);
        m2.load_init_safetensors(init_path);
        std::vector<float> hi1(m.total_numel), hi2(m2.total_numel);
        ASSERT_EQ(
            cudaMemcpy(hi1.data(), m.init_f32, m.total_numel * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(hi2.data(), m2.init_f32, m2.total_numel * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        EXPECT_EQ(hi1, hi2);
        std::filesystem::remove(init_path);

        // Set master = init + 1.0 on specific elements, grad = 0, run step with l2_init_wd=0.2, wd=0.
        V72ModelWorkspace ws;
        ws.allocate(cfg, 2, 16, true);
        V72OptState opt;
        opt.allocate(m);
        m.zero_grad(nullptr);

        auto read_f = [&](const float* p) -> float {
            float v = 0.0F;
            EXPECT_EQ(cudaMemcpy(&v, p, 4U, cudaMemcpyDeviceToHost), cudaSuccess);
            return v;
        };
        auto write_f = [&](float* p, float v) {
            EXPECT_EQ(cudaMemcpy(p, &v, 4U, cudaMemcpyHostToDevice), cudaSuccess);
        };

        const float w_wo_init = read_f(m.init_f32 + (m.f32.layers[0].w_o - m.master_f32));
        const float w_stem_init = read_f(m.init_f32 + (m.f32.w_stem - m.master_f32));
        const float w_gam_init = read_f(m.init_f32 + (m.f32.gamma_stem - m.master_f32));
        const float w_sb1_row0 = read_f(m.f32.w_sb1);

        write_f(m.f32.layers[0].w_o, w_wo_init + 1.0F);
        write_f(m.f32.w_stem, w_stem_init + 1.0F);
        write_f(m.f32.gamma_stem, w_gam_init + 1.0F);

        V72OptConfig oc{};
        oc.lr_muon = 0.05F;
        oc.lr_adamw = 0.05F;
        oc.muon_wd = 0.0F;
        oc.adam_wd = 0.0F;
        oc.l2_init_wd = 0.2F;
        oc.max_grad_norm = 0.0F;
        oc.step_idx = 1;
        v72_model_optimizer_step(m, opt, ws, oc, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        // Muon non-sphere (w_o): w_init + 1.0 - 0.05 * 0.2 * 1.0 = w_init + 0.99.
        EXPECT_NEAR(read_f(m.f32.layers[0].w_o), w_wo_init + 0.99F, 1.0e-5F);
        // Region-B WD lane (stem.w): w_init + 1.0 - 0.05 * 0.2 * 1.0 = w_init + 0.99.
        EXPECT_NEAR(read_f(m.f32.w_stem), w_stem_init + 0.99F, 1.0e-5F);
        // Region-B no-WD lane (stem.gamma): strictly exempt -> stays w_init + 1.0!
        EXPECT_FLOAT_EQ(read_f(m.f32.gamma_stem), w_gam_init + 1.0F);
        // SimBaV2 unit-sphere row (w_sb1): strictly exempt!
        EXPECT_NEAR(read_f(m.f32.w_sb1), w_sb1_row0, 1.0e-5F);
    }

    // 2. v73_new_layer_lr_mult (Region A + Region B) & event_gru_dw_lr_mult (non-hardcoded!).
    {
        const V72ModelConfig cfg = v72_actor_config_from_name("5m");
        V72ModelParams m;
        m.allocate_and_init(cfg, 73710ULL, false);
        V72ModelWorkspace ws;
        ws.allocate(cfg, 2, 16, true);
        V72OptState opt;
        opt.allocate(m);

        ASSERT_EQ(cudaMemset(m.master_f32, 0, m.total_numel * 4U), cudaSuccess);
        ASSERT_EQ(cudaMemset(m.grad_f32, 0, m.total_numel * 4U), cudaSuccess);
        const float one = 1.0F;
        for (float* gp :
             {m.grad.w_glob,
              m.grad.w_hero_seat,
              m.grad.w_stem,
              m.grad.w_stem_ext,
              m.grad.chi_geom_emb,
              m.grad.w_cand_feat,
              m.grad.eg_dw1_w,
              m.grad.eg_gru_wx}) {
            ASSERT_EQ(cudaMemcpy(gp, &one, 4U, cudaMemcpyHostToDevice), cudaSuccess);
        }

        V72OptConfig oc{};
        oc.lr_muon = 1.0e-3F;
        oc.lr_adamw = 1.0e-3F;
        oc.muon_wd = 0.0F;
        oc.adam_wd = 0.0F;
        oc.max_grad_norm = 0.0F;
        oc.event_gru_dw_lr_mult = 3.0F;
        oc.v73_new_layer_lr_mult = 4.5F;
        oc.step_idx = 1;
        v72_model_optimizer_step(m, opt, ws, oc, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        auto read_f = [&](const float* p) -> float {
            float v = 0.0F;
            EXPECT_EQ(cudaMemcpy(&v, p, 4U, cudaMemcpyDeviceToHost), cudaSuccess);
            return v;
        };
        const float dw_glob = std::fabs(read_f(m.f32.w_glob));
        const float dw_hero = std::fabs(read_f(m.f32.w_hero_seat));
        ASSERT_GT(dw_glob, 1.0e-5F);
        EXPECT_NEAR(dw_hero / dw_glob, 4.5F, 1.0e-3F);

        EXPECT_NEAR(read_f(m.f32.w_stem), -1.0e-3F, 1.0e-6F);
        EXPECT_NEAR(read_f(m.f32.w_stem_ext), -4.5e-3F, 1.0e-6F);
        EXPECT_NEAR(read_f(m.f32.chi_geom_emb), -4.5e-3F, 1.0e-6F);
        EXPECT_NEAR(read_f(m.f32.w_cand_feat), -4.5e-3F, 1.0e-6F);
        EXPECT_NEAR(read_f(m.f32.eg_dw1_w), -3.0e-3F, 1.0e-6F);
        EXPECT_NEAR(read_f(m.f32.eg_gru_wx), -1.0e-3F, 1.0e-6F);
    }

    // 3. Tier-A Huber q_huber_delta on BOTH scalar launch_v72_cand_mse_loss_bwd & DistQRank4 PrivQ.
    {
        // 3a. Scalar launch_v72_cand_mse_loss_bwd
        const std::vector<float> h_pred = {1.5F, -0.2F, -2.0F, 0.3F};
        const std::vector<float> h_tgt = {0.0F, 0.0F, 0.0F, 0.0F};
        DevArr<float> d_p(4U), d_t(4U), d_g(4U), d_l(1U);
        d_p.upload(h_pred);
        d_t.upload(h_tgt);
        launch_v72_cand_mse_loss_bwd(
            {4, 1.0F, 0.5F},
            d_p.get(),
            d_t.get(),
            nullptr,
            d_g.get(),
            d_l.get(),
            nullptr
        );
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto g = d_g.download();
        const auto l = d_l.download();
        EXPECT_NEAR(g[0], 0.5F / 4.0F, 1.0e-6F);  // |1.5| > 0.5 -> +0.5/4
        EXPECT_NEAR(g[1], -0.2F / 4.0F, 1.0e-6F);  // |-0.2| <= 0.5 -> -0.2/4
        EXPECT_NEAR(g[2], -0.5F / 4.0F, 1.0e-6F);  // |-2.0| > 0.5 -> -0.5/4
        EXPECT_NEAR(g[3], 0.3F / 4.0F, 1.0e-6F);  // |0.3| <= 0.5 -> +0.3/4
        const float exp_l =
            (0.5F * (1.5F - 0.25F) + 0.5F * 0.04F + 0.5F * (2.0F - 0.25F) + 0.5F * 0.09F) / 4.0F;
        EXPECT_NEAR(l[0], exp_l, 1.0e-6F);

        // 3b. Distributional PrivQ DistQRank4 q_mse Huber(delta = 0.5)
        V72ModelConfig qcfg = v72_privq_config_from_names("5m", "5m");
        qcfg.enable_dist_q_rank4 = true;
        V72ModelParams qm;
        qm.allocate_and_init(qcfg, 73720ULL, false);
        const auto sb = SyntheticBatch::make(2, qcfg.wire_width, 73721U);
        V72ModelWorkspace wsq;
        wsq.allocate(qcfg, sb.B, sb.TC);

        DevArr<Bf16> d_tok(sb.tokens.size());
        DevArr<std::int8_t> d_desc(sb.desc.size());
        DevArr<std::uint32_t> d_off(sb.offsets.size());
        DevArr<std::uint8_t> d_lc(sb.lcs.size());
        d_tok.upload(sb.tokens);
        d_desc.upload(sb.desc);
        d_off.upload(sb.offsets);
        d_lc.upload(sb.lcs);

        V72ForwardInput fin{};
        fin.batch = sb.B;
        fin.total_cands = sb.TC;
        fin.tokens_bf16 = d_tok.get();
        fin.desc_i8 = d_desc.get();
        fin.offsets = d_off.get();
        fin.legal_count = d_lc.get();
        fin.q_payoff = v72_payoff_vec(V72UtilityMode::ArenaPlackettLuce);

        V72ForwardOutput fo{};
        v72_model_forward(qm, wsq, fin, fo, true, nullptr);
        // Zero q_rank4_logits => uniform p = [0.25]*4 => q_u = 0.25*(1+0.6+0-1.2) = +0.1.
        // Target = -1.2 => diff = +1.3 > delta=0.5 => clamped grad dq_u = +0.5 * scale!
        std::vector<float> h_qt(static_cast<Sz>(sb.TC), -1.2F);
        std::vector<float> h_qmask(static_cast<Sz>(sb.TC), 0.0F);
        h_qmask[0] = 1.0F;
        DevArr<float> d_qt(h_qt.size()), d_qm(h_qmask.size()), d_qloss(7U);
        d_qt.upload(h_qt);
        d_qm.upload(h_qmask);

        V72LossTargets lt{};
        lt.q_targets = d_qt.get();
        lt.q_mask = d_qm.get();
        lt.q_weight = 1.0F;
        lt.q_huber_delta = 0.5F;
        lt.rank4_weight = 0.0F;
        lt.hlgauss_weight = 0.0F;
        qm.zero_grad(nullptr);
        v72_model_backward_and_loss(qm, wsq, fin, lt, d_qloss.get(), nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto ls = d_qloss.download();
        // diff = 0.1 - (-1.2) = 1.3; Huber(1.3, 0.5) = 0.5 * (1.3 - 0.25) = 0.525.
        EXPECT_NEAR(ls[5], 0.525F, 1.0e-5F);
        std::vector<float> dq(4U);
        ASSERT_EQ(
            cudaMemcpy(dq.data(), wsq.d_q_rank4_f32, 16U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        // Exact softmax Jacobian at uniform p=0.25 with dq_u = +0.5: 0.5 * 0.25 * (u_r - 0.1).
        const auto pv = fin.q_payoff;
        for (int r = 0; r < 4; ++r) {
            EXPECT_NEAR(dq[static_cast<Sz>(r)], 0.5F * 0.25F * (pv.u[r] - 0.1F), 1.0e-5F);
        }
    }
}

TEST(V72Model, OptionalTpuParityHook) {
    const char* bin_path = std::getenv("HYDRA3_TPU_PARITY_BIN");
    if (bin_path == nullptr || bin_path[0] == '\0') {
        GTEST_SKIP() << "Set HYDRA3_TPU_PARITY_BIN=<path> to run TPU-vs-CUDA 1-step parity check";
    }
    std::ifstream in(bin_path, std::ios::binary);
    ASSERT_TRUE(in.good()) << "cannot open " << bin_path;
    char magic[8] = {};
    in.read(magic, 8);
    ASSERT_EQ(std::memcmp(magic, "H3TPUP1\0", 8), 0);
    std::uint32_t ckpt_len = 0U;
    std::uint32_t b_u = 0U;
    std::uint32_t tc_u = 0U;
    std::uint32_t directed_u = 0U;
    std::uint32_t cand_direct_u = 0U;
    in.read(reinterpret_cast<char*>(&ckpt_len), 4);
    in.read(reinterpret_cast<char*>(&b_u), 4);
    in.read(reinterpret_cast<char*>(&tc_u), 4);
    in.read(reinterpret_cast<char*>(&directed_u), 4);
    in.read(reinterpret_cast<char*>(&cand_direct_u), 4);
    std::string ckpt_path(ckpt_len, '\0');
    in.read(ckpt_path.data(), static_cast<std::streamsize>(ckpt_len));

    V72ModelConfig cfg = v72_actor_config_from_name("5m");
    cfg.directed_graph_bias = (directed_u != 0U);
    cfg.enable_cand_direct = (cand_direct_u != 0U);
    V72ModelParams m;
    m.allocate_and_init(cfg, 42ULL, false);
    m.load_safetensors(ckpt_path, false);

    const int B = static_cast<int>(b_u);
    const int TC = static_cast<int>(tc_u);
    std::vector<Bf16> h_tok(static_cast<Sz>(B) * 39U * static_cast<Sz>(cfg.wire_width));
    std::vector<Bf16> h_ext(static_cast<Sz>(B) * 39U * 16U);
    std::vector<Bf16> h_cf(static_cast<Sz>(TC) * 16U);
    std::vector<std::int8_t> h_desc(static_cast<Sz>(TC) * 16U);
    std::vector<std::uint32_t> h_off(static_cast<Sz>(B));
    std::vector<std::uint8_t> h_lc(static_cast<Sz>(B));
    std::vector<float> h_ref(static_cast<Sz>(TC));
    in.read(reinterpret_cast<char*>(h_tok.data()), static_cast<std::streamsize>(h_tok.size() * 2U));
    in.read(reinterpret_cast<char*>(h_ext.data()), static_cast<std::streamsize>(h_ext.size() * 2U));
    in.read(reinterpret_cast<char*>(h_cf.data()), static_cast<std::streamsize>(h_cf.size() * 2U));
    in.read(reinterpret_cast<char*>(h_desc.data()), static_cast<std::streamsize>(h_desc.size()));
    in.read(reinterpret_cast<char*>(h_off.data()), static_cast<std::streamsize>(h_off.size() * 4U));
    in.read(reinterpret_cast<char*>(h_lc.data()), static_cast<std::streamsize>(h_lc.size()));
    in.read(reinterpret_cast<char*>(h_ref.data()), static_cast<std::streamsize>(h_ref.size() * 4U));
    ASSERT_TRUE(in.good());

    DevArr<Bf16> d_tok(h_tok.size()), d_ext(h_ext.size()), d_cf(h_cf.size());
    DevArr<std::int8_t> d_desc(h_desc.size());
    DevArr<std::uint32_t> d_off(h_off.size());
    DevArr<std::uint8_t> d_lc(h_lc.size());
    d_tok.upload(h_tok);
    d_ext.upload(h_ext);
    d_cf.upload(h_cf);
    d_desc.upload(h_desc);
    d_off.upload(h_off);
    d_lc.upload(h_lc);

    V72ModelWorkspace ws;
    ws.allocate(cfg, B, TC, true);
    V72ForwardInput fin{};
    fin.batch = B;
    fin.total_cands = TC;
    fin.tokens_bf16 = d_tok.get();
    fin.tok_ext_bf16 = d_ext.get();
    fin.cand_feat_bf16 = d_cf.get();
    fin.desc_i8 = d_desc.get();
    fin.offsets = d_off.get();
    fin.legal_count = d_lc.get();
    V72ForwardOutput fo{};
    v72_model_forward(m, ws, fin, fo, false, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> h_got(static_cast<Sz>(TC));
    ASSERT_EQ(
        cudaMemcpy(h_got.data(), fo.action_logits, h_got.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    float max_diff = 0.0F;
    for (Sz i = 0U; i < h_got.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(h_got[i] - h_ref[i]));
    }
    EXPECT_LT(max_diff, 2.5e-2F);
}

TEST(V72Model, Wave4bAbc1bQPubRank4FwdBwdAndWroteDScMid) {
    V72ModelConfig cfg = v72_actor_config_from_name("5m_clean");
    cfg.enable_cand_target = true;
    cfg.enable_actor_q_pub_rank4 = true;

    V72ModelParams m;
    m.allocate_and_init(cfg, 74101ULL, false);
    ASSERT_NE(m.f32.w_q_pub_rank4, nullptr);
    ASSERT_NE(m.f32.b_q_pub_rank4, nullptr);
    ASSERT_NE(m.bf16.w_q_pub_rank4, nullptr);
    ASSERT_NE(m.grad.w_q_pub_rank4, nullptr);
    ASSERT_NE(m.grad.b_q_pub_rank4, nullptr);

    // 1. Exact TPU parameter key parity, Region-B placement, and zero-init verification.
    bool saw_w = false;
    bool saw_b = false;
    const Sz wu = static_cast<Sz>(cfg.width);
    for (const auto& sl : m.slices) {
        if (sl.name == "scorer.w_q_pub_rank4") {
            saw_w = true;
            EXPECT_GE(sl.offset, m.muon_numel);
            ASSERT_EQ(sl.shape.size(), 2U);
            EXPECT_EQ(sl.shape[0], 4U);
            EXPECT_EQ(sl.shape[1], wu);
            std::vector<float> hw(sl.numel, 1.0F);
            ASSERT_EQ(
                cudaMemcpy(hw.data(), m.f32.w_q_pub_rank4, sl.numel * 4U, cudaMemcpyDeviceToHost),
                cudaSuccess
            );
            for (float v : hw) {
                EXPECT_FLOAT_EQ(v, 0.0F);
            }
        } else if (sl.name == "scorer.b_q_pub_rank4") {
            saw_b = true;
            EXPECT_GE(sl.offset, m.muon_numel);
            ASSERT_EQ(sl.shape.size(), 1U);
            EXPECT_EQ(sl.shape[0], 4U);
            std::vector<float> hb(sl.numel, 1.0F);
            ASSERT_EQ(
                cudaMemcpy(hb.data(), m.f32.b_q_pub_rank4, sl.numel * 4U, cudaMemcpyDeviceToHost),
                cudaSuccess
            );
            for (float v : hb) {
                EXPECT_FLOAT_EQ(v, 0.0F);
            }
        }
    }
    EXPECT_TRUE(saw_w);
    EXPECT_TRUE(saw_b);

    // Populate non-zero deterministic weights for Q_pub_rank4 and CandTarget so backward
    // through both heads is non-trivial.
    std::vector<float> h_wq(4U * wu);
    std::vector<float> h_bq = {0.15F, -0.25F, 0.05F, 0.30F};
    std::vector<float> h_wct(4U * wu);
    for (Sz i = 0U; i < 4U * wu; ++i) {
        h_wq[i] = 0.08F * std::sin(static_cast<float>(i) * 0.13F + 0.5F);
        h_wct[i] = 0.07F * std::cos(static_cast<float>(i) * 0.17F - 0.3F);
    }
    ASSERT_EQ(
        cudaMemcpy(m.f32.w_q_pub_rank4, h_wq.data(), h_wq.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(m.f32.b_q_pub_rank4, h_bq.data(), h_bq.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(m.f32.w_cand_target, h_wct.data(), h_wct.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    m.sync_bf16_from_f32(nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto sb = SyntheticBatch::make(2, cfg.wire_width, 74102U);
    V72ModelWorkspace ws;
    ws.allocate(cfg, sb.B, sb.TC, false);

    DevArr<Bf16> d_tok(sb.tokens.size());
    DevArr<Bf16> d_ext(static_cast<Sz>(sb.B) * 39U * 16U);
    DevArr<Bf16> d_cf(static_cast<Sz>(sb.TC) * 16U);
    DevArr<std::int8_t> d_desc(sb.desc.size());
    DevArr<std::uint32_t> d_off(sb.offsets.size());
    DevArr<std::uint8_t> d_lc(sb.lcs.size());
    d_tok.upload(sb.tokens);
    d_desc.upload(sb.desc);
    d_off.upload(sb.offsets);
    d_lc.upload(sb.lcs);

    V72ForwardInput fin{};
    fin.batch = sb.B;
    fin.total_cands = sb.TC;
    fin.tokens_bf16 = d_tok.get();
    fin.tok_ext_bf16 = d_ext.get();
    fin.cand_feat_bf16 = d_cf.get();
    fin.desc_i8 = d_desc.get();
    fin.offsets = d_off.get();
    fin.legal_count = d_lc.get();

    // 2. Rollout/eval skip_q_pub_head == true => nullptr output (0.0 ms inference cost).
    fin.skip_q_pub_head = true;
    V72ForwardOutput fo_skip{};
    v72_model_forward(m, ws, fin, fo_skip, false, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(fo_skip.actor_q_pub_rank4_logits, nullptr);

    // 3. Forward with skip_q_pub_head == false matches manual sc_mid_act @ w_q_pub^T + b.
    fin.skip_q_pub_head = false;
    V72ForwardOutput fo{};
    v72_model_forward(m, ws, fin, fo, true, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_NE(fo.actor_q_pub_rank4_logits, nullptr);

    std::vector<Bf16> h_mid(static_cast<Sz>(sb.TC) * wu);
    std::vector<float> h_qpub(static_cast<Sz>(sb.TC) * 4U);
    ASSERT_EQ(
        cudaMemcpy(
            h_mid.data(),
            ws.sc_mid_act,
            h_mid.size() * sizeof(Bf16),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(
            h_qpub.data(),
            fo.actor_q_pub_rank4_logits,
            h_qpub.size() * 4U,
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    for (int c = 0; c < sb.TC; ++c) {
        for (int r = 0; r < 4; ++r) {
            double ref = static_cast<double>(h_bq[static_cast<Sz>(r)]);
            for (Sz j = 0U; j < wu; ++j) {
                const float x = __bfloat162float(h_mid[static_cast<Sz>(c) * wu + j]);
                const float w_q =
                    __bfloat162float(__float2bfloat16_rn(h_wq[static_cast<Sz>(r) * wu + j]));
                ref += static_cast<double>(x) * static_cast<double>(w_q);
            }
            EXPECT_NEAR(h_qpub[static_cast<Sz>(c) * 4U + static_cast<Sz>(r)], ref, 2.5e-2);
        }
    }

    // 4. Mandatory Wave-3 #1 P0 fix: wrote_d_sc_mid = true after has_cand_target!
    // Run aux-only backward (has_main_scalar == false) with CandTarget-only, Q_pub-only,
    // and BOTH simultaneously; verify grad(both) == grad(CandTarget) + grad(Q_pub) on w_scorer_mid!
    std::vector<float> h_ct_tgt(static_cast<Sz>(sb.TC) * 4U, 0.25F);
    std::vector<float> h_ct_mask(static_cast<Sz>(sb.TC), 1.0F);
    std::vector<float> h_dqpub(static_cast<Sz>(sb.TC) * 4U);
    for (Sz i = 0U; i < h_dqpub.size(); ++i) {
        h_dqpub[i] = 0.05F * std::sin(static_cast<float>(i) * 0.31F + 0.2F);
    }
    DevArr<float> d_ct_tgt(h_ct_tgt.size()), d_ct_mask(h_ct_mask.size()), d_dqpub(h_dqpub.size()),
        d_loss7(7U);
    d_ct_tgt.upload(h_ct_tgt);
    d_ct_mask.upload(h_ct_mask);
    d_dqpub.upload(h_dqpub);

    auto run_bwd_and_read_mid = [&](bool en_ct, bool en_qp) -> std::vector<float> {
        V72LossTargets lt{};
        lt.rank4_weight = 0.0F;
        lt.hlgauss_weight = 0.0F;
        lt.b1_weight = 0.0F;
        lt.b2_wait_weight = 0.0F;
        lt.b2_danger_weight = 0.0F;
        if (en_ct) {
            lt.cand_target_targets = d_ct_tgt.get();
            lt.cand_target_mask = d_ct_mask.get();
            lt.cand_target_weight = 1.0F;
        }
        if (en_qp) {
            lt.d_actor_q_pub_rank4_logits = d_dqpub.get();
        }
        m.zero_grad(nullptr);
        v72_model_backward_and_loss(m, ws, fin, lt, d_loss7.get(), nullptr);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> g_mid(wu * wu);
        EXPECT_EQ(
            cudaMemcpy(
                g_mid.data(),
                m.grad.w_scorer_mid,
                g_mid.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        return g_mid;
    };

    const auto g_ct = run_bwd_and_read_mid(true, false);
    const auto g_qp = run_bwd_and_read_mid(false, true);
    const auto g_both = run_bwd_and_read_mid(true, true);

    float max_ct_abs = 0.0F;
    float max_qp_abs = 0.0F;
    float max_add_err = 0.0F;
    for (Sz i = 0U; i < g_both.size(); ++i) {
        max_ct_abs = std::max(max_ct_abs, std::fabs(g_ct[i]));
        max_qp_abs = std::max(max_qp_abs, std::fabs(g_qp[i]));
        max_add_err = std::max(max_add_err, std::fabs(g_both[i] - (g_ct[i] + g_qp[i])));
    }
    EXPECT_GT(max_ct_abs, 1.0e-4F);
    EXPECT_GT(max_qp_abs, 1.0e-4F);
    EXPECT_LT(max_add_err, 2.0e-3F);

    // Verify exact Q_pub bias gradient sum_c d_actor_q_pub_rank4_logits[c, r].
    std::vector<float> h_gbq(4U, 0.0F);
    ASSERT_EQ(
        cudaMemcpy(h_gbq.data(), m.grad.b_q_pub_rank4, 4U * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    for (int r = 0; r < 4; ++r) {
        double ref_b = 0.0;
        for (int c = 0; c < sb.TC; ++c) {
            ref_b += static_cast<double>(h_dqpub[static_cast<Sz>(c) * 4U + static_cast<Sz>(r)]);
        }
        EXPECT_NEAR(h_gbq[static_cast<Sz>(r)], ref_b, 1.0e-4);
    }

    // 5. ABC-2 HL-Gauss soft blend preserves hlgauss_mask == 0.0F rows with exact 0.0F gradient.
    std::vector<float> h_hlg_tgt(static_cast<Sz>(sb.B), 4000.0F);
    std::vector<float> h_hlg_mask(static_cast<Sz>(sb.B), 0.0F);
    h_hlg_mask[0] = 1.0F;
    // Row 1 is masked out (e.g., truncated kyoku / TV held-out / non-hero) with non-zero priv probs.
    std::vector<Bf16> h_priv_hlg(static_cast<Sz>(sb.B) * static_cast<Sz>(cfg.hl_gauss_bins));
    for (Sz i = 0U; i < h_priv_hlg.size(); ++i) {
        h_priv_hlg[i] = __float2bfloat16_rn(1.0F / static_cast<float>(cfg.hl_gauss_bins));
    }
    DevArr<float> d_ht(h_hlg_tgt.size()), d_hm(h_hlg_mask.size());
    DevArr<Bf16> d_ph(h_priv_hlg.size());
    d_ht.upload(h_hlg_tgt);
    d_hm.upload(h_hlg_mask);
    d_ph.upload(h_priv_hlg);

    V72LossTargets lt_hlg{};
    lt_hlg.rank4_weight = 0.0F;
    lt_hlg.b1_weight = 0.0F;
    lt_hlg.b2_wait_weight = 0.0F;
    lt_hlg.b2_danger_weight = 0.0F;
    lt_hlg.hlgauss_targets = d_ht.get();
    lt_hlg.hlgauss_mask = d_hm.get();
    lt_hlg.hlgauss_weight = 1.0F;
    lt_hlg.hlgauss_soft_blend_bf16 = d_ph.get();
    lt_hlg.hlgauss_soft_blend_beta = 0.5F;
    m.zero_grad(nullptr);
    v72_model_backward_and_loss(m, ws, fin, lt_hlg, d_loss7.get(), nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> h_dhlg(static_cast<Sz>(sb.B) * static_cast<Sz>(cfg.hl_gauss_bins));
    ASSERT_EQ(
        cudaMemcpy(h_dhlg.data(), ws.d_hlgauss_f32, h_dhlg.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    float row0_norm = 0.0F;
    for (int k = 0; k < cfg.hl_gauss_bins; ++k) {
        row0_norm += std::fabs(h_dhlg[static_cast<Sz>(k)]);
        EXPECT_FLOAT_EQ(h_dhlg[static_cast<Sz>(cfg.hl_gauss_bins) + static_cast<Sz>(k)], 0.0F);
    }
    EXPECT_GT(row0_norm, 1.0e-5F);
}

}  // namespace
