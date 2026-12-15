#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "hydra3/kernels/v8_attn.cuh"
#include "hydra3/v72/arch/gh200_opt.hpp"
#include "hydra3/v72/v72_model.hpp"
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
    EXPECT_LT(max_ldiff, 1.0e-4F);
    EXPECT_LT(max_rkdiff, 1.0e-4F);
    EXPECT_LT(max_eg_gdiff, 2.0e-4F);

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
    launch_v72_edit_scorer_bwd(
        {kB, kW},
        {d_desc.get(),
         d_off.get(),
         d_lc.get(),
         d_hpre.get(),
         d_dhact.get(),
         ref_dtp.get(),
         ref_dte.get(),
         ref_dsp.get(),
         ref_dgp.get(),
         ref_dkind.get(),
         ref_dscal.get(),
         ref_dnp.get(),
         ref_dns.get(),
         ref_dec.get(),
         ref_der.get(),
         ref_dbs.get()},
        nullptr
    );
    ASSERT_TRUE(
        gh200::try_launch_v72_edit_scorer_bwd_gh200(
            {kB, kW},
            {d_desc.get(),
             d_off.get(),
             d_lc.get(),
             d_hpre.get(),
             d_dhact.get(),
             gh_dtp.get(),
             gh_dte.get(),
             gh_dsp.get(),
             gh_dgp.get(),
             gh_dkind.get(),
             gh_dscal.get(),
             gh_dnp.get(),
             gh_dns.get(),
             gh_dec.get(),
             gh_der.get(),
             gh_dbs.get()},
            nullptr
        )
    );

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
    EXPECT_LT(max_abs_f32(ref_dgwh.download(), gh_dgwh.download()), 8.0e-2F);
    EXPECT_LT(max_abs_f32(ref_dgwx.download(), gh_dgwx.download()), 8.0e-2F);
    EXPECT_LT(max_abs_f32(ref_dgbx.download(), gh_dgbx.download()), 8.0e-2F);
    EXPECT_LT(max_abs_f32(ref_dgbh.download(), gh_dgbh.download()), 8.0e-2F);
}

}  // namespace
