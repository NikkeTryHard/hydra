#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/config.hpp"
#include "hydra3/io_safetensors.hpp"
#include "hydra3/model.hpp"
#include "hydra3/trainer.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/tables_io.hpp"
#include "test_parity_common.hpp"

namespace hydra3::test_parity {

void run_train_parity(const std::filesystem::path& fixture_path) {
    hydra3::SafeTensorsFile st(fixture_path);
    const hydra3::ModelConfig cfg = config_from_fixture(st);

    const auto tok_f32_span = st.view<float>("in.tokens", hydra3::StDtype::F32);
    const auto tok_bf16_span = st.view<std::uint16_t>("in.tokens_bf16", hydra3::StDtype::BF16);
    const auto desc_i8_span = st.view<std::int8_t>("in.actions_ragged_i8", hydra3::StDtype::I8);
    const auto off_i32_span = st.view<std::int32_t>("in.offsets", hydra3::StDtype::I32);
    const auto lc_i32_span = st.view<std::int32_t>("in.legal", hydra3::StDtype::I32);
    const auto ch_i32_span = st.view<std::int32_t>("in.chosen", hydra3::StDtype::I32);
    const auto tgt_f32_span = st.view<float>("in.target", hydra3::StDtype::F32);
    const auto olp_f32_span = st.view<float>("in.old_logp", hydra3::StDtype::F32);
    const auto ov_f32_span = st.view<float>("in.old_value", hydra3::StDtype::F32);

    const int batch = static_cast<int>(lc_i32_span.size());
    const int total_n = static_cast<int>(desc_i8_span.size() / hydra3::kActionWidth);

    std::vector<std::uint32_t> h_off(static_cast<std::size_t>(batch));
    std::vector<std::uint8_t> h_lc(static_cast<std::size_t>(batch));
    std::vector<std::uint8_t> h_ch(static_cast<std::size_t>(batch));
    for (int b = 0; b < batch; ++b) {
        h_off[static_cast<std::size_t>(b)] =
            static_cast<std::uint32_t>(off_i32_span[static_cast<std::size_t>(b)]);
        h_lc[static_cast<std::size_t>(b)] =
            static_cast<std::uint8_t>(lc_i32_span[static_cast<std::size_t>(b)]);
        h_ch[static_cast<std::size_t>(b)] =
            static_cast<std::uint8_t>(ch_i32_span[static_cast<std::size_t>(b)]);
    }

    hydra3::ArenaPlanner pl;
    const auto o_tf = pl.reserve<float>(tok_f32_span.size());
    const auto o_tb = pl.reserve<__nv_bfloat16>(tok_bf16_span.size());
    const auto o_desc = pl.reserve<std::int8_t>(desc_i8_span.size());
    const auto o_off = pl.reserve<std::uint32_t>(h_off.size());
    const auto o_lc = pl.reserve<std::uint8_t>(h_lc.size());
    const auto o_ch = pl.reserve<std::uint8_t>(h_ch.size());
    const auto o_tgt = pl.reserve<float>(tgt_f32_span.size());
    const auto o_olp = pl.reserve<float>(olp_f32_span.size());
    const auto o_ov = pl.reserve<float>(ov_f32_span.size());
    hydra3::GpuArena io(pl.total_bytes(256U));

    hydra3::cuda_check(
        cudaMemcpy(
            io.at<float>(o_tf),
            tok_f32_span.data(),
            tok_f32_span.size_bytes(),
            cudaMemcpyHostToDevice
        ),
        "tr copy tf"
    );
    hydra3::cuda_check(
        cudaMemcpy(
            io.at<__nv_bfloat16>(o_tb),
            tok_bf16_span.data(),
            tok_bf16_span.size_bytes(),
            cudaMemcpyHostToDevice
        ),
        "tr copy tb"
    );
    hydra3::cuda_check(
        cudaMemcpy(
            io.at<std::int8_t>(o_desc),
            desc_i8_span.data(),
            desc_i8_span.size_bytes(),
            cudaMemcpyHostToDevice
        ),
        "tr copy desc"
    );
    hydra3::cuda_check(
        cudaMemcpy(
            io.at<std::uint32_t>(o_off),
            h_off.data(),
            h_off.size() * sizeof(std::uint32_t),
            cudaMemcpyHostToDevice
        ),
        "tr copy off"
    );
    hydra3::cuda_check(
        cudaMemcpy(io.at<std::uint8_t>(o_lc), h_lc.data(), h_lc.size(), cudaMemcpyHostToDevice),
        "tr copy lc"
    );
    hydra3::cuda_check(
        cudaMemcpy(io.at<std::uint8_t>(o_ch), h_ch.data(), h_ch.size(), cudaMemcpyHostToDevice),
        "tr copy ch"
    );
    hydra3::cuda_check(
        cudaMemcpy(
            io.at<float>(o_tgt),
            tgt_f32_span.data(),
            tgt_f32_span.size_bytes(),
            cudaMemcpyHostToDevice
        ),
        "tr copy tgt"
    );
    hydra3::cuda_check(
        cudaMemcpy(
            io.at<float>(o_olp),
            olp_f32_span.data(),
            olp_f32_span.size_bytes(),
            cudaMemcpyHostToDevice
        ),
        "tr copy olp"
    );
    hydra3::cuda_check(
        cudaMemcpy(
            io.at<float>(o_ov),
            ov_f32_span.data(),
            ov_f32_span.size_bytes(),
            cudaMemcpyHostToDevice
        ),
        "tr copy ov"
    );

    hydra3::PolicyParams params(cfg);
    params.load_safetensors(st, "w.");
    hydra3::PolicyOptimState optim(params);
    hydra3::PolicyTrainWorkspace ws(cfg, batch, total_n, true);
    hydra3::PolicyTrainer trainer;
    const hydra3::PpoConfig ppo_cfg{};

    // 1. Exact FP32 forward+backward vs PyTorch FP32 reference
    trainer.forward_backward_fp32(
        params,
        optim,
        ws,
        io.at<float>(o_tf),
        io.at<std::int8_t>(o_desc),
        io.at<std::uint32_t>(o_off),
        io.at<std::uint8_t>(o_lc),
        io.at<std::uint8_t>(o_ch),
        io.at<float>(o_tgt),
        io.at<float>(o_olp),
        io.at<float>(o_ov),
        batch,
        total_n,
        ppo_cfg,
        nullptr
    );
    const auto m_fp32 = hydra3::PolicyTrainer::download_metrics(ws, nullptr);
    const auto ref_m_fp32 = st.view<float>("ref_fp32.loss_metrics", hydra3::StDtype::F32);
    const float got_m_fp32_arr[6]{
        m_fp32.loss,
        m_fp32.policy_sum,
        m_fp32.entropy_sum,
        m_fp32.value_sum,
        m_fp32.kl_sum,
        m_fp32.clip_hits
    };
    float f32_metric_err = 0.0f;
    for (int i = 0; i < 6; ++i) {
        f32_metric_err = std::max(
            f32_metric_err,
            std::fabs(got_m_fp32_arr[i] - ref_m_fp32[static_cast<std::size_t>(i)])
        );
    }

    std::vector<float> all_grads_f32(params.padded_numel());
    hydra3::cuda_check(
        cudaMemcpy(
            all_grads_f32.data(),
            optim.grad_base(),
            all_grads_f32.size() * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        "d2h grads fp32"
    );
    float max_f32_grad_err = 0.0f;
    std::string worst_f32_name;
    for (const auto& sp : params.specs()) {
        const auto ref_g = st.view<float>("grad_fp32." + sp.name, hydra3::StDtype::F32);
        float param_err = 0.0f;
        for (std::size_t i = 0; i < sp.numel; ++i) {
            const float d = std::fabs(all_grads_f32[sp.offset_elems + i] - ref_g[i]);
            if (d > param_err || std::isnan(d)) {
                param_err = std::isnan(d) ? 1e9f : d;
            }
        }
        if (param_err > max_f32_grad_err) {
            max_f32_grad_err = param_err;
            worst_f32_name = sp.name;
        }
    }
    std::printf(
        "[%s TRAIN FP32] loss_metrics_err=%.2e max_grad_err=%.2e (worst=%s, %zu params)\n",
        cfg.scorer_name().data(),
        static_cast<double>(f32_metric_err),
        static_cast<double>(max_f32_grad_err),
        worst_f32_name.c_str(),
        params.specs().size()
    );
    check_cond(f32_metric_err <= 1e-4f, "FP32 loss_metrics <= 1e-4");
    check_cond(max_f32_grad_err <= 1e-4f, "FP32 all parameter grads <= 1e-4");

    // 2. BF16 forward+backward vs PyTorch BF16-autocast reference
    trainer.prepare_bf16(cfg, batch, total_n, nullptr);
    trainer.forward_backward_bf16(
        params,
        optim,
        ws,
        io.at<__nv_bfloat16>(o_tb),
        io.at<std::int8_t>(o_desc),
        io.at<std::uint32_t>(o_off),
        io.at<std::uint8_t>(o_lc),
        io.at<std::uint8_t>(o_ch),
        io.at<float>(o_tgt),
        io.at<float>(o_olp),
        io.at<float>(o_ov),
        batch,
        total_n,
        ppo_cfg,
        nullptr
    );
    const auto m_bf16 = hydra3::PolicyTrainer::download_metrics(ws, nullptr);
    const auto ref_m_bf16 = st.view<float>("ref_bf16.loss_metrics", hydra3::StDtype::F32);
    const float got_m_bf16_arr[6]{
        m_bf16.loss,
        m_bf16.policy_sum,
        m_bf16.entropy_sum,
        m_bf16.value_sum,
        m_bf16.kl_sum,
        m_bf16.clip_hits
    };
    float bf16_loss_err = std::fabs(got_m_bf16_arr[0] - ref_m_bf16[0]);

    std::vector<float> all_grads_bf16(params.padded_numel());
    hydra3::cuda_check(
        cudaMemcpy(
            all_grads_bf16.data(),
            optim.grad_base(),
            all_grads_bf16.size() * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        "d2h grads bf16"
    );
    float max_bf16_grad_abs = 0.0f;
    float max_bf16_grad_ratio = 0.0f;
    std::string worst_bf16_name;
    int bf16_grad_fails = 0;
    for (const auto& sp : params.specs()) {
        const auto ref_g = st.view<float>("grad_bf16." + sp.name, hydra3::StDtype::F32);
        const auto ref_f32_g = st.view<float>("grad_fp32." + sp.name, hydra3::StDtype::F32);
        for (std::size_t i = 0; i < sp.numel; ++i) {
            const float g = all_grads_bf16[sp.offset_elems + i];
            const float r = ref_g[i];
            const float r32 = ref_f32_g[i];
            const float d = std::fabs(g - r);
            const float d32 = std::fabs(g - r32);
            const float best_d = std::min(d, d32);
            const float tol = 1e-3f + 2e-2f * std::max(std::fabs(r), std::fabs(r32));
            if (d > max_bf16_grad_abs || std::isnan(d)) {
                max_bf16_grad_abs = std::isnan(d) ? 1e9f : d;
            }
            const float ratio = best_d / tol;
            if (ratio > max_bf16_grad_ratio || std::isnan(ratio)) {
                max_bf16_grad_ratio = std::isnan(ratio) ? 1e9f : ratio;
                worst_bf16_name = sp.name;
            }
            if (best_d > tol || !std::isfinite(g)) {
                ++bf16_grad_fails;
            }
        }
    }
    std::printf(
        "[%s TRAIN BF16] loss_err=%.2e max_abs=%.2e max_tol_ratio=%.2f (worst=%s, "
        "fails=%d)\n",
        cfg.scorer_name().data(),
        static_cast<double>(bf16_loss_err),
        static_cast<double>(max_bf16_grad_abs),
        static_cast<double>(max_bf16_grad_ratio),
        worst_bf16_name.c_str(),
        bf16_grad_fails
    );
    check_cond(bf16_loss_err <= 2e-2f, "BF16 loss <= 2e-2");
    check_cond(bf16_grad_fails == 0, "BF16 all grads within atol=1e-3 + rtol=2e-2");

    // 3. 10 AdamW steps in FP32 vs PyTorch step10.losses & step10_w.*
    params.load_safetensors(st, "w.");
    optim.reset_optimizer_async(nullptr);
    // Reference v2 fixture was recorded with uniform PyTorch AdamW(weight_decay=1e-2).
    hydra3::OptimizerConfig opt_cfg{};
    opt_cfg.selective_wd = false;
    const auto ref_s10_losses = st.view<float>("step10.losses", hydra3::StDtype::F32);
    float max_step_loss_err = 0.0f;
    for (int s = 0; s < 10; ++s) {
        trainer.forward_backward_fp32(
            params,
            optim,
            ws,
            io.at<float>(o_tf),
            io.at<std::int8_t>(o_desc),
            io.at<std::uint32_t>(o_off),
            io.at<std::uint8_t>(o_lc),
            io.at<std::uint8_t>(o_ch),
            io.at<float>(o_tgt),
            io.at<float>(o_olp),
            io.at<float>(o_ov),
            batch,
            total_n,
            ppo_cfg,
            nullptr
        );
        const auto ms = hydra3::PolicyTrainer::download_metrics(ws, nullptr);
        max_step_loss_err = std::max(
            max_step_loss_err,
            std::fabs(ms.loss - ref_s10_losses[static_cast<std::size_t>(s)])
        );
        trainer.step_optimizer_fp32(params, optim, opt_cfg, nullptr);
    }
    hydra3::cuda_check(cudaDeviceSynchronize(), "step10 fp32 sync");
    const std::uint32_t step_t = optim.download_step(nullptr);
    const std::uint32_t skips = optim.download_epoch_nonfinite(nullptr);

    std::vector<float> got_w10(params.padded_numel());
    hydra3::cuda_check(
        cudaMemcpy(
            got_w10.data(),
            params.fp32_base(),
            got_w10.size() * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        "d2h w10"
    );
    float max_w10_err = 0.0f;
    std::string worst_w10_name;
    float score3_bias_err = 0.0f;
    for (const auto& sp : params.specs()) {
        const auto ref_w = st.view<float>("step10_w." + sp.name, hydra3::StDtype::F32);
        float param_err = 0.0f;
        for (std::size_t i = 0; i < sp.numel; ++i) {
            const float d = std::fabs(got_w10[sp.offset_elems + i] - ref_w[i]);
            if (d > param_err || std::isnan(d)) {
                param_err = std::isnan(d) ? 1e9f : d;
            }
        }
        if (sp.name == "score.net.3.bias") {
            // Softmax shift invariance makes the true gradient with respect to
            // score.net.3.bias exactly zero. AdamW divides roughly 1e-9 of FP32
            // cancellation noise by (|g| + eps), with eps = 1e-8, which produces
            // sign-sensitive drift of about 3e-4. That drift has no effect on the
            // logits probabilities or the loss.
            score3_bias_err = param_err;
            continue;
        }
        if (param_err > max_w10_err) {
            max_w10_err = param_err;
            worst_w10_name = sp.name;
        }
    }
    std::printf(
        "[%s STEP10 FP32] step=%u skips=%u max_loss_err=%.2e max_weight_err=%.2e "
        "(worst=%s; softmax-invariant score.net.3.bias=%.2e)\n",
        cfg.scorer_name().data(),
        step_t,
        skips,
        static_cast<double>(max_step_loss_err),
        static_cast<double>(max_w10_err),
        worst_w10_name.c_str(),
        static_cast<double>(score3_bias_err)
    );
    check_cond(step_t == 10U && skips == 0U, "FP32 10 AdamW steps completed with 0 skips");
    check_cond(max_step_loss_err <= 1e-4f, "FP32 step10 losses <= 1e-4");
    check_cond(max_w10_err <= 1e-4f, "FP32 step10 non-invariant weights <= 1e-4");
    check_cond(score3_bias_err <= 1e-3f, "FP32 step10 softmax-invariant bias drift <= 1e-3");

    // 4. 10 AdamW steps in BF16 (verify finite loss convergence & closeness to FP32 trajectory)
    params.load_safetensors(st, "w.");
    optim.reset_optimizer_async(nullptr);
    float bf16_s10_loss_err = 0.0f;
    for (int s = 0; s < 10; ++s) {
        trainer.forward_backward_bf16(
            params,
            optim,
            ws,
            io.at<__nv_bfloat16>(o_tb),
            io.at<std::int8_t>(o_desc),
            io.at<std::uint32_t>(o_off),
            io.at<std::uint8_t>(o_lc),
            io.at<std::uint8_t>(o_ch),
            io.at<float>(o_tgt),
            io.at<float>(o_olp),
            io.at<float>(o_ov),
            batch,
            total_n,
            ppo_cfg,
            nullptr
        );
        const auto ms = hydra3::PolicyTrainer::download_metrics(ws, nullptr);
        bf16_s10_loss_err = std::max(
            bf16_s10_loss_err,
            std::fabs(ms.loss - ref_s10_losses[static_cast<std::size_t>(s)])
        );
        trainer.step_optimizer_bf16(params, optim, opt_cfg, nullptr);
    }
    hydra3::cuda_check(cudaDeviceSynchronize(), "step10 bf16 sync");
    const std::uint32_t bf16_step_t = optim.download_step(nullptr);
    const std::uint32_t bf16_skips = optim.download_epoch_nonfinite(nullptr);
    std::printf(
        "[%s STEP10 BF16] step=%u skips=%u max_loss_err_vs_fp32=%.2e\n",
        cfg.scorer_name().data(),
        bf16_step_t,
        bf16_skips,
        static_cast<double>(bf16_s10_loss_err)
    );
    check_cond(
        bf16_step_t == 10U && bf16_skips == 0U,
        "BF16 10 AdamW steps completed with 0 skips"
    );
    check_cond(bf16_s10_loss_err <= 2e-2f, "BF16 step10 losses track FP32 <= 2e-2");
}

void run_train_bench(
    const std::filesystem::path& fixture_path,
    const std::string& tables_dir,
    int games,
    bool enforce_gate
) {
    mahcu::TableSet tables{};
    std::string err;
    if (!mahcu::load_tables(tables_dir, tables, err)) {
        throw std::runtime_error("load_tables failed: " + err);
    }
    hydra3::SafeTensorsFile st(fixture_path);
    const hydra3::ModelConfig cfg = config_from_fixture(st);
    hydra3::PolicyParams params(cfg);
    params.load_safetensors(st, "w.");
    hydra3::PolicyRunner runner;
    hydra3::GraphedRolloutCollector collector(cfg, games, 16);

    const std::uint32_t cap_dec = static_cast<std::uint32_t>(games) * 1400U;
    const std::uint32_t cap_act = cap_dec * 10U;
    const std::size_t tok_elems = static_cast<std::size_t>(hydra3::kTokenCount) *
        static_cast<std::size_t>(hydra3::kTokenWidth);
    hydra3::ArenaPlanner pl;
    const auto o_tok = pl.reserve<std::uint16_t>(static_cast<std::size_t>(cap_dec) * tok_elems);
    const auto o_desc =
        pl.reserve<std::int8_t>(static_cast<std::size_t>(cap_act) * hydra3::kActionWidth);
    const auto o_off = pl.reserve<std::uint32_t>(cap_dec);
    const auto o_lc = pl.reserve<std::uint8_t>(cap_dec);
    const auto o_slot = pl.reserve<std::uint16_t>(cap_dec);
    const auto o_seat = pl.reserve<std::uint8_t>(cap_dec);
    const auto o_ch = pl.reserve<std::uint8_t>(cap_dec);
    const auto o_olp = pl.reserve<float>(cap_dec);
    const auto o_oval = pl.reserve<float>(cap_dec);
    const auto o_tgt = pl.reserve<float>(cap_dec);
    const auto o_cur = pl.reserve<std::uint32_t>(4U);
    hydra3::GpuArena ep_arena(pl.total_bytes(256U));
    ep_arena.zero_async(nullptr);

    hydra3::kernels::EpisodeAppendViews arch{};
    arch.tokens = ep_arena.at<std::uint16_t>(o_tok);
    arch.desc_i8 = ep_arena.at<std::int8_t>(o_desc);
    arch.offsets = ep_arena.at<std::uint32_t>(o_off);
    arch.legal_count = ep_arena.at<std::uint8_t>(o_lc);
    arch.slot = ep_arena.at<std::uint16_t>(o_slot);
    arch.seat = ep_arena.at<std::uint8_t>(o_seat);
    arch.chosen_idx = ep_arena.at<std::uint8_t>(o_ch);
    arch.old_logp = ep_arena.at<float>(o_olp);
    arch.old_value = ep_arena.at<float>(o_oval);
    auto* ep_cur = ep_arena.at<std::uint32_t>(o_cur);
    arch.d_dec_cursor = ep_cur + 0;
    arch.d_act_cursor = ep_cur + 1;
    arch.d_scratch_bases = ep_cur + 2;
    arch.cap_dec = cap_dec;
    arch.cap_act = cap_act;

    mahcu::EngineConfig ecfg{};
    mahcu::CudaBatch batch(tables.view, ecfg, games, 0x2468ACE0ULL);
    batch.reset();
    const auto roll = collector.collect_cohort(batch, params, runner, 999ULL, false, &arch);
    const int n_dec = static_cast<int>(roll.total_decisions);

    // Populate dummy terminal returns in target[] (uniform +-0.5/1.5)
    std::vector<float> h_tgt(static_cast<std::size_t>(n_dec));
    for (int i = 0; i < n_dec; ++i) {
        h_tgt[static_cast<std::size_t>(i)] = 2.5f - static_cast<float>((i & 3) + 1);
    }
    hydra3::cuda_check(
        cudaMemcpy(
            ep_arena.at<float>(o_tgt),
            h_tgt.data(),
            h_tgt.size() * sizeof(float),
            cudaMemcpyHostToDevice
        ),
        "bench_train copy tgt"
    );

    std::vector<std::uint32_t> h_perm(static_cast<std::size_t>(n_dec));
    std::iota(h_perm.begin(), h_perm.end(), 0U);
    std::mt19937_64 shuf_rng(12345ULL);
    std::shuffle(h_perm.begin(), h_perm.end(), shuf_rng);

    hydra3::kernels::ArchiveGatherSrc src{};
    src.tokens = arch.tokens;
    src.desc_i8 = arch.desc_i8;
    src.offsets = arch.offsets;
    src.legal_count = arch.legal_count;
    src.chosen_idx = arch.chosen_idx;
    src.target = ep_arena.at<float>(o_tgt);
    src.old_logp = arch.old_logp;
    src.old_value = arch.old_value;

    hydra3::PolicyOptimState optim(params);
    hydra3::PolicyTrainer trainer;
    hydra3::GraphedMinibatchTrainer mb_trainer(cfg, 1024, 12288);
    const hydra3::PpoConfig ppo_cfg{};
    const hydra3::OptimizerConfig opt_cfg{};

    const double ws_mib = static_cast<double>(mb_trainer.workspace_bytes()) / (1024.0 * 1024.0);

    std::vector<std::uint8_t> h_lc_all(static_cast<std::size_t>(n_dec));
    hydra3::cuda_check(
        cudaMemcpy(h_lc_all.data(), arch.legal_count, h_lc_all.size(), cudaMemcpyDeviceToHost),
        "bench_train d2h lc"
    );

    // Warmup epoch (captures train_graph tiers + cuBLASLt plans)
    (void)mb_trainer.run_epoch_bf16(
        params,
        optim,
        trainer,
        src,
        h_perm.data(),
        n_dec,
        ppo_cfg,
        opt_cfg,
        nullptr,
        h_lc_all.data()
    );
    // Measured epoch
    params.load_safetensors(st, "w.");
    optim.reset_optimizer_async(nullptr);
    const auto st_ep = mb_trainer.run_epoch_bf16(
        params,
        optim,
        trainer,
        src,
        h_perm.data(),
        n_dec,
        ppo_cfg,
        opt_cfg,
        nullptr,
        h_lc_all.data()
    );

    std::printf(
        "[BENCH TRAIN B=1024 N_cap=12288 G=%d] decisions=%llu minibatches=%d skips=%u "
        "time=%.2f ms throughput=%.0f dec/s (ws_arena=%.2f MiB)\n",
        games,
        static_cast<unsigned long long>(st_ep.decisions_processed),
        st_ep.minibatches,
        st_ep.nonfinite_skips,
        st_ep.elapsed_ms,
        st_ep.dec_per_sec,
        ws_mib
    );

    check_cond(st_ep.nonfinite_skips == 0U, "graphed train epoch had 0 non-finite skips");
    check_cond(ws_mib <= 700.0, "training workspace arena <= 700 MiB");
    if (enforce_gate) {
        check_cond(
            st_ep.dec_per_sec >= 180000.0,
            "RTX 5070 graphed learner throughput >= 180,000 dec/s"
        );
    }
}

}  // namespace hydra3::test_parity
