#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/config.hpp"
#include "hydra3/evaluator.hpp"
#include "hydra3/io_safetensors.hpp"
#include "hydra3/model.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/tables_io.hpp"
#include "test_parity_common.hpp"

namespace hydra3::test_parity {

int g_failures = 0;

void run_forward_parity(const std::filesystem::path& fixture_path) {
    hydra3::SafeTensorsFile st(fixture_path);
    const hydra3::ModelConfig cfg = config_from_fixture(st);
    const bool is_edit = (cfg.scorer == hydra3::ScorerKind::Edit);

    const auto tok_f32_span = st.view<float>("in.tokens", hydra3::StDtype::F32);
    const auto tok_bf16_span = st.view<std::uint16_t>("in.tokens_bf16", hydra3::StDtype::BF16);
    const auto desc_i8_span = st.view<std::int8_t>("in.actions_ragged_i8", hydra3::StDtype::I8);
    const auto off_i32_span = st.view<std::int32_t>("in.offsets", hydra3::StDtype::I32);
    const auto lc_i32_span = st.view<std::int32_t>("in.legal", hydra3::StDtype::I32);

    const int batch = static_cast<int>(lc_i32_span.size());
    const int total_n = static_cast<int>(desc_i8_span.size() / hydra3::kActionWidth);
    const auto& logits_info = st.info("ref_fp32.logits");
    const int max_k = static_cast<int>(logits_info.shape[1]);

    std::vector<std::uint32_t> h_off(static_cast<std::size_t>(batch));
    std::vector<std::uint8_t> h_lc(static_cast<std::size_t>(batch));
    for (int b = 0; b < batch; ++b) {
        h_off[static_cast<std::size_t>(b)] =
            static_cast<std::uint32_t>(off_i32_span[static_cast<std::size_t>(b)]);
        h_lc[static_cast<std::size_t>(b)] =
            static_cast<std::uint8_t>(lc_i32_span[static_cast<std::size_t>(b)]);
    }

    hydra3::PolicyParams params(cfg);
    params.load_safetensors(st, "w.");

    hydra3::PolicyRunner runner;
    hydra3::PolicyForwardWorkspace ws(cfg, batch, total_n, true);

    hydra3::ArenaPlanner pl;
    const std::size_t o_tf = pl.reserve<float>(tok_f32_span.size());
    const std::size_t o_tb = pl.reserve<__nv_bfloat16>(tok_bf16_span.size());
    const std::size_t o_desc = pl.reserve<std::int8_t>(desc_i8_span.size());
    const std::size_t o_off = pl.reserve<std::uint32_t>(h_off.size());
    const std::size_t o_lc = pl.reserve<std::uint8_t>(h_lc.size());
    const std::size_t o_log = pl.reserve<float>(static_cast<std::size_t>(total_n));
    const std::size_t o_val = pl.reserve<float>(static_cast<std::size_t>(batch));
    hydra3::GpuArena io(pl.total_bytes(256U));

    hydra3::cuda_check(
        cudaMemcpy(
            io.at<float>(o_tf),
            tok_f32_span.data(),
            tok_f32_span.size_bytes(),
            cudaMemcpyHostToDevice
        ),
        "copy tok f32"
    );
    hydra3::cuda_check(
        cudaMemcpy(
            io.at<__nv_bfloat16>(o_tb),
            tok_bf16_span.data(),
            tok_bf16_span.size_bytes(),
            cudaMemcpyHostToDevice
        ),
        "copy tok bf16"
    );
    hydra3::cuda_check(
        cudaMemcpy(
            io.at<std::int8_t>(o_desc),
            desc_i8_span.data(),
            desc_i8_span.size_bytes(),
            cudaMemcpyHostToDevice
        ),
        "copy desc i8"
    );
    hydra3::cuda_check(
        cudaMemcpy(
            io.at<std::uint32_t>(o_off),
            h_off.data(),
            h_off.size() * sizeof(std::uint32_t),
            cudaMemcpyHostToDevice
        ),
        "copy off"
    );
    hydra3::cuda_check(
        cudaMemcpy(io.at<std::uint8_t>(o_lc), h_lc.data(), h_lc.size(), cudaMemcpyHostToDevice),
        "copy lc"
    );

    // 1. Exact FP32 forward pass + layer-by-layer parity checks
    hydra3::ForwardDebugCapture dbg{};
    runner.forward_ragged_fp32(
        params,
        ws,
        io.at<float>(o_tf),
        io.at<std::int8_t>(o_desc),
        io.at<std::uint32_t>(o_off),
        io.at<std::uint8_t>(o_lc),
        batch,
        total_n,
        io.at<float>(o_log),
        io.at<float>(o_val),
        nullptr,
        &dbg
    );
    hydra3::cuda_check(cudaDeviceSynchronize(), "fp32 fwd sync");

    std::vector<float> got_log_f32(static_cast<std::size_t>(total_n));
    std::vector<float> got_val_f32(static_cast<std::size_t>(batch));
    hydra3::cuda_check(
        cudaMemcpy(
            got_log_f32.data(),
            io.at<float>(o_log),
            got_log_f32.size() * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        "d2h log f32"
    );
    hydra3::cuda_check(
        cudaMemcpy(
            got_val_f32.data(),
            io.at<float>(o_val),
            got_val_f32.size() * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        "d2h val f32"
    );

    auto get_vec = [&](std::string_view key) {
        const auto sp = st.view<float>(key, hydra3::StDtype::F32);
        return std::vector<float>(sp.begin(), sp.end());
    };

    const float err_xin = max_abs_diff(dbg.x_in, get_vec("ref_fp32.x_in"));
    float err_blk_max = 0.0f;
    for (int l = 0; l < cfg.depth; ++l) {
        err_blk_max = std::max(
            err_blk_max,
            max_abs_diff(
                dbg.block_out[static_cast<std::size_t>(l)],
                get_vec("ref_fp32.block_" + std::to_string(l) + "_out")
            )
        );
    }
    const float err_enc = max_abs_diff(dbg.encoded, get_vec("ref_fp32.encoded"));
    const auto ref_pub_rag = pack_padded_3d_to_ragged(
        st.view<float>("ref_fp32.public", hydra3::StDtype::F32).data(),
        h_off,
        h_lc,
        batch,
        max_k,
        cfg.width,
        total_n
    );
    const float err_pub = max_abs_diff(dbg.public_out, ref_pub_rag);
    float err_priv = 0.0f;
    float err_fused = 0.0f;
    if (is_edit) {
        const auto ref_priv_rag = pack_padded_3d_to_ragged(
            st.view<float>("ref_fp32.private", hydra3::StDtype::F32).data(),
            h_off,
            h_lc,
            batch,
            max_k,
            cfg.width,
            total_n
        );
        const auto ref_fused_rag = pack_padded_3d_to_ragged(
            st.view<float>("ref_fp32.fused", hydra3::StDtype::F32).data(),
            h_off,
            h_lc,
            batch,
            max_k,
            cfg.width,
            total_n
        );
        err_priv = max_abs_diff(dbg.private_out, ref_priv_rag);
        err_fused = max_abs_diff(dbg.fused_out, ref_fused_rag);
    }
    float f32_log_err = 0.0f;
    float f32_tv = 0.0f;
    bool f32_mask_ok = false;
    compare_ragged_logits(
        got_log_f32,
        get_vec("ref_fp32.logits"),
        h_off,
        h_lc,
        batch,
        max_k,
        f32_log_err,
        f32_tv,
        f32_mask_ok
    );
    const float f32_val_err = max_abs_diff(got_val_f32, get_vec("ref_fp32.value"));

    std::printf(
        "[%s FP32] x_in=%.2e blk=%.2e enc=%.2e pub=%.2e priv=%.2e fused=%.2e "
        "logits=%.2e val=%.2e tv=%.2e\n",
        cfg.scorer_name().data(),
        static_cast<double>(err_xin),
        static_cast<double>(err_blk_max),
        static_cast<double>(err_enc),
        static_cast<double>(err_pub),
        static_cast<double>(err_priv),
        static_cast<double>(err_fused),
        static_cast<double>(f32_log_err),
        static_cast<double>(f32_val_err),
        static_cast<double>(f32_tv)
    );

    check_cond(f32_mask_ok, "FP32 100% -inf mask match");
    check_cond(
        err_xin <= 1e-3f && err_blk_max <= 1e-3f && err_enc <= 1e-3f,
        "FP32 encoder layers <= 1e-3"
    );
    check_cond(
        err_pub <= 1e-3f && err_priv <= 1e-3f && err_fused <= 1e-3f,
        "FP32 scorer layers <= 1e-3"
    );
    check_cond(f32_log_err <= 1e-3f && f32_val_err <= 1e-3f, "FP32 logits and value <= 1e-3");

    // 2. BF16 forward pass vs PyTorch BF16 autocast reference
    runner.prepare_bf16(cfg, batch, total_n, nullptr);
    runner.forward_ragged_bf16(
        params,
        ws,
        io.at<__nv_bfloat16>(o_tb),
        io.at<std::int8_t>(o_desc),
        io.at<std::uint32_t>(o_off),
        io.at<std::uint8_t>(o_lc),
        batch,
        total_n,
        io.at<float>(o_log),
        io.at<float>(o_val),
        nullptr
    );
    hydra3::cuda_check(cudaDeviceSynchronize(), "bf16 fwd sync");

    std::vector<float> got_log_bf16(static_cast<std::size_t>(total_n));
    std::vector<float> got_val_bf16(static_cast<std::size_t>(batch));
    hydra3::cuda_check(
        cudaMemcpy(
            got_log_bf16.data(),
            io.at<float>(o_log),
            got_log_bf16.size() * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        "d2h log bf16"
    );
    hydra3::cuda_check(
        cudaMemcpy(
            got_val_bf16.data(),
            io.at<float>(o_val),
            got_val_bf16.size() * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        "d2h val bf16"
    );

    float bf16_log_err = 0.0f;
    float bf16_tv = 0.0f;
    bool bf16_mask_ok = false;
    compare_ragged_logits(
        got_log_bf16,
        get_vec("ref_bf16.logits"),
        h_off,
        h_lc,
        batch,
        max_k,
        bf16_log_err,
        bf16_tv,
        bf16_mask_ok
    );
    const float bf16_val_err = max_abs_diff(got_val_bf16, get_vec("ref_bf16.value"));

    float bf16_vs_f32_log = 0.0f;
    float bf16_vs_f32_tv = 0.0f;
    bool bf16_vs_f32_mask = false;
    compare_ragged_logits(
        got_log_bf16,
        get_vec("ref_fp32.logits"),
        h_off,
        h_lc,
        batch,
        max_k,
        bf16_vs_f32_log,
        bf16_vs_f32_tv,
        bf16_vs_f32_mask
    );
    const float bf16_vs_f32_val = max_abs_diff(got_val_bf16, get_vec("ref_fp32.value"));

    std::printf(
        "[%s BF16] vs_ref_bf16: logits=%.2e val=%.2e tv=%.2e | "
        "vs_ref_fp32: logits=%.2e val=%.2e tv=%.2e\n",
        cfg.scorer_name().data(),
        static_cast<double>(bf16_log_err),
        static_cast<double>(bf16_val_err),
        static_cast<double>(bf16_tv),
        static_cast<double>(bf16_vs_f32_log),
        static_cast<double>(bf16_vs_f32_val),
        static_cast<double>(bf16_vs_f32_tv)
    );

    check_cond(bf16_mask_ok && bf16_vs_f32_mask, "BF16 100% -inf mask match");
    check_cond(bf16_log_err <= 2e-2f, "BF16 logits max_abs_err <= 2e-2");
    check_cond(bf16_val_err <= 1e-2f, "BF16 value max_abs_err <= 1e-2");
    check_cond(bf16_tv <= 5e-3f, "BF16 prob TV <= 5e-3");
}

void run_eval_sanity(const std::filesystem::path& fixture_path, const std::string& tables_dir) {
    // 1. Check exact 13-atom DP and FFT bootstrap CIs
    {
        std::vector<int> zero_sums(64, 10);
        const auto [lo0, hi0] = hydra3::exact_contrast_ci_95(zero_sums);
        check_cond(
            std::fabs(lo0) < 1e-12 && std::fabs(hi0) < 1e-12,
            "exact CI on all-zero contrasts is [0, 0]"
        );

        std::vector<int> mixed;
        for (int i = 0; i < 64; ++i) {
            mixed.push_back(4 + ((i * 5) % 13));
        }
        const auto [lo_dp, hi_dp] = hydra3::exact_contrast_ci_95(mixed);
        check_cond(lo_dp < hi_dp && lo_dp > -2.0 && hi_dp < 2.0, "exact DP CI bounds valid");

        std::vector<int> large;
        for (int i = 0; i < 512; ++i) {
            large.push_back(4 + ((i * 5) % 13));
        }
        const auto [lo_fft, hi_fft] = hydra3::exact_contrast_ci_95(large);
        check_cond(
            lo_fft < hi_fft && std::fabs((lo_fft + hi_fft) * 0.5 - (lo_dp + hi_dp) * 0.5) < 0.05,
            "exact FFT CI matches DP mean center"
        );
    }

    // 2. GPU self-evaluation sanity check: the candidate and the reference are the
    //    same policy, with 64 wall blocks, or 256 hanchan.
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

    const hydra3::EvalResult res =
        hydra3::evaluate_paired_gpu(tables.view, params, params, runner, 64, 12345ULL, 64);
    std::printf(
        "[EVAL SELF-PLAY 64 blocks = %d hanchan] mean_rank=%.6f delta=%.6f "
        "ci=[%.6f, %.6f] time=%.1f ms\n",
        res.completed_hanchan,
        res.candidate_mean_rank,
        res.rank_delta,
        res.ci_low,
        res.ci_high,
        res.elapsed_ms
    );
    check_cond(res.completed_hanchan == 256, "self-eval completed 256 hanchan");
    check_cond(std::fabs(res.rank_delta) < 1e-12, "self-eval exact rank_delta == 0.0");
    check_cond(
        std::fabs(res.candidate_mean_rank - 2.5) < 1e-12,
        "self-eval candidate_mean_rank == 2.5"
    );
    check_cond(
        res.has_ci && std::fabs(res.ci_low) < 1e-12 && std::fabs(res.ci_high) < 1e-12,
        "self-eval exact CI == [0, 0]"
    );
    check_cond(
        res.has_combat && std::fabs(res.cand_mean_score - res.ref_mean_score) < 1e-9,
        "self-eval combat cand_mean_score == ref_mean_score"
    );
    check_cond(
        std::fabs(res.cand_ron_per_game - res.ref_ron_per_game) < 1e-9 &&
            std::fabs(res.cand_houjuu_per_game - res.ref_houjuu_per_game) < 1e-9 &&
            std::fabs(res.cand_houjuu_per_game - res.cand_ron_per_game) < 1e-9 &&
            std::fabs(res.cand_riichi_rate - res.ref_riichi_rate) < 1e-9,
        "self-eval combat action symmetry"
    );

    hydra3::PolicyRunner fp8_runner(32U * 1024U * 1024U, false, true);
    const hydra3::EvalResult fp8_res =
        hydra3::evaluate_paired_gpu(tables.view, params, params, fp8_runner, 16, 12345ULL, 16);
    check_cond(fp8_res.completed_hanchan == 64, "fp8 self-eval completed 64 hanchan");
    check_cond(std::fabs(fp8_res.rank_delta) < 1e-12, "fp8 self-eval exact rank_delta == 0.0");
    check_cond(
        std::fabs(fp8_res.candidate_mean_rank - 2.5) < 1e-12,
        "fp8 self-eval candidate_mean_rank == 2.5"
    );
    check_cond(
        fp8_res.has_ci && std::fabs(fp8_res.ci_low) < 1e-12 && std::fabs(fp8_res.ci_high) < 1e-12,
        "fp8 self-eval exact CI == [0, 0]"
    );
    check_cond(
        fp8_res.has_combat && std::fabs(fp8_res.cand_mean_score - fp8_res.ref_mean_score) < 1e-9 &&
            std::fabs(fp8_res.cand_ron_per_game - fp8_res.ref_ron_per_game) < 1e-9,
        "fp8 self-eval combat symmetry"
    );
}

void run_collection_bench(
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

    // Allocate EpisodeArchive matching full cohort capacity (~1280 dec/game, ~12 cand/dec)
    const std::uint32_t cap_dec = static_cast<std::uint32_t>(games) * 1400U;
    const std::uint32_t cap_act = cap_dec * 10U;
    const std::size_t tok_elems = static_cast<std::size_t>(hydra3::kTokenCount) *
        static_cast<std::size_t>(hydra3::kTokenWidth);
    hydra3::ArenaPlanner pl;
    const std::size_t o_tok =
        pl.reserve<std::uint16_t>(static_cast<std::size_t>(cap_dec) * tok_elems);
    const std::size_t o_desc =
        pl.reserve<std::int8_t>(static_cast<std::size_t>(cap_act) * hydra3::kActionWidth);
    const std::size_t o_off = pl.reserve<std::uint32_t>(cap_dec);
    const std::size_t o_lc = pl.reserve<std::uint8_t>(cap_dec);
    const std::size_t o_slot = pl.reserve<std::uint16_t>(cap_dec);
    const std::size_t o_seat = pl.reserve<std::uint8_t>(cap_dec);
    const std::size_t o_rid = pl.reserve<std::uint8_t>(cap_dec);
    const std::size_t o_flg = pl.reserve<std::uint8_t>(cap_dec);
    const std::size_t o_mro = pl.reserve<std::uint8_t>(cap_dec);
    const std::size_t o_ch = pl.reserve<std::uint8_t>(cap_dec);
    const std::size_t o_olp = pl.reserve<float>(cap_dec);
    const std::size_t o_oval = pl.reserve<float>(cap_dec);
    const std::size_t o_cur = pl.reserve<std::uint32_t>(4U);
    hydra3::GpuArena ep_arena(pl.total_bytes(256U));

    hydra3::kernels::EpisodeAppendViews arch{};
    arch.tokens = ep_arena.at<std::uint16_t>(o_tok);
    arch.desc_i8 = ep_arena.at<std::int8_t>(o_desc);
    arch.offsets = ep_arena.at<std::uint32_t>(o_off);
    arch.legal_count = ep_arena.at<std::uint8_t>(o_lc);
    arch.slot = ep_arena.at<std::uint16_t>(o_slot);
    arch.seat = ep_arena.at<std::uint8_t>(o_seat);
    arch.round_id = ep_arena.at<std::uint8_t>(o_rid);
    arch.step_flags = ep_arena.at<std::uint8_t>(o_flg);
    arch.max_readout = ep_arena.at<std::uint8_t>(o_mro);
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
    mahcu::CudaBatch batch(tables.view, ecfg, games, 0x12345678ULL);

    // Warmup cohort (captures graph + fills caches)
    batch.reset();
    hydra3::cuda_check(cudaMemset(ep_cur, 0, 4U * sizeof(std::uint32_t)), "zero ep cur warm");
    (void)collector.collect_cohort(batch, params, runner, 777ULL, false, &arch);

    // Measured cohort
    batch.reset();
    hydra3::cuda_check(cudaMemset(ep_cur, 0, 4U * sizeof(std::uint32_t)), "zero ep cur");
    const auto stats = collector.collect_cohort(batch, params, runner, 888ULL, false, &arch);

    const double dec_per_sec =
        static_cast<double>(stats.total_decisions) / (stats.elapsed_ms * 1e-3);
    std::printf(
        "[BENCH ROLLOUT G=%d] decisions=%llu cands=%llu turns=%d time=%.2f ms "
        "throughput=%.0f dec/s (archive=%.1f MiB)\n",
        games,
        static_cast<unsigned long long>(stats.total_decisions),
        static_cast<unsigned long long>(stats.total_candidates),
        stats.turns_executed,
        stats.elapsed_ms,
        dec_per_sec,
        static_cast<double>(ep_arena.bytes()) / (1024.0 * 1024.0)
    );

    check_cond(
        stats.total_decisions > static_cast<std::uint64_t>(games) * 150U,
        "rollout recorded full hanchan decisions"
    );
    if (enforce_gate) {
        check_cond(dec_per_sec >= 500000.0, "RTX 5070 collection throughput >= 500,000 dec/s");
    }
}

}  // namespace hydra3::test_parity

int main(int argc, char** argv) {
    try {
        std::string mode = "forward";
        std::filesystem::path fixture = "tests/fixtures/policy_v2_fixture.safetensors";
        std::string tables_dir = "mahcu/assets";
        int bench_games = 1024;
        bool enforce_gate = true;

        for (int i = 1; i < argc; ++i) {
            const std::string_view arg = argv[i];
            if (arg == "--mode" && i + 1 < argc) {
                mode = argv[++i];
            } else if (arg == "--tables" && i + 1 < argc) {
                tables_dir = argv[++i];
            } else if (arg == "--games" && i + 1 < argc) {
                bench_games = std::stoi(argv[++i]);
            } else if (arg == "--no-gate") {
                enforce_gate = false;
            } else {
                fixture = arg;
            }
        }

        if (mode == "forward") {
            hydra3::test_parity::run_forward_parity(fixture);
        } else if (mode == "train") {
            hydra3::test_parity::run_train_parity(fixture);
        } else if (mode == "eval") {
            hydra3::test_parity::run_eval_sanity(fixture, tables_dir);
        } else if (mode == "bench") {
            hydra3::test_parity::run_collection_bench(
                fixture,
                tables_dir,
                bench_games,
                enforce_gate
            );
        } else if (mode == "bench_train") {
            hydra3::test_parity::run_train_bench(fixture, tables_dir, bench_games, enforce_gate);
        } else if (mode == "v7") {
            hydra3::test_parity::run_v7_parity();
        } else if (mode == "all") {
            hydra3::test_parity::run_forward_parity(fixture);
            hydra3::test_parity::run_train_parity(fixture);
            hydra3::test_parity::run_eval_sanity(fixture, tables_dir);
            hydra3::test_parity::run_collection_bench(
                fixture,
                tables_dir,
                bench_games,
                enforce_gate
            );
            hydra3::test_parity::run_train_bench(fixture, tables_dir, bench_games, enforce_gate);
        } else {
            std::printf("Unknown mode: %s\n", mode.c_str());
            return 2;
        }

        if (hydra3::test_parity::g_failures == 0) {
            std::printf("OK: hydra3_parity_test (%s) passed\n", mode.c_str());
            return 0;
        }
        std::printf(
            "FAIL: hydra3_parity_test (%s) had %d failures\n",
            mode.c_str(),
            hydra3::test_parity::g_failures
        );
        return 1;
    } catch (const std::exception& ex) {
        std::printf("EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
