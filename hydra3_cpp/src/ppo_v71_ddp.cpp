#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <format>
#include <memory>
#include <numeric>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/build_info.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/telemetry.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/bc_ddp.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/rl.hpp"
#include "hydra3/v71/rl_state.hpp"
#include "ppo_v71_ddp_state.hpp"
#include "v71_host_common.hpp"
#include "v71_ppo_eval_helpers.hpp"
#include "v71_ppo_internal.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::v71 {

namespace ppo_detail {

namespace {

using O = V71PpoOptions;
using PP = V71PolicyParams;
using GM = V71GrpMarkovTable;
using sz = std::size_t;
using u64 = std::uint64_t;
using Path = std::filesystem::path;
using std::tie;
using std::tuple;

int parse_env_int(const char* name, int fallback, int lo, int hi) noexcept {
    const char* const raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') {
        return fallback;
    }
    int val = fallback;
    const std::string_view sv(raw);
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), val);
    if (ec != std::errc{} || ptr != sv.data() + sv.size()) {
        return fallback;
    }
    return std::clamp(val, lo, hi);
}

struct ReservedSmGuard {
    int prev = 0;

    explicit ReservedSmGuard(int reserve_sms) noexcept : prev(query_h100_ddp_reserved_sms()) {
        set_h100_ddp_reserved_sms(reserve_sms);
    }

    ~ReservedSmGuard() noexcept {
        set_h100_ddp_reserved_sms(prev);
    }

    ReservedSmGuard(const ReservedSmGuard&) = delete;
    ReservedSmGuard& operator=(const ReservedSmGuard&) = delete;
    ReservedSmGuard(ReservedSmGuard&&) = delete;
    ReservedSmGuard& operator=(ReservedSmGuard&&) = delete;
};

#ifdef HYDRA3_HAS_BC_RUST
void run_val_bc_ddp(
    const H3BcManifest* m,
    const O& o,
    const PpoDdpShared& sh,
    const std::array<u64, 3>& g
) {
    const bool ev = o.val_bc_every > 0 && g[2] % static_cast<u64>(o.val_bc_every) == 0U;
    if (m == nullptr || !(g[2] == 0U ? o.eval_at_start : ev)) {
        return;
    }
    V71BcOptions vo{};
    tie(vo.assets_dir, vo.eval_precision, vo.seed, vo.val_decisions) =
        tuple{o.tables_dir, o.eval_precision, o.seed, 65536U};
    const char* const fast_env = std::getenv("HYDRA3_H100_BC_EVAL_FAST");
    const bool use_multi_h100 =
        sh.all_h100 && (sh.ranks.size() > 1U) && (fast_env == nullptr || fast_env[0] != '0');
    V71BcEvalResult vr{};
    if (use_multi_h100) {
        const sz world = sh.ranks.size();
        const sz numel = sh.ranks[0]->act->total_numel();
        sh.coll->broadcast_bytes(sh.act_f32_ptrs, numel * sizeof(float), 0, sh.train_streams);
        std::vector<const PP*> act_ptrs(world);
        std::vector<V71PolicyRunner*> runners(world);
        for (sz r = 0U; r < world; ++r) {
            cuda_check(cudaSetDevice(sh.devs[r]), "ppo ddp val_bc sync dev");
            if (sh.ranks[r]->act->bf16_base() != nullptr) {
                sh.ranks[r]->act->sync_bf16_from_f32(false, 0ULL, 0U, sh.ranks[r]->train_s);
            }
            cuda_check(cudaStreamSynchronize(sh.ranks[r]->train_s), "ppo ddp val_bc sync");
            act_ptrs[r] = sh.ranks[r]->act.get();
            runners[r] = sh.ranks[r]->runner.get();
        }
        cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp val_bc restore r0");
        vr = run_v71_bc_validation_mjai_h100_multi_gpu(
            m,
            act_ptrs,
            runners,
            sh.devs,
            vo,
            sh.train_streams
        );
        cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp val_bc restore r0 post");
    } else {
        vr = run_v71_bc_validation_mjai(
            m,
            *sh.ranks[0]->act,
            *sh.ranks[0]->runner,
            vo,
            sh.ranks[0]->train_s
        );
    }
    emit_ppo_val_bc_json(g[0], g[1], vr);
}
#endif

void init_all_ranks_parallel(
    PpoDdpShared& sh,
    const V71ModelConfig& act_cfg,
    const V71ModelConfig* priv_cfg,
    const std::vector<int>& sp_g,
    const std::vector<int>& lg_g
) {
    const sz world = sh.devs.size();
    sh.ranks.resize(world);
    std::vector<std::exception_ptr> errs(world);
    {
        std::vector<std::jthread> ths;
        ths.reserve(world);
        for (sz r = 0U; r < world; ++r) {
            ths.emplace_back([&, r] {
                try {
                    init_ppo_ddp_rank(sh, static_cast<int>(r), act_cfg, priv_cfg, sp_g[r], lg_g[r]);
                } catch (...) {
                    errs[r] = std::current_exception();
                }
            });
        }
    }
    for (const auto& ep : errs) {
        if (ep) {
            std::rethrow_exception(ep);
        }
    }
    cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp init restore r0");
}

void print_ppo_ddp_init_json(
    const V71DdpCollective& coll,
    const std::vector<int>& sp_g,
    const std::vector<int>& lg_g,
    int split_stages
) {
    auto fmt_vec = [](std::span<const int> xs) {
        std::string out = "[";
        for (sz i = 0U; i < xs.size(); ++i) {
            if (i > 0U) {
                out.push_back(',');
            }
            out += std::to_string(xs[i]);
        }
        out.push_back(']');
        return out;
    };
    std::println(
        R"({{"event":"ppo_ddp_init","world_size":{},"backend":"{}","nccl_version":{},"devices":{},"sp_games_per_rank":{},"lg_games_per_rank":{},"split_stages":{}}})",
        coll.world_size(),
        coll.backend_name(),
        coll.nccl_version(),
        fmt_vec(coll.device_ids()),
        fmt_vec(sp_g),
        fmt_vec(lg_g),
        split_stages
    );
    (void)std::fflush(stdout);
}

V71EvalResult run_ddp_paired_eval(
    const PpoDdpShared& sh,
    const std::vector<const PP*>& cands,
    const std::vector<const PP*>& refs,
    int blocks,
    u64 seed,
    PrecisionMode eval_prec,
    int cohort_blocks
) {
    std::vector<V71PolicyRunner*> runners(sh.ranks.size());
    for (sz r = 0U; r < sh.ranks.size(); ++r) {
        runners[r] = sh.ranks[r]->runner.get();
    }
    return evaluate_v71_paired_multi_gpu(
        *sh.tables,
        cands,
        refs,
        runners,
        sh.devs,
        blocks,
        seed,
        eval_prec,
        cohort_blocks,
        sh.train_streams
    );
}

[[nodiscard]] float max_param_diff_across_ranks(
    const PpoDdpShared& sh,
    const std::vector<const PP*>& params
) {
    if (params.size() < 2U || params[0] == nullptr) {
        return 0.0F;
    }
    std::vector<float> h0;
    cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp diff r0");
    params[0]->copy_f32_to_host(h0, sh.ranks[0]->train_s);
    float mx = 0.0F;
    std::vector<float> hr;
    for (sz r = 1U; r < params.size(); ++r) {
        if (params[r] == nullptr) {
            continue;
        }
        cuda_check(cudaSetDevice(sh.devs[r]), "ppo ddp diff rr");
        params[r]->copy_f32_to_host(hr, sh.ranks[r]->train_s);
        const sz n = std::min(h0.size(), hr.size());
        for (sz i = 0U; i < n; ++i) {
            mx = std::max(mx, std::fabs(h0[i] - hr[i]));
        }
    }
    cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp diff restore r0");
    return mx;
}

void load_r0_and_init_ddp_state(
    const O& o,
    PpoDdpShared& sh,
    V71CrnEmaState& crn_ema,
    V71AdaptiveEntropyState& ent,
    const Path& lstats,
    u64 expected_updates
) {
    const sz world = sh.ranks.size();
    PpoDdpRankState& r0 = *sh.ranks[0];
    cudaStream_t s0 = r0.train_s;
    load_v71_checkpoint(o.init_path, *r0.act, o.reset_opt ? nullptr : r0.ao.get(), nullptr, s0);
    if (!o.anchor_ckpt.empty()) {
        load_v71_checkpoint(o.anchor_ckpt, *r0.anc, nullptr, nullptr, s0);
    } else {
        copy_ppo_param_d2d(*r0.anc, *r0.act, s0);
    }
    copy_ppo_param_d2d(*r0.ema, *r0.act, s0);
    if (o.enable_priv_critic) {
        warm_priv_from_actor(*r0.act, *r0.pr[0], derive_seed(o.seed, "v71/priv", 0U), s0);
        copy_ppo_param_d2d(*r0.pr[1], *r0.pr[0], s0);
    }
    const V71PpoCompanionRefs crefs{
        r0.ema.get(),
        r0.pr[0].get(),
        r0.pr[1].get(),
        r0.po.get(),
        &crn_ema,
        o.adaptive_entropy ? &ent : nullptr,
        r0.vrpo.get(),
    };
    (void)load_v71_ppo_companions(o.init_path, crefs, o.reset_opt, s0, expected_updates);
    cuda_check(cudaStreamSynchronize(s0), "ppo ddp r0 load sync");
    setup_ppo_ddp_pointers_and_broadcast(
        sh,
        r0.ao->step(),
        (r0.po != nullptr) ? r0.po->step() : 0U
    );

    const Path anc_path = o.anchor_ckpt.empty() ? o.init_path : o.anchor_ckpt;
    const bool loaded_best = !o.best_out.empty() && is_v71_checkpoint(o.best_out);
    for (sz r = 0U; r < world; ++r) {
        cuda_check(cudaSetDevice(sh.devs[r]), "ppo ddp pool/best dev");
        sh.ranks[r]->pool->set_no_anchor_slot(o.pfsp_no_anchor_slot);
        if (!o.pfsp_no_anchor_slot) {
            sh.ranks[r]->pool->register_anchor(anc_path, sh.ranks[r]->anc.get());
        }
        sh.ranks[r]->pool->scan_directory();
        if (!o.opponent_weights_json.empty()) {
            sh.ranks[r]->pool->load_opponent_weights_json(o.opponent_weights_json);
        }
        sh.ranks[r]->pool->load_stats_json(lstats);
        if (!o.eval_ref_ckpt.empty()) {
            sh.ranks[r]->eval_ref = load_v71_checkpoint_new(
                o.eval_ref_ckpt,
                o.precision,
                nullptr,
                sh.ranks[r]->train_s
            );
        }
        sh.ranks[r]->pbest = loaded_best
            ? load_v71_checkpoint_new(o.best_out, o.precision, nullptr, sh.ranks[r]->train_s)
            : std::make_unique<PP>(r0.act->config(), o.precision);
        if (!loaded_best) {
            copy_ppo_param_d2d(*sh.ranks[r]->pbest, *sh.ranks[r]->act, sh.ranks[r]->train_s);
        }
        cuda_check(cudaStreamSynchronize(sh.ranks[r]->train_s), "ppo ddp pbest sync");
    }
    cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp pool restore r0");
}

struct DdpEvalState {
    PpoEvalBestState best{};
    std::vector<const PP*> act_ptrs;
    std::vector<const PP*> ref_ptrs;
    std::vector<const PP*> best_ptrs;
};

template <class SaveFn>
void run_ddp_eval_tier(
    const V71PpoOptions& o,
    PpoDdpShared& sh,
    DdpEvalState& evs,
    const SaveFn& save_m,
    const PpoEvalTierSpec& sp
) {
    auto eval_pair = [&](bool cand_is_best, bool ref_is_best, const char* tg2, u64 k) {
        const auto& c = cand_is_best ? evs.best_ptrs : evs.act_ptrs;
        const auto& r = ref_is_best ? evs.best_ptrs : evs.ref_ptrs;
        return run_ddp_paired_eval(
            sh,
            c,
            r,
            sp.blocks,
            derive_seed(o.seed, tg2, k),
            o.eval_precision,
            o.eval_cohort_blocks
        );
    };
    auto on_promote = [&](u64 dg) {
        for (sz r = 0U; r < sh.devs.size(); ++r) {
            cuda_check(cudaSetDevice(sh.devs[r]), "ppo ddp promote best dev");
            copy_ppo_param_d2d(*sh.ranks[r]->pbest, *sh.ranks[r]->act, sh.ranks[r]->train_s);
            cuda_check(cudaStreamSynchronize(sh.ranks[r]->train_s), "ppo ddp best sync");
        }
        cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp promote restore r0");
        if (!o.best_out.empty()) {
            save_m(o.best_out, dg, true);
        }
    };
    run_ppo_eval_tier_common(sh.ranks[0]->ao->step(), evs.best, sp, eval_pair, on_promote);
}

template <class SaveFn>
void maybe_update_ddp_league(
    const V71PpoOptions& o,
    const PpoDdpShared& sh,
    const Path& lstats,
    u64 dg,
    const SaveFn& save_m
) {
    if (!o.league_readonly && !o.league_dir.empty() && o.snapshot_every > 0 &&
        dg % static_cast<u64>(o.snapshot_every) == 0U) {
        std::filesystem::create_directories(o.league_dir);
        const bool is_ms = (dg % 50U == 0U) || (dg % static_cast<u64>(o.snapshot_every * 5) == 0U);
        const auto fname = is_ms ? std::format("ms_gen_{:05d}.safetensors", dg)
                                 : std::format("gen_{:05d}.safetensors", dg);
        const auto spp = o.league_dir / fname;
        save_m(spp, dg, false);
        for (const auto& rp : sh.ranks) {
            rp->pool->register_snapshot(spp, dg, is_ms);
        }
        sh.ranks[0]->pool->save_stats_json(lstats);
    }
    if (!o.league_dir.empty() && o.league_rescan_every > 0 &&
        dg % static_cast<u64>(o.league_rescan_every) == 0U) {
        for (const auto& rp : sh.ranks) {
            rp->pool->scan_directory();
        }
    }
}

}  // namespace

int cmd_ppo_v71_ddp(const V71PpoOptions& o) {
    reset_v71_ppo_stop_flag();
    install_v71_ppo_signal_handlers();
    int dev_count = 0;
    cuda_check(cudaGetDeviceCount(&dev_count), "ppo ddp dev count");
    if (o.num_gpus < 2 || o.num_gpus > dev_count) {
        throw std::invalid_argument(
            "v7.1 ppo --gpus " + std::to_string(o.num_gpus) +
            " requires 2 <= gpus <= visible CUDA devices (" + std::to_string(dev_count) + ")"
        );
    }
    const ScopedCudaDevice restore_dev;
    const auto world = static_cast<sz>(o.num_gpus);
    std::vector<int> devs(world);
    std::ranges::iota(devs, 0);
    cuda_check(cudaSetDevice(devs[0]), "ppo ddp set dev 0");

    const bool is_h100 = query_device_profile().is_h100;
    const int nccl_ctas = parse_env_int("HYDRA3_NCCL_CTAS", is_h100 ? 2 : 0, 0, 32);
    const char* nccl_lib_env = std::getenv("HYDRA3_NCCL_LIB");
    const std::string_view nccl_lib = (nccl_lib_env != nullptr) ? nccl_lib_env : std::string_view{};

    V71DdpCollective coll;
    coll.init(devs, nccl_lib, nccl_ctas);
    const int default_reserve_sms = (is_h100 && coll.uses_nccl() && nccl_ctas > 0) ? nccl_ctas : 0;
    const int reserve_sms =
        is_h100 ? parse_env_int("HYDRA3_H100_DDP_RESERVE_SMS", default_reserve_sms, 0, 32) : 0;
    const ReservedSmGuard sm_guard(reserve_sms);

    const mahcu::TableSet tb = cli::load_mahcu_tables(o.tables_dir);
    const V71CheckpointMeta imeta = read_v71_checkpoint_meta(o.init_path);
    const u64 sgen = (o.reset_opt || !imeta.bc_state_json.empty()) ? 0ULL : imeta.updates;
    const std::string isha = compute_file_sha256(o.init_path);
    const std::string asha = o.anchor_ckpt.empty() ? isha : compute_file_sha256(o.anchor_ckpt);

    std::vector<int> sp_g;
    std::vector<int> lg_g;
    shard_ppo_games(o.games, o.league_frac, o.crn_group, o.num_gpus, sp_g, lg_g);

    V71ModelConfig priv_cfg = imeta.config;
    tie(priv_cfg.is_priv_critic, priv_cfg.enable_belief_heads) = tuple{true, false};
    const V71ModelConfig* priv_cfg_ptr = o.enable_priv_critic ? &priv_cfg : nullptr;

    GM grp;
    if (!o.grp_path.empty()) {
        grp.load_h3grp1(o.grp_path);
    }
    V71CrnEmaState crn_ema{};
    V71AdaptiveEntropyState ent{};
    ent.init_from_options(o);

    PpoDdpShared sh{};
    sh.opt = &o;
    sh.tables = &tb.view;
    sh.coll = &coll;
    sh.grp = &grp;
    sh.crn_ema = &crn_ema;
    sh.ent = &ent;
    sh.devs = devs;
    init_all_ranks_parallel(sh, imeta.config, priv_cfg_ptr, sp_g, lg_g);

    const Path lstats = o.league_dir.empty() ? Path{} : (o.league_dir / "league_stats.json");
    load_r0_and_init_ddp_state(o, sh, crn_ema, ent, lstats, imeta.updates);
    PpoDdpRankState& r0 = *sh.ranks[0];
    cudaStream_t s0 = r0.train_s;
    const V71PpoCompanionRefs crefs{
        r0.ema.get(),
        r0.pr[0].get(),
        r0.pr[1].get(),
        r0.po.get(),
        &crn_ema,
        &ent,
        r0.vrpo.get(),
    };
    print_ppo_ddp_init_json(coll, sp_g, lg_g, sh.stage_plan.num_stages);

    V71CheckpointMeta bm = build_ppo_base_meta(o, imeta, r0.act->config(), sgen, isha, asha);
    PpoWeightDyn wdyn;
    emit_ppo_start_json(o, bm, r0.act->total_numel(), wdyn.init(*r0.act, s0), sgen, r0.ao->step());
    const bool loaded_best = !o.best_out.empty() && is_v71_checkpoint(o.best_out);

    auto save_m = [&](const Path& p, u64 dg, bool ho) {
        tie(bm.updates, bm.opt_step, bm.has_optimizer) = tuple{dg, r0.ao->step(), ho};
        // Commit companions FIRST and main checkpoint LAST so latest.safetensors is an atomic barrier.
        if (ho) {
            save_v71_ppo_companions(p, crefs, bm, s0);
            if (!o.league_readonly) {
                r0.pool->save_stats_json(lstats);
            }
        }
        save_v71_checkpoint(p, *r0.act, ho ? r0.ao.get() : nullptr, bm, s0);
    };

    DdpEvalState ev_st{{-1.0e30, loaded_best, !loaded_best}, {}, {}, {}};
    ev_st.act_ptrs.resize(world);
    ev_st.ref_ptrs.resize(world);
    ev_st.best_ptrs.resize(world);
    for (sz r = 0U; r < world; ++r) {
        ev_st.act_ptrs[r] = sh.ranks[r]->act.get();
        ev_st.ref_ptrs[r] = (sh.ranks[r]->eval_ref != nullptr) ? sh.ranks[r]->eval_ref.get()
                                                               : sh.ranks[r]->anc.get();
        ev_st.best_ptrs[r] = sh.ranks[r]->pbest.get();
    }
    auto do_eval =
        [&](std::string_view tr, int en, int blk, bool is_start, u64 dg, const char* tag) {
            run_ddp_eval_tier(o, sh, ev_st, save_m, {tr, en, blk, is_start, dg, tag});
        };

#ifdef HYDRA3_HAS_BC_RUST
    const auto vm = open_ppo_val_bc_manifest(o);
    run_val_bc_ddp(vm.get(), o, sh, {sgen, r0.ao->step(), 0U});
#endif
    do_eval(
        "tier1_anchor",
        o.eval_at_start ? 1 : 0,
        o.eval_tier1_blocks,
        true,
        sgen,
        "v71/eval/t1"
    );

    const u64 tg = std::max(
        sgen + static_cast<u64>(std::max(1, o.generations)),
        static_cast<u64>(std::max(0, o.total_generations))
    );
    u64 last_dg = sgen;
    bool stopped_by_signal = false;
    for (int gi = 0; gi < o.generations; ++gi) {
        if (v71_ppo_stop_requested()) {
            stopped_by_signal = true;
            emit_ppo_done_json(last_dg, r0.ao->step(), "signal", v71_ppo_stop_signal());
            break;
        }
        const int g1 = gi + 1;
        const u64 cur_gen = sgen + static_cast<u64>(gi);
        const u64 dg = cur_gen + 1U;
        last_dg = dg;
        const auto t0 = cli::Clock::now();
        HardwareSampler hw(dg, o.telemetry);
        V71PpoGenMetrics metrics{};
        run_ppo_ddp_generation_parallel(sh, gi, cur_gen, tg, metrics);
        hw.stop();
        const V71PpoWeightDiag ws = wdyn.update(*r0.act, s0);
        metrics.adamw_l2_snr = compute_v71_adamw_momentum_snr(*r0.act, *r0.ao, s0);
        metrics.elapsed_ms = cli::elapsed_ms(t0, cli::Clock::now());
        for (sz k = 0U; k < 4U; ++k) {
            metrics.ent_alpha[k] = double{ent.alpha[k]};
        }
        const bool stop_now = v71_ppo_stop_requested();
        const bool sv = stop_now || (g1 == o.generations) ||
            (o.save_every > 0 && dg % static_cast<u64>(o.save_every) == 0U);
        if (sv) {
            save_m(o.out_path, dg, true);
        }
        maybe_update_ddp_league(o, sh, lstats, dg, save_m);
        emit_ppo_gen_json(metrics, ws, dg, sv);
        if (stop_now) {
            stopped_by_signal = true;
            emit_ppo_done_json(dg, r0.ao->step(), "signal", v71_ppo_stop_signal());
            break;
        }
#ifdef HYDRA3_HAS_BC_RUST
        run_val_bc_ddp(vm.get(), o, sh, {dg, r0.ao->step(), dg});
#endif
        do_eval("tier1_anchor", o.eval_every, o.eval_tier1_blocks, false, dg, "v71/eval/t1");
        do_eval("tier2_audit", o.eval_tier2_every, o.eval_tier2_blocks, false, dg, "v71/eval/t2");
    }
    if (!stopped_by_signal) {
        emit_ppo_done_json(last_dg, r0.ao->step(), "completed", 0);
    }
    return 0;
}

}  // namespace ppo_detail

V71PpoDdpTestSummary run_v71_ppo_ddp_test_generation(
    const V71PpoOptions& opt,
    const mahcu::Tables& tables,
    const V71ModelConfig& cfg,
    int world_size,
    bool use_host_only_comm
) {
    if (world_size < 2) {
        throw std::invalid_argument("run_v71_ppo_ddp_test_generation requires world_size >= 2");
    }
    const ScopedCudaDevice restore_dev;
    const auto wu = static_cast<std::size_t>(world_size);
    std::vector<int> devs(wu, 0);
    if (!use_host_only_comm) {
        std::ranges::iota(devs, 0);
    }
    V71DdpCollective coll;
    if (use_host_only_comm) {
        coll.init_test_host_only(devs);
    } else {
        coll.init(devs);
    }

    std::vector<int> sp_g;
    std::vector<int> lg_g;
    ppo_detail::shard_ppo_games(opt.games, opt.league_frac, opt.crn_group, world_size, sp_g, lg_g);

    V71ModelConfig priv_cfg = cfg;
    priv_cfg.is_priv_critic = true;
    priv_cfg.enable_belief_heads = false;
    const V71ModelConfig* priv_ptr = opt.enable_priv_critic ? &priv_cfg : nullptr;

    V71GrpMarkovTable grp;
    V71CrnEmaState crn_ema{};
    V71AdaptiveEntropyState ent{};
    ent.init_from_options(opt);

    ppo_detail::PpoDdpShared sh{};
    sh.opt = &opt;
    sh.tables = &tables;
    sh.coll = &coll;
    sh.grp = &grp;
    sh.crn_ema = &crn_ema;
    sh.ent = &ent;
    sh.devs = devs;
    ppo_detail::init_all_ranks_parallel(sh, cfg, priv_ptr, sp_g, lg_g);

    ppo_detail::PpoDdpRankState& r0 = *sh.ranks[0];
    r0.act->init_seeded(derive_seed(opt.seed, "v71/ddp/test_act", 0U), r0.train_s);
    ppo_detail::copy_ppo_param_d2d(*r0.anc, *r0.act, r0.train_s);
    ppo_detail::copy_ppo_param_d2d(*r0.ema, *r0.act, r0.train_s);
    if (opt.enable_priv_critic) {
        ppo_detail::warm_priv_from_actor(
            *r0.act,
            *r0.pr[0],
            derive_seed(opt.seed, "v71/ddp/test_priv", 0U),
            r0.train_s
        );
        ppo_detail::copy_ppo_param_d2d(*r0.pr[1], *r0.pr[0], r0.train_s);
    }
    cuda_check(cudaStreamSynchronize(r0.train_s), "ppo ddp test init sync");
    ppo_detail::setup_ppo_ddp_pointers_and_broadcast(sh, 0U, 0U);
    for (std::size_t r = 0U; r < wu; ++r) {
        sh.ranks[r]->pool->register_anchor("anchor_test", sh.ranks[r]->anc.get());
    }

    ppo_detail::V71PpoGenMetrics m{};
    ppo_detail::run_ppo_ddp_generation_parallel(sh, 0, 0U, 4U, m);

    std::vector<const V71PolicyParams*> act_p(wu);
    std::vector<const V71PolicyParams*> ema_p(wu);
    std::vector<const V71PolicyParams*> pr_p(wu, nullptr);
    std::vector<const V71PolicyParams*> pe_p(wu, nullptr);
    for (std::size_t r = 0U; r < wu; ++r) {
        act_p[r] = sh.ranks[r]->act.get();
        ema_p[r] = sh.ranks[r]->ema.get();
        if (sh.ranks[r]->pr[0] != nullptr) {
            pr_p[r] = sh.ranks[r]->pr[0].get();
            pe_p[r] = sh.ranks[r]->pr[1].get();
        }
    }
    V71PpoDdpTestSummary out{};
    out.decisions = m.decisions;
    out.updates = m.updates;
    out.critic_steps = m.critic_steps;
    out.max_actor_weight_diff = ppo_detail::max_param_diff_across_ranks(sh, act_p);
    out.max_ema_weight_diff = ppo_detail::max_param_diff_across_ranks(sh, ema_p);
    if (opt.enable_priv_critic) {
        out.max_priv_weight_diff = ppo_detail::max_param_diff_across_ranks(sh, pr_p);
        out.max_priv_ema_weight_diff = ppo_detail::max_param_diff_across_ranks(sh, pe_p);
    }
    return out;
}

}  // namespace hydra3::v71
