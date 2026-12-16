#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/build_info.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/telemetry.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/rl_state.hpp"
#include "v71_host_common.hpp"
#include "v71_ppo_eval_helpers.hpp"
#include "v71_ppo_internal.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::v71 {

namespace {

using O = V71PpoOptions;
using PP = V71PolicyParams;
using Run = V71PolicyRunner;
using GM = V71GrpMarkovTable;
using sz = std::size_t;
using u64 = std::uint64_t;
using U3 = std::array<u64, 3>;
using Path = std::filesystem::path;
using ppo_detail::PpoEvalBestState;
using ppo_detail::PpoEvalTierSpec;
using ppo_detail::PpoWeightDyn;
using ppo_detail::V71PpoGenMetrics;
using ppo_detail::V71PpoStepRefs;
using ppo_detail::V71PpoStepRunner;
using ppo_detail::V71PpoWeightDiag;
using std::tie;
using std::tuple;

void del_stream(cudaStream_t s) noexcept {
    (void)cudaStreamSynchronize(s);
    (void)cudaStreamDestroy(s);
}

#ifdef HYDRA3_HAS_BC_RUST
void run_val_bc(
    const H3BcManifest* m,
    const O& o,
    const PP& a,
    Run& r,
    const U3& g,
    cudaStream_t s
) {
    const bool ev = o.val_bc_every > 0 && g[2] % static_cast<u64>(o.val_bc_every) == 0U;
    if (m == nullptr || !(g[2] == 0U ? o.eval_at_start : ev)) {
        return;
    }
    V71BcOptions vo{};
    tie(vo.assets_dir, vo.eval_precision, vo.seed, vo.val_decisions) =
        tuple{o.tables_dir, o.eval_precision, o.seed, 65536U};
    const auto vr = run_v71_bc_validation_mjai(m, a, r, vo, s);
    ppo_detail::emit_ppo_val_bc_json(g[0], g[1], vr);
}
#endif

struct PpoEvalTracker {
    PpoEvalBestState best{};
    std::unique_ptr<PP> pbest;
};

template <class SaveFn>
void run_ppo_eval_tier(
    const V71PpoOptions& o,
    const mahcu::Tables& tbv,
    const PP& act,
    const PP& eval_ref,
    const V71OptimState& ao,
    Run& run,
    cudaStream_t raw_s,
    PpoEvalTracker& trk,
    const SaveFn& save_m,
    const PpoEvalTierSpec& sp
) {
    auto eval_pair = [&](bool cand_is_best, bool ref_is_best, const char* tg2, u64 k) {
        const PP& cand = cand_is_best ? *trk.pbest : act;
        const PP& ref = ref_is_best ? *trk.pbest : eval_ref;
        return evaluate_v71_paired_gpu(
            tbv,
            cand,
            ref,
            run,
            sp.blocks,
            derive_seed(o.seed, tg2, k),
            o.eval_precision,
            o.eval_cohort_blocks,
            raw_s
        );
    };
    auto on_promote = [&](u64 dg) {
        trk.pbest = ppo_detail::clone_ppo_param(act, raw_s);
        if (!o.best_out.empty()) {
            save_m(o.best_out, dg, true);
        }
    };
    ppo_detail::run_ppo_eval_tier_common(ao.step(), trk.best, sp, eval_pair, on_promote);
}

void init_ppo_league_pool(
    V71PfspPool& pl,
    const V71PpoOptions& o,
    const PP* anc,
    const Path& lstats
) {
    pl.set_no_anchor_slot(o.pfsp_no_anchor_slot);
    if (!o.pfsp_no_anchor_slot) {
        pl.register_anchor(o.anchor_ckpt.empty() ? o.init_path : o.anchor_ckpt, anc);
    }
    pl.scan_directory();
    if (!o.opponent_weights_json.empty()) {
        pl.load_opponent_weights_json(o.opponent_weights_json);
    }
    pl.load_stats_json(lstats);
}

template <class SaveFn>
void maybe_update_ppo_league(
    const V71PpoOptions& o,
    V71PfspPool& pl,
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
        pl.register_snapshot(spp, dg, is_ms);
        pl.save_stats_json(lstats);
    }
    if (!o.league_dir.empty() && o.league_rescan_every > 0 &&
        dg % static_cast<u64>(o.league_rescan_every) == 0U) {
        pl.scan_directory();
    }
}

}  // namespace

int cmd_ppo_v71(const std::vector<std::string>& args) {
    const V71PpoOptions o = parse_v71_ppo_options(args);
    if (o.init_path.empty() || o.out_path.empty()) {
        throw std::invalid_argument("v7.1 ppo requires --init and --out checkpoints");
    }
    if (o.chord_coef > 0.0F) {
        throw std::invalid_argument(
            "--chord-coef > 0 is not yet implemented in v7.1 PPO (would be a silent no-op)"
        );
    }
    if (o.num_gpus > 1) {
        return ppo_detail::cmd_ppo_v71_ddp(o);
    }
    ppo_detail::reset_v71_ppo_stop_flag();
    ppo_detail::install_v71_ppo_signal_handlers();
    const mahcu::TableSet tb = cli::load_mahcu_tables(o.tables_dir);
    cudaStream_t raw_s = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&raw_s, cudaStreamNonBlocking), "ppo stream");
    const std::unique_ptr<CUstream_st, decltype(&del_stream)> sg(raw_s, &del_stream);
    const V71CheckpointMeta imeta = read_v71_checkpoint_meta(o.init_path);
    const u64 sgen = (o.reset_opt || !imeta.bc_state_json.empty()) ? 0ULL : imeta.updates;
    const std::string isha = compute_file_sha256(o.init_path);
    const std::string asha = o.anchor_ckpt.empty() ? isha : compute_file_sha256(o.anchor_ckpt);
    PP act(imeta.config, o.precision);
    V71OptimState ao(act);
    load_v71_checkpoint(o.init_path, act, o.reset_opt ? nullptr : &ao, nullptr, raw_s);
    auto ld = [&](const Path& p, bool ok) {
        return ok ? load_v71_checkpoint_new(p, o.precision, nullptr, raw_s)
                  : ppo_detail::clone_ppo_param(act, raw_s);
    };
    auto anc = ld(o.anchor_ckpt, !o.anchor_ckpt.empty());
    auto eval_ref_own =
        !o.eval_ref_ckpt.empty() ? ld(o.eval_ref_ckpt, true) : std::unique_ptr<PP>{};
    const PP& eval_ref = eval_ref_own ? *eval_ref_own : *anc;
    auto ema = ppo_detail::clone_ppo_param(act, raw_s);
    std::array<std::unique_ptr<PP>, 2> pr{};
    std::unique_ptr<V71OptimState> po;
    if (o.enable_priv_critic) {
        V71ModelConfig pc = act.config();
        tie(pc.is_priv_critic, pc.enable_belief_heads) = tuple{true, false};
        pr[0] = std::make_unique<PP>(pc, o.precision);
        ppo_detail::warm_priv_from_actor(act, *pr[0], derive_seed(o.seed, "v71/priv", 0U), raw_s);
        pr[1] = ppo_detail::clone_ppo_param(*pr[0], raw_s);
        po = std::make_unique<V71OptimState>(*pr[0]);
    }
    std::vector<int> sp_vec;
    std::vector<int> lg_vec;
    ppo_detail::shard_ppo_games(o.games, o.league_frac, o.crn_group, 1, sp_vec, lg_vec);
    const int sp = sp_vec[0];
    const int lg = lg_vec[0];
    std::unique_ptr<V71VrpoQHeadTrainer> vrpo;
    if (o.enable_vrpo) {
        const auto cd_vrpo = static_cast<std::uint32_t>(std::max(4096, sp * 1024 + lg * 256));
        vrpo = std::make_unique<V71VrpoQHeadTrainer>(
            o.vrpo_rank,
            cd_vrpo,
            cd_vrpo * 14U,
            derive_seed(o.seed, "v71/vrpo", 0U),
            raw_s
        );
    }
    // Syncs `raw_s` before po/pr/ema/anc/ao/act destroy if setup throws before `final_sync`.
    const StreamSyncGuard setup_sync(raw_s);
    V71CrnEmaState crn_ema{};
    V71AdaptiveEntropyState ent{};
    ent.init_from_options(o);
    V71CriticReplayFifo cfifo(o.critic_replay_gens);
    const V71PpoCompanionRefs crefs{
        ema.get(),
        pr[0].get(),
        pr[1].get(),
        po.get(),
        &crn_ema,
        o.adaptive_entropy ? &ent : nullptr,
        vrpo.get(),
    };
    (void)load_v71_ppo_companions(o.init_path, crefs, o.reset_opt, raw_s, imeta.updates);
    GM grp;
    if (!o.grp_path.empty()) {
        grp.load_h3grp1(o.grp_path);
    }
    const Path lstats = o.league_dir.empty() ? Path{} : (o.league_dir / "league_stats.json");
    V71PfspPool pl(o.league_dir, o.precision);
    init_ppo_league_pool(pl, o, anc.get(), lstats);
    Run run(query_device_profile().cublas_ws_bytes);
    const V71PpoStepRefs step_refs{
        &act,
        anc.get(),
        ema.get(),
        pr[0].get(),
        pr[1].get(),
        &ao,
        po.get(),
        &grp,
        &pl,
        &run,
        &crn_ema,
        &ent,
        &cfifo,
        vrpo.get(),
    };
    V71PpoStepRunner step_runner(o, tb.view, raw_s, sp, lg, step_refs);

    V71CheckpointMeta bm =
        ppo_detail::build_ppo_base_meta(o, imeta, act.config(), sgen, isha, asha);
    PpoWeightDyn wdyn;
    ppo_detail::emit_ppo_start_json(
        o,
        bm,
        act.total_numel(),
        wdyn.init(act, raw_s),
        sgen,
        ao.step()
    );
    auto save_m = [&](const Path& p, u64 dg, bool ho) {
        tie(bm.updates, bm.opt_step, bm.has_optimizer) = tuple{dg, ao.step(), ho};
        // Commit companions FIRST and main checkpoint LAST so latest.safetensors is an atomic barrier.
        if (ho) {
            save_v71_ppo_companions(p, crefs, bm, raw_s);
            if (!o.league_readonly) {
                pl.save_stats_json(lstats);
            }
        }
        save_v71_checkpoint(p, act, ho ? &ao : nullptr, bm, raw_s);
    };
    const bool loaded_best = !o.best_out.empty() && is_v71_checkpoint(o.best_out);
    PpoEvalTracker ev_trk{{-1.0e30, loaded_best, !loaded_best}, ld(o.best_out, loaded_best)};
    // Declared AFTER all device-owning objects so `raw_s` ALWAYS syncs before any GpuArena /
    // CublasLtContext destructor runs on normal return or exception unwind.
    const StreamSyncGuard final_sync(raw_s);
    auto do_eval =
        [&](std::string_view tr, int en, int blk, bool is_start, u64 dg, const char* tag) {
            run_ppo_eval_tier(
                o,
                tb.view,
                act,
                eval_ref,
                ao,
                run,
                raw_s,
                ev_trk,
                save_m,
                {tr, en, blk, is_start, dg, tag}
            );
        };
#ifdef HYDRA3_HAS_BC_RUST
    const auto vm = ppo_detail::open_ppo_val_bc_manifest(o);
    run_val_bc(vm.get(), o, act, run, {sgen, ao.step(), 0U}, raw_s);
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
        if (ppo_detail::v71_ppo_stop_requested()) {
            stopped_by_signal = true;
            ppo_detail::emit_ppo_done_json(
                last_dg,
                ao.step(),
                "signal",
                ppo_detail::v71_ppo_stop_signal()
            );
            break;
        }
        const int g1 = gi + 1;
        const u64 cur_gen = sgen + static_cast<u64>(gi);
        const u64 dg = cur_gen + 1U;
        last_dg = dg;
        const auto t0 = cli::Clock::now();
        HardwareSampler hw(dg, o.telemetry);
        V71PpoGenMetrics metrics{};
        step_runner.run_generation(gi, cur_gen, tg, metrics);
        hw.stop();
        const V71PpoWeightDiag ws = wdyn.update(act, raw_s);
        metrics.adamw_l2_snr = compute_v71_adamw_momentum_snr(act, ao, raw_s);
        metrics.elapsed_ms = cli::elapsed_ms(t0, cli::Clock::now());
        for (sz k = 0U; k < 4U; ++k) {
            metrics.ent_alpha[k] = double{ent.alpha[k]};
        }
        const bool stop_now = ppo_detail::v71_ppo_stop_requested();
        const bool sv = stop_now || (g1 == o.generations) ||
            (o.save_every > 0 && dg % static_cast<u64>(o.save_every) == 0U);
        if (sv) {
            save_m(o.out_path, dg, true);
        }
        maybe_update_ppo_league(o, pl, lstats, dg, save_m);
        ppo_detail::emit_ppo_gen_json(metrics, ws, dg, sv);
        if (stop_now) {
            stopped_by_signal = true;
            ppo_detail::emit_ppo_done_json(
                dg,
                ao.step(),
                "signal",
                ppo_detail::v71_ppo_stop_signal()
            );
            break;
        }
#ifdef HYDRA3_HAS_BC_RUST
        run_val_bc(vm.get(), o, act, run, {dg, ao.step(), dg}, raw_s);
#endif
        do_eval("tier1_anchor", o.eval_every, o.eval_tier1_blocks, false, dg, "v71/eval/t1");
        do_eval("tier2_audit", o.eval_tier2_every, o.eval_tier2_blocks, false, dg, "v71/eval/t2");
    }
    if (!stopped_by_signal) {
        ppo_detail::emit_ppo_done_json(last_dg, ao.step(), "completed", 0);
    }
    return 0;
}

}  // namespace hydra3::v71
