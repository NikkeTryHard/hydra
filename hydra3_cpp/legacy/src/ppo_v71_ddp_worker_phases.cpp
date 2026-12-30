#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/kernels.cuh"
#include "ppo_v71_ddp_state.hpp"
#include "ppo_v71_ddp_worker_internal.hpp"

namespace hydra3::v71::ppo_detail {

namespace {

using sz = std::size_t;
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr auto kD2H = cudaMemcpyDeviceToHost;

struct CriticHookCtx {
    PpoDdpShared* sh = nullptr;
    sz rank_idx = 0U;
    bool is_vrpo = false;
};

void critic_ddp_allreduce_cb(void* raw_ctx, float* /*grad_base*/, sz numel, cudaStream_t /*s*/) {
    auto* hc = static_cast<CriticHookCtx*>(raw_ctx);
    PpoDdpShared& sh = *hc->sh;
    sh.bar->arrive_and_wait();
    if (sh.has_failed()) {
        return;
    }
    if (hc->rank_idx == 0U) {
        sh.coll->allreduce_sum_f32(sh.priv_grad_ptrs, numel, sh.train_streams);
        cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp critic ar restore dev");
    }
    sh.bar->arrive_and_wait();
}

void critic_ddp_split_allreduce_cb(void* raw_ctx, bool detached_only) {
    auto* hc = static_cast<CriticHookCtx*>(raw_ctx);
    PpoDdpShared& sh = *hc->sh;
    sh.bar->arrive_and_wait();
    if (sh.has_failed()) {
        return;
    }
    if (hc->rank_idx == 0U) {
        const V71DdpStagePlan& plan = sh.priv_stage_plan;
        if (detached_only) {
            const V71DdpBucketSpan& sp = plan.buckets[0][0];
            const std::array<V71DdpBucketSpec, 1U> spec{{{sp.off_elems, sp.numel}}};
            sh.coll->allreduce_bucket_sum_f32(sh.priv_grad_ptrs, spec, sh.train_streams);
            cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp priv det ar restore dev");
        } else {
            const sz world = sh.ranks.size();
            for (int k = 0; k < plan.num_stages; ++k) {
                const auto ku = static_cast<sz>(k);
                for (sz r = 0U; r < world; ++r) {
                    cuda_check(cudaSetDevice(sh.devs[r]), "ppo ddp priv split wait dev");
                    cuda_check(
                        cudaStreamWaitEvent(sh.nccl_streams[r], sh.ranks[r]->ev_stage[0][ku], 0U),
                        "ppo ddp priv split wait stage"
                    );
                }
                const int n_sp = plan.bucket_spans[ku];
                std::array<V71DdpBucketSpec, 2U> specs{};
                for (int j = 0; j < n_sp; ++j) {
                    const auto ju = static_cast<sz>(j);
                    specs[ju] = {plan.buckets[ku][ju].off_elems, plan.buckets[ku][ju].numel};
                }
                sh.coll->allreduce_bucket_sum_f32(
                    sh.priv_grad_ptrs,
                    std::span<const V71DdpBucketSpec>(specs.data(), static_cast<sz>(n_sp)),
                    sh.nccl_streams
                );
            }
            for (sz r = 0U; r < world; ++r) {
                cuda_check(cudaSetDevice(sh.devs[r]), "ppo ddp priv split rec dev");
                cuda_check(
                    cudaEventRecord(sh.ranks[r]->ev_ar_done[0], sh.nccl_streams[r]),
                    "ppo ddp priv split rec ar_done"
                );
            }
            cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp priv split restore dev");
        }
    }
    sh.bar->arrive_and_wait();
}

void broadcast_critic_asym_heal_r0(PpoDdpShared& sh, int bcast_root, bool is_vrpo) {
    const sz world = sh.ranks.size();
    if (is_vrpo) {
        if (sh.ranks[0]->vrpo == nullptr) {
            return;
        }
        const sz vr_bytes = sh.ranks[0]->vrpo->total_numel() * sizeof(float);
        std::vector<void*> vr_m(world);
        std::vector<void*> vr_v(world);
        for (sz r = 0U; r < world; ++r) {
            vr_m[r] = sh.ranks[r]->vrpo->opt_m_base();
            vr_v[r] = sh.ranks[r]->vrpo->opt_v_base();
        }
        sh.coll->broadcast_bytes(sh.vrpo_param_ptrs, vr_bytes, bcast_root, sh.train_streams);
        sh.coll->broadcast_bytes(sh.vrpo_ema_ptrs, vr_bytes, bcast_root, sh.train_streams);
        sh.coll->broadcast_bytes(vr_m, vr_bytes, bcast_root, sh.train_streams);
        sh.coll->broadcast_bytes(vr_v, vr_bytes, bcast_root, sh.train_streams);
        for (const auto& rp : sh.ranks) {
            cuda_check(cudaSetDevice(rp->dev_id), "ppo ddp vrpo nf heal sync dev");
            cuda_check(cudaStreamSynchronize(rp->train_s), "ppo ddp vrpo nf heal sync");
        }
        cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp vrpo nf heal restore r0");
        return;
    }
    if (sh.ranks[0]->pr[0] == nullptr || sh.ranks[0]->po == nullptr) {
        return;
    }
    const sz priv_bytes = sh.ranks[0]->pr[0]->total_numel() * sizeof(float);
    std::vector<void*> po_m(world);
    std::vector<void*> po_v(world);
    for (sz r = 0U; r < world; ++r) {
        po_m[r] = sh.ranks[r]->po->m_base();
        po_v[r] = sh.ranks[r]->po->v_base();
    }
    sh.coll->broadcast_bytes(sh.priv_f32_ptrs, priv_bytes, bcast_root, sh.train_streams);
    sh.coll->broadcast_bytes(po_m, priv_bytes, bcast_root, sh.train_streams);
    sh.coll->broadcast_bytes(po_v, priv_bytes, bcast_root, sh.train_streams);
    for (const auto& rp : sh.ranks) {
        cuda_check(cudaSetDevice(rp->dev_id), "ppo ddp critic nf heal dev");
        if (rp->pr[0]->precision() == PrecisionMode::Bf16Sr) {
            rp->pr[0]->sync_bf16_from_f32(false, 0ULL, 0U, rp->train_s);
        }
        cuda_check(cudaStreamSynchronize(rp->train_s), "ppo ddp critic nf heal sync");
    }
    cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp critic nf heal restore r0");
}

bool critic_ddp_any_nf_cb(void* raw_ctx, bool local_nf) {
    auto* hc = static_cast<CriticHookCtx*>(raw_ctx);
    PpoDdpShared& sh = *hc->sh;
    sh.critic_nf_flags[hc->rank_idx] = local_nf;
    sh.bar->arrive_and_wait();
    if (sh.has_failed()) {
        return true;
    }
    if (hc->rank_idx == 0U) {
        bool any_nf = false;
        bool all_nf = true;
        int skip_root = -1;
        for (sz r = 0U; r < sh.critic_nf_flags.size(); ++r) {
            if (sh.critic_nf_flags[r]) {
                any_nf = true;
                if (skip_root < 0) {
                    skip_root = static_cast<int>(r);
                }
            } else {
                all_nf = false;
            }
        }
        sh.critic_step_any_nf = any_nf;
        if (any_nf) {
            sh.gen_had_nf_skip = true;
        }
        // Only on a rare asymmetric step (any_nf && !all_nf) have finite ranks mutated weights
        // and Adam moments m/v while skipping rank(s) preserved clean pre-step state. Immediately
        // broadcast weights + moments from a skipping rank before step st + 1 so ranks stay locked.
        if (any_nf && !all_nf && skip_root >= 0) {
            broadcast_critic_asym_heal_r0(sh, skip_root, hc->is_vrpo);
        }
    }
    sh.bar->arrive_and_wait();
    return sh.critic_step_any_nf;
}

void vrpo_ddp_allreduce_cb(void* raw_ctx, float* /*grad_base*/, sz numel, cudaStream_t /*s*/) {
    auto* hc = static_cast<CriticHookCtx*>(raw_ctx);
    PpoDdpShared& sh = *hc->sh;
    sh.bar->arrive_and_wait();
    if (sh.has_failed()) {
        return;
    }
    if (hc->rank_idx == 0U) {
        sh.coll->allreduce_sum_f32(sh.vrpo_grad_ptrs, numel, sh.train_streams);
        cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp vrpo ar restore dev");
    }
    sh.bar->arrive_and_wait();
}

}  // namespace

void rank_phase_rollout_and_ref_kl(PpoDdpShared& sh, sz r_idx) {
    PpoDdpRankState& me = *sh.ranks[r_idx];
    const V71PpoOptions& o = *sh.opt;
    const u64 gs = sh.gen_seed;
    const auto ru = static_cast<u64>(r_idx);
    const auto* pr_roll = (me.pr[1] != nullptr) ? me.pr[1].get() : me.pr[0].get();
    me.gen_cand_ov = 0U;
    me.gen_arch_ov = 0U;
    me.lg_obs.clear();
    me.arch.reset_cursors(me.train_s);
    if (me.sp_g > 0) {
        std::vector<u64> lsd(static_cast<sz>(me.sp_g));
        const u64 rgs = derive_seed(gs, "v71/sp/rank", ru);
        cli::fill_generation_seeds(lsd, rgs, "v71/sp", o.crn_group);
        const u64 s0 = derive_seed(rgs, "v71/sp/act", 0U);
        me.gen_cand_ov += me.sp_col
                              ->collect_self_play(
                                  *me.sp_b,
                                  *me.act,
                                  *me.runner,
                                  me.arch,
                                  lsd.data(),
                                  s0,
                                  o.temperature,
                                  pr_roll,
                                  me.train_s
                              )
                              .cand_overflows;
    }
    if (me.lg_g > 0) {
        const u64 rgs = derive_seed(gs, "v71/pfsp/rank", ru);
        const u64 s0 = derive_seed(rgs, "v71/pfsp", 0U);
        const u64 s1 = derive_seed(rgs, "v71/lg/act", 0U);
        const auto ch = me.pool->sample_sub_cohorts(me.lg_g, o.league_sub_cohorts, s0, me.train_s);
        const auto r = me.lg_col->collect_pfsp_cohorts(
            *sh.tables,
            *me.act,
            *me.runner,
            me.arch,
            ch,
            s1,
            o.temperature,
            me.sp_g,
            pr_roll,
            me.train_s
        );
        me.gen_cand_ov += r.cand_overflows;
        for (sz k = 0U; k < ch.size() && k < kPfspMaxSubCohorts; ++k) {
            if (r.sub_games[k] > 0) {
                me.lg_obs.push_back({ch[k].opp_name, r.sub_games[k], r.sub_focal_mean_rank[k]});
            }
        }
    }
    cp_ddp_s(me.h_u32_pin[0]->data(), me.arch.d_cursors, 16U, kD2H, me.train_s);
    cuda_check(cudaStreamSynchronize(me.train_s), "ppo ddp cur sync");
    me.gen_n_dec = std::min(me.h_u32_pin[0]->data()[0], me.arch.cap_dec);
    me.gen_arch_ov = me.h_u32_pin[0]->data()[3];

    // Overlap faster ranks' ref-logp and GRP advantage compute with the slowest rank's rollout
    // tail (neither reads sh.common_n_dec or mutates shared GRP/CRN/PFSP state).
    if (me.gen_n_dec > 0U) {
        const auto nd = static_cast<sz>(me.gen_n_dec);
        if (!sh.critic_only && (sh.ph.kl_bc > 0.0F || sh.ph.kl_ema > 0.0F)) {
            u8* const h_lc = me.h_lc_pin->data();
            cp_ddp_s(h_lc, me.arch.legal_count, nd, kD2H, me.train_s);
            cuda_check(cudaStreamSynchronize(me.train_s), "ppo ddp ref lc sync");
            if (sh.ph.kl_bc > 0.0F && sh.ph.kl_ema > 0.0F) {
                me.sp_col->compute_ref_cand_logp_pair(
                    *me.anc,
                    me.arch.anchor_cand_logp,
                    *me.ema,
                    me.arch.ema_cand_logp,
                    *me.runner,
                    me.arch,
                    me.gen_n_dec,
                    me.train_s,
                    h_lc
                );
            } else if (sh.ph.kl_bc > 0.0F) {
                me.sp_col->compute_ref_cand_logp(
                    *me.anc,
                    *me.runner,
                    me.arch,
                    me.gen_n_dec,
                    me.arch.anchor_cand_logp,
                    me.train_s,
                    h_lc
                );
            } else {
                me.sp_col->compute_ref_cand_logp(
                    *me.ema,
                    *me.runner,
                    me.arch,
                    me.gen_n_dec,
                    me.arch.ema_cand_logp,
                    me.train_s,
                    h_lc
                );
            }
        }
        const V71PpoGrpContext gctx{
            sh.opt,
            sh.grp,
            &me.arch,
            &me.gv,
            me.perm,
            &me.grp_scratch,
            me.train_s,
            me.sp_g,
            me.lg_g,
            me.ccap
        };
        me.gen_has_grp = run_ppo_adv_and_critic_diag_rank(
            gctx,
            nd,
            sh.done_gen,
            sh.ph,
            sh.crn_ema,
            me.h_u8,
            me.h_f,
            me.adv_stats
        );
        if (o.enable_vrpo && me.vrpo != nullptr) {
            const float bw = compute_vrpo_blend_weight(o, sh.done_gen, sh.critic_only);
            me.vrpo->compute_adv_and_blend(
                me.arch,
                me.gen_n_dec,
                me.sp_g + me.lg_g,
                o,
                sh.ph,
                bw,
                me.vrpo_diag,
                me.train_s
            );
        }
    } else {
        me.gen_has_grp = false;
        me.adv_stats = {};
        me.vrpo_diag = {};
    }

    sh.bar->arrive_and_wait();
    if (sh.has_failed()) {
        return;
    }
    if (r_idx == 0U) {
        V71PpoGenMetrics& out = *sh.cur_metrics;
        u32 min_dec = std::numeric_limits<u32>::max();
        for (const auto& rp : sh.ranks) {
            out.decisions += rp->gen_n_dec;
            out.cand_cap_overflow_dec += rp->gen_cand_ov;
            out.archive_overflow += rp->gen_arch_ov;
            min_dec = std::min(min_dec, rp->gen_n_dec);
            for (const auto& obs : rp->lg_obs) {
                for (const auto& dst : sh.ranks) {
                    dst->pool->record_cohort_result(obs.opp_name, obs.games, obs.mean_rank);
                }
            }
        }
        out.pfsp_pool_size = sh.ranks[0]->pool->size();
        sh.common_n_dec = (min_dec == std::numeric_limits<u32>::max()) ? 0U : min_dec;
        sh.gen_skip_empty = (sh.common_n_dec == 0U);
        if (!sh.gen_skip_empty) {
            std::vector<V71PpoAdvRankStats> all_stats;
            all_stats.reserve(sh.ranks.size());
            bool hg_all = true;
            for (const auto& rp : sh.ranks) {
                all_stats.push_back(rp->adv_stats);
                hg_all = hg_all && rp->gen_has_grp;
            }
            sh.gen_has_grp = hg_all;
            finalize_ppo_adv_ddp_stats(
                *sh.grp,
                sh.done_gen,
                o.grp_refresh_every,
                sh.crn_ema,
                all_stats,
                out
            );
        }
    }
    sh.bar->arrive_and_wait();
}

void rank_phase_critic_fifo(PpoDdpShared& sh, sz r_idx) {
    PpoDdpRankState& me = *sh.ranks[r_idx];
    if (me.pr[0] == nullptr || me.pr[1] == nullptr || me.po == nullptr || me.cfifo == nullptr) {
        return;
    }
    const auto nd = static_cast<sz>(me.gen_n_dec);
    me.cfifo->push_from_archive(
        me.arch,
        me.gen_n_dec,
        me.h_u8.data() + nd * 3U,
        me.h_f.data() + nd * 8U,
        me.train_s
    );
    me.fifo_samples = me.cfifo->total_samples();

    sh.bar->arrive_and_wait();
    if (sh.has_failed()) {
        return;
    }
    if (r_idx == 0U) {
        const V71PpoOptions& o = *sh.opt;
        const int world = static_cast<int>(sh.ranks.size());
        sz gtot = 0U;
        sz mtot = std::numeric_limits<sz>::max();
        for (const auto& rp : sh.ranks) {
            gtot += rp->fifo_samples;
            mtot = std::min(mtot, rp->fifo_samples);
        }
        sh.critic_global_samples = gtot;
        if (mtot == 0U || mtot == std::numeric_limits<sz>::max() || o.critic_steps_per_gen <= 0) {
            sh.critic_forced_pb = 0;
            sh.critic_forced_steps = 0;
        } else {
            const int pref = (me.tws->max_batch >= 512 && o.minibatch >= 512) ? 512 : 256;
            const int cap = std::min({std::max(1, o.minibatch), me.tws->max_batch, pref});
            const auto pb = static_cast<int>(std::min<sz>(static_cast<sz>(cap), mtot));
            const auto pbu = static_cast<sz>(pb);
            const auto w_u = static_cast<sz>(world);
            const int tst = std::max(1, static_cast<int>((gtot + pbu * w_u - 1U) / (pbu * w_u)));
            sh.critic_forced_pb = pb;
            sh.critic_forced_steps =
                (gtot < 4096U) ? std::min(o.critic_steps_per_gen, tst) : o.critic_steps_per_gen;
        }
    }
    sh.bar->arrive_and_wait();
    if (sh.has_failed() || sh.critic_forced_steps <= 0) {
        return;
    }

    CriticHookCtx hctx{&sh, r_idx, false};
    const bool use_priv_split = sh.all_h100 && (sh.priv_stage_plan.num_stages > 1);
    const V71CriticDdpHook hook{
        static_cast<int>(sh.ranks.size()),
        static_cast<int>(r_idx),
        sh.critic_global_samples,
        sh.critic_forced_steps,
        sh.critic_forced_pb,
        0,
        &hctx,
        &critic_ddp_allreduce_cb,
        &critic_ddp_any_nf_cb,
        use_priv_split ? &sh.priv_stage_plan : nullptr,
        use_priv_split ? me.ev_stage[0].data() : nullptr,
        use_priv_split ? me.ev_ar_done[0] : nullptr,
        use_priv_split ? &critic_ddp_split_allreduce_cb : nullptr
    };
    me.critic_diag = me.cfifo->train_generation(
        *sh.opt,
        sh.ph,
        sh.done_gen,
        sh.total_gens,
        sh.gen_seed,
        *me.pr[0],
        *me.pr[1],
        *me.po,
        *me.trainer,
        *me.tws,
        me.train_s,
        &hook
    );

    sh.bar->arrive_and_wait();
    if (sh.has_failed()) {
        return;
    }
    if (r_idx == 0U) {
        V71PpoGenMetrics& out = *sh.cur_metrics;
        out.critic_steps = static_cast<u64>(sh.ranks[0]->critic_diag.steps_completed);
        out.critic_skips = static_cast<u64>(sh.ranks[0]->critic_diag.nonfinite_skips);
        double ce_sum = 0.0;
        double hl_sum = 0.0;
        for (const auto& rp : sh.ranks) {
            ce_sum += rp->critic_diag.mean_ce_loss;
            hl_sum += rp->critic_diag.mean_hl_loss;
        }
        const auto wd = static_cast<double>(sh.ranks.size());
        out.critic_ce_loss = ce_sum / wd;
        out.critic_hl_loss = hl_sum / wd;
    }
    sh.bar->arrive_and_wait();
}

void rank_phase_vrpo_train(PpoDdpShared& sh, sz r_idx) {
    PpoDdpRankState& me = *sh.ranks[r_idx];
    const V71PpoOptions& o = *sh.opt;
    if (!o.enable_vrpo || me.vrpo == nullptr) {
        return;
    }
    CriticHookCtx hctx{&sh, r_idx, true};
    const V71VrpoDdpHook hook{
        &hctx,
        &vrpo_ddp_allreduce_cb,
        &critic_ddp_any_nf_cb,
        static_cast<int>(sh.ranks.size()),
    };
    me.vrpo
        ->train_gen(me.arch, me.gen_n_dec, o, sh.ph, sh.gen_seed, &hook, me.vrpo_diag, me.train_s);
    sh.bar->arrive_and_wait();
    if (sh.has_failed()) {
        return;
    }
    if (r_idx == 0U) {
        V71PpoGenMetrics& out = *sh.cur_metrics;
        out.vrpo_enabled = true;
        out.vrpo_blend = me.vrpo_diag.blend_weight;
        out.vrpo_q_steps = me.vrpo_diag.q_steps;
        double ls = 0.0;
        double gn = 0.0;
        double ast = 0.0;
        double qam = 0.0;
        for (const auto& rp : sh.ranks) {
            ls += rp->vrpo_diag.q_loss;
            gn += rp->vrpo_diag.q_grad_norm;
            ast += rp->vrpo_diag.adv_std;
            qam += rp->vrpo_diag.q_adv_mean;
        }
        const auto wd = static_cast<double>(sh.ranks.size());
        out.vrpo_q_loss = ls / wd;
        out.vrpo_q_grad_norm = gn / wd;
        out.vrpo_adv_std = ast / wd;
        out.vrpo_q_adv_mean = qam / wd;
    }
    sh.bar->arrive_and_wait();
}

}  // namespace hydra3::v71::ppo_detail
