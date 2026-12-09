#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"
#include "ppo_v71_ddp_state.hpp"

namespace hydra3::v71::ppo_detail {

namespace {

using sz = std::size_t;
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using FI = V71ForwardInputs;
using BC = kernels::BeliefV71Config;
using P4 = std::array<float, 4>;
using std::tie;
using std::tuple;

constexpr auto kD2H = cudaMemcpyDeviceToHost;
constexpr auto kH2D = cudaMemcpyHostToDevice;
constexpr auto kD2D = cudaMemcpyDeviceToDevice;

template <class... Ts>
void reserve_or_bind(ArenaPlanner& p, GpuArena& a, sz n, bool bind, Ts*&... qs) {
    if (n > 0U) {
        ((qs = bind ? a.at<Ts>(p.reserve<Ts>(n, 64U)) : (void(p.reserve<Ts>(n, 64U)), qs)), ...);
    }
}

void cp_s(void* d, const void* src, sz n, cudaMemcpyKind k, cudaStream_t s) {
    if (n > 0U) {
        cuda_check(cudaMemcpyAsync(d, src, n, k, s), "ppo ddp memcpy");
    }
}

[[nodiscard]] int select_ddp_cand_bucket(int b, int tc, int ccap) noexcept {
    const auto b64 = static_cast<std::int64_t>(b);
    const auto cap64 = static_cast<std::int64_t>(ccap);
    const std::array<int, 3U> kBuckets{
        static_cast<int>(std::min<std::int64_t>(b64 * 10, cap64)),
        static_cast<int>(std::min<std::int64_t>(b64 * 12, cap64)),
        static_cast<int>(std::min<std::int64_t>(b64 * 16, cap64)),
    };
    for (const int c : kBuckets) {
        if (c >= tc && c > 0) {
            return c;
        }
    }
    return ccap;
}

void enqueue_actor_allreduce(PpoDdpShared& sh, sz slot, bool use_split) {
    const sz world = sh.ranks.size();
    if (!use_split) {
        sh.coll->allreduce_sum_f32(
            sh.act_grad_ptrs,
            sh.ranks[0]->act->total_numel(),
            sh.train_streams
        );
        cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp restore r0 dev");
        return;
    }
    const V71DdpStagePlan& plan = sh.stage_plan;
    for (int k = 0; k < plan.num_stages; ++k) {
        const auto ku = static_cast<sz>(k);
        for (sz r = 0U; r < world; ++r) {
            cuda_check(cudaSetDevice(sh.devs[r]), "ppo ddp split wait dev");
            cuda_check(
                cudaStreamWaitEvent(sh.nccl_streams[r], sh.ranks[r]->ev_stage[slot][ku], 0U),
                "ppo ddp split wait stage"
            );
        }
        const int n_sp = plan.bucket_spans[ku];
        std::array<V71DdpBucketSpec, 2U> specs{};
        for (int j = 0; j < n_sp; ++j) {
            const auto ju = static_cast<sz>(j);
            specs[ju] = {plan.buckets[ku][ju].off_elems, plan.buckets[ku][ju].numel};
        }
        sh.coll->allreduce_bucket_sum_f32(
            sh.act_grad_ptrs,
            std::span<const V71DdpBucketSpec>(specs.data(), static_cast<sz>(n_sp)),
            sh.nccl_streams
        );
    }
    for (sz r = 0U; r < world; ++r) {
        cuda_check(cudaSetDevice(sh.devs[r]), "ppo ddp split rec dev");
        cuda_check(
            cudaEventRecord(sh.ranks[r]->ev_ar_done[slot], sh.nccl_streams[r]),
            "ppo ddp split rec ar_done"
        );
    }
    cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp restore r0 dev after split");
}

struct CriticHookCtx {
    PpoDdpShared* sh = nullptr;
    sz rank_idx = 0U;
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

bool critic_ddp_any_nf_cb(void* raw_ctx, bool local_nf) {
    auto* hc = static_cast<CriticHookCtx*>(raw_ctx);
    PpoDdpShared& sh = *hc->sh;
    sh.critic_nf_flags[hc->rank_idx] = local_nf;
    sh.bar->arrive_and_wait();
    if (hc->rank_idx == 0U) {
        sh.critic_step_any_nf = std::ranges::any_of(sh.critic_nf_flags, [](bool v) noexcept {
            return v;
        });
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
    cp_s(me.h_u32_pin[0]->data(), me.arch.d_cursors, 16U, kD2H, me.train_s);
    cuda_check(cudaStreamSynchronize(me.train_s), "ppo ddp cur sync");
    me.gen_n_dec = std::min(me.h_u32_pin[0]->data()[0], me.arch.cap_dec);
    me.gen_arch_ov = me.h_u32_pin[0]->data()[3];

    // Overlap faster ranks' ref-logp and GRP advantage compute with the slowest rank's rollout
    // tail (neither reads sh.common_n_dec or mutates shared GRP/CRN/PFSP state).
    if (me.gen_n_dec > 0U) {
        const auto nd = static_cast<sz>(me.gen_n_dec);
        if (!sh.critic_only && (sh.ph.kl_bc > 0.0F || sh.ph.kl_ema > 0.0F)) {
            u8* const h_lc = me.h_lc_pin->data();
            cp_s(h_lc, me.arch.legal_count, nd, kD2H, me.train_s);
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

struct ActorStepDesc {
    int acc = 0;
    int ep = 0;
    bool bel = false;
    bool use_split = false;
    u64 step_salt = 0U;
};

void retire_actor_slot_r0(PpoDdpShared& sh, sz slot, int acc, int ep, bool bel, float lr) {
    const V71PpoOptions& o = *sh.opt;
    const sz world = sh.ranks.size();
    V71PpoGenMetrics& out = *sh.cur_metrics;
    out.eff_lr = double{lr};
    bool any_nf = false;
    for (const auto& rp : sh.ranks) {
        any_nf = any_nf || rp->step_local_nf;
    }
    sh.step_any_nf = any_nf;
    if (!sh.ep0_recorded && out.updates == 0U && ep == 0 && acc > 0) {
        double kl_sum = 0.0;
        double row_sum = 0.0;
        for (const auto& rp : sh.ranks) {
            for (int a = 0; a < rp->step_acc; ++a) {
                const float* hm =
                    rp->h_met_pin[slot]->data() + static_cast<sz>(a) * kPpoDdpMetStride;
                kl_sum += double{hm[kRlMetEp0InitKl]};
                row_sum += double{hm[kRlMetActorRows]};
            }
        }
        if (row_sum > 0.0) {
            out.ep0_init_kl = kl_sum / row_sum;
        }
        sh.ep0_recorded = true;
    }
    if (any_nf) {
        ++out.nonfinite_skips;
        sh.gen_had_nf_skip = true;
        return;
    }
    const double gn = std::sqrt(std::max(0.0, double{sh.ranks[0]->step_local_gnsq}));
    out.grad_norm_last = gn;
    out.grad_norm_sum += gn;
    out.grad_norm_max = std::max(out.grad_norm_max, gn);
    out.grad_clipped_steps += (o.max_grad_norm > 0.0F && gn > double{o.max_grad_norm}) ? 1U : 0U;
    out.belief_mbs += bel ? static_cast<u64>(world * static_cast<sz>(acc)) : 0U;
    ++out.updates;
    for (const auto& rp : sh.ranks) {
        for (int a = 0; a < rp->step_acc; ++a) {
            const float* hm = rp->h_met_pin[slot]->data() + static_cast<sz>(a) * kPpoDdpMetStride;
            for (sz k = 0U; k < static_cast<sz>(kRlLossMetricCount); ++k) {
                out.rl_loss[k] += double{hm[k]};
            }
            if (bel) {
                out.b1_loss_sum += double{hm[kRlLossMetricCount]};
                out.b2a_loss_sum += double{hm[kRlLossMetricCount + 1]};
                out.b2b_loss_sum += double{hm[kRlLossMetricCount + 2]};
            }
            const float r0 = hm[kRlMetRatioMin];
            if (r0 > 0.0F && r0 < 1.0e8F) {
                out.ratio_min = std::min(out.ratio_min, double{r0});
            }
            out.ratio_max = std::max(out.ratio_max, double{hm[kRlMetRatioMax]});
        }
    }
}

void sync_and_retire_actor_slot(
    PpoDdpShared& sh,
    PpoDdpRankState& me,
    sz r_idx,
    sz slot,
    int acc,
    int ep,
    bool bel,
    float lr
) {
    cuda_check(cudaEventSynchronize(me.ev_step_done[slot]), "ppo ddp opt sync");
    const sz met_n = static_cast<sz>(acc) * kPpoDdpMetStride;
    me.step_local_gnsq = me.h_met_pin[slot]->data()[met_n];
    me.step_local_nf = (me.h_u32_pin[slot]->data()[0] != 0U) || !std::isfinite(me.step_local_gnsq);
    me.step_acc = acc;
    sh.bar->arrive_and_wait();
    if (sh.has_failed()) {
        return;
    }
    if (r_idx == 0U) {
        retire_actor_slot_r0(sh, slot, acc, ep, bel, lr);
    }
    sh.bar->arrive_and_wait();
}

void rank_drain_pending_actor_step(
    PpoDdpShared& sh,
    PpoDdpRankState& me,
    sz r_idx,
    PpoDdpPipeState& pipe
) {
    if (!pipe.has_prev) {
        return;
    }
    sync_and_retire_actor_slot(
        sh,
        me,
        r_idx,
        pipe.prev_slot,
        pipe.prev_acc,
        pipe.prev_ep,
        pipe.prev_bel,
        pipe.prev_lr
    );
    if (sh.has_failed()) {
        return;
    }
    if (sh.step_any_nf) {
        me.ao->set_step(pipe.prev_step_before);
        me.ao->zero_grad(me.train_s);
    }
    pipe.has_prev = false;
}

void rank_finish_actor_step(
    PpoDdpShared& sh,
    PpoDdpRankState& me,
    sz r_idx,
    PpoDdpPipeState& pipe,
    const ActorStepDesc& sd
) {
    const V71PpoOptions& o = *sh.opt;
    const sz world = sh.ranks.size();
    cudaStream_t s = me.train_s;
    const sz cur = pipe.next_slot;
    sh.bar->arrive_and_wait();
    if (sh.has_failed()) {
        return;
    }
    if (r_idx == 0U) {
        enqueue_actor_allreduce(sh, cur, sd.use_split);
    }
    sh.bar->arrive_and_wait();
    if (sh.has_failed()) {
        return;
    }
    if (sd.use_split) {
        cuda_check(cudaStreamWaitEvent(s, me.ev_ar_done[cur], 0U), "ppo ddp wait ar_done");
    }
    const auto nxt = static_cast<float>(static_cast<u64>(me.ao->step()) + 1U);
    const float ws =
        (o.warmup_steps > 0) ? std::min(1.0F, nxt / static_cast<float>(o.warmup_steps)) : 1.0F;
    const float lr = sh.base_lr * ws;
    const float lr_enc = sh.critic_only ? 0.0F : (lr * o.enc_lr_scale);
    const float lr_scr = sh.critic_only ? 0.0F : lr;
    const float lr_crt = (me.pr[0] != nullptr) ? 0.0F : (lr * o.critic_lr_scale);
    V71OptimConfig oc{};
    tie(oc.kind, oc.lr_enc, oc.lr_scorer, oc.lr_critic, oc.beta1, oc.beta2) =
        tuple{o.optimizer, lr_enc, lr_scr, lr_crt, o.beta1, o.beta2};
    tie(oc.weight_decay, oc.max_grad_norm, oc.grad_accum, oc.sr_seed) = tuple{
        o.weight_decay,
        o.max_grad_norm,
        o.grad_accum,
        derive_seed(sh.gen_seed, "v71/sr", sd.step_salt)
    };
    oc.grad_scale = 1.0F / static_cast<float>(world * static_cast<sz>(sd.acc));

    const u32 step_before = me.ao->step();
    me.trainer->optimizer_step(*me.act, *me.ao, oc, me.anc.get(), s);
    const sz met_n = static_cast<sz>(sd.acc) * kPpoDdpMetStride;
    cp_s(me.h_met_pin[cur]->data(), me.d_met_stage, met_n * 4U, kD2H, s);
    cp_s(me.h_met_pin[cur]->data() + met_n, me.ao->grad_norm_sq(), 4U, kD2H, s);
    cp_s(me.h_u32_pin[cur]->data(), me.ao->nonfinite_flag(), 4U, kD2H, s);
    cuda_check(cudaEventRecord(me.ev_step_done[cur], s), "ppo ddp rec step_done");
    pipe.next_slot = 1U - cur;

    // 1-step host pipelining: retire `prev_slot` while `cur` executes on GPU.
    if (pipe.has_prev) {
        sync_and_retire_actor_slot(
            sh,
            me,
            r_idx,
            pipe.prev_slot,
            pipe.prev_acc,
            pipe.prev_ep,
            pipe.prev_bel,
            pipe.prev_lr
        );
        if (sh.has_failed()) {
            return;
        }
        if (sh.step_any_nf) {
            // Rare nonfinite on `prev`: drain already-enqueued `cur` before aligning step state.
            sync_and_retire_actor_slot(sh, me, r_idx, cur, sd.acc, sd.ep, sd.bel, lr);
            if (sh.has_failed()) {
                return;
            }
            if (sh.step_any_nf) {
                me.ao->set_step(pipe.prev_step_before);
                me.ao->zero_grad(s);
            } else {
                me.ao->set_step(pipe.prev_step_before + 1U);
            }
            pipe.has_prev = false;
            return;
        }
    }
    pipe.has_prev = true;
    pipe.prev_slot = cur;
    pipe.prev_acc = sd.acc;
    pipe.prev_ep = sd.ep;
    pipe.prev_bel = sd.bel;
    pipe.prev_lr = lr;
    pipe.prev_step_before = step_before;
}

struct ActorMicroCtx {
    const PpoDdpShared* sh = nullptr;
    PpoDdpRankState* me = nullptr;
    const kernels::V71RlLossConfig* lc = nullptr;
    const kernels::V71RlLossViews* cur_lv = nullptr;
    bool bel = false;
    bool use_act_v = false;
    bool co = false;
};

[[nodiscard]] PpoDdpGraphKey make_ppo_ddp_graph_key(
    const ActorMicroCtx& ctx,
    int stage,
    int bcap,
    int b,
    int acc
) noexcept {
    const PpoDdpRankState& me = *ctx.me;
    const kernels::V71RlLossConfig& lc = *ctx.lc;
    const kernels::V71RlLossViews& cur_lv = *ctx.cur_lv;
    const V71RlPhaseValues& ph = ctx.sh->ph;
    return PpoDdpGraphKey{
        stage,
        bcap,
        b,
        acc,
        me.act->config().belief_rank,
        static_cast<int>(me.act->precision()),
        ctx.bel,
        ctx.use_act_v,
        ctx.co,
        lc.residual_critic,
        lc.use_cispo,
        {std::bit_cast<u32>(lc.clip_lo),
         std::bit_cast<u32>(lc.clip_hi),
         std::bit_cast<u32>(lc.kl_bc_coef),
         std::bit_cast<u32>(lc.kl_ema_coef),
         std::bit_cast<u32>(lc.ent_disc_coef),
         std::bit_cast<u32>(lc.ent_call_coef),
         std::bit_cast<u32>(lc.ent_riichi_coef),
         std::bit_cast<u32>(lc.ent_kan_coef),
         std::bit_cast<u32>(lc.value_coef),
         std::bit_cast<u32>(lc.dual_clip),
         std::bit_cast<u32>(lc.ppo_lambda),
         std::bit_cast<u32>(ph.w_b1),
         std::bit_cast<u32>(ph.w_b2a),
         std::bit_cast<u32>(ph.w_b2b)},
        {me.act->f32_base(),
         me.act->bf16_base(),
         me.ao->grad_base(),
         me.tws.get(),
         me.d_mb_idx,
         me.d_met_stage,
         cur_lv.d_logits,
         cur_lv.d_value_4c,
         cur_lv.kyoku_start_p4,
         me.train_s},
    };
}

void exec_actor_fwd_loss(
    const ActorMicroCtx& ctx,
    const FI& fi,
    int b,
    int acc,
    int fi_cap,
    V71BackwardGrads& bg
) {
    PpoDdpRankState& me = *ctx.me;
    cudaStream_t s = me.train_s;
    const kernels::V71RlLossViews& cur_lv = *ctx.cur_lv;
    kernels::launch_v71_gather_unpack_mb({b, me.ccap}, me.gv, s);
    me.trainer->forward(*me.act, *me.tws, fi, s);
    kernels::V71RlLossConfig lc_mb = *ctx.lc;
    lc_mb.batch = b;
    lc_mb.cand_cap = fi_cap;
    kernels::launch_v71_rl_dapo_cispo_kl_loss(lc_mb, cur_lv, s);
    float* dm = me.d_met_stage + static_cast<sz>(acc) * kPpoDdpMetStride;
    cp_s(dm, cur_lv.d_metrics, static_cast<sz>(kRlLossMetricCount) * 4U, kD2D, s);
    if (ctx.bel) {
        cuda_check(cudaMemsetAsync(me.bv.d_losses_out, 0, 12U, s), "ppo ddp zero bl");
        const V71RlPhaseValues& ph = ctx.sh->ph;
        const BC
            bc{b, me.act->config().belief_rank, ph.w_b1, ph.w_b2a, ph.w_b2b, 0.0F, 0.0F, 21, 4};
        kernels::launch_v71_belief_loss_bwd(bc, me.bv, s);
        cp_s(dm + kRlLossMetricCount, me.bv.d_losses_out, 12U, kD2D, s);
        tie(bg.d_b1_logits, bg.d_b2a_logits, bg.d_b2b_logits) =
            tie(me.bv.db1_logits, me.bv.db2a_logits, me.bv.db2b_logits);
    }
}

void exec_actor_microbatch(
    const ActorMicroCtx& ctx,
    u32 pos,
    int b,
    int tc,
    int acc,
    bool use_graph,
    bool use_split,
    sz pipe_slot
) {
    PpoDdpRankState& me = *ctx.me;
    const PpoDdpShared& sh = *ctx.sh;
    cudaStream_t s = me.train_s;
    auto build_fi_bg = [&](int fi_tc, int fi_cap, FI& fi, V71BackwardGrads& bg) {
        fi =
            FI{me.gv.dst_tok_f32,
               me.gv.dst_desc,
               me.gv.dst_off,
               me.gv.dst_lc,
               nullptr,
               b,
               fi_tc,
               fi_cap};
        fi.run_critic = ctx.use_act_v;
        fi.run_value_hl = false;
        fi.run_belief_b12 = ctx.bel;
        fi.run_belief_b3 = false;
        bg = V71BackwardGrads{};
        tie(bg.d_logits, bg.d_value_4c, bg.zero_grad_first, bg.detach_critic_enc) = tuple{
            ctx.co ? nullptr : ctx.cur_lv->d_logits,
            ctx.use_act_v ? ctx.cur_lv->d_value_4c : nullptr,
            acc == 0,
            ctx.co
        };
    };
    if (use_split) {
        const int bcap = use_graph ? select_ddp_cand_bucket(b, tc, me.ccap) : me.ccap;
        const int fi_tc = use_graph ? bcap : tc;
        if (use_graph) {
            cp_s(me.d_mb_idx, me.perm + pos, static_cast<sz>(b) * 4U, kD2D, s);
            me.gv.row_idx = me.d_mb_idx;
        } else {
            me.gv.row_idx = me.perm + pos;
        }
        FI fi{};
        V71BackwardGrads bg{};
        build_fi_bg(fi_tc, bcap, fi, bg);
        auto run_s0 = [&] {
            exec_actor_fwd_loss(ctx, fi, b, acc, bcap, bg);
            (void)me.trainer->backward_heads(*me.act, *me.tws, *me.ao, fi, bg, s);
        };
        const V71ModelConfig& cfg = me.act->config();
        const bool dw_ov = (acc == 0) && me.is_h100 && !ctx.co &&
            (me.act->precision() == PrecisionMode::Bf16Sr) &&
            (me.tws->h100_enc_strip_active == 0) && ((cfg.width % 8) == 0) && ((cfg.ff % 8) == 0) &&
            (cfg.head_dim() == 64) && (me.tws->v_bank_bf16 != nullptr) &&
            (me.tws->dy_sub_bank_bf16 != nullptr) && !me.tws->blocks.empty() &&
            (me.tws->blocks[0].ln_attn_bf16 != nullptr) &&
            (me.tws->enc_pre_final_bf16 != nullptr) && (me.tws->dx_tmp0_bf16 != nullptr) &&
            (me.tws->blocks[0].x_attn_in_bf16 != nullptr) &&
            (me.tws->blocks[0].x_ff_in_bf16 != nullptr) && (me.tws->blocks[0].qgkv_bf16 != nullptr);
        if (use_graph) {
            me.actor_graphs.run(make_ppo_ddp_graph_key(ctx, 0, bcap, b, acc), s, run_s0);
        } else {
            run_s0();
        }
        cuda_check(cudaEventRecord(me.ev_stage[pipe_slot][0], s), "ppo ddp rec stage0");
        for (int k = 1; k < sh.stage_plan.num_stages; ++k) {
            const auto ku = static_cast<sz>(k);
            const V71EncBwdRange rng_k = sh.stage_plan.enc_ranges[ku - 1U];
            auto run_sk = [&] {
                me.tws->h100_dw_overwrite_active = dw_ov;
                me.trainer->backward_encoder_range(*me.act, *me.tws, *me.ao, fi, rng_k, s);
            };
            if (use_graph) {
                me.actor_graphs.run(make_ppo_ddp_graph_key(ctx, k, bcap, b, acc), s, run_sk);
            } else {
                run_sk();
            }
            cuda_check(cudaEventRecord(me.ev_stage[pipe_slot][ku], s), "ppo ddp rec stagek");
        }
        me.tws->h100_dw_overwrite_active = false;
        return;
    }
    if (use_graph) {
        const int bcap = select_ddp_cand_bucket(b, tc, me.ccap);
        cp_s(me.d_mb_idx, me.perm + pos, static_cast<sz>(b) * 4U, kD2D, s);
        me.gv.row_idx = me.d_mb_idx;
        me.actor_graphs.run(make_ppo_ddp_graph_key(ctx, -1, bcap, b, acc), s, [&] {
            FI fi{};
            V71BackwardGrads bg{};
            build_fi_bg(bcap, bcap, fi, bg);
            exec_actor_fwd_loss(ctx, fi, b, acc, bcap, bg);
            me.trainer->backward(*me.act, *me.tws, *me.ao, fi, bg, s);
        });
        return;
    }
    me.gv.row_idx = me.perm + pos;
    FI fi{};
    V71BackwardGrads bg{};
    build_fi_bg(tc, me.ccap, fi, bg);
    exec_actor_fwd_loss(ctx, fi, b, acc, me.ccap, bg);
    me.trainer->backward(*me.act, *me.tws, *me.ao, fi, bg, s);
}

void rank_phase_actor_epochs(PpoDdpShared& sh, sz r_idx) {
    PpoDdpRankState& me = *sh.ranks[r_idx];
    const V71PpoOptions& o = *sh.opt;
    const V71ModelConfig& cfg = me.act->config();
    cudaStream_t s = me.train_s;
    const bool co = sh.critic_only;
    const bool bel =
        !co && (me.bv.d_losses_out != nullptr) && (sh.ph.w_b1 + sh.ph.w_b2a + sh.ph.w_b2b > 0.0F);
    const P4 ea = (sh.ent != nullptr)
        ? sh.ent->alpha
        : P4{o.ent_disc_coef, o.ent_call_coef, o.ent_riichi_coef, o.ent_kan_coef};
    const bool use_act_v = me.use_act_v;
    kernels::V71RlLossConfig lc{};
    tie(lc.cand_cap, lc.clip_lo, lc.clip_hi, lc.use_cispo, lc.kl_bc_coef, lc.kl_ema_coef) =
        tuple{me.ccap, o.clip_lo, o.clip_hi, o.use_cispo, sh.ph.kl_bc, sh.ph.kl_ema};
    tie(lc.ent_disc_coef, lc.ent_call_coef, lc.ent_riichi_coef, lc.ent_kan_coef) =
        tuple{ea[0], ea[1], ea[2], ea[3]};
    tie(lc.value_coef, lc.critic_only, lc.dual_clip, lc.residual_critic, lc.ppo_lambda) = tuple{
        use_act_v ? o.value_coef : 0.0F,
        co,
        o.dual_clip,
        sh.gen_has_grp && (me.arch.kyoku_start_p4 != nullptr),
        sh.ph.lambda_sp
    };
    kernels::V71RlLossViews cur_lv = me.lv;
    cur_lv.kyoku_start_p4 = lc.residual_critic ? me.gv.dst_kyoku_start_p4 : nullptr;
    if (!use_act_v) {
        cur_lv.d_value_4c = nullptr;
    }
    if (co) {
        cur_lv.d_logits = nullptr;
    }
    cuda_check(cudaMemsetAsync(me.meta, 0, 8U, s), "ppo ddp zero meta");
    if (me.is_h100 && !me.scorer_zeroed && me.tws) {
        const auto w = static_cast<sz>(cfg.width);
        const auto mc = static_cast<sz>(std::max(me.tws->max_cands, 0));
        const std::array<std::pair<void*, sz>, 4U> sbufs{{
            {me.tws->edit_in, mc * 6U * w * sizeof(float)},
            {me.tws->desc_in, mc * 4U * w * sizeof(float)},
            {me.tws->edit_in_bf16, mc * 6U * w * sizeof(__nv_bfloat16)},
            {me.tws->desc_in_bf16, mc * 4U * w * sizeof(__nv_bfloat16)},
        }};
        for (const auto& [ptr, bytes] : sbufs) {
            if (ptr != nullptr && bytes > 0U) {
                cuda_check(cudaMemsetAsync(ptr, 0, bytes, s), "ppo ddp zero scorer");
            }
        }
        me.scorer_zeroed = true;
    }

    const ActorMicroCtx mctx{&sh, &me, &lc, &cur_lv, bel, use_act_v, co};
    const u32 nd_common = sh.common_n_dec;
    const auto nd_full = static_cast<sz>(me.gen_n_dec);
    const u8* lc_a = me.h_u8.data() + nd_full * 3U;
    std::vector<u32> hp(nd_full);
    const int min_tail = std::max(1, o.grad_accum / 2);
    const bool can_split = sh.all_h100 && !co && (sh.stage_plan.num_stages > 1);
    u64 step_salt = 0U;
    PpoDdpPipeState pipe{};
    me.gen_max_cands = 0U;
    me.gen_last_b = 0;

    for (int ep = 0; ep < o.epochs; ++ep) {
        std::ranges::iota(hp, 0U);
        const u64 perm_salt = static_cast<u64>(ep) * 64U + static_cast<u64>(r_idx);
        cli::fast_shuffle_u32(hp.data(), nd_full, derive_seed(sh.gen_seed, "v71/perm", perm_salt));
        cp_s(me.perm, hp.data(), static_cast<sz>(nd_common) * 4U, kH2D, s);
        int acc = 0;
        int ep_st = 0;
        const auto mbu = static_cast<u32>(o.minibatch);
        for (u32 pos = 0U; pos < nd_common; pos += mbu) {
            if (acc == 0 && o.drop_small_tail && ep_st > 0) {
                const u32 rem_mbs = (nd_common - pos + mbu - 1U) / mbu;
                if (std::cmp_less(rem_mbs, min_tail)) {
                    break;
                }
            }
            const auto b = static_cast<int>(std::min(mbu, nd_common - pos));
            me.gen_last_b = b;
            sz suma = 0U;
            for (int i = 0; i < b; ++i) {
                suma += lc_a[hp[pos + static_cast<u32>(i)]];
            }
            me.gen_max_cands = std::max(me.gen_max_cands, static_cast<u64>(suma));
            const auto tc = static_cast<int>(std::min<sz>(suma, static_cast<sz>(me.ccap)));
            const bool end = (pos + static_cast<u32>(b)) >= nd_common;
            const bool will_step = (acc + 1 >= o.grad_accum) || end;
            const bool drop_tail =
                end && o.drop_small_tail && (ep_st > 0) && ((acc + 1) < min_tail);
            const bool use_graph =
                me.is_h100 && (b == o.minibatch) && (tc > 0) && h100_ppo_graphs_enabled(s);
            const bool use_split = can_split && will_step && !drop_tail && (b == o.minibatch);

            exec_actor_microbatch(mctx, pos, b, tc, acc, use_graph, use_split, pipe.next_slot);
            ++acc;
            if (will_step) {
                if (drop_tail) {
                    me.ao->zero_grad(s);
                } else {
                    const ActorStepDesc sd{acc, ep, bel, use_split, step_salt++};
                    rank_finish_actor_step(sh, me, r_idx, pipe, sd);
                    if (sh.has_failed()) {
                        return;
                    }
                    ++ep_st;
                }
                acc = 0;
            }
        }
    }
    rank_drain_pending_actor_step(sh, me, r_idx, pipe);
    if (sh.has_failed()) {
        return;
    }

    if (!co && sh.cur_metrics->updates > 0U && me.ema != nullptr) {
        const sz n = me.act->total_numel();
        kernels::launch_v71_ema_update(me.ema->f32_base(), me.act->f32_base(), n, o.ema_decay, s);
        if (me.ema->precision() == PrecisionMode::Bf16Sr) {
            me.ema->sync_bf16_from_f32(false, 0ULL, me.ao->step(), s);
        }
    }
    cp_s(me.h_u32_pin[0]->data(), me.meta + 1, 4U, kD2H, s);
    cuda_check(cudaStreamSynchronize(s), "ppo ddp ov sync");
    me.gen_cand_ov = me.h_u32_pin[0]->data()[0];

    sh.bar->arrive_and_wait();
    if (sh.has_failed()) {
        return;
    }
    if (r_idx == 0U) {
        V71PpoGenMetrics& out = *sh.cur_metrics;
        for (const auto& rp : sh.ranks) {
            out.cand_cap_overflow_dec += rp->gen_cand_ov;
            out.cand_cap_max_cands = std::max(out.cand_cap_max_cands, rp->gen_max_cands);
        }
        out.opt_step = me.ao->step();
        out.ratio_min = (out.ratio_min < 1.0e8) ? out.ratio_min : 1.0;
        out.ratio_max = (out.ratio_max > 0.0) ? out.ratio_max : 1.0;
        probe_v71_g1_heads(*me.act, *me.tws, me.d_g1, me.gen_last_b, s, out);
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

    CriticHookCtx hctx{&sh, r_idx};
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
    CriticHookCtx hctx{&sh, r_idx};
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

void run_ppo_ddp_worker_body(PpoDdpShared& sh, sz r, u64 cwg, u64 done_gen) {
    PpoBarrierDropGuard drop_guard(*sh.bar);
    try {
        PpoDdpRankState& me = *sh.ranks[r];
        cuda_check(cudaSetDevice(me.dev_id), "ppo ddp worker set dev");
        if (cwg > 0U && done_gen == cwg) {
            me.ao->reset_moments(me.train_s);
        }
        rank_phase_rollout_and_ref_kl(sh, r);
        if (sh.has_failed() || sh.gen_skip_empty) {
            drop_guard.disarm();
            return;
        }
        if (!(sh.critic_only && me.pr[0] != nullptr)) {
            rank_phase_actor_epochs(sh, r);
            if (sh.has_failed()) {
                drop_guard.disarm();
                return;
            }
        } else if (r == 0U) {
            sh.cur_metrics->ratio_min = 1.0;
            sh.cur_metrics->ratio_max = 1.0;
            sh.cur_metrics->opt_step = me.ao->step();
        }
        rank_phase_critic_fifo(sh, r);
        if (sh.has_failed()) {
            drop_guard.disarm();
            return;
        }
        rank_phase_vrpo_train(sh, r);
        cuda_check(cudaStreamSynchronize(me.train_s), "ppo ddp worker end sync");
    } catch (...) {
        sh.record_exception(std::current_exception());
    }
    drop_guard.disarm();
}

}  // namespace

void init_ppo_ddp_rank(
    PpoDdpShared& sh,
    int rank_idx,
    const V71ModelConfig& act_cfg,
    const V71ModelConfig* priv_cfg,
    int sp_g,
    int lg_g
) {
    const V71PpoOptions& o = *sh.opt;
    auto& rp = sh.ranks[static_cast<sz>(rank_idx)];
    rp = std::make_unique<PpoDdpRankState>();
    PpoDdpRankState& c = *rp;
    c.rank = rank_idx;
    c.dev_id = sh.devs[static_cast<sz>(rank_idx)];
    c.sp_g = sp_g;
    c.lg_g = lg_g;
    cuda_check(cudaSetDevice(c.dev_id), "ppo ddp rank set dev");

    const DeviceProfile& prof = query_device_profile();
    c.is_h100 = prof.is_h100;
    int lp = 0;
    int gp = 0;
    cuda_check(cudaDeviceGetStreamPriorityRange(&lp, &gp), "ppo ddp pri range");
    cuda_check(
        cudaStreamCreateWithPriority(&c.train_s, cudaStreamNonBlocking, lp),
        "ppo ddp train stream"
    );
    cuda_check(
        cudaStreamCreateWithPriority(&c.nccl_s, cudaStreamNonBlocking, gp),
        "ppo ddp nccl stream"
    );
    for (sz slot = 0U; slot < 2U; ++slot) {
        for (cudaEvent_t& ev : c.ev_stage[slot]) {
            cuda_check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "ppo ddp stage ev");
        }
        cuda_check(
            cudaEventCreateWithFlags(&c.ev_ar_done[slot], cudaEventDisableTiming),
            "ppo ddp ar ev"
        );
        cuda_check(
            cudaEventCreateWithFlags(&c.ev_step_done[slot], cudaEventDisableTiming),
            "ppo ddp step ev"
        );
    }

    c.act = std::make_unique<V71PolicyParams>(act_cfg, o.precision);
    c.anc = std::make_unique<V71PolicyParams>(act_cfg, o.precision);
    c.ema = std::make_unique<V71PolicyParams>(act_cfg, o.precision);
    c.ao = std::make_unique<V71OptimState>(*c.act);
    if (priv_cfg != nullptr) {
        c.pr[0] = std::make_unique<V71PolicyParams>(*priv_cfg, o.precision);
        c.pr[1] = std::make_unique<V71PolicyParams>(*priv_cfg, o.precision);
        c.po = std::make_unique<V71OptimState>(*c.pr[0]);
        c.cfifo = std::make_unique<V71CriticReplayFifo>(o.critic_replay_gens);
    }
    c.pool = std::make_unique<V71PfspPool>(o.league_dir, o.precision);
    c.runner = std::make_unique<V71PolicyRunner>(prof.cublas_ws_bytes);
    c.trainer = std::make_unique<V71PolicyTrainer>(prof.cublas_ws_bytes, false);
    c.trainer->ensure_aux_ready();

    const auto cd = static_cast<u32>(std::max(4096, sp_g * 1024 + lg_g * 256));
    c.arch = V71SemiMdpArchive(cd, cd * 14U, std::max(1, sp_g + lg_g), o.enable_vrpo);
    if (o.enable_vrpo) {
        c.vrpo = std::make_unique<V71VrpoQHeadTrainer>(
            o.vrpo_rank,
            cd,
            cd * 14U,
            derive_seed(o.seed, "v71/vrpo", 0U),
            c.train_s
        );
    }
    if (sp_g > 0) {
        mahcu::EngineConfig ec{};
        tie(ec.fused_riichi, ec.crn_round_wall_key) = tuple{true, o.crn_group > 1};
        c.sp_b = std::make_unique<mahcu::CudaBatch>(*sh.tables, ec, sp_g, o.seed);
    }
    const int h100_ref_min = c.is_h100 ? 512 : 1;
    const int sp_col_games = std::max({1, h100_ref_min, std::min(sp_g + lg_g, 512), sp_g});
    c.sp_col = std::make_unique<V71RolloutCollector>(act_cfg, sp_col_games, o.precision, priv_cfg);
    c.lg_col = std::make_unique<V71LeagueRolloutCollector>(
        act_cfg,
        std::max(1, lg_g),
        o.precision,
        priv_cfg
    );
    c.lg_col->set_crn_group(o.crn_group);

    const int mb = o.minibatch;
    c.ccap = std::max(compute_safe_cand_cap(std::min(mb, 256)), mb * 20);
    c.tws = std::make_unique<V71TrainWorkspace>(act_cfg, mb, c.ccap, o.precision);
    const auto bu = static_cast<sz>(mb);
    const auto cu = static_cast<sz>(c.ccap);
    c.bel_enabled = act_cfg.enable_belief_heads && (o.w_b1_rl + o.w_b2a_rl + o.w_b2b_rl > 0.0F);
    c.use_act_v = (priv_cfg == nullptr) && (o.value_coef > 0.0F);
    const sz bb = c.bel_enabled ? bu : 0U;
    auto& g = c.gv;
    auto& lv = c.lv;
    auto& bv = c.bv;
    for (const bool bind : {false, true}) {
        ArenaPlanner ap;
        reserve_or_bind(ap, c.arena, bu * 2496U, bind, g.dst_tok_f32);
        reserve_or_bind(ap, c.arena, cu * 16U, bind, g.dst_desc);
        reserve_or_bind(ap, c.arena, bu, bind, g.dst_off, g.dst_lc, g.dst_ch, g.dst_win, g.dst_cat);
        reserve_or_bind(ap, c.arena, bu, bind, g.dst_old_logp, g.dst_adv, g.dst_aw, g.dst_cw);
        reserve_or_bind(
            ap,
            c.arena,
            bu * 4U,
            bind,
            g.dst_ret_v4,
            g.dst_kyoku_start_p4,
            lv.d_value_4c
        );
        reserve_or_bind(ap, c.arena, cu, bind, lv.d_logits);
        reserve_or_bind(ap, c.arena, (o.kl_bc_coef > 0.0F) ? cu : 0U, bind, g.dst_anchor_lp);
        reserve_or_bind(ap, c.arena, (o.kl_ema_coef > 0.0F) ? cu : 0U, bind, g.dst_ema_lp);
        reserve_or_bind(ap, c.arena, bb * 34U, bind, g.dst_b1);
        reserve_or_bind(ap, c.arena, bb * 3U, bind, g.dst_b2a, g.dst_b2b, bv.db2a_logits);
        reserve_or_bind(ap, c.arena, bb * 136U, bind, bv.db1_logits);
        reserve_or_bind(ap, c.arena, bb * 102U, bind, bv.db2b_logits);
        reserve_or_bind(ap, c.arena, c.bel_enabled ? 3U : 0U, bind, bv.d_losses_out);
        reserve_or_bind(ap, c.arena, static_cast<sz>(kRlLossMetricCount), bind, lv.d_metrics);
        const sz g1n =
            std::max<sz>(static_cast<sz>(act_cfg.depth) * static_cast<sz>(act_cfg.heads) * 4U, 4U);
        const sz met_stage_n = static_cast<sz>(std::max(1, o.grad_accum)) * kPpoDdpMetStride;
        reserve_or_bind(ap, c.arena, g1n, bind, c.d_g1);
        reserve_or_bind(ap, c.arena, met_stage_n, bind, c.d_met_stage);
        reserve_or_bind(ap, c.arena, static_cast<sz>(cd), bind, c.perm);
        reserve_or_bind(ap, c.arena, bu, bind, c.d_mb_idx);
        reserve_or_bind(ap, c.arena, 4U, bind, c.meta);
        if (!bind) {
            c.arena.allocate(ap.total_bytes(256U));
        }
    }
    const auto& a = c.arch;
    const auto& w = *c.tws;
    tie(g.src_packed_tok, g.src_desc, g.src_off, g.src_lc, g.src_ch) =
        tie(a.packed_tokens, a.desc_i8, a.offsets, a.legal_count, a.chosen_idx);
    tie(g.src_win, g.src_cat, g.src_old_logp, g.src_adv) =
        tie(a.is_win_choice, a.ent_category, a.old_logp, a.adv);
    tie(g.src_aw, g.src_cw, g.src_ret_v4, g.dst_total_cands, g.dst_overflow_cnt) =
        tuple{a.actor_weight, a.critic_weight, a.ret_v4, c.meta, c.meta + 1};
    tie(g.src_anchor_lp, g.src_ema_lp, g.src_kyoku_start_p4) =
        tie(a.anchor_cand_logp, a.ema_cand_logp, a.kyoku_start_p4);
    tie(g.src_b1, g.src_b2a, g.src_b2b) = tie(a.b1_owner_u8, a.b2a_tenpai_u8, a.b2b_waits_u64);
    tie(bv.b1_logits, bv.b1_target, bv.b2a_logits) = tie(w.b1_logits, g.dst_b1, w.b2a_logits);
    tie(bv.b2a_target, bv.b2b_logits, bv.b2b_wait_mask) = tie(g.dst_b2a, w.b2b_logits, g.dst_b2b);
    tie(lv.logits, lv.offsets, lv.legal_count, lv.chosen_idx) =
        tie(w.logits, g.dst_off, g.dst_lc, g.dst_ch);
    tie(lv.is_win_choice, lv.ent_category, lv.old_logp, lv.adv, lv.actor_weight) =
        tie(g.dst_win, g.dst_cat, g.dst_old_logp, g.dst_adv, g.dst_aw);
    tie(lv.anchor_cand_logp, lv.ema_cand_logp, lv.value_4c, lv.ret_v4, lv.critic_weight) =
        tie(g.dst_anchor_lp, g.dst_ema_lp, w.value_4c, g.dst_ret_v4, g.dst_cw);
    c.h_u8.resize(static_cast<sz>(cd) * 5U);
    c.h_f.resize(static_cast<sz>(cd) * 9U);
    const sz met_pin_elems = static_cast<sz>(std::max(1, o.grad_accum)) * kPpoDdpMetStride + 1U;
    for (sz slot = 0U; slot < 2U; ++slot) {
        c.h_met_pin[slot] = std::make_unique<cli::PinnedBuffer<float>>(met_pin_elems);
        c.h_u32_pin[slot] = std::make_unique<cli::PinnedBuffer<u32>>(8U);
    }
    c.h_lc_pin = std::make_unique<cli::PinnedBuffer<u8>>(static_cast<sz>(cd));
    cuda_check(cudaStreamSynchronize(c.train_s), "ppo ddp rank init sync");
}

void setup_ppo_ddp_pointers_and_broadcast(
    PpoDdpShared& sh,
    std::uint32_t act_step,
    std::uint32_t priv_step
) {
    const sz world = sh.ranks.size();
    sh.train_streams.resize(world);
    sh.nccl_streams.resize(world);
    sh.act_grad_ptrs.resize(world);
    sh.act_f32_ptrs.resize(world);
    sh.ema_f32_ptrs.resize(world);
    sh.critic_nf_flags.assign(world, false);
    std::vector<void*> anc_f32(world);
    std::vector<void*> ao_m(world);
    std::vector<void*> ao_v(world);
    const bool has_priv = (sh.ranks[0]->pr[0] != nullptr);
    const bool has_vrpo = (sh.ranks[0]->vrpo != nullptr);
    if (has_priv) {
        sh.priv_grad_ptrs.resize(world);
        sh.priv_f32_ptrs.resize(world);
        sh.priv_ema_f32_ptrs.resize(world);
    }
    if (has_vrpo) {
        sh.vrpo_grad_ptrs.resize(world);
        sh.vrpo_param_ptrs.resize(world);
        sh.vrpo_ema_ptrs.resize(world);
    }
    std::vector<void*> po_m(has_priv ? world : 0U);
    std::vector<void*> po_v(has_priv ? world : 0U);
    std::vector<void*> vr_m(has_vrpo ? world : 0U);
    std::vector<void*> vr_v(has_vrpo ? world : 0U);
    const u32 vrpo_step = has_vrpo ? sh.ranks[0]->vrpo->opt_step() : 0U;
    sh.all_h100 = true;
    for (sz r = 0U; r < world; ++r) {
        PpoDdpRankState& c = *sh.ranks[r];
        sh.all_h100 = sh.all_h100 && c.is_h100;
        sh.train_streams[r] = c.train_s;
        sh.nccl_streams[r] = c.nccl_s;
        sh.act_grad_ptrs[r] = c.ao->grad_base();
        sh.act_f32_ptrs[r] = c.act->f32_base();
        sh.ema_f32_ptrs[r] = c.ema->f32_base();
        anc_f32[r] = c.anc->f32_base();
        ao_m[r] = c.ao->m_base();
        ao_v[r] = c.ao->v_base();
        c.ao->set_step(act_step);
        if (has_priv) {
            sh.priv_grad_ptrs[r] = c.po->grad_base();
            sh.priv_f32_ptrs[r] = c.pr[0]->f32_base();
            sh.priv_ema_f32_ptrs[r] = c.pr[1]->f32_base();
            po_m[r] = c.po->m_base();
            po_v[r] = c.po->v_base();
            c.po->set_step(priv_step);
        }
        if (has_vrpo) {
            sh.vrpo_grad_ptrs[r] = c.vrpo->grad_base();
            sh.vrpo_param_ptrs[r] = c.vrpo->param_base();
            sh.vrpo_ema_ptrs[r] = c.vrpo->ema_base();
            vr_m[r] = c.vrpo->opt_m_base();
            vr_v[r] = c.vrpo->opt_v_base();
            c.vrpo->set_opt_step(vrpo_step);
        }
    }
    if (sh.all_h100) {
        sh.stage_plan = make_v71_ddp_stage_plan(*sh.ranks[0]->act);
        if (has_priv) {
            sh.priv_stage_plan = make_v71_ddp_stage_plan(*sh.ranks[0]->pr[0]);
        }
    }
    const sz act_bytes = sh.ranks[0]->act->total_numel() * sizeof(float);
    sh.coll->broadcast_bytes(sh.act_f32_ptrs, act_bytes, 0, sh.train_streams);
    sh.coll->broadcast_bytes(anc_f32, act_bytes, 0, sh.train_streams);
    sh.coll->broadcast_bytes(sh.ema_f32_ptrs, act_bytes, 0, sh.train_streams);
    sh.coll->broadcast_bytes(ao_m, act_bytes, 0, sh.train_streams);
    sh.coll->broadcast_bytes(ao_v, act_bytes, 0, sh.train_streams);
    if (has_priv) {
        const sz pb = sh.ranks[0]->pr[0]->total_numel() * sizeof(float);
        sh.coll->broadcast_bytes(sh.priv_f32_ptrs, pb, 0, sh.train_streams);
        sh.coll->broadcast_bytes(sh.priv_ema_f32_ptrs, pb, 0, sh.train_streams);
        sh.coll->broadcast_bytes(po_m, pb, 0, sh.train_streams);
        sh.coll->broadcast_bytes(po_v, pb, 0, sh.train_streams);
    }
    if (has_vrpo) {
        const sz vb = sh.ranks[0]->vrpo->total_numel() * sizeof(float);
        sh.coll->broadcast_bytes(sh.vrpo_param_ptrs, vb, 0, sh.train_streams);
        sh.coll->broadcast_bytes(sh.vrpo_ema_ptrs, vb, 0, sh.train_streams);
        sh.coll->broadcast_bytes(vr_m, vb, 0, sh.train_streams);
        sh.coll->broadcast_bytes(vr_v, vb, 0, sh.train_streams);
    }
    for (sz r = 0U; r < world; ++r) {
        PpoDdpRankState& c = *sh.ranks[r];
        cuda_check(cudaSetDevice(c.dev_id), "ppo ddp bcast sync dev");
        if (c.act->precision() == PrecisionMode::Bf16Sr) {
            c.act->sync_bf16_from_f32(false, 0ULL, 0U, c.train_s);
            c.anc->sync_bf16_from_f32(false, 0ULL, 0U, c.train_s);
            c.ema->sync_bf16_from_f32(false, 0ULL, 0U, c.train_s);
            if (has_priv) {
                c.pr[0]->sync_bf16_from_f32(false, 0ULL, 0U, c.train_s);
                c.pr[1]->sync_bf16_from_f32(false, 0ULL, 0U, c.train_s);
            }
        }
        cuda_check(cudaStreamSynchronize(c.train_s), "ppo ddp bcast sync");
    }
    cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp restore r0 dev");
}

void broadcast_ppo_actor_and_ema(PpoDdpShared& sh, int root) {
    const sz act_bytes = sh.ranks[0]->act->total_numel() * sizeof(float);
    sh.coll->broadcast_bytes(sh.act_f32_ptrs, act_bytes, root, sh.train_streams);
    sh.coll->broadcast_bytes(sh.ema_f32_ptrs, act_bytes, root, sh.train_streams);
    const bool has_priv = (sh.ranks[0]->pr[0] != nullptr);
    if (has_priv) {
        const sz priv_bytes = sh.ranks[0]->pr[0]->total_numel() * sizeof(float);
        sh.coll->broadcast_bytes(sh.priv_f32_ptrs, priv_bytes, root, sh.train_streams);
        sh.coll->broadcast_bytes(sh.priv_ema_f32_ptrs, priv_bytes, root, sh.train_streams);
    }
    if (sh.ranks[0]->vrpo != nullptr) {
        const sz vr_bytes = sh.ranks[0]->vrpo->total_numel() * sizeof(float);
        sh.coll->broadcast_bytes(sh.vrpo_param_ptrs, vr_bytes, root, sh.train_streams);
        sh.coll->broadcast_bytes(sh.vrpo_ema_ptrs, vr_bytes, root, sh.train_streams);
    }
    for (const auto& rp : sh.ranks) {
        cuda_check(cudaSetDevice(rp->dev_id), "ppo ddp sync parity dev");
        if (rp->act->precision() == PrecisionMode::Bf16Sr) {
            rp->act->sync_bf16_from_f32(false, 0ULL, 0U, rp->train_s);
            rp->ema->sync_bf16_from_f32(false, 0ULL, 0U, rp->train_s);
            if (has_priv) {
                rp->pr[0]->sync_bf16_from_f32(false, 0ULL, 0U, rp->train_s);
                rp->pr[1]->sync_bf16_from_f32(false, 0ULL, 0U, rp->train_s);
            }
        }
    }
    cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp sync parity restore r0");
}

void run_ppo_ddp_generation_parallel(
    PpoDdpShared& sh,
    int local_gen_idx,
    std::uint64_t done_gen,
    std::uint64_t total_gens,
    V71PpoGenMetrics& out
) {
    const V71PpoOptions& o = *sh.opt;
    out = V71PpoGenMetrics{};
    sh.local_gen_idx = local_gen_idx;
    sh.done_gen = done_gen;
    sh.total_gens = total_gens;
    sh.ph = compute_v71_rl_phase(o, done_gen, local_gen_idx, total_gens);
    const auto cwg = static_cast<u64>(std::max(0, o.critic_warmup_gens));
    sh.critic_only = (done_gen < cwg);
    sh.base_lr = cli::cosine_decay_scalar(o.lr, o.min_lr, done_gen, total_gens);
    sh.gen_seed = derive_seed(o.seed, "v71/ppo/gen", done_gen);
    sh.gen_has_grp = false;
    sh.gen_skip_empty = false;
    sh.gen_had_nf_skip = false;
    sh.ep0_recorded = false;
    sh.cur_metrics = &out;

    out.lambda_sp = double{sh.ph.lambda_sp};
    out.lambda_lg = double{sh.ph.lambda_lg};
    out.eff_lr = double{sh.base_lr};
    out.critic_only = sh.critic_only;
    out.ratio_min = 1.0e9;
    out.ratio_max = 0.0;
    for (const auto& rp : sh.ranks) {
        out.sp_games += static_cast<u64>(rp->sp_g);
        out.lg_games += static_cast<u64>(rp->lg_g);
    }

    const sz world = sh.ranks.size();
    sh.failed.store(false, std::memory_order_release);
    sh.first_err = nullptr;
    sh.bar = std::make_unique<PpoSpinBarrier>(static_cast<u32>(world));
    {
        std::vector<std::jthread> workers;
        workers.reserve(world);
        for (sz r = 0U; r < world; ++r) {
            workers.emplace_back([&, r, cwg, done_gen] {
                run_ppo_ddp_worker_body(sh, r, cwg, done_gen);
            });
        }
    }
    cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp post gen restore r0");
    if (sh.first_err != nullptr) {
        std::rethrow_exception(sh.first_err);
    }
    if (!sh.gen_skip_empty && (sh.gen_had_nf_skip || ((done_gen + 1U) % 10U == 0U))) {
        broadcast_ppo_actor_and_ema(sh, 0);
        for (const auto& rp : sh.ranks) {
            cuda_check(cudaSetDevice(rp->dev_id), "ppo ddp post parity sync dev");
            cuda_check(cudaStreamSynchronize(rp->train_s), "ppo ddp post parity sync");
        }
        cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp post parity restore r0");
    }
    if (sh.gen_skip_empty) {
        out.ratio_min = 1.0;
        out.ratio_max = 1.0;
        out.opt_step = sh.ranks[0]->ao->step();
        return;
    }
    if (o.adaptive_entropy && !sh.critic_only && sh.ent != nullptr) {
        const auto& rl = out.rl_loss;
        const std::array<double, 4> cnt{
            rl[kRlMetEntDiscCnt],
            rl[kRlMetEntCallCnt],
            rl[kRlMetEntRiiCnt],
            rl[kRlMetEntKanCnt],
        };
        std::array<double, 4> mn{
            rl[kRlMetEntDiscSum],
            rl[kRlMetEntCallSum],
            rl[kRlMetEntRiiSum],
            rl[kRlMetEntKanSum],
        };
        for (sz k = 0U; k < 4U; ++k) {
            mn[k] = (cnt[k] > 0.0) ? (mn[k] / cnt[k]) : 0.0;
        }
        sh.ent->update_after_gen(done_gen, mn, cnt);
    }
}

}  // namespace hydra3::v71::ppo_detail
