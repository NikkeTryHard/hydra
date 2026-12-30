#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <span>
#include <thread>
#include <tuple>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/device_profile.hpp"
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
using std::tie;
using std::tuple;

template <class... Ts>
void reserve_or_bind(ArenaPlanner& p, GpuArena& a, sz n, bool bind, Ts*&... qs) {
    if (n > 0U) {
        ((qs = bind ? a.at<Ts>(p.reserve<Ts>(n, 64U)) : (void(p.reserve<Ts>(n, 64U)), qs)), ...);
    }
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
