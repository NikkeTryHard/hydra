#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <tuple>
#include <utility>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"
#include "ppo_v71_ddp_state.hpp"
#include "ppo_v71_ddp_worker_internal.hpp"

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

struct ActorStepDesc {
    int acc = 0;
    int ep = 0;
    bool bel = false;
    bool use_split = false;
    u64 step_salt = 0U;
};

struct ActorNfSummary {
    bool any_nf = false;
    bool all_nf = true;
    int skip_root = -1;
};

void broadcast_actor_asym_heal_r0(PpoDdpShared& sh, int bcast_root) {
    const sz world = sh.ranks.size();
    const sz act_bytes = sh.ranks[0]->act->total_numel() * sizeof(float);
    std::vector<void*> ao_m(world);
    std::vector<void*> ao_v(world);
    for (sz r = 0U; r < world; ++r) {
        ao_m[r] = sh.ranks[r]->ao->m_base();
        ao_v[r] = sh.ranks[r]->ao->v_base();
    }
    sh.coll->broadcast_bytes(sh.act_f32_ptrs, act_bytes, bcast_root, sh.train_streams);
    sh.coll->broadcast_bytes(ao_m, act_bytes, bcast_root, sh.train_streams);
    sh.coll->broadcast_bytes(ao_v, act_bytes, bcast_root, sh.train_streams);
    for (const auto& rp : sh.ranks) {
        cuda_check(cudaSetDevice(rp->dev_id), "ppo ddp actor nf heal dev");
        if (rp->act->precision() == PrecisionMode::Bf16Sr) {
            rp->act->sync_bf16_from_f32(false, 0ULL, 0U, rp->train_s);
        }
        cuda_check(cudaStreamSynchronize(rp->train_s), "ppo ddp actor nf heal sync");
    }
    cuda_check(cudaSetDevice(sh.devs[0]), "ppo ddp actor nf heal restore r0");
}

ActorNfSummary retire_actor_slot_r0(
    PpoDdpShared& sh,
    sz slot,
    int acc,
    int ep,
    bool bel,
    float lr,
    std::vector<bool>* nf_flags_out = nullptr
) {
    const V71PpoOptions& o = *sh.opt;
    const sz world = sh.ranks.size();
    V71PpoGenMetrics& out = *sh.cur_metrics;
    out.eff_lr = double{lr};
    ActorNfSummary nfs{};
    if (nf_flags_out != nullptr) {
        nf_flags_out->resize(world);
    }
    for (sz r = 0U; r < world; ++r) {
        const bool lnf = sh.ranks[r]->step_local_nf;
        if (nf_flags_out != nullptr) {
            (*nf_flags_out)[r] = lnf;
        }
        if (lnf) {
            nfs.any_nf = true;
            if (nfs.skip_root < 0) {
                nfs.skip_root = static_cast<int>(r);
            }
        } else {
            nfs.all_nf = false;
        }
    }
    sh.step_any_nf = nfs.any_nf;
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
    if (nfs.any_nf) {
        ++out.nonfinite_skips;
        sh.gen_had_nf_skip = true;
        return nfs;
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
    return nfs;
}

ActorNfSummary sync_and_retire_actor_slot(
    PpoDdpShared& sh,
    PpoDdpRankState& me,
    sz r_idx,
    sz slot,
    int acc,
    int ep,
    bool bel,
    float lr,
    bool heal_asym_now,
    std::vector<bool>* nf_flags_out = nullptr
) {
    cuda_check(cudaEventSynchronize(me.ev_step_done[slot]), "ppo ddp opt sync");
    const sz met_n = static_cast<sz>(acc) * kPpoDdpMetStride;
    me.step_local_gnsq = me.h_met_pin[slot]->data()[met_n];
    me.step_local_nf = (me.h_u32_pin[slot]->data()[0] != 0U) || !std::isfinite(me.step_local_gnsq);
    me.step_acc = acc;
    sh.bar->arrive_and_wait();
    if (sh.has_failed()) {
        return {};
    }
    ActorNfSummary nfs{};
    if (r_idx == 0U) {
        nfs = retire_actor_slot_r0(sh, slot, acc, ep, bel, lr, nf_flags_out);
        if (heal_asym_now && nfs.any_nf && !nfs.all_nf && nfs.skip_root >= 0) {
            broadcast_actor_asym_heal_r0(sh, nfs.skip_root);
        }
    }
    sh.bar->arrive_and_wait();
    return nfs;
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
    static_cast<void>(sync_and_retire_actor_slot(
        sh,
        me,
        r_idx,
        pipe.prev_slot,
        pipe.prev_acc,
        pipe.prev_ep,
        pipe.prev_bel,
        pipe.prev_lr,
        /*heal_asym_now=*/true
    ));
    if (sh.has_failed()) {
        return;
    }
    if (sh.step_any_nf) {
        me.ao->set_step(pipe.prev_step_before);
        me.ao->zero_grad(me.train_s);
    }
    pipe.has_prev = false;
}

namespace {

[[nodiscard]] u32 resolve_pipelined_asym_heal_r0(
    PpoDdpShared& sh,
    const ActorNfSummary& prev_nfs,
    const ActorNfSummary& cur_nfs,
    const std::vector<bool>& prev_nf_flags,
    const std::vector<bool>& cur_nf_flags,
    u32 prev_step_before,
    sz world
) {
    int bcast_root = 0;
    u32 aligned_step = prev_step_before;
    if (!cur_nfs.any_nf && prev_nfs.skip_root >= 0) {
        bcast_root = prev_nfs.skip_root;
        aligned_step = prev_step_before + 1U;
    } else if (cur_nfs.all_nf && prev_nfs.skip_root >= 0) {
        bcast_root = prev_nfs.skip_root;
        aligned_step = prev_step_before;
    } else if (prev_nfs.all_nf && cur_nfs.skip_root >= 0) {
        bcast_root = cur_nfs.skip_root;
        aligned_step = prev_step_before;
    } else {
        int both_skip = -1;
        for (sz r = 0U; r < world; ++r) {
            if (prev_nf_flags[r] && cur_nf_flags[r]) {
                both_skip = static_cast<int>(r);
                break;
            }
        }
        if (both_skip >= 0) {
            bcast_root = both_skip;
            aligned_step = prev_step_before;
        } else {
            bcast_root = 0;
            aligned_step =
                prev_step_before + (prev_nf_flags[0] ? 0U : 1U) + (cur_nf_flags[0] ? 0U : 1U);
        }
    }
    broadcast_actor_asym_heal_r0(sh, bcast_root);
    return aligned_step;
}

}  // namespace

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
    cp_ddp_s(me.h_met_pin[cur]->data(), me.d_met_stage, met_n * 4U, kD2H, s);
    cp_ddp_s(me.h_met_pin[cur]->data() + met_n, me.ao->grad_norm_sq(), 4U, kD2H, s);
    cp_ddp_s(me.h_u32_pin[cur]->data(), me.ao->nonfinite_flag(), 4U, kD2H, s);
    cuda_check(cudaEventRecord(me.ev_step_done[cur], s), "ppo ddp rec step_done");
    pipe.next_slot = 1U - cur;

    // 1-step host pipelining: retire `prev_slot` while `cur` executes on GPU.
    if (pipe.has_prev) {
        std::vector<bool> prev_nf_flags;
        const ActorNfSummary prev_nfs = sync_and_retire_actor_slot(
            sh,
            me,
            r_idx,
            pipe.prev_slot,
            pipe.prev_acc,
            pipe.prev_ep,
            pipe.prev_bel,
            pipe.prev_lr,
            /*heal_asym_now=*/false,
            (r_idx == 0U) ? &prev_nf_flags : nullptr
        );
        if (sh.has_failed()) {
            return;
        }
        if (sh.step_any_nf) {
            // Rare nonfinite on `prev`: drain already-enqueued `cur` before aligning step state
            // and healing actor weights + Adam moments immediately on any asymmetric rank split.
            cuda_check(cudaEventSynchronize(me.ev_step_done[cur]), "ppo ddp opt sync cur");
            me.step_local_gnsq = me.h_met_pin[cur]->data()[met_n];
            me.step_local_nf =
                (me.h_u32_pin[cur]->data()[0] != 0U) || !std::isfinite(me.step_local_gnsq);
            me.step_acc = sd.acc;
            sh.bar->arrive_and_wait();
            if (sh.has_failed()) {
                return;
            }
            if (r_idx == 0U) {
                std::vector<bool> cur_nf_flags;
                const ActorNfSummary cur_nfs =
                    retire_actor_slot_r0(sh, cur, sd.acc, sd.ep, sd.bel, lr, &cur_nf_flags);
                const bool prev_asym = prev_nfs.any_nf && !prev_nfs.all_nf;
                const bool cur_asym = cur_nfs.any_nf && !cur_nfs.all_nf;
                u32 aligned_step =
                    cur_nfs.any_nf ? pipe.prev_step_before : (pipe.prev_step_before + 1U);
                if (prev_asym || cur_asym) {
                    aligned_step = resolve_pipelined_asym_heal_r0(
                        sh,
                        prev_nfs,
                        cur_nfs,
                        prev_nf_flags,
                        cur_nf_flags,
                        pipe.prev_step_before,
                        world
                    );
                }
                for (const auto& rp : sh.ranks) {
                    rp->ao->set_step(aligned_step);
                }
            }
            sh.bar->arrive_and_wait();
            if (sh.has_failed()) {
                return;
            }
            if (sh.step_any_nf) {
                me.ao->zero_grad(s);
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
    cp_ddp_s(dm, cur_lv.d_metrics, static_cast<sz>(kRlLossMetricCount) * 4U, kD2D, s);
    if (ctx.bel) {
        cuda_check(cudaMemsetAsync(me.bv.d_losses_out, 0, 12U, s), "ppo ddp zero bl");
        const V71RlPhaseValues& ph = ctx.sh->ph;
        const BC
            bc{b, me.act->config().belief_rank, ph.w_b1, ph.w_b2a, ph.w_b2b, 0.0F, 0.0F, 21, 4};
        kernels::launch_v71_belief_loss_bwd(bc, me.bv, s);
        cp_ddp_s(dm + kRlLossMetricCount, me.bv.d_losses_out, 12U, kD2D, s);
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
            cp_ddp_s(me.d_mb_idx, me.perm + pos, static_cast<sz>(b) * 4U, kD2D, s);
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
        cp_ddp_s(me.d_mb_idx, me.perm + pos, static_cast<sz>(b) * 4U, kD2D, s);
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

}  // namespace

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
        cp_ddp_s(me.perm, hp.data(), static_cast<sz>(nd_common) * 4U, kH2D, s);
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
    cp_ddp_s(me.h_u32_pin[0]->data(), me.meta + 1, 4U, kD2H, s);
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

}  // namespace hydra3::v71::ppo_detail
