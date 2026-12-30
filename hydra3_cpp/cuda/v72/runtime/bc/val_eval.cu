#include "v72_bc_host_pool.cuh"
#include "v72_bc_prefetch.cuh"
#include "v72_bc_rank_ctx.cuh"

namespace hydra3::v72 {

#ifdef HYDRA3_HAS_BC_RUST

ValMetrics run_bc_val_eval(
    BcRankCtx& r0,
    const H3BcManifest* manifest,
    const V72BcConfig& cfg,
    const V72ModelConfig& acfg,
    const V72ModelConfig& qcfg,
    const mahcu::State& dummy_state,
    const mahcu::Tables& tables,
    BcHostPool& host_pool
) {
    ValMetrics vm{};
    if (cfg.val_max_decisions == 0ULL) {
        return vm;
    }
    ck(cudaSetDevice(r0.dev), "bc val setDevice");
    ck(cudaStreamSynchronize(r0.enc_stream), "bc val sync enc");
    ck(cudaStreamSynchronize(r0.stream), "bc val sync stream");
    for (int s = 0; s < 2; ++s) {
        r0.slots[s].h2d_pending = false;
        r0.slots[s].encode_pending = false;
        r0.slots[s].consume_pending = false;
    }

    r0.actor.sync_bf16_from_ema(r0.stream);
    if (cfg.train_privq) {
        r0.privq.sync_bf16_from_ema(r0.stream);
    }

    const int B = r0.batch_size;
    const V72PayoffVec payoff = v72_payoff_vec(cfg.utility_mode, cfg.uma_lambda);
    auto& sl = r0.slots[0];

    H3BcV72StreamOpts vopts{};
    vopts.use_val = 1;
    vopts.chunk_decisions = std::min<Sz>(
        static_cast<Sz>(std::max(B, cfg.chunk_decisions)),
        static_cast<Sz>(std::max<U64>(static_cast<U64>(B), cfg.val_max_decisions))
    );
    vopts.num_workers = (cfg.num_workers > 0) ? static_cast<Sz>(cfg.num_workers) : 0U;
    vopts.has_shuffle_seed = 0;
    vopts.reservoir_decisions = 0U;
    vopts.player_weights_path_or_null = nullptr;
    vopts.actor_weight_min = 1.0F;
    vopts.actor_weight_max = 1.0F;
    vopts.critic_subsample_kyoku = 0;

    try {
        BcChunkPrefetcher pf(manifest, vopts);
        BcChunkCursor cur(pf);
        std::vector<H3BcV72RawDecision> batch_raw;

        ck(cudaMemsetAsync(r0.d_ce_stats7, 0, 7U * sizeof(float), r0.stream), "bc val zero ce");
        ck(cudaMemsetAsync(r0.d_val4, 0, 4U * sizeof(float), r0.stream), "bc val zero val4");

        U64 seen = 0ULL;
        while (seen < cfg.val_max_decisions) {
            const Sz want =
                static_cast<Sz>(std::min<U64>(static_cast<U64>(B), cfg.val_max_decisions - seen));
            const Sz got = cur.next_batch(batch_raw, want);
            if (got == 0U) {
                break;
            }
            seen += static_cast<U64>(got);

            // Previous val batch already synced tc2_ready_ev (after h2d_done_ev) on r0.stream,
            // so sl pinned buffers are safe to refill and r0.stream orders GPU buffer reuse.
            stage_slice_to_slot(
                sl,
                B,
                batch_raw.data(),
                static_cast<int>(got),
                dummy_state,
                tables,
                true,
                &host_pool
            );
            encode_slot_async(r0, sl, static_cast<int>(got), acfg, qcfg, payoff, true, r0.stream);
            ck(cudaEventSynchronize(sl.tc2_ready_ev), "bc val sync tc2");
            const int tc = static_cast<int>(std::min<U32>(sl.h_tc2_pin[0], r0.cap_cands));
            const int evlen = std::min<int>(r0.ev_stride, static_cast<int>(sl.h_tc2_pin[1]));
            if (tc <= 0) {
                continue;
            }

            V72ForwardInput ain{};
            ain.batch = B;
            ain.total_cands = tc;
            ain.tokens_bf16 = reinterpret_cast<const Bf16*>(sl.tok72_pub);
            ain.tok_ext_bf16 =
                acfg.is_v73_wire() ? reinterpret_cast<const Bf16*>(sl.tok_ext) : nullptr;
            ain.cand_feat_bf16 =
                acfg.is_v73_wire() ? reinterpret_cast<const Bf16*>(sl.cand_feat_c) : nullptr;
            ain.desc_i8 = sl.desc_compact;
            ain.offsets = sl.offsets;
            ain.legal_count = sl.lc;
            ain.events_u32 = (acfg.enable_event_gru && evlen > 0) ? sl.events_u32 : nullptr;
            ain.event_lens = (acfg.enable_event_gru && evlen > 0) ? sl.ev_lens : nullptr;
            ain.event_seq_len = acfg.enable_event_gru ? evlen : 0;
            ain.event_stride = acfg.enable_event_gru ? r0.ev_stride : 0;
            ain.skip_value_head = (cfg.train_privq || cfg.actor_rank4_weight <= 0.0F);
            ain.skip_belief_heads = true;
            ain.skip_q_pub_head = true;

            V72ForwardOutput aout{};
            v72_model_forward(r0.actor, r0.ws_a, ain, aout, false, r0.stream);

            launch_ce_loss_bwd_impl(
                {aout.action_logits,
                 sl.desc_compact,
                 sl.offsets,
                 sl.lc,
                 sl.d_chosen_idx,
                 sl.d_forced,
                 sl.d_actor_weight,
                 nullptr,
                 r0.d_ce_stats7,
                 B,
                 tc,
                 0.0F,
                 1.0F},
                r0.stream
            );

            const float* eval_q_rk4 = nullptr;
            const float* eval_v_rk4 =
                (!cfg.train_privq && cfg.actor_rank4_weight > 0.0F) ? aout.rank4_logits : nullptr;
            if (cfg.train_privq) {
                V72ForwardInput qin{};
                qin.batch = B;
                qin.total_cands = r0.need_privq_q ? tc : 0;
                qin.tokens_bf16 = reinterpret_cast<const Bf16*>(sl.tok72_priv);
                qin.tok_ext_bf16 =
                    qcfg.is_v73_wire() ? reinterpret_cast<const Bf16*>(sl.tok_ext) : nullptr;
                qin.cand_feat_bf16 = (r0.need_privq_q && qcfg.is_v73_wire())
                    ? reinterpret_cast<const Bf16*>(sl.cand_feat_c)
                    : nullptr;
                qin.desc_i8 = r0.need_privq_q ? sl.desc_compact : nullptr;
                qin.offsets = r0.need_privq_q ? sl.offsets : nullptr;
                qin.legal_count = r0.need_privq_q ? sl.lc : nullptr;
                qin.events_u32 = (qcfg.enable_event_gru && evlen > 0) ? sl.events_u32 : nullptr;
                qin.event_lens = (qcfg.enable_event_gru && evlen > 0) ? sl.ev_lens : nullptr;
                qin.event_seq_len = qcfg.enable_event_gru ? evlen : 0;
                qin.event_stride = qcfg.enable_event_gru ? r0.ev_stride : 0;
                qin.skip_value_head = (cfg.critic_rank4_weight <= 0.0F);
                qin.skip_belief_heads = true;
                qin.skip_q_pub_head = true;
                qin.q_payoff = payoff;
                qin.q_utility_mode = cfg.utility_mode;

                V72ForwardOutput qout{};
                v72_model_forward(r0.privq, r0.ws_q, qin, qout, false, r0.stream);
                eval_q_rk4 = qcfg.enable_dist_q_rank4 ? qout.q_rank4_logits : nullptr;
                eval_v_rk4 = (cfg.critic_rank4_weight > 0.0F) ? qout.rank4_logits : nullptr;
            }
            if (eval_q_rk4 != nullptr || eval_v_rk4 != nullptr) {
                const unsigned int raw_blk = static_cast<unsigned int>((B + 255) / 256);
                const unsigned int blks = (raw_blk < 64U) ? raw_blk : 64U;
                v72_bc_critic_eval_metrics_kernel<<<blks, 256U, 0U, r0.stream>>>(
                    {eval_q_rk4,
                     eval_v_rk4,
                     sl.offsets,
                     sl.lc,
                     sl.d_chosen_idx,
                     sl.d_critic_keep,
                     sl.d_rank4_rel,
                     r0.d_val4,
                     B}
                );
                ck(cudaGetLastError(), "v72_bc_critic_eval_metrics");
            }
        }

        ck(cudaMemcpyAsync(
               r0.h_ce_stats_pin,
               r0.d_ce_stats7,
               7U * sizeof(float),
               cudaMemcpyDeviceToHost,
               r0.stream
           ),
           "bc val d2h ce");
        ck(cudaMemcpyAsync(
               r0.h_val4_pin,
               r0.d_val4,
               4U * sizeof(float),
               cudaMemcpyDeviceToHost,
               r0.stream
           ),
           "bc val d2h val4");
        ck(cudaStreamSynchronize(r0.stream), "bc val sync");
        sl.h2d_pending = false;
        sl.encode_pending = false;
        sl.consume_pending = false;

        if (seen > 0ULL) {
            vm.ran = true;
            vm.decisions = seen;
            const double wsum = static_cast<double>(r0.h_ce_stats_pin[4]);
            if (wsum > 0.0) {
                vm.ce = static_cast<double>(r0.h_ce_stats_pin[0]) / wsum;
                vm.top1 = static_cast<double>(r0.h_ce_stats_pin[1]) / wsum;
                vm.top3 = static_cast<double>(r0.h_ce_stats_pin[2]) / wsum;
                vm.ent = static_cast<double>(r0.h_ce_stats_pin[3]) / wsum;
            }
            const double qcnt = static_cast<double>(r0.h_val4_pin[1]);
            const double vcnt = static_cast<double>(r0.h_val4_pin[3]);
            vm.q_ce = (qcnt > 0.0) ? (static_cast<double>(r0.h_val4_pin[0]) / qcnt) : 0.0;
            vm.v_ce = (vcnt > 0.0) ? (static_cast<double>(r0.h_val4_pin[2]) / vcnt) : 0.0;
        }
    } catch (...) {
        r0.actor.sync_bf16_from_f32(r0.stream);
        if (cfg.train_privq) {
            r0.privq.sync_bf16_from_f32(r0.stream);
        }
        (void)cudaStreamSynchronize(r0.stream);
        sl.h2d_pending = false;
        sl.encode_pending = false;
        sl.consume_pending = false;
        throw;
    }

    r0.actor.sync_bf16_from_f32(r0.stream);
    if (cfg.train_privq) {
        r0.privq.sync_bf16_from_f32(r0.stream);
    }
    return vm;
}

#endif

}  // namespace hydra3::v72
