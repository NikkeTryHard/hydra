#include "v72_eval_context.cuh"

namespace hydra3::v72 {

void EvalRunContext::compact_side_desc(bool is_cand, std::uint8_t* lc_full_opt) {
    const bool side_v73 = is_cand ? cand_is_v73 : opp_is_v73;
    const EvalCompactArgs ca{
        buf.desc_dense,
        is_cand ? buf.cand_desc_compact : buf.opp_desc_compact,
        side_v73 ? buf.cand_feat_dense : nullptr,
        side_v73 ? (is_cand ? buf.cand_feat_compact : buf.opp_cand_feat_compact) : nullptr,
        is_cand ? buf.cand_slot_masks : buf.opp_slot_masks,
        is_cand ? buf.cand_offsets : buf.opp_offsets,
        is_cand ? buf.cand_lc : buf.opp_lc,
        lc_full_opt,
        is_cand ? buf.cand_active_lanes : buf.opp_active_lanes,
        is_cand ? (buf.d_counters + 2) : (buf.d_counters + 3),
        is_cand ? (buf.d_counters + 4) : (buf.d_counters + 5),
        B,
        buf.compact_cap,
        buf.cap_cands
    };
    v72_eval_count_desc_kernel<<<cmp_blks, 128U, 0U, stream>>>(ca);
    v72_eval_scan_offsets_kernel<<<1U, 256U, 0U, stream>>>(ca);
    v72_eval_compact_desc_kernel<<<cmp_blks, 128U, 0U, stream>>>(ca);
}

void EvalRunContext::run_infer_both(const EvalInferSide& cs, const EvalInferSide& os) {
    if (fused_v72_mirror) {
        cand_m.infer_actions(*batch, buf, cs, stream);
        return;
    }
    if (cand_is_hydra != opp_is_hydra && stream_opp != nullptr) {
        const bool ext_active = cand_is_hydra ? (os.active_n > 0) : (cs.active_n > 0);
        if (ext_active) {
            ck(cudaEventRecord(ev_infer_start, stream), "eval rec infer start");
            ck(cudaStreamWaitEvent(stream_opp, ev_infer_start, 0U), "eval wait infer start");
        }
        // Launch Hydra (zero host sync) first on `stream`, then external (Mortal/Epsilon,
        // which syncs for Pass-2/meta) on `stream_opp` so both execute concurrently on GPU!
        if (cand_is_hydra) {
            cand_m.infer_actions(*batch, buf, cs, stream);
            if (os.active_n > 0) {
                opp_m.infer_actions(*batch, buf, os, stream_opp);
            }
        } else {
            opp_m.infer_actions(*batch, buf, os, stream);
            if (cs.active_n > 0) {
                cand_m.infer_actions(*batch, buf, cs, stream_opp);
            }
        }
        if (ext_active) {
            ck(cudaEventRecord(ev_opp_done, stream_opp), "eval rec opp done");
            ck(cudaStreamWaitEvent(stream, ev_opp_done, 0U), "eval wait opp done");
        }
    } else {
        cand_m.infer_actions(*batch, buf, cs, stream);
        opp_m.infer_actions(*batch, buf, os, stream);
    }
}

std::vector<QuadEvalRecord> EvalRunContext::run_wave_direction(bool swap_seats) {
    std::vector<QuadEvalRecord> out;
    out.reserve(static_cast<Sz>(dir_quads));
    const U32 cand_stream = make_v72_rng_stream(V72RngDomain::Eval, 0, swap_seats ? 2 : 0);
    const U32 opp_stream = make_v72_rng_stream(V72RngDomain::Eval, 0, swap_seats ? 3 : 1);

    int quads_done = 0;
    while (quads_done < dir_quads) {
        const int active_quads = std::min(wave_quads, dir_quads - quads_done);
        for (int q = 0; q < wave_quads; ++q) {
            const U64 qseed =
                eval_quad_seed(cfg.seed, quads_done + q + 1, swap_seats, cfg.indep_dir_seeds);
            for (int s = 0; s < 4; ++s) {
                const Sz idx = static_cast<Sz>(q * 4 + s);
                h_seeds[idx] = qseed;
                h_rng_keys[idx] = eval_slot_rng_key(cfg.seed, quads_done + q + 1, s, swap_seats);
            }
        }
        ck(cudaMemcpyAsync(
               buf.lane_seeds,
               h_seeds.data(),
               static_cast<Sz>(B) * sizeof(U64),
               cudaMemcpyHostToDevice,
               stream
           ),
           "eval h2d seeds");
        ck(cudaMemcpyAsync(
               buf.lane_rng_keys,
               h_rng_keys.data(),
               static_cast<Sz>(B) * sizeof(U64),
               cudaMemcpyHostToDevice,
               stream
           ),
           "eval h2d rng keys");
        batch->reset_with_seeds_async(buf.lane_seeds, stream);
        mahcu::fast::DeviceBatch fast_fb{};
        mahcu::Tables fast_tbl{};
        batch->get_fast_device_handles(&fast_fb, &fast_tbl);
        ck(cudaMemsetAsync(buf.latched_done, 0, static_cast<Sz>(B), stream), "eval zero latch");
        ck(cudaMemsetAsync(
               buf.lane_hanchan_flags,
               0,
               static_cast<Sz>(B) * sizeof(std::uint16_t),
               stream
           ),
           "eval zero hf");
        ck(cudaMemsetAsync(buf.final_rank, 0, static_cast<Sz>(B), stream), "eval zero rank");
        ck(cudaMemsetAsync(buf.final_score, 0, static_cast<Sz>(B) * sizeof(std::int32_t), stream),
           "eval zero score");
        if (cfg.use_aivat) {
            batch->aivat_reset_async(buf.aivat_states, nullptr, stream);
            batch->aivat_observe_post_step_async(buf.aivat_states, stream);
        }

        bool wave_done = false;
        for (int tick = 0; tick < kMaxEvalTicks; ++tick) {
            batch->extract_lane_rollout_meta_async(buf.meta, B, stream);
            if (need_v72) {
                mahcu::PacketV72DenseViews pv{};
                pv.tok_v71_bf16 = buf.tok71_bf16;
                pv.desc_i8 = buf.desc_dense;
                pv.tok_v72_pub_bf16 = buf.tok72_pub_bf16;
                pv.events_u32 = need_events ? buf.events_u32 : nullptr;
                pv.event_lens = need_events ? buf.event_lens : nullptr;
                pv.tok_ext_bf16 = need_v73_wire ? buf.tok_ext_bf16 : nullptr;
                pv.cand_feat_bf16 = need_v73_wire ? buf.cand_feat_dense : nullptr;
                pv.max_events = eval_max_events;
                pv.enable_s3_equiv = false;  // applied per-side on compacted tokens after gather
                batch->encode_packet_v72_dense_async(pv, stream);
            } else if (need_v71) {
                mahcu::PacketV71DenseViews pv{};
                pv.tokens_bf16 = buf.tok71_bf16;
                pv.desc_i8 = buf.desc_dense;
                batch->encode_packet_v71_dense_async(pv, stream);
            }

            ck(cudaMemsetAsync(buf.d_counters, 0, 6U * sizeof(U32), stream), "eval zero ctrs");
            v72_eval_latch_outcomes_kernel<<<blk_b, 256U, 0U, stream>>>(
                {buf.meta,
                 fast_fb.hot,
                 nullptr,
                 buf.cand_act,
                 buf.opp_act,
                 nullptr,
                 buf.latched_done,
                 buf.final_rank,
                 buf.final_score,
                 buf.d_counters + 0,
                 need_events ? buf.event_lens : nullptr,
                 buf.d_counters + 1,
                 buf.cand_lane_mask,
                 buf.opp_lane_mask,
                 (s_eng != nullptr) ? buf.lc : nullptr,
                 nullptr,
                 nullptr,
                 nullptr,
                 buf.pre_flags,
                 B,
                 swap_seats ? 1 : 0}
            );
            v72_eval_compact_active_lanes_kernel<<<1U, 256U, 0U, stream>>>(
                {buf.cand_lane_mask,
                 buf.opp_lane_mask,
                 buf.cand_active_lanes,
                 buf.d_counters + 2,
                 buf.opp_active_lanes,
                 buf.d_counters + 3,
                 B,
                 fused_v72_mirror ? 1 : 0}
            );

            if (cand_is_hydra) {
                compact_side_desc(true, (s_eng != nullptr) ? buf.lc : nullptr);
            }
            if (opp_is_hydra_exec) {
                compact_side_desc(false, nullptr);
            }

            ck(cudaMemcpyAsync(
                   buf.h_u32_pinned,
                   buf.d_counters,
                   6U * sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "eval d2h ctrs");
            ck(cudaStreamSynchronize(stream), "eval sync tick");
            if (buf.h_u32_pinned[0] >= static_cast<U32>(B)) {
                wave_done = true;
                break;
            }
            const int active_evlen =
                std::max(1, std::min<int>(eval_max_events, static_cast<int>(buf.h_u32_pinned[1])));
            const int cand_act_n = static_cast<int>(buf.h_u32_pinned[2]);
            const int opp_act_n = static_cast<int>(buf.h_u32_pinned[3]);
            const int cand_tc = static_cast<int>(std::min<U32>(buf.h_u32_pinned[4], buf.cap_cands));
            const int opp_tc = static_cast<int>(std::min<U32>(buf.h_u32_pinned[5], buf.cap_cands));

            ++rng_tick;
            run_infer_both(
                {buf.cand_lane_mask,
                 buf.cand_active_lanes,
                 buf.cand_desc_compact,
                 cand_is_v73 ? buf.cand_feat_compact : nullptr,
                 buf.cand_offsets,
                 buf.cand_lc,
                 cand_act_n,
                 cand_tc,
                 active_evlen,
                 inv_t_c,
                 rng_tick,
                 cfg.seed,
                 cand_stream,
                 buf.cand_logits,
                 buf.cand_act,
                 fused_v72_mirror ? buf.opp_act : nullptr,
                 fast_fb.hot,
                 active_agari_0ply},
                {buf.opp_lane_mask,
                 buf.opp_active_lanes,
                 buf.opp_desc_compact,
                 opp_is_v73 ? buf.opp_cand_feat_compact : nullptr,
                 buf.opp_offsets,
                 buf.opp_lc,
                 opp_act_n,
                 opp_tc,
                 active_evlen,
                 inv_t_o,
                 rng_tick,
                 cfg.seed,
                 opp_stream,
                 buf.opp_logits,
                 buf.opp_act,
                 nullptr,
                 fast_fb.hot,
                 false}
            );
            v72_eval_merge_actions_kernel<<<blk_b, 256U, 0U, stream>>>(
                {buf.meta, nullptr, nullptr,           buf.cand_act, buf.opp_act, buf.merged_act,
                 nullptr,  nullptr, nullptr,           nullptr,      nullptr,     nullptr,
                 nullptr,  nullptr, nullptr,           nullptr,      nullptr,     nullptr,
                 nullptr,  B,       swap_seats ? 1 : 0}
            );

            apply_search_overrides(quads_done, swap_seats);
            if (cfg.use_aivat) {
                batch->aivat_pre_action_ura_async(buf.merged_act, buf.aivat_states, stream);
            }
            batch->step_cohort_async(buf.merged_act, stream, true);
            v72_eval_record_combat_kernel<<<blk_b, 256U, 0U, stream>>>(
                {buf.meta,
                 buf.pre_flags,
                 buf.merged_act,
                 buf.latched_done,
                 nullptr,
                 fast_fb.hot,
                 fast_fb.cold,
                 buf.lane_hanchan_flags,
                 buf.d_combat,
                 active_quads * 4,
                 swap_seats ? 1 : 0}
            );
            if (cfg.use_aivat) {
                batch->aivat_observe_post_step_async(buf.aivat_states, stream);
            }
        }
        if (!wave_done) {
            throw std::runtime_error(
                "run_v72_paired_eval: wave exceeded kMaxEvalTicks=" + std::to_string(kMaxEvalTicks)
            );
        }

        ck(cudaMemcpyAsync(
               h_ranks.data(),
               buf.final_rank,
               static_cast<Sz>(B),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "eval d2h ranks");
        ck(cudaMemcpyAsync(
               h_scores.data(),
               buf.final_score,
               static_cast<Sz>(B) * sizeof(std::int32_t),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "eval d2h scores");
        if (cfg.use_aivat) {
            ck(cudaMemcpyAsync(
                   h_aivat.data(),
                   buf.aivat_states,
                   static_cast<Sz>(B) * sizeof(mahcu::AivatLaneState),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "eval d2h aivat");
        }
        ck(cudaStreamSynchronize(stream), "eval sync wave");

        for (int q = 0; q < active_quads; ++q) {
            QuadEvalRecord rec{};
            for (int r = 0; r < 4; ++r) {
                rec.p[r] = 0.0;
            }
            double sc = 0.0;
            for (int s = 0; s < 4; ++s) {
                const Sz idx = static_cast<Sz>(q * 4 + s);
                const int rk = std::min(3, static_cast<int>(h_ranks[idx]));
                rec.p[rk] += 0.25;
                sc += static_cast<double>(h_scores[idx]);
                if (cfg.use_aivat) {
                    for (int c = 0; c < mahcu::kAivatChannels; ++c) {
                        rec.cv[c] += 0.25 * static_cast<double>(h_aivat[idx].accum[c]);
                    }
                }
            }
            rec.mean_score = sc * 0.25;
            out.push_back(rec);
        }
        quads_done += active_quads;
    }
    return out;
}

void EvalRunContext::run_eval_pass(
    bool enable_agari_pass,
    std::vector<QuadEvalRecord>& q_1v3,
    std::vector<QuadEvalRecord>& q_3v1,
    unsigned long long combat_out[2 * kEvalCombatSlots]
) {
    active_agari_0ply = enable_agari_pass;
    rng_tick = 0ULL;
    q_1v3.clear();
    q_3v1.clear();
    ck(cudaMemsetAsync(
           buf.d_combat,
           0,
           static_cast<Sz>(2 * kEvalCombatSlots) * sizeof(unsigned long long),
           stream
       ),
       "eval zero combat");
    if (use_unified_bidir) {
        run_continuous(true, false, q_1v3, q_3v1);
    } else if (cfg.continuous_refill && s_eng == nullptr && dir_quads > wave_quads) {
        std::vector<QuadEvalRecord> unused_3v1;
        run_continuous(false, false, q_1v3, unused_3v1);
        if (cfg.bidirectional) {
            run_continuous(false, true, q_3v1, unused_3v1);
        }
    } else {
        q_1v3 = run_wave_direction(false);
        if (cfg.bidirectional) {
            q_3v1 = run_wave_direction(true);
        }
    }
    ck(cudaMemcpyAsync(
           combat_out,
           buf.d_combat,
           static_cast<Sz>(2 * kEvalCombatSlots) * sizeof(unsigned long long),
           cudaMemcpyDeviceToHost,
           stream
       ),
       "eval d2h combat");
    ck(cudaStreamSynchronize(stream), "eval sync combat");
}

}  // namespace hydra3::v72
