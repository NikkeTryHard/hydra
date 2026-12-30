#include "v72_eval_context.cuh"

namespace hydra3::v72 {

void EvalRunContext::decode_queue_idx(
    const EvalContinuousState& st,
    int k,
    int& d_out,
    int& q_out
) const noexcept {
    if (st.bidir_unified) {
        d_out = k & 1;
        q_out = k >> 1;
    } else {
        d_out = 0;
        q_out = k;
    }
}

int EvalRunContext::harvest_and_stage_refill(EvalContinuousState& st, U32 pend_cnt) {
    if (pend_cnt == 0U) {
        return 0;
    }
    const U32 n_copy = std::min<U32>(pend_cnt, static_cast<U32>(B));
    ck(cudaMemcpyAsync(
           buf.h_done_records,
           buf.done_records,
           static_cast<Sz>(n_copy) * sizeof(EvalCompletedRecord),
           cudaMemcpyDeviceToHost,
           stream
       ),
       "eval d2h done recs");
    ck(cudaMemsetAsync(buf.d_counters + 6, 0, sizeof(U32), stream), "eval zero pend");
    ck(cudaStreamSynchronize(stream), "eval sync done recs");

    // Deterministic ascending lane order guarantees 100% repeatable lane->quad assignment!
    std::sort(
        buf.h_done_records,
        buf.h_done_records + n_copy,
        [](const EvalCompletedRecord& a, const EvalCompletedRecord& b) {
            return a.lane < b.lane;
        }
    );

    int n_refill = 0;
    for (U32 i = 0U; i < n_copy; ++i) {
        const EvalCompletedRecord& rec = buf.h_done_records[i];
        const int g = rec.lane;
        if (g < 0 || g >= B) {
            continue;
        }
        const int q = st.lane_quad[static_cast<Sz>(g)];
        if (q < 0) {
            continue;
        }
        const int d = st.lane_dir[static_cast<Sz>(g)];
        const int s = g & 3;
        auto& qs = st.qseats[d][static_cast<Sz>(q)];
        qs.rank[s] = static_cast<std::uint8_t>(std::min(3, static_cast<int>(rec.final_rank)));
        qs.score[s] = rec.final_score;
        if (cfg.use_aivat) {
            for (int c = 0; c < mahcu::kAivatChannels; ++c) {
                qs.cv[s][c] = rec.aivat_accum[c];
            }
        }
        qs.seen_mask = static_cast<std::uint8_t>(
            qs.seen_mask | static_cast<std::uint8_t>(1U << static_cast<unsigned int>(s))
        );
        ++st.games_finished;
        if (st.next_idx_for_seat[s] < st.total_quads) {
            const int nk = st.next_idx_for_seat[s]++;
            int nd = 0;
            int nq = 0;
            decode_queue_idx(st, nk, nd, nq);
            const bool nsw = st.bidir_unified ? (nd != 0) : st.single_swap;
            st.lane_dir[static_cast<Sz>(g)] = nd;
            st.lane_quad[static_cast<Sz>(g)] = nq;
            buf.h_refill_lanes[n_refill] = g;
            buf.h_refill_seeds[n_refill] =
                eval_quad_seed(cfg.seed, nq + 1, nsw, cfg.indep_dir_seeds);
            buf.h_refill_rng_keys[n_refill] = eval_slot_rng_key(cfg.seed, nq + 1, s, nsw);
            buf.h_refill_swap[n_refill] = nsw ? 1U : 0U;
            ++n_refill;
        } else {
            st.lane_quad[static_cast<Sz>(g)] = -1;
        }
    }
    if (n_refill > 0) {
        ck(cudaMemcpyAsync(
               buf.refill_lanes,
               buf.h_refill_lanes,
               static_cast<Sz>(n_refill) * sizeof(int),
               cudaMemcpyHostToDevice,
               stream
           ),
           "eval h2d refill lanes");
        ck(cudaMemcpyAsync(
               buf.refill_seeds,
               buf.h_refill_seeds,
               static_cast<Sz>(n_refill) * sizeof(U64),
               cudaMemcpyHostToDevice,
               stream
           ),
           "eval h2d refill seeds");
        ck(cudaMemcpyAsync(
               buf.refill_rng_keys,
               buf.h_refill_rng_keys,
               static_cast<Sz>(n_refill) * sizeof(U64),
               cudaMemcpyHostToDevice,
               stream
           ),
           "eval h2d refill rng keys");
        if (st.bidir_unified) {
            ck(cudaMemcpyAsync(
                   buf.refill_swap,
                   buf.h_refill_swap,
                   static_cast<Sz>(n_refill) * sizeof(std::uint8_t),
                   cudaMemcpyHostToDevice,
                   stream
               ),
               "eval h2d refill swap");
        }
    }
    return n_refill;
}

void EvalRunContext::enqueue_staged_refill(
    const EvalContinuousState& st,
    int n_refill,
    mahcu::fast::DeviceBatch& fast_fb,
    mahcu::Tables& fast_tbl
) {
    if (n_refill <= 0) {
        return;
    }
    const unsigned int r_blks = static_cast<unsigned int>((n_refill + 255) / 256);
    v72_eval_prepare_refill_kernel<<<r_blks, 256U, 0U, stream>>>(
        {buf.refill_lanes,
         buf.refill_seeds,
         buf.refill_rng_keys,
         st.bidir_unified ? buf.refill_swap : nullptr,
         n_refill,
         buf.lane_seeds,
         buf.lane_rng_keys,
         st.bidir_unified ? buf.lane_swap : nullptr,
         buf.latched_done,
         buf.lane_hanchan_flags,
         fast_fb.cold_queue,
         fast_fb.cold_count,
         cfg.use_aivat ? buf.aivat_states : nullptr}
    );
    ck(cudaGetLastError(), "eval prepare refill");
    mahcu::fast::launch_fast_reset_fallback(fast_fb, cfg.seed, fast_tbl, ecfg, stream);
    ck(cudaGetLastError(), "eval refill reset");
    batch->mark_fast_dirty();
    if (cfg.use_aivat) {
        batch->aivat_observe_post_step_async(buf.aivat_states, stream);
    }
}

void EvalRunContext::emit_dir(
    const EvalContinuousState& st,
    int d,
    std::vector<QuadEvalRecord>& dst
) {
    dst.clear();
    dst.reserve(static_cast<Sz>(dir_quads));
    for (int q = 0; q < dir_quads; ++q) {
        const auto& qs = st.qseats[d][static_cast<Sz>(q)];
        if (qs.seen_mask != 0xFU) {
            throw std::runtime_error(
                "run_v72_paired_eval: incomplete seat mask for quad " + std::to_string(q)
            );
        }
        QuadEvalRecord rec{};
        for (int r = 0; r < 4; ++r) {
            rec.p[r] = 0.0;
        }
        double sc = 0.0;
        for (int s = 0; s < 4; ++s) {
            const int rk = std::min(3, static_cast<int>(qs.rank[s]));
            rec.p[rk] += 0.25;
            sc += static_cast<double>(qs.score[s]);
            if (cfg.use_aivat) {
                for (int c = 0; c < mahcu::kAivatChannels; ++c) {
                    rec.cv[c] += 0.25 * static_cast<double>(qs.cv[s][c]);
                }
            }
        }
        rec.mean_score = sc * 0.25;
        dst.push_back(rec);
    }
}

void EvalRunContext::run_continuous(
    bool bidir_unified,
    bool single_swap,
    std::vector<QuadEvalRecord>& out_1v3,
    std::vector<QuadEvalRecord>& out_3v1
) {
    EvalContinuousState st{};
    st.bidir_unified = bidir_unified;
    st.single_swap = single_swap;
    const int n_dirs = bidir_unified ? 2 : 1;
    st.total_quads = dir_quads * n_dirs;
    st.total_games = st.total_quads * 4;
    st.qseats[0].resize(static_cast<Sz>(dir_quads));
    if (bidir_unified) {
        st.qseats[1].resize(static_cast<Sz>(dir_quads));
    }
    st.lane_quad.assign(static_cast<Sz>(B), -1);
    st.lane_dir.assign(static_cast<Sz>(B), 0);
    st.next_idx_for_seat[0] = wave_quads;
    st.next_idx_for_seat[1] = wave_quads;
    st.next_idx_for_seat[2] = wave_quads;
    st.next_idx_for_seat[3] = wave_quads;
    st.games_finished = 0;
    st.base_refill_thresh = std::clamp(B / 32, 4, 64);

    for (int k = 0; k < wave_quads; ++k) {
        int d = 0;
        int q = 0;
        decode_queue_idx(st, k, d, q);
        const bool sw = bidir_unified ? (d != 0) : single_swap;
        const U64 qseed = eval_quad_seed(cfg.seed, q + 1, sw, cfg.indep_dir_seeds);
        for (int s = 0; s < 4; ++s) {
            const int g = k * 4 + s;
            h_seeds[static_cast<Sz>(g)] = qseed;
            h_rng_keys[static_cast<Sz>(g)] = eval_slot_rng_key(cfg.seed, q + 1, s, sw);
            h_lane_swap[static_cast<Sz>(g)] = sw ? 1U : 0U;
            st.lane_dir[static_cast<Sz>(g)] = d;
            st.lane_quad[static_cast<Sz>(g)] = q;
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
    if (bidir_unified) {
        ck(cudaMemcpyAsync(
               buf.lane_swap,
               h_lane_swap.data(),
               static_cast<Sz>(B) * sizeof(std::uint8_t),
               cudaMemcpyHostToDevice,
               stream
           ),
           "eval h2d lane_swap");
    }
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
    ck(cudaMemsetAsync(buf.d_counters + 6, 0, sizeof(U32), stream), "eval zero pend");
    if (cfg.use_aivat) {
        batch->aivat_reset_async(buf.aivat_states, nullptr, stream);
        batch->aivat_observe_post_step_async(buf.aivat_states, stream);
    }

    const U32 cand_stream =
        make_v72_rng_stream(V72RngDomain::Eval, 0, (!bidir_unified && single_swap) ? 2 : 0);
    const U32 opp_stream =
        make_v72_rng_stream(V72RngDomain::Eval, 0, (!bidir_unified && single_swap) ? 3 : 1);

    const int n_waves_equiv = (st.total_quads + wave_quads - 1) / wave_quads;
    const int max_dir_ticks = std::max(kMaxEvalTicks, n_waves_equiv * kMaxEvalTicks);
    for (int tick = 0; tick < max_dir_ticks; ++tick) {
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

        // Zero counters [0..5] only; [6] accumulates newly-finished lanes until drained!
        ck(cudaMemsetAsync(buf.d_counters, 0, 6U * sizeof(U32), stream), "eval zero ctrs");
        v72_eval_latch_outcomes_kernel<<<blk_b, 256U, 0U, stream>>>(
            {buf.meta,
             fast_fb.hot,
             bidir_unified ? buf.lane_swap : nullptr,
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
             nullptr,
             cfg.use_aivat ? buf.aivat_states : nullptr,
             buf.done_records,
             buf.d_counters + 6,
             buf.pre_flags,
             B,
             (!bidir_unified && single_swap) ? 1 : 0}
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
            compact_side_desc(true, nullptr);
        }
        if (opp_is_hydra_exec) {
            compact_side_desc(false, nullptr);
        }

        ck(cudaMemcpyAsync(
               buf.h_u32_pinned,
               buf.d_counters,
               7U * sizeof(U32),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "eval d2h ctrs");
        ck(cudaStreamSynchronize(stream), "eval sync tick");

        const U32 done_cnt = buf.h_u32_pinned[0];
        const U32 pend_cnt = buf.h_u32_pinned[6];
        const int rem_queued = (st.total_quads - st.next_idx_for_seat[0]) +
            (st.total_quads - st.next_idx_for_seat[1]) +
            (st.total_quads - st.next_idx_for_seat[2]) + (st.total_quads - st.next_idx_for_seat[3]);
        if (done_cnt >= static_cast<U32>(B)) {
            const int nr = harvest_and_stage_refill(st, pend_cnt);
            if (nr > 0) {
                enqueue_staged_refill(st, nr, fast_fb, fast_tbl);
                continue;
            }
            break;
        }

        int staged_refill = 0;
        if (rem_queued > 0 && pend_cnt > 0U) {
            const int eff_thresh = std::min(st.base_refill_thresh, rem_queued);
            if (static_cast<int>(pend_cnt) >= eff_thresh) {
                staged_refill = harvest_and_stage_refill(st, pend_cnt);
            }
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
            {buf.meta,     nullptr,     bidir_unified ? buf.lane_swap : nullptr,
             buf.cand_act, buf.opp_act, buf.merged_act,
             nullptr,      nullptr,     nullptr,
             nullptr,      nullptr,     nullptr,
             nullptr,      nullptr,     nullptr,
             nullptr,      nullptr,     nullptr,
             nullptr,      B,           (!bidir_unified && single_swap) ? 1 : 0}
        );
        if (cfg.use_aivat) {
            batch->aivat_pre_action_ura_async(buf.merged_act, buf.aivat_states, stream);
        }
        batch->step_cohort_async(buf.merged_act, stream, true);
        v72_eval_record_combat_kernel<<<blk_b, 256U, 0U, stream>>>(
            {buf.meta,
             buf.pre_flags,
             buf.merged_act,
             buf.latched_done,
             bidir_unified ? buf.lane_swap : nullptr,
             fast_fb.hot,
             fast_fb.cold,
             buf.lane_hanchan_flags,
             buf.d_combat,
             B,
             (!bidir_unified && single_swap) ? 1 : 0}
        );
        if (cfg.use_aivat) {
            batch->aivat_observe_post_step_async(buf.aivat_states, stream);
        }
        if (staged_refill > 0) {
            enqueue_staged_refill(st, staged_refill, fast_fb, fast_tbl);
        }
    }

    if (st.games_finished != st.total_games) {
        throw std::runtime_error(
            "run_v72_paired_eval: continuous refill finished " + std::to_string(st.games_finished) +
            " of " + std::to_string(st.total_games) + " games"
        );
    }
    emit_dir(st, 0, out_1v3);
    if (bidir_unified) {
        emit_dir(st, 1, out_3v1);
    }
}

}  // namespace hydra3::v72
