#include "v72_bc_host_pool.cuh"
#include "v72_bc_rank_ctx.cuh"

namespace hydra3::v72 {

#ifdef HYDRA3_HAS_BC_RUST

void stage_slice_to_slot(
    BcRankCtx::BcEncodedSlot& sl,
    int B,
    const H3BcV72RawDecision* raw_slice,
    int valid_n,
    const mahcu::State& dummy_state,
    const mahcu::Tables& tables,
    bool for_eval,
    BcHostPool* pool_opt
) {
    auto fill_valid = [&](int i) {
        const Sz iu = static_cast<Sz>(i);
        const H3BcV72RawDecision& raw = raw_slice[iu];
        v72_bc_raw_to_mahcu_state(raw, sl.h_states_pin[iu], &tables);
        sl.h_meta.chosen_aid[iu] = raw.chosen_action_id;
        sl.h_meta.forced[iu] = raw.forced;
        sl.h_meta.critic_keep[iu] = raw.critic_keep;
        sl.h_meta.actor_seat[iu] = raw.pub.seat;
        sl.h_meta.actor_weight[iu] = for_eval ? 1.0F : raw.actor_weight;
        sl.h_meta.kyoku_delta_pts[iu] = static_cast<float>(raw.kyoku_delta_pts);
        const Sz b4 = iu * 4U;
        for (int p = 0; p < 4; ++p) {
            sl.h_meta.term_ranks4[b4 + static_cast<Sz>(p)] = raw.term_ranks4[p];
        }
    };

    if (pool_opt != nullptr) {
        pool_opt->parallel_for(valid_n, fill_valid);
    } else {
        for (int i = 0; i < valid_n; ++i) {
            fill_valid(i);
        }
    }
    pad_slot_tail(sl, valid_n, B, dummy_state);
}

// Phase A (training): wait for slot reuse across all W ranks, then convert all `got`
// raw decisions in one Grace-wide parallel_for into ranks[r]->slots[slot_idx].
void stage_global_to_slots(
    const std::vector<std::unique_ptr<BcRankCtx>>& ranks,
    int slot_idx,
    const H3BcV72RawDecision* raw_data,
    Sz got,
    const mahcu::State& dummy_state,
    const mahcu::Tables& tables,
    BcHostPool& host_pool,
    std::vector<int>& r_cnt_out
) {
    const int W = static_cast<int>(ranks.size());
    const Sz wu = static_cast<Sz>(W);
    for (int r = 0; r < W; ++r) {
        auto& rk = *ranks[static_cast<Sz>(r)];
        wait_slot_reusable(rk, rk.slots[slot_idx]);
    }

    const Sz base_n = got / wu;
    const Sz rem_n = got % wu;
    for (int r = 0; r < W; ++r) {
        r_cnt_out[static_cast<Sz>(r)] =
            static_cast<int>(base_n + (static_cast<Sz>(r) < rem_n ? 1U : 0U));
    }

    const Sz split = rem_n * (base_n + 1U);
    host_pool.parallel_for(static_cast<int>(got), [&](int idx_i) {
        const Sz idx = static_cast<Sz>(idx_i);
        Sz r_u = 0U;
        Sz loc_u = 0U;
        if (idx < split) {
            r_u = idx / (base_n + 1U);
            loc_u = idx - r_u * (base_n + 1U);
        } else {
            const Sz rem_idx = idx - split;
            r_u = rem_n + (rem_idx / base_n);
            loc_u = rem_idx % base_n;
        }
        auto& sl = ranks[r_u]->slots[slot_idx];
        const H3BcV72RawDecision& raw = raw_data[idx];
        v72_bc_raw_to_mahcu_state(raw, sl.h_states_pin[loc_u], &tables);
        sl.h_meta.chosen_aid[loc_u] = raw.chosen_action_id;
        sl.h_meta.forced[loc_u] = raw.forced;
        sl.h_meta.critic_keep[loc_u] = raw.critic_keep;
        sl.h_meta.actor_seat[loc_u] = raw.pub.seat;
        sl.h_meta.actor_weight[loc_u] = raw.actor_weight;
        sl.h_meta.kyoku_delta_pts[loc_u] = static_cast<float>(raw.kyoku_delta_pts);
        const Sz b4 = loc_u * 4U;
        for (int p = 0; p < 4; ++p) {
            sl.h_meta.term_ranks4[b4 + static_cast<Sz>(p)] = raw.term_ranks4[p];
        }
    });

    for (int r = 0; r < W; ++r) {
        auto& rk = *ranks[static_cast<Sz>(r)];
        pad_slot_tail(
            rk.slots[slot_idx],
            r_cnt_out[static_cast<Sz>(r)],
            rk.batch_size,
            dummy_state
        );
    }
}

// Phase B: enqueue all H2D copies, MahCu v7.2/v7.3 packet encoding, B2 unpack, padded-aux
// masking, chosen-action matching, and Q/cand target scatter asynchronously on `enc_s`.
void encode_slot_async(
    BcRankCtx& rk,
    BcRankCtx::BcEncodedSlot& sl,
    int valid_n,
    const V72ModelConfig& acfg,
    const V72ModelConfig& qcfg,
    const V72PayoffVec& payoff,
    bool for_eval,
    cudaStream_t enc_s
) {
    const int B = rk.batch_size;
    const Sz bu = static_cast<Sz>(B);

    sl.batch->upload_states_async(sl.h_states_pin, B, enc_s);
    ck(cudaMemcpyAsync(sl.d_chosen_aid, sl.h_meta.chosen_aid, bu, cudaMemcpyHostToDevice, enc_s),
       "bc h2d chosen_aid");
    ck(cudaMemcpyAsync(sl.d_forced, sl.h_meta.forced, bu, cudaMemcpyHostToDevice, enc_s),
       "bc h2d forced");
    ck(cudaMemcpyAsync(sl.d_critic_keep, sl.h_meta.critic_keep, bu, cudaMemcpyHostToDevice, enc_s),
       "bc h2d critic_keep");
    ck(cudaMemcpyAsync(sl.d_actor_seat, sl.h_meta.actor_seat, bu, cudaMemcpyHostToDevice, enc_s),
       "bc h2d actor_seat");
    ck(cudaMemcpyAsync(
           sl.d_term_ranks4,
           sl.h_meta.term_ranks4,
           bu * 4U,
           cudaMemcpyHostToDevice,
           enc_s
       ),
       "bc h2d term_ranks4");
    ck(cudaMemcpyAsync(
           sl.d_actor_weight,
           sl.h_meta.actor_weight,
           bu * sizeof(float),
           cudaMemcpyHostToDevice,
           enc_s
       ),
       "bc h2d actor_weight");
    ck(cudaMemcpyAsync(
           sl.d_kyoku_delta_pts,
           sl.h_meta.kyoku_delta_pts,
           bu * sizeof(float),
           cudaMemcpyHostToDevice,
           enc_s
       ),
       "bc h2d kyoku_delta");
    ck(cudaEventRecord(sl.h2d_done_ev, enc_s), "bc rec h2d done");
    sl.h2d_pending = true;

    const bool need_events = acfg.enable_event_gru || (rk.train_privq && qcfg.enable_event_gru);
    mahcu::PacketV72DenseViews pv{};
    pv.tok_v71_bf16 = sl.tok71_bf16;
    pv.desc_i8 = sl.desc_dense;
    pv.tok_v72_pub_bf16 = sl.tok72_pub;
    pv.events_u32 = need_events ? sl.events_u32 : nullptr;
    pv.event_lens = need_events ? sl.ev_lens : nullptr;
    pv.tok_v72_priv_bf16 = rk.train_privq ? sl.tok72_priv : nullptr;
    pv.b1_cd1_4x37 = (!for_eval && rk.need_b1) ? sl.b1_counts : nullptr;
    pv.b1_row_sums_4 = (!for_eval && rk.need_b1) ? sl.b1_rows : nullptr;
    pv.b1_col_sums_37 = (!for_eval && rk.need_b1) ? sl.b1_cols : nullptr;
    pv.b2_wait_u64 = (!for_eval && rk.need_b2) ? sl.b2_wait_u64 : nullptr;
    pv.b2_danger_u64 = (!for_eval && rk.need_b2) ? sl.b2_danger_u64 : nullptr;
    pv.tok_ext_bf16 = rk.need_v73 ? sl.tok_ext : nullptr;
    pv.cand_feat_bf16 = rk.need_v73 ? sl.cand_feat_c : nullptr;
    pv.reading_opp_f32 = (!for_eval && rk.need_reading) ? sl.reading_opp : nullptr;
    pv.reading_tile_f32 = (!for_eval && rk.need_reading) ? sl.reading_tile : nullptr;
    pv.max_events = rk.ev_stride;
    pv.enable_s3_equiv = acfg.enable_s3_equiv || (rk.train_privq && qcfg.enable_s3_equiv);
    pv.compact_desc_i8 = sl.desc_compact;
    pv.compact_offsets = sl.offsets;
    pv.compact_lc = sl.lc;
    pv.d_tc2_out = sl.d_tc2;
    pv.h_tc2_pinned = sl.h_tc2_pin;
    pv.tc2_ready_event = sl.tc2_ready_ev;
    pv.compact_cap_cands = rk.cap_cands;

    {
        const mahcu::cuda_detail::ScopedPacketV72PrivFactorizationA fact_a_guard(true);
        sl.batch->encode_packet_v72_dense_async(pv, enc_s);
    }

    if (!for_eval && rk.need_b2) {
        const unsigned int blks_b2 = static_cast<unsigned int>((B * 102 + 255) / 256);
        v72_bc_unpack_b2_kernel<<<blks_b2, 256U, 0U, enc_s>>>(
            {sl.b2_wait_u64, sl.b2_danger_u64, sl.d_chosen_aid, sl.b2_wait, sl.b2_danger, B}
        );
        ck(cudaGetLastError(), "v72_bc_unpack_b2");
    }
    if (!for_eval && valid_n < B && (rk.need_b1 || rk.need_reading)) {
        const unsigned int blks_m = static_cast<unsigned int>((B + 255) / 256);
        v72_bc_mask_padded_aux_kernel<<<blks_m, 256U, 0U, enc_s>>>(
            {sl.d_chosen_aid,
             rk.need_b1 ? sl.b1_rows : nullptr,
             rk.need_b1 ? sl.b1_cols : nullptr,
             rk.need_b1 ? sl.b1_counts : nullptr,
             rk.need_reading ? sl.reading_opp : nullptr,
             rk.need_reading ? sl.reading_tile : nullptr,
             B}
        );
        ck(cudaGetLastError(), "v72_bc_mask_padded_aux");
    }

    launch_match_chosen_impl(
        {sl.desc_compact,
         sl.offsets,
         sl.lc,
         sl.d_chosen_aid,
         sl.d_term_ranks4,
         sl.d_actor_seat,
         sl.d_critic_keep,
         sl.d_chosen_idx,
         sl.d_rank4_rel,
         sl.d_hlgauss_mask,
         rk.d_mismatch,
         B},
        enc_s
    );

    if (!for_eval && (rk.need_privq_q || rk.need_cand_target)) {
        launch_scatter_q_targets_impl(
            {sl.offsets,
             sl.lc,
             sl.d_chosen_idx,
             sl.d_critic_keep,
             sl.d_rank4_rel,
             sl.d_kyoku_delta_pts,
             rk.need_privq_q ? sl.d_q_rk4_soft : nullptr,
             rk.need_privq_q ? sl.d_q_rk4_mask : nullptr,
             rk.need_privq_q ? sl.d_q_targets : nullptr,
             rk.need_privq_q ? sl.d_q_mask : nullptr,
             rk.qboost_4seat ? sl.d_q_rk4_opp_soft : nullptr,
             rk.qboost_4seat ? sl.d_q_rk4_opp_mask : nullptr,
             rk.need_cand_target ? sl.d_cand_target : nullptr,
             rk.need_cand_target ? sl.d_cand_target_mask : nullptr,
             payoff,
             B},
            enc_s
        );
    }

    ck(cudaEventRecord(sl.encode_done_ev, enc_s), "bc rec encode done");
    sl.encode_pending = true;
}

#endif

}  // namespace hydra3::v72
