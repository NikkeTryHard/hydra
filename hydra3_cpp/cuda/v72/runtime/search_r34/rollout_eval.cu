#include "v72_search_r34_state.cuh"

namespace hydra3::v72 {

void SearchR34Run::run_rollout_wave(
    const std::vector<int>& cand_list,
    int w_off,
    int kr,
    int policy_tilt,
    const int* wave_world_orig
) {
    const int m_cnt = static_cast<int>(cand_list.size());
    const int lanes = m_cnt * kr;
    const U32 cap_cands_wave = static_cast<U32>(lanes) * static_cast<U32>(mahcu::kMaxActions);
    // Bug 3B: forward per-world seeds so all actions m=0..M-1 for world k draw identical
    // next-kyoku walls under `crn_round_wall_key = true`.
    batch_roll_
        ->tile_worlds_slice_from_async(*batch_worlds_, w_off, kr, m_cnt, stream, d_world_seeds_);
    if (wave_world_orig != nullptr) {
        ck(cudaMemcpyAsync(
               d_roll_world_orig_,
               wave_world_orig,
               static_cast<Sz>(kr) * sizeof(int),
               cudaMemcpyHostToDevice,
               stream
           ),
           "r4 worig h2d");
    }
    for (int m = 0; m < m_cnt; ++m) {
        stg.cands[m] = static_cast<std::int32_t>(cand_mahcu_all[cand_list[static_cast<Sz>(m)]]);
    }
    ck(cudaMemcpyAsync(
           d_cand_mahcu_,
           stg.cands,
           static_cast<Sz>(m_cnt) * 4U,
           cudaMemcpyHostToDevice,
           stream
       ),
       "r4 cands");
    v72_r4_fill_root_actions_kernel<<<
        static_cast<unsigned int>((lanes + 255) / 256),
        256U,
        0U,
        stream>>>(d_cand_mahcu_, d_roll_acts_, m_cnt, kr);
    if (use_kyoku_latch) {
        ck(cudaMemsetAsync(d_lane_latched_, 0, static_cast<Sz>(lanes), stream), "r4 zlat");
        ck(cudaMemsetAsync(d_latch_cnt_, 0, 2U * sizeof(U32), stream), "r4 zlcnt");
    }
    batch_roll_->step_cohort_async(d_roll_acts_, stream, true);
    ++res.total_rollout_plies;

    const bool need_roll_ev =
        rollout_model->cfg.enable_event_gru || (use_kyoku_latch && privq_opt->cfg.enable_event_gru);
    U32 latched_so_far = 0U;
    U32 max_latched_ev = 0U;

    for (int ply = 1; ply < D; ++ply) {
        mahcu::PacketV72DenseViews rpv{};
        rpv.tok_v71_bf16 = d_roll_tok71_;
        rpv.desc_i8 = d_roll_desc_d_;
        rpv.tok_v72_pub_bf16 = d_roll_tok72_;
        rpv.tok_v72_priv_bf16 = use_kyoku_latch ? d_roll_priv_ : nullptr;
        rpv.events_u32 = need_roll_ev ? d_roll_ev_ : nullptr;
        rpv.event_lens = need_roll_ev ? d_roll_evl_ : nullptr;
        batch_roll_->encode_packet_v72_dense_async(rpv, stream);
        batch_roll_->extract_lane_rollout_meta_async(d_roll_meta_, lanes, stream);
        v72_r4_extract_roll_done_kernel<<<
            static_cast<unsigned int>((lanes + 255) / 256),
            256U,
            0U,
            stream>>>(d_roll_meta_, d_roll_done_, lanes);
        if (use_kyoku_latch) {
            v72_r4_latch_kyoku_end_kernel<<<
                static_cast<unsigned int>((lanes + 3) / 4),
                128U,
                0U,
                stream>>>(
                {d_roll_priv_,
                 d_roll_meta_,
                 privq_opt->cfg.enable_event_gru ? d_roll_ev_ : nullptr,
                 privq_opt->cfg.enable_event_gru ? d_roll_evl_ : nullptr,
                 d_latched_priv_,
                 d_latched_meta_,
                 privq_opt->cfg.enable_event_gru ? d_latched_ev_ : nullptr,
                 privq_opt->cfg.enable_event_gru ? d_latched_evl_ : nullptr,
                 d_lane_latched_,
                 d_latch_cnt_,
                 lanes,
                 root_round_i,
                 root_honba_i,
                 0}
            );
            ck(cudaMemcpyAsync(
                   h_latch_cnt_pin_,
                   d_latch_cnt_,
                   2U * sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "r4 lcnt");
        }
        ck(cudaMemsetAsync(d_roll_tc2_, 0, 8U, stream), "r4 ztc");
        v72_r4_compact_desc_kernel<<<
            static_cast<unsigned int>((lanes + 3) / 4),
            128U,
            0U,
            stream>>>(
            {d_roll_desc_d_,
             rollout_model->cfg.enable_event_gru ? d_roll_evl_ : nullptr,
             use_kyoku_latch ? d_lane_latched_ : nullptr,
             d_roll_done_,
             d_roll_desc_c_,
             d_roll_offs_,
             d_roll_lc_,
             d_roll_tc2_,
             lanes,
             cap_cands_wave}
        );
        ck(cudaMemcpyAsync(h_tc2_pin_, d_roll_tc2_, 8U, cudaMemcpyDeviceToHost, stream), "r4 tc");
        ck(cudaStreamSynchronize(stream), "r4 tc sync");
        if (use_kyoku_latch) {
            latched_so_far = h_latch_cnt_pin_[0];
            max_latched_ev = h_latch_cnt_pin_[1];
            if (latched_so_far >= static_cast<U32>(lanes)) {
                break;
            }
        }
        const int tc = static_cast<int>(std::min<U32>(h_tc2_pin_[0], cap_cands_wave));
        if (tc <= 0) {
            break;
        }
        const int max_ev = std::min<int>(kV72MaxEvents, static_cast<int>(h_tc2_pin_[1]));
        V72ForwardInput fin_f{};
        fin_f.batch = lanes;
        fin_f.total_cands = tc;
        fin_f.tokens_bf16 = reinterpret_cast<const Bf16*>(d_roll_tok72_);
        fin_f.desc_i8 = d_roll_desc_c_;
        fin_f.offsets = d_roll_offs_;
        fin_f.legal_count = d_roll_lc_;
        fin_f.events_u32 =
            (rollout_model->cfg.enable_event_gru && max_ev > 0) ? d_roll_ev_ : nullptr;
        fin_f.event_lens =
            (rollout_model->cfg.enable_event_gru && max_ev > 0) ? d_roll_evl_ : nullptr;
        fin_f.event_seq_len = (rollout_model->cfg.enable_event_gru && max_ev > 0) ? max_ev : 0;
        fin_f.event_stride =
            (rollout_model->cfg.enable_event_gru && max_ev > 0) ? kV72MaxEvents : 0;
        fin_f.skip_value_head = true;
        fin_f.skip_belief_heads = true;
        V72ForwardOutput fout_f{};
        v72_model_forward(*rollout_model, ws_fast_, fin_f, fout_f, false, stream);
        v72_r4_pick_actions_kernel<<<
            static_cast<unsigned int>((lanes + 255) / 256),
            256U,
            0U,
            stream>>>(
            {fout_f.action_logits,
             d_roll_desc_c_,
             d_roll_offs_,
             d_roll_lc_,
             d_roll_acts_,
             d_roll_meta_,
             (wave_world_orig != nullptr) ? d_roll_world_orig_ : nullptr,
             lanes,
             kr,
             ply,
             inv_ft,
             cfg.rng_seed,
             policy_tilt,
             hero_seat_i}
        );
        batch_roll_->step_cohort_async(d_roll_acts_, stream, true);
        ++res.total_rollout_plies;
    }

    const std::uint16_t* leaf_priv_ptr = d_roll_priv_;
    const mahcu::LaneRolloutMeta* leaf_meta_ptr = d_roll_meta_;
    const U32* leaf_ev_ptr = d_roll_ev_;
    const std::int32_t* leaf_evl_ptr = d_roll_evl_;
    int leaf_max_ev = std::min<int>(kV72MaxEvents, root_ev_len + 2 * D + 4);

    if (use_kyoku_latch) {
        if (latched_so_far < static_cast<U32>(lanes)) {
            batch_roll_->extract_lane_rollout_meta_async(d_roll_meta_, lanes, stream);
            mahcu::PacketV72DenseViews lpv{};
            lpv.tok_v71_bf16 = d_roll_tok71_;
            lpv.desc_i8 = d_roll_desc_d_;
            lpv.tok_v72_pub_bf16 = d_roll_tok72_;
            lpv.tok_v72_priv_bf16 = d_roll_priv_;
            lpv.events_u32 = privq_opt->cfg.enable_event_gru ? d_roll_ev_ : nullptr;
            lpv.event_lens = privq_opt->cfg.enable_event_gru ? d_roll_evl_ : nullptr;
            batch_roll_->encode_packet_v72_dense_async(lpv, stream);
            v72_r4_latch_kyoku_end_kernel<<<
                static_cast<unsigned int>((lanes + 3) / 4),
                128U,
                0U,
                stream>>>(
                {d_roll_priv_,
                 d_roll_meta_,
                 privq_opt->cfg.enable_event_gru ? d_roll_ev_ : nullptr,
                 privq_opt->cfg.enable_event_gru ? d_roll_evl_ : nullptr,
                 d_latched_priv_,
                 d_latched_meta_,
                 privq_opt->cfg.enable_event_gru ? d_latched_ev_ : nullptr,
                 privq_opt->cfg.enable_event_gru ? d_latched_evl_ : nullptr,
                 d_lane_latched_,
                 d_latch_cnt_,
                 lanes,
                 root_round_i,
                 root_honba_i,
                 1}
            );
            ck(cudaMemcpyAsync(
                   h_latch_cnt_pin_,
                   d_latch_cnt_,
                   2U * sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "r4 lcnt final");
            ck(cudaStreamSynchronize(stream), "r4 lcnt sync");
            max_latched_ev = h_latch_cnt_pin_[1];
        }
        leaf_priv_ptr = d_latched_priv_;
        leaf_meta_ptr = d_latched_meta_;
        leaf_ev_ptr = d_latched_ev_;
        leaf_evl_ptr = d_latched_evl_;
        leaf_max_ev = std::min<int>(kV72MaxEvents, static_cast<int>(max_latched_ev));
    } else {
        batch_roll_->extract_lane_rollout_meta_async(d_roll_meta_, lanes, stream);
        mahcu::PacketV72DenseViews lpv{};
        lpv.tok_v71_bf16 = d_roll_tok71_;
        lpv.desc_i8 = d_roll_desc_d_;
        lpv.tok_v72_pub_bf16 = d_roll_tok72_;
        lpv.tok_v72_priv_bf16 = d_roll_priv_;
        lpv.events_u32 = privq_opt->cfg.enable_event_gru ? d_roll_ev_ : nullptr;
        lpv.event_lens = privq_opt->cfg.enable_event_gru ? d_roll_evl_ : nullptr;
        batch_roll_->encode_packet_v72_dense_async(lpv, stream);
    }

    V72ForwardInput fin_l{};
    fin_l.batch = lanes;
    fin_l.total_cands = 0;
    fin_l.tokens_bf16 = reinterpret_cast<const Bf16*>(leaf_priv_ptr);
    fin_l.events_u32 = (privq_opt->cfg.enable_event_gru && leaf_max_ev > 0) ? leaf_ev_ptr : nullptr;
    fin_l.event_lens =
        (privq_opt->cfg.enable_event_gru && leaf_max_ev > 0) ? leaf_evl_ptr : nullptr;
    fin_l.event_seq_len = (privq_opt->cfg.enable_event_gru && leaf_max_ev > 0) ? leaf_max_ev : 0;
    fin_l.event_stride = (privq_opt->cfg.enable_event_gru && leaf_max_ev > 0) ? kV72MaxEvents : 0;
    fin_l.q_payoff = payoff_vec;
    V72ForwardOutput fout_l{};
    v72_model_forward(*privq_opt, ws_leaf_q_, fin_l, fout_l, false, stream);

    v72_r4_eval_leaf_utility_kernel<<<
        static_cast<unsigned int>((lanes + 255) / 256),
        256U,
        0U,
        stream>>>(
        {leaf_meta_ptr, fout_l.rank4_logits, d_leaf_util_, payoff_vec, lanes, hero_seat_i}
    );
    ck(cudaMemcpyAsync(
           h_leaf_util_pin_,
           d_leaf_util_,
           static_cast<Sz>(lanes) * 4U,
           cudaMemcpyDeviceToHost,
           stream
       ),
       "r4 leaf d2h");
    ck(cudaStreamSynchronize(stream), "r4 leaf sync");
}

}  // namespace hydra3::v72
