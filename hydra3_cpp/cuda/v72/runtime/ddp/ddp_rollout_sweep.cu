#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

void DdpStage2aRunner::rollout_rank_privq_sweep(RlRank& rk) {
    const bool pure_v_priv_sweep =
        (!cfg.use_q_boost && cfg.alpha_q_start <= 0.0F && cfg.alpha_q_end <= 0.0F &&
         !cfg.dr_control_variate && !cfg.kuba_baseline && eff_qpub_w <= 0.0F && !regret_active &&
         cfg.q_rk4_weight <= 0.0F && cfg.q_mse_weight <= 0.0F && !cfg.qboost_4seat &&
         num_forks <= 0);
    const float* beh_base = has_league ? rk.beh_lp : rk.old_lp;
    for (int t = 0; t < T;) {
        const Sz tu = static_cast<Sz>(t);
        const int tc0 = rk.tc_t[tu];
        if (tc0 <= 0) {
            ++t;
            continue;
        }
        const bool can_pair = rk.pack2_enabled && (t + 1 < T) && (rk.tc_t[tu + 1U] > 0) &&
            (tc0 + rk.tc_t[tu + 1U] <= static_cast<int>(2U * cap_cands));
        if (can_pair) {
            const int tc1 = rk.tc_t[tu + 1U];
            const int tc_eff = tc0 + tc1;
            const int b_eff = 2 * B;
            const int max_ev = std::max(rk.ev_t[tu], rk.ev_t[tu + 1U]);
            if (!pure_v_priv_sweep) {
                gh200::launch_v72_gh200_pack_pair_offsets(
                    {B, static_cast<U32>(tc0)},
                    {rk.offs + tu * b, rk.offs + (tu + 1U) * b, rk.pack_offsets},
                    rk.stream
                );
                gh200::launch_v72_gh200_pack_pair_cands(
                    {static_cast<U32>(tc0), static_cast<U32>(tc1)},
                    {rk.desc_c + tu * cc * 16U,
                     rk.desc_c + (tu + 1U) * cc * 16U,
                     rk.pack_desc,
                     beh_base + tu * cc,
                     beh_base + (tu + 1U) * cc,
                     rk.pack_old_lp,
                     nullptr,
                     nullptr,
                     nullptr,
                     nullptr,
                     nullptr,
                     nullptr,
                     nullptr,
                     nullptr,
                     nullptr},
                    rk.stream
                );
                if (qcfg.is_v73_wire() && rk.pack_cand_feat != nullptr) {
                    constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
                    ck(cudaMemcpyAsync(
                           rk.pack_cand_feat,
                           rk.cand_feat_c + tu * cc * kCfCols,
                           static_cast<Sz>(tc0) * kCfCols * sizeof(std::uint16_t),
                           cudaMemcpyDeviceToDevice,
                           rk.stream
                       ),
                       "ddp pack qcf0");
                    ck(cudaMemcpyAsync(
                           rk.pack_cand_feat + static_cast<Sz>(tc0) * kCfCols,
                           rk.cand_feat_c + (tu + 1U) * cc * kCfCols,
                           static_cast<Sz>(tc1) * kCfCols * sizeof(std::uint16_t),
                           cudaMemcpyDeviceToDevice,
                           rk.stream
                       ),
                       "ddp pack qcf1");
                }
            }
            V72ForwardInput fin_q{};
            fin_q.batch = b_eff;
            fin_q.total_cands = pure_v_priv_sweep ? 0 : tc_eff;
            fin_q.tokens_bf16 = reinterpret_cast<const Bf16*>(
                rk.tok_priv + tu * b * static_cast<Sz>(kV72PrivWireFloats)
            );
            if (qcfg.is_v73_wire()) {
                fin_q.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                    rk.tok_ext + tu * b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                );
                fin_q.cand_feat_bf16 =
                    pure_v_priv_sweep ? nullptr : reinterpret_cast<const Bf16*>(rk.pack_cand_feat);
            }
            fin_q.desc_i8 = pure_v_priv_sweep ? nullptr : rk.pack_desc;
            fin_q.offsets = pure_v_priv_sweep ? nullptr : rk.pack_offsets;
            fin_q.legal_count = pure_v_priv_sweep ? nullptr : (rk.lc + tu * b);
            fin_q.events_u32 =
                (qcfg.enable_event_gru && max_ev > 0) ? (rk.ev_u32 + tu * b * ev_s) : nullptr;
            fin_q.event_lens = (qcfg.enable_event_gru && max_ev > 0) ? (rk.evl + tu * b) : nullptr;
            fin_q.event_seq_len = qcfg.enable_event_gru ? max_ev : 0;
            fin_q.event_stride = qcfg.enable_event_gru ? ev_stride : 0;
            fin_q.skip_value_head = false;
            fin_q.emit_regret_head = regret_active;
            fin_q.q_payoff = payoff_vec;
            if constexpr (requires { fin_q.q_lane_lambda_opt; }) {
                fin_q.q_lane_lambda_opt = cfg.multi_lambda ? rk.lane_lambda : nullptr;
                fin_q.q_utility_mode = cfg.utility_mode;
            }
            V72ForwardOutput fout_q{};
            v72_model_forward(rk.privq_ema, rk.ws_q, fin_q, fout_q, false, rk.stream);
            launch_v72_extract_act_rank4_probs(
                b_eff,
                fout_q.rank4_logits,
                rk.v_rk4_act + tu * b * 4U,
                rk.stream
            );
            if (eff_qpub_w > 0.0F && fout_q.q_rank4_logits != nullptr) {
                launch_v72_extract_q_rank4_probs_bf16(
                    {fout_q.q_rank4_logits,
                     rk.priv_q_rk4_bf16 + tu * cc * 4U,
                     rk.priv_q_rk4_bf16 + (tu + 1U) * cc * 4U,
                     tc0,
                     tc1},
                    rk.stream
                );
            }
            if (eff_vh_priv_beta > 0.0F) {
                launch_v72_extract_priv_vh_probs_bf16(
                    {fout_q.rank4_logits,
                     fout_q.hlgauss_logits,
                     rk.priv_v_rk4_bf16 + tu * b * 16U,
                     rk.priv_v_hlg_bf16 + tu * b * static_cast<Sz>(acfg.hl_gauss_bins),
                     b_eff,
                     acfg.hl_gauss_bins},
                    rk.stream
                );
            }
            if (!pure_v_priv_sweep) {
                gh200::launch_v72_gh200_unpack_pair_f32(
                    {static_cast<U32>(tc0), static_cast<U32>(tc1)},
                    fout_q.action_logits,
                    rk.qp + tu * cc,
                    rk.qp + (tu + 1U) * cc,
                    rk.stream
                );
                if (regret_active && fout_q.regret_logits != nullptr) {
                    gh200::launch_v72_gh200_unpack_pair_f32(
                        {static_cast<U32>(tc0), static_cast<U32>(tc1)},
                        fout_q.regret_logits,
                        rk.regret_priv + tu * cc,
                        rk.regret_priv + (tu + 1U) * cc,
                        rk.stream
                    );
                }
            }
            if (cfg.use_q_boost) {
                launch_v72_compute_v_exp(
                    b_eff,
                    {rk.pack_offsets,
                     rk.lc + tu * b,
                     rk.pack_old_lp,
                     fout_q.action_logits,
                     rk.ve + tu * b,
                     rk.ch + tu * b,
                     rk.q_ch + tu * b,
                     qboost4_active ? fout_q.action_q4_rel : nullptr,
                     qboost4_active ? (rk.v_exp4_rel + tu * b * 4U) : nullptr,
                     qboost4_active ? (rk.q_ch4_rel + tu * b * 4U) : nullptr},
                    rk.stream
                );
            } else {
                launch_v72_compute_v_state_from_rk4(
                    b_eff,
                    rk.v_rk4_act + tu * b * 4U,
                    cfg.multi_lambda ? rk.lane_lambda : nullptr,
                    cfg.utility_mode,
                    cfg.uma_lambda,
                    rk.ve + tu * b,
                    rk.stream
                );
            }
            t += 2;
        } else {
            const int max_ev = rk.ev_t[tu];
            V72ForwardInput fin_q{};
            fin_q.batch = B;
            fin_q.total_cands = pure_v_priv_sweep ? 0 : tc0;
            fin_q.tokens_bf16 = reinterpret_cast<const Bf16*>(
                rk.tok_priv + tu * b * static_cast<Sz>(kV72PrivWireFloats)
            );
            if (qcfg.is_v73_wire()) {
                fin_q.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                    rk.tok_ext + tu * b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                );
                fin_q.cand_feat_bf16 = pure_v_priv_sweep
                    ? nullptr
                    : reinterpret_cast<const Bf16*>(
                          rk.cand_feat_c + tu * cc * static_cast<Sz>(kV73CandFeatCols)
                      );
            }
            fin_q.desc_i8 = pure_v_priv_sweep ? nullptr : (rk.desc_c + tu * cc * 16U);
            fin_q.offsets = pure_v_priv_sweep ? nullptr : (rk.offs + tu * b);
            fin_q.legal_count = pure_v_priv_sweep ? nullptr : (rk.lc + tu * b);
            fin_q.events_u32 =
                (qcfg.enable_event_gru && max_ev > 0) ? (rk.ev_u32 + tu * b * ev_s) : nullptr;
            fin_q.event_lens = (qcfg.enable_event_gru && max_ev > 0) ? (rk.evl + tu * b) : nullptr;
            fin_q.event_seq_len = qcfg.enable_event_gru ? max_ev : 0;
            fin_q.event_stride = qcfg.enable_event_gru ? ev_stride : 0;
            fin_q.skip_value_head = false;
            fin_q.emit_regret_head = regret_active;
            fin_q.q_payoff = payoff_vec;
            if constexpr (requires { fin_q.q_lane_lambda_opt; }) {
                fin_q.q_lane_lambda_opt = cfg.multi_lambda ? rk.lane_lambda : nullptr;
                fin_q.q_utility_mode = cfg.utility_mode;
            }
            V72ForwardOutput fout_q{};
            v72_model_forward(rk.privq_ema, rk.ws_q, fin_q, fout_q, false, rk.stream);
            launch_v72_extract_act_rank4_probs(
                B,
                fout_q.rank4_logits,
                rk.v_rk4_act + tu * b * 4U,
                rk.stream
            );
            if (eff_qpub_w > 0.0F && fout_q.q_rank4_logits != nullptr) {
                launch_v72_extract_q_rank4_probs_bf16(
                    {fout_q.q_rank4_logits, rk.priv_q_rk4_bf16 + tu * cc * 4U, nullptr, tc0, 0},
                    rk.stream
                );
            }
            if (eff_vh_priv_beta > 0.0F) {
                launch_v72_extract_priv_vh_probs_bf16(
                    {fout_q.rank4_logits,
                     fout_q.hlgauss_logits,
                     rk.priv_v_rk4_bf16 + tu * b * 16U,
                     rk.priv_v_hlg_bf16 + tu * b * static_cast<Sz>(acfg.hl_gauss_bins),
                     B,
                     acfg.hl_gauss_bins},
                    rk.stream
                );
            }
            if (!pure_v_priv_sweep) {
                ck(cudaMemcpyAsync(
                       rk.qp + tu * cc,
                       fout_q.action_logits,
                       static_cast<Sz>(tc0) * 4U,
                       cudaMemcpyDeviceToDevice,
                       rk.stream
                   ),
                   "qp");
                if (regret_active && fout_q.regret_logits != nullptr) {
                    ck(cudaMemcpyAsync(
                           rk.regret_priv + tu * cc,
                           fout_q.regret_logits,
                           static_cast<Sz>(tc0) * 4U,
                           cudaMemcpyDeviceToDevice,
                           rk.stream
                       ),
                       "ddp regret_priv");
                }
            }
            if (cfg.use_q_boost) {
                launch_v72_compute_v_exp(
                    B,
                    {fin_q.offsets,
                     fin_q.legal_count,
                     beh_base + tu * cc,
                     rk.qp + tu * cc,
                     rk.ve + tu * b,
                     rk.ch + tu * b,
                     rk.q_ch + tu * b,
                     qboost4_active ? fout_q.action_q4_rel : nullptr,
                     qboost4_active ? (rk.v_exp4_rel + tu * b * 4U) : nullptr,
                     qboost4_active ? (rk.q_ch4_rel + tu * b * 4U) : nullptr},
                    rk.stream
                );
            } else {
                launch_v72_compute_v_state_from_rk4(
                    B,
                    rk.v_rk4_act + tu * b * 4U,
                    cfg.multi_lambda ? rk.lane_lambda : nullptr,
                    cfg.utility_mode,
                    cfg.uma_lambda,
                    rk.ve + tu * b,
                    rk.stream
                );
            }
            ++t;
        }
    }
}

}  // namespace hydra3::v72::ddp
