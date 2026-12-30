#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

void DdpStage2aRunner::run_ddp_ref_sweep(RlRank& rk, const V72ModelParams& ref_m, float* dst_lp) {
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
                 nullptr,
                 nullptr,
                 nullptr,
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
            if (acfg.is_v73_wire() && rk.pack_cand_feat != nullptr) {
                constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
                ck(cudaMemcpyAsync(
                       rk.pack_cand_feat,
                       rk.cand_feat_c + tu * cc * kCfCols,
                       static_cast<Sz>(tc0) * kCfCols * sizeof(std::uint16_t),
                       cudaMemcpyDeviceToDevice,
                       rk.stream
                   ),
                   "ddp pack rcf0");
                ck(cudaMemcpyAsync(
                       rk.pack_cand_feat + static_cast<Sz>(tc0) * kCfCols,
                       rk.cand_feat_c + (tu + 1U) * cc * kCfCols,
                       static_cast<Sz>(tc1) * kCfCols * sizeof(std::uint16_t),
                       cudaMemcpyDeviceToDevice,
                       rk.stream
                   ),
                   "ddp pack rcf1");
            }
            V72ForwardInput fin_r{};
            fin_r.batch = b_eff;
            fin_r.total_cands = tc_eff;
            fin_r.tokens_bf16 = reinterpret_cast<const Bf16*>(
                rk.tok_pub + tu * b * static_cast<Sz>(kV72PublicWireFloats)
            );
            if (acfg.is_v73_wire()) {
                fin_r.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                    rk.tok_ext + tu * b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                );
                fin_r.cand_feat_bf16 = reinterpret_cast<const Bf16*>(rk.pack_cand_feat);
            }
            fin_r.desc_i8 = rk.pack_desc;
            fin_r.offsets = rk.pack_offsets;
            fin_r.legal_count = rk.lc + tu * b;
            fin_r.events_u32 =
                (acfg.enable_event_gru && max_ev > 0) ? (rk.ev_u32 + tu * b * ev_s) : nullptr;
            fin_r.event_lens = (acfg.enable_event_gru && max_ev > 0) ? (rk.evl + tu * b) : nullptr;
            fin_r.event_seq_len = acfg.enable_event_gru ? max_ev : 0;
            fin_r.event_stride = acfg.enable_event_gru ? ev_stride : 0;
            fin_r.skip_value_head = true;
            fin_r.skip_belief_heads = true;
            fin_r.skip_q_pub_head = true;
            V72ForwardOutput fout_r{};
            v72_model_forward(ref_m, rk.ws_a, fin_r, fout_r, false, rk.stream);
            launch_v72_logsoftmax_sample(
                {b_eff, 0.0F, 0ULL},
                {fout_r.action_logits,
                 nullptr,
                 fin_r.offsets,
                 fin_r.legal_count,
                 rk.pack_tmp_lp,
                 nullptr,
                 nullptr,
                 nullptr,
                 nullptr},
                rk.stream
            );
            gh200::launch_v72_gh200_unpack_pair_f32(
                {static_cast<U32>(tc0), static_cast<U32>(tc1)},
                rk.pack_tmp_lp,
                dst_lp + tu * cc,
                dst_lp + (tu + 1U) * cc,
                rk.stream
            );
            t += 2;
        } else {
            const int max_ev = rk.ev_t[tu];
            V72ForwardInput fin_r{};
            fin_r.batch = B;
            fin_r.total_cands = tc0;
            fin_r.tokens_bf16 = reinterpret_cast<const Bf16*>(
                rk.tok_pub + tu * b * static_cast<Sz>(kV72PublicWireFloats)
            );
            if (acfg.is_v73_wire()) {
                fin_r.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                    rk.tok_ext + tu * b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                );
                fin_r.cand_feat_bf16 = reinterpret_cast<const Bf16*>(
                    rk.cand_feat_c + tu * cc * static_cast<Sz>(kV73CandFeatCols)
                );
            }
            fin_r.desc_i8 = rk.desc_c + tu * cc * 16U;
            fin_r.offsets = rk.offs + tu * b;
            fin_r.legal_count = rk.lc + tu * b;
            fin_r.events_u32 =
                (acfg.enable_event_gru && max_ev > 0) ? (rk.ev_u32 + tu * b * ev_s) : nullptr;
            fin_r.event_lens = (acfg.enable_event_gru && max_ev > 0) ? (rk.evl + tu * b) : nullptr;
            fin_r.event_seq_len = acfg.enable_event_gru ? max_ev : 0;
            fin_r.event_stride = acfg.enable_event_gru ? ev_stride : 0;
            fin_r.skip_value_head = true;
            fin_r.skip_belief_heads = true;
            fin_r.skip_q_pub_head = true;
            V72ForwardOutput fout_r{};
            v72_model_forward(ref_m, rk.ws_a, fin_r, fout_r, false, rk.stream);
            launch_v72_logsoftmax_sample(
                {B, 0.0F, 0ULL},
                {fout_r.action_logits,
                 nullptr,
                 fin_r.offsets,
                 fin_r.legal_count,
                 dst_lp + tu * cc,
                 nullptr,
                 nullptr,
                 nullptr,
                 nullptr},
                rk.stream
            );
            ++t;
        }
    }
}

}  // namespace hydra3::v72::ddp
