#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "params_internal.hpp"

namespace hydra3::v72 {

LayoutOffsets build_layout(const V72ModelConfig& c, bool enable_qboost_4seat, LayoutBuilder& lb) {
    const int eff_d = c.effective_depth();
    if (c.depth <= 0 || c.depth > kV72MaxDepth || eff_d <= 0 || eff_d > kV72MaxDepth ||
        c.width <= 0 || (c.width % 64) != 0 || c.rec_loops < 1 || c.rec_loops > kV72MaxRecLoops) {
        throw std::invalid_argument(
            "V72ModelConfig: invalid depth/effective_depth/width/rec_loops"
        );
    }
    if (c.rec_core_len > 0 &&
        (c.rec_core_start < 0 || c.rec_core_start + c.rec_core_len > c.depth)) {
        throw std::invalid_argument("V72ModelConfig: invalid rec_core_start/rec_core_len");
    }
    LayoutOffsets o{};
    const int W = c.width;
    const int F = c.swiglu_ff;
    const int H = c.heads;
    const int De = c.event_dim;

    // Region A: Muon 2D matrices
    for (int l = 0; l < c.depth; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        o.w_qgkv[l] = lb.add_muon(p + "w_qgkv", 4 * W, W, 4, false, true, false, 4 * H);
        o.w_o[l] = lb.add_muon(p + "w_o", W, W, 1, true, true, false, H);
        o.w_gate_up[l] = lb.add_muon(p + "w_gate_up", 2 * F, W, 2);
        o.w_down[l] = lb.add_muon(p + "w_down", W, F, 1);
    }
    o.w_tile_prim = lb.add_muon("scorer.w_tile_prim", W, W, 1);
    o.w_tile_edit = lb.add_muon("scorer.w_tile_edit", W, W, 1);
    o.w_seat = lb.add_muon("scorer.w_seat", W, W, 1);
    o.w_glob = lb.add_muon("scorer.w_glob", W, W, 1);
    if (c.is_v73_wire()) {
        o.w_hero_seat = lb.add_muon("scorer.w_hero_seat", W, W, 1, false, false, false, 0, true);
    }
    o.w_scorer_mid = lb.add_muon("scorer.w_mid", W, W, 1);
    o.w_critic_in = lb.add_muon("critic.w_in", W, 4 * W, 1);
    o.w_sb1 = lb.add_muon("critic.w_sb1", W, W, 1, false, false, true, 0);
    o.w_sb2 = lb.add_muon("critic.w_sb2", W, W, 1, false, false, true, 0);
    o.muon_numel = align_up(lb.cur, kAlignElems);
    lb.cur = o.muon_numel;

    // Region B: AdamW params (embeddings, stem, GRU, norms, biases, output heads)
    const Sz wu = static_cast<Sz>(W);
    o.w_stem = lb.add_adam("stem.w", {wu, static_cast<Sz>(c.wire_width)});
    if (c.is_v73_wire()) {
        o.w_stem_ext = lb.add_adam("stem.w_ext", {wu, static_cast<Sz>(c.tok_ext_cols())});
    }
    o.pos_emb = lb.add_adam("stem.pos_emb", {39U, wu});
    o.gamma_stem = lb.add_adam("stem.gamma", {wu});

    if (c.enable_event_gru) {
        const Sz deu = static_cast<Sz>(De);
        o.eg_emb_table =
            lb.add_adam("event_gru.emb_table", {static_cast<Sz>(kEventEmbTotalRows), deu});
        o.eg_dw1_w = lb.add_adam("event_gru.dw1_w", {static_cast<Sz>(c.event_conv_k), deu});
        o.eg_dw1_b = lb.add_adam("event_gru.dw1_b", {deu});
        o.eg_dw2_w = lb.add_adam("event_gru.dw2_w", {static_cast<Sz>(c.event_conv_k), deu});
        o.eg_dw2_b = lb.add_adam("event_gru.dw2_b", {deu});
        o.eg_gru_wx = lb.add_adam("event_gru.gru_wx", {deu, 3U * deu});
        o.eg_gru_wh = lb.add_adam("event_gru.gru_wh", {deu, 3U * deu});
        o.eg_gru_bx = lb.add_adam("event_gru.gru_bx", {3U * deu});
        o.eg_gru_bh = lb.add_adam("event_gru.gru_bh", {3U * deu});
        o.eg_w_out_proj = lb.add_adam("event_gru.w_out_proj", {wu, 2U * deu});
    }

    for (int l = 0; l < c.depth; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        o.gamma_pre_attn[l] = lb.add_adam(p + "gamma_pre_attn", {wu});
        o.gamma_q[l] = lb.add_adam(p + "gamma_q", {wu});
        o.gamma_k[l] = lb.add_adam(p + "gamma_k", {wu});
        if (c.enable_graph_bias) {
            o.b_graph[l] = lb.add_adam(
                p + "b_graph",
                {static_cast<Sz>(H), static_cast<Sz>(c.graph_edge_types())}
            );
        }
        o.gamma_pre_ffn[l] = lb.add_adam(p + "gamma_pre_ffn", {wu});
    }
    if (c.enable_attn_res) {
        for (int q = 0; q < 2 * eff_d + 1; ++q) {
            o.attnres_q[q] = lb.add_adam("attnres.q." + std::to_string(q), {wu});
        }
    }
    if (c.rec_core_len > 0 && c.rec_loops > 1) {
        for (int p = 1; p < c.rec_loops; ++p) {
            o.loop_emb[p] = lb.add_adam("rec.loop_emb." + std::to_string(p), {wu});
        }
    }
    o.gamma_final = lb.add_adam("final_norm.gamma", {wu});

    o.kind_emb = lb.add_adam("scorer.kind_emb", {13U, wu});
    o.scal_emb = lb.add_adam("scorer.scal_emb", {14U, wu});
    o.null_prim = lb.add_adam("scorer.null_prim", {wu});
    o.null_seat = lb.add_adam("scorer.null_seat", {wu});
    o.edit_cnt_emb = lb.add_adam("scorer.edit_cnt_emb", {4U, wu});
    o.edit_red_emb = lb.add_adam("scorer.edit_red_emb", {wu});
    if (c.is_v73_wire()) {
        o.chi_geom_emb = lb.add_adam("scorer.chi_geom_emb", {3U, wu});
        o.w_cand_feat =
            lb.add_adam("scorer.w_cand_feat", {wu, static_cast<Sz>(c.cand_feat_cols())});
        if (c.enable_cand_direct && !c.is_priv_qcritic) {
            o.w_cand_direct =
                lb.add_adam("scorer.w_cand_direct", {13U, static_cast<Sz>(c.cand_feat_cols())});
        }
    }
    o.b_scorer = lb.add_adam("scorer.b", {wu});
    o.b_scorer_mid = lb.add_adam("scorer.b_mid", {wu});
    o.w_scorer_out = lb.add_adam("scorer.w_out", {wu});
    o.b_scorer_out = lb.add_adam("scorer.b_out", {1U});
    if (c.is_priv_qcritic && c.enable_dist_q_rank4) {
        o.w_q_rank4 = lb.add_adam("scorer.w_q_rank4", {4U, wu});
        o.b_q_rank4 = lb.add_adam("scorer.b_q_rank4", {4U});
        if (enable_qboost_4seat) {
            o.w_q_rank4_opp = lb.add_adam("scorer.w_q_rank4_opp", {12U, wu});
            o.b_q_rank4_opp = lb.add_adam("scorer.b_q_rank4_opp", {12U});
        }
    }
    if (!c.is_priv_qcritic && c.enable_actor_q_pub_rank4) {
        o.w_q_pub_rank4 = lb.add_adam("scorer.w_q_pub_rank4", {4U, wu});
        o.b_q_pub_rank4 = lb.add_adam("scorer.b_q_pub_rank4", {4U});
    }

    o.pma_seeds = lb.add_adam("critic.pma_seeds", {4U, wu});
    o.b_critic_in = lb.add_adam("critic.b_in", {wu});
    o.alpha_sb1 = lb.add_adam("critic.alpha_sb1", {1U});
    o.alpha_sb2 = lb.add_adam("critic.alpha_sb2", {1U});
    o.w_rank4 = lb.add_adam("critic.w_rank4", {16U, wu});
    o.b_rank4 = lb.add_adam("critic.b_rank4", {16U});
    o.w_hlgauss = lb.add_adam("critic.w_hlgauss", {static_cast<Sz>(c.hl_gauss_bins), wu});
    o.b_hlgauss = lb.add_adam("critic.b_hlgauss", {static_cast<Sz>(c.hl_gauss_bins)});

    if (!c.is_priv_qcritic) {
        o.w_b1_seat = lb.add_adam("belief.w_b1_seat", {static_cast<Sz>(kV72BeliefRank), wu});
        o.w_b1_tile = lb.add_adam("belief.w_b1_tile", {static_cast<Sz>(kV72BeliefRank), wu});
        o.w_b1_red5 = lb.add_adam("belief.w_b1_red5", {3U * static_cast<Sz>(kV72BeliefRank), wu});
        o.b1_bias = lb.add_adam("belief.b1_bias", {4U, 37U});
        o.w_b2_wait = lb.add_adam("belief.w_b2_wait", {3U, wu});
        o.b_b2_wait = lb.add_adam("belief.b_b2_wait", {3U});
        o.w_b2_danger = lb.add_adam("belief.w_b2_danger", {3U, wu});
        o.b_b2_danger = lb.add_adam("belief.b_b2_danger", {3U});
        if (c.enable_reading_heads) {
            o.w_read_opp =
                lb.add_adam("reading.w_opp_seat", {static_cast<Sz>(kV73ReadingOppDim), wu});
            o.b_read_opp = lb.add_adam("reading.b_opp_seat", {static_cast<Sz>(kV73ReadingOppDim)});
            o.w_read_tile =
                lb.add_adam("reading.w_tile_dpts", {static_cast<Sz>(kV73ReadingTileDim), wu});
            o.b_read_tile =
                lb.add_adam("reading.b_tile_dpts", {static_cast<Sz>(kV73ReadingTileDim)});
        }
        if (c.enable_cand_target) {
            o.w_cand_target =
                lb.add_adam("cand_target.w", {static_cast<Sz>(kV73CandTargetDim), wu});
            o.b_cand_target = lb.add_adam("cand_target.b", {static_cast<Sz>(kV73CandTargetDim)});
        }
    }

    o.total_numel = align_up(lb.cur, kAlignElems);
    o.adamw_numel = o.total_numel - o.muon_numel;
    return o;
}

}  // namespace hydra3::v72
