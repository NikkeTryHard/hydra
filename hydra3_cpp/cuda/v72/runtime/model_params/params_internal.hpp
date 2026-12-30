#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v72/v72_model.hpp"

namespace hydra3::v72 {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;

inline constexpr Sz kAlignElems = 32U;  // 128 bytes for FP32, 64 bytes for BF16

inline constexpr Sz align_up(Sz n, Sz a) noexcept {
    return (n + a - 1U) / a * a;
}

inline void ck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

inline bool is_no_wd_region_b_param(const V72TensorSlice& sl) noexcept {
    const std::string& name = sl.name;
    if (sl.shape.size() < 2U && name != "scorer.w_out") {
        return true;
    }
    if (name.find("gamma") != std::string::npos || name.find("alpha_sb") != std::string::npos ||
        name.find("b_graph") != std::string::npos || name.find("attnres.q.") != std::string::npos ||
        name.rfind("rec.loop_emb.", 0U) == 0U || name == "critic.pma_seeds" ||
        name == "scorer.null_prim" || name == "scorer.null_seat" || name == "scorer.edit_red_emb" ||
        name == "belief.b1_bias" || name == "belief.b_b2_wait" || name == "belief.b_b2_danger" ||
        name == "event_gru.dw1_b" || name == "event_gru.dw2_b" || name == "event_gru.gru_bx" ||
        name == "event_gru.gru_bh") {
        return true;
    }
    const Sz dot = name.rfind('.');
    if (dot != std::string::npos && dot + 1U < name.size()) {
        const std::string leaf = name.substr(dot + 1U);
        return (leaf == "b" || leaf.rfind("b_", 0U) == 0U);
    }
    return false;
}

inline bool is_v73_new_layer_region_b_param(const std::string& name) noexcept {
    return name == "stem.w_ext" || name == "scorer.chi_geom_emb" || name == "scorer.w_cand_feat";
}

inline bool is_optional_zero_init_load_key(const std::string& name) noexcept {
    return name == "scorer.w_q_rank4" || name == "scorer.b_q_rank4" ||
        name == "scorer.w_q_rank4_opp" || name == "scorer.b_q_rank4_opp" ||
        name == "scorer.w_q_pub_rank4" || name == "scorer.b_q_pub_rank4" || name == "stem.w_ext" ||
        name == "scorer.w_hero_seat" || name == "scorer.chi_geom_emb" ||
        name == "scorer.w_cand_feat" || name == "scorer.w_cand_direct" || name == "cand_target.w" ||
        name == "cand_target.b" || name == "reading.w_opp_seat" || name == "reading.b_opp_seat" ||
        name == "reading.w_tile_dpts" || name == "reading.b_tile_dpts";
}

template <typename Cfg>
inline void apply_metadata_privq_fact_a(Cfg& cfg, bool val) noexcept {
    if constexpr (requires { cfg.privq_factorization_a; }) {
        cfg.privq_factorization_a = val;
    } else {
        (void)cfg;
        (void)val;
    }
}

struct LayoutBuilder {
    std::vector<V72TensorSlice> slices;
    std::vector<V72MuonMatrixSpec> muon_specs;
    Sz cur = 0U;
    Sz radii_cur = 0U;

    Sz add_muon(
        const std::string& name,
        int rows,
        int cols,
        int num_slices,
        bool col_slices = false,
        bool is_attn_head = false,
        bool is_row_sphere = false,
        int per_head_slices = 0,
        bool is_v73_new_layer = false
    ) {
        cur = align_up(cur, kAlignElems);
        const Sz off = cur;
        const Sz n = static_cast<Sz>(rows) * static_cast<Sz>(cols);
        slices.push_back({name, off, n, {static_cast<Sz>(rows), static_cast<Sz>(cols)}});
        const Sz rad_whole = radii_cur;
        radii_cur += static_cast<Sz>(std::max(1, num_slices));
        Sz rad_ph = rad_whole;
        if (is_attn_head && per_head_slices > 0) {
            rad_ph = radii_cur;
            radii_cur += static_cast<Sz>(per_head_slices);
        }
        muon_specs.push_back(
            {off,
             rows,
             cols,
             num_slices,
             col_slices,
             is_attn_head,
             is_row_sphere,
             is_v73_new_layer,
             rad_whole,
             rad_ph}
        );
        cur += n;
        return off;
    }

    Sz add_adam(const std::string& name, const std::vector<Sz>& shape) {
        cur = align_up(cur, kAlignElems);
        const Sz off = cur;
        Sz n = 1U;
        for (Sz d : shape) {
            n *= d;
        }
        slices.push_back({name, off, n, shape});
        cur += n;
        return off;
    }
};

struct LayoutOffsets {
    // Region A: Muon matrices
    Sz w_qgkv[kV72MaxDepth]{};
    Sz w_o[kV72MaxDepth]{};
    Sz w_gate_up[kV72MaxDepth]{};
    Sz w_down[kV72MaxDepth]{};
    Sz w_tile_prim = 0U;
    Sz w_tile_edit = 0U;
    Sz w_seat = 0U;
    Sz w_glob = 0U;
    Sz w_hero_seat = 0U;
    Sz w_scorer_mid = 0U;
    Sz w_critic_in = 0U;
    Sz w_sb1 = 0U;
    Sz w_sb2 = 0U;

    // Region B: AdamW params
    Sz w_stem = 0U;
    Sz w_stem_ext = 0U;
    Sz pos_emb = 0U;
    Sz gamma_stem = 0U;
    Sz eg_emb_table = 0U, eg_dw1_w = 0U, eg_dw1_b = 0U, eg_dw2_w = 0U, eg_dw2_b = 0U;
    Sz eg_gru_wx = 0U, eg_gru_wh = 0U, eg_gru_bx = 0U, eg_gru_bh = 0U, eg_w_out_proj = 0U;
    Sz gamma_pre_attn[kV72MaxDepth]{};
    Sz gamma_q[kV72MaxDepth]{};
    Sz gamma_k[kV72MaxDepth]{};
    Sz b_graph[kV72MaxDepth]{};
    Sz gamma_pre_ffn[kV72MaxDepth]{};
    Sz attnres_q[kV72MaxAttnResQueries]{};
    Sz loop_emb[kV72MaxRecLoops]{};
    Sz gamma_final = 0U;
    Sz kind_emb = 0U, scal_emb = 0U, null_prim = 0U, null_seat = 0U;
    Sz edit_cnt_emb = 0U, edit_red_emb = 0U;
    Sz chi_geom_emb = 0U, w_cand_feat = 0U, w_cand_direct = 0U;
    Sz b_scorer = 0U, b_scorer_mid = 0U;
    Sz w_scorer_out = 0U, b_scorer_out = 0U;
    Sz w_q_rank4 = 0U, b_q_rank4 = 0U;
    Sz w_q_rank4_opp = 0U, b_q_rank4_opp = 0U;
    Sz w_q_pub_rank4 = 0U, b_q_pub_rank4 = 0U;
    Sz pma_seeds = 0U, b_critic_in = 0U, alpha_sb1 = 0U, alpha_sb2 = 0U;
    Sz w_rank4 = 0U, b_rank4 = 0U, w_hlgauss = 0U, b_hlgauss = 0U;
    Sz w_b1_seat = 0U, w_b1_tile = 0U, w_b1_red5 = 0U, b1_bias = 0U;
    Sz w_b2_wait = 0U, b_b2_wait = 0U, w_b2_danger = 0U, b_b2_danger = 0U;
    Sz w_cand_target = 0U, b_cand_target = 0U;
    Sz w_read_opp = 0U, b_read_opp = 0U, w_read_tile = 0U, b_read_tile = 0U;

    Sz muon_numel = 0U;
    Sz adamw_numel = 0U;
    Sz total_numel = 0U;
};

LayoutOffsets build_layout(const V72ModelConfig& c, bool enable_qboost_4seat, LayoutBuilder& lb);

template <typename T>
inline V72ParamPtrs<T> bind_ptrs(
    T* base,
    const V72ModelConfig& c,
    bool enable_qboost_4seat,
    const LayoutOffsets& o
) {
    V72ParamPtrs<T> p{};
    if (base == nullptr) {
        return p;
    }
    p.w_stem = base + o.w_stem;
    p.w_stem_ext = c.is_v73_wire() ? (base + o.w_stem_ext) : nullptr;
    p.pos_emb = base + o.pos_emb;
    p.gamma_stem = base + o.gamma_stem;
    if (c.enable_event_gru) {
        p.eg_emb_table = base + o.eg_emb_table;
        p.eg_dw1_w = base + o.eg_dw1_w;
        p.eg_dw1_b = base + o.eg_dw1_b;
        p.eg_dw2_w = base + o.eg_dw2_w;
        p.eg_dw2_b = base + o.eg_dw2_b;
        p.eg_gru_wx = base + o.eg_gru_wx;
        p.eg_gru_wh = base + o.eg_gru_wh;
        p.eg_gru_bx = base + o.eg_gru_bx;
        p.eg_gru_bh = base + o.eg_gru_bh;
        p.eg_w_out_proj = base + o.eg_w_out_proj;
    }
    for (int l = 0; l < c.depth; ++l) {
        p.layers[l].gamma_pre_attn = base + o.gamma_pre_attn[l];
        p.layers[l].w_qgkv = base + o.w_qgkv[l];
        p.layers[l].gamma_q = base + o.gamma_q[l];
        p.layers[l].gamma_k = base + o.gamma_k[l];
        p.layers[l].b_graph = c.enable_graph_bias ? (base + o.b_graph[l]) : nullptr;
        p.layers[l].w_o = base + o.w_o[l];
        p.layers[l].gamma_pre_ffn = base + o.gamma_pre_ffn[l];
        p.layers[l].w_gate_up = base + o.w_gate_up[l];
        p.layers[l].w_down = base + o.w_down[l];
    }
    if (c.enable_attn_res) {
        const int eff_d = c.effective_depth();
        for (int q = 0; q < 2 * eff_d + 1; ++q) {
            p.attnres_q[q] = base + o.attnres_q[q];
        }
    }
    if (c.rec_core_len > 0 && c.rec_loops > 1) {
        for (int lp_i = 1; lp_i < c.rec_loops; ++lp_i) {
            p.loop_emb[lp_i] = base + o.loop_emb[lp_i];
        }
    }
    p.gamma_final = base + o.gamma_final;
    p.w_tile_prim = base + o.w_tile_prim;
    p.w_tile_edit = base + o.w_tile_edit;
    p.w_seat = base + o.w_seat;
    p.w_glob = base + o.w_glob;
    p.w_hero_seat = c.is_v73_wire() ? (base + o.w_hero_seat) : nullptr;
    p.kind_emb = base + o.kind_emb;
    p.scal_emb = base + o.scal_emb;
    p.null_prim = base + o.null_prim;
    p.null_seat = base + o.null_seat;
    p.edit_cnt_emb = base + o.edit_cnt_emb;
    p.edit_red_emb = base + o.edit_red_emb;
    if (c.is_v73_wire()) {
        p.chi_geom_emb = base + o.chi_geom_emb;
        p.w_cand_feat = base + o.w_cand_feat;
        if (c.enable_cand_direct && !c.is_priv_qcritic) {
            p.w_cand_direct = base + o.w_cand_direct;
        }
    }
    p.b_scorer = base + o.b_scorer;
    p.w_scorer_mid = base + o.w_scorer_mid;
    p.b_scorer_mid = base + o.b_scorer_mid;
    p.w_scorer_out = base + o.w_scorer_out;
    p.b_scorer_out = base + o.b_scorer_out;
    if (c.is_priv_qcritic && c.enable_dist_q_rank4) {
        p.w_q_rank4 = base + o.w_q_rank4;
        p.b_q_rank4 = base + o.b_q_rank4;
        if (enable_qboost_4seat) {
            p.w_q_rank4_opp = base + o.w_q_rank4_opp;
            p.b_q_rank4_opp = base + o.b_q_rank4_opp;
        }
    }
    if (!c.is_priv_qcritic && c.enable_actor_q_pub_rank4) {
        p.w_q_pub_rank4 = base + o.w_q_pub_rank4;
        p.b_q_pub_rank4 = base + o.b_q_pub_rank4;
    }
    p.pma_seeds = base + o.pma_seeds;
    p.w_critic_in = base + o.w_critic_in;
    p.b_critic_in = base + o.b_critic_in;
    p.w_sb1 = base + o.w_sb1;
    p.alpha_sb1 = base + o.alpha_sb1;
    p.w_sb2 = base + o.w_sb2;
    p.alpha_sb2 = base + o.alpha_sb2;
    p.w_rank4 = base + o.w_rank4;
    p.b_rank4 = base + o.b_rank4;
    p.w_hlgauss = base + o.w_hlgauss;
    p.b_hlgauss = base + o.b_hlgauss;
    if (!c.is_priv_qcritic) {
        p.w_b1_seat = base + o.w_b1_seat;
        p.w_b1_tile = base + o.w_b1_tile;
        p.w_b1_red5 = base + o.w_b1_red5;
        p.b1_bias = base + o.b1_bias;
        p.w_b2_wait = base + o.w_b2_wait;
        p.b_b2_wait = base + o.b_b2_wait;
        p.w_b2_danger = base + o.w_b2_danger;
        p.b_b2_danger = base + o.b_b2_danger;
        if (c.enable_reading_heads) {
            p.w_read_opp = base + o.w_read_opp;
            p.b_read_opp = base + o.b_read_opp;
            p.w_read_tile = base + o.w_read_tile;
            p.b_read_tile = base + o.b_read_tile;
        }
        if (c.enable_cand_target) {
            p.w_cand_target = base + o.w_cand_target;
            p.b_cand_target = base + o.b_cand_target;
        }
    }
    return p;
}

}  // namespace hydra3::v72
