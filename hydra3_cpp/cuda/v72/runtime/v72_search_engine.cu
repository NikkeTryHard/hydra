#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "hydra3/v72/v72_search.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/swar_hand.hpp"
#include "v72_search_detail.cuh"

namespace hydra3::v72 {

void V72SearchEngine::init(
    const V72ModelConfig& actor_cfg,
    const V72ModelConfig& privq_cfg,
    const BNetV72Config& bnet_cfg,
    const mahcu::TableSet& host_tables,
    int max_worlds
) {
    free_all();
    max_worlds_ = std::max(1, max_worlds);
    actor_cfg_ = actor_cfg;
    privq_cfg_ = privq_cfg;
    bnet_cfg_ = bnet_cfg;

    ws_actor_.allocate(actor_cfg_, 1, kMaxAct, true);
    ws_privq_.allocate(privq_cfg_, max_worlds_, max_worlds_ * kMaxAct, true);
    ws_bnet_.allocate(bnet_cfg_, max_worlds_);

    // Upload MahCu lookup tables for exact SWAR fast_can_win_mask & opp_shanten
    if (!host_tables.hand.empty()) {
        ck(cudaMalloc(&d_hand_bits_, host_tables.hand.size() * sizeof(U32)), "search hand tbl");
        ck(cudaMemcpy(
               d_hand_bits_,
               host_tables.hand.data(),
               host_tables.hand.size() * sizeof(U32),
               cudaMemcpyHostToDevice
           ),
           "search hand h2d");
    }
    if (!host_tables.shanten.empty()) {
        ck(cudaMalloc(&d_shanten_words_, host_tables.shanten.size() * sizeof(U32)),
           "search sh tbl");
        ck(cudaMemcpy(
               d_shanten_words_,
               host_tables.shanten.data(),
               host_tables.shanten.size() * sizeof(U32),
               cudaMemcpyHostToDevice
           ),
           "search sh h2d");
    }
    if (!host_tables.suit_flags.empty()) {
        ck(cudaMalloc(&d_suit_flags_, host_tables.suit_flags.size()), "search sf tbl");
        ck(cudaMemcpy(
               d_suit_flags_,
               host_tables.suit_flags.data(),
               host_tables.suit_flags.size(),
               cudaMemcpyHostToDevice
           ),
           "search sf h2d");
    }
    d_tables_ = {};
    d_tables_.hand_bits = d_hand_bits_;
    d_tables_.shanten = d_shanten_words_;
    d_tables_.suit_flags = d_suit_flags_;

    const Sz K = static_cast<Sz>(max_worlds_);
    auto mal = [](auto*& p, Sz n) {
        ck(cudaMalloc(&p, n * sizeof(*p)), "search mal");
        ck(cudaMemset(p, 0, n * sizeof(*p)), "search memset");
    };
    mal(d_off1_, 1U);
    mal(d_lc1_, 1U);
    mal(d_evlen1_, 1U);
    mal(d_worlds_4x37_, K * 148U);
    mal(d_world_valid_, K);
    mal(d_tok_priv_k_, K * 39U * kTokPrivW);
    mal(d_desc_k_, K * static_cast<Sz>(kMaxAct) * 16U);
    mal(d_offs_k_, K);
    mal(d_lc_k_, K);
    mal(d_events_k_, K * 72U);
    mal(d_evlens_k_, K);
    mal(d_out_buf_, 383U);
    ck(cudaMallocHost(&h_out_pin_, 383U * sizeof(float)), "search pin out");
    ck(cudaMallocHost(&h_world_valid_pin_, K * sizeof(std::uint8_t)), "search pin valid");
}

void V72SearchEngine::free_all() noexcept {
    ws_actor_.free_all();
    ws_privq_.free_all();
    ws_bnet_.free_all();
    auto fr = [](auto*& p) {
        if (p != nullptr) {
            (void)cudaFree(p);
            p = nullptr;
        }
    };
    fr(d_hand_bits_);
    fr(d_shanten_words_);
    fr(d_suit_flags_);
    fr(d_off1_);
    fr(d_lc1_);
    fr(d_evlen1_);
    fr(d_worlds_4x37_);
    fr(d_world_valid_);
    fr(d_tok_priv_k_);
    fr(d_desc_k_);
    fr(d_offs_k_);
    fr(d_lc_k_);
    fr(d_events_k_);
    fr(d_evlens_k_);
    fr(d_out_buf_);
    if (h_out_pin_ != nullptr) {
        (void)cudaFreeHost(h_out_pin_);
        h_out_pin_ = nullptr;
    }
    if (h_world_valid_pin_ != nullptr) {
        (void)cudaFreeHost(h_world_valid_pin_);
        h_world_valid_pin_ = nullptr;
    }
    d_tables_ = {};
    max_worlds_ = 0;
}

V72SearchResult V72SearchEngine::eval_god_equation_from_q(
    const float* d_q_kxa,
    const float* d_actor_logits,
    const float* d_eq_logits_opt,
    const std::int8_t* d_desc_i8,
    int num_worlds,
    int num_actions,
    float tau,
    float beta,
    cudaStream_t stream
) {
    const int A = std::clamp(num_actions, 1, kMaxAct);
    v72_search_god_equation_reduce_kernel<<<1U, 128U, 0U, stream>>>(
        {d_q_kxa,
         d_actor_logits,
         d_eq_logits_opt,
         d_desc_i8,
         nullptr,
         d_out_buf_,
         num_worlds,
         A,
         tau,
         beta}
    );
    ck(cudaMemcpyAsync(
           h_out_pin_,
           d_out_buf_,
           383U * sizeof(float),
           cudaMemcpyDeviceToHost,
           stream
       ),
       "search d2h god");
    ck(cudaStreamSynchronize(stream), "search sync god");

    V72SearchResult res{};
    res.num_actions = A;
    for (int i = 0; i < A; ++i) {
        res.sigma_star[i] = h_out_pin_[i];
        res.q_bar[i] = h_out_pin_[125 + i];
        res.actor_logits[i] = h_out_pin_[250 + i];
    }
    res.best_idx = static_cast<int>(h_out_pin_[375] + 0.5F);
    res.best_mahcu_action = static_cast<int>(h_out_pin_[376] + 0.5F);
    res.v_god = h_out_pin_[377];
    res.v_clairvoyant = h_out_pin_[378];
    res.jensen_gap = res.v_clairvoyant - res.v_god;
    res.riichi_invalid_worlds = static_cast<int>(h_out_pin_[379] + 0.5F);
    return res;
}

V72ForwardOutput V72SearchEngine::run_actor_forward_single_(
    const V72ModelParams& actor,
    const BNetV72Params* bnet_opt,
    const V72SearchStateInput& state,
    const V72SearchConfig& cfg,
    int num_actions,
    int evlen,
    cudaStream_t stream
) {
    // 1. Run 0-ply Actor forward (B=1) -> action_logits, detached encoded_bf16, B1_CD1 probs
    v72_search_set_meta1_kernel<<<1U, 32U, 0U, stream>>>(
        d_off1_,
        d_lc1_,
        d_evlen1_,
        num_actions,
        evlen
    );
    V72ForwardInput fin_a{};
    fin_a.batch = 1;
    fin_a.total_cands = num_actions;
    fin_a.tokens_bf16 = state.tok_v72_pub_bf16;
    fin_a.desc_i8 = state.desc_i8;
    fin_a.offsets = d_off1_;
    fin_a.legal_count = d_lc1_;
    fin_a.events_u32 = (actor.cfg.enable_event_gru && evlen > 0) ? state.events_u32 : nullptr;
    fin_a.event_lens = (actor.cfg.enable_event_gru && evlen > 0) ? d_evlen1_ : nullptr;
    fin_a.event_seq_len = (actor.cfg.enable_event_gru && evlen > 0) ? evlen : 0;
    fin_a.cd1_row_sums_4 = state.row_sums_4;
    fin_a.cd1_col_sums_37 = state.col_sums_37;
    fin_a.skip_value_head = true;
    fin_a.skip_belief_heads =
        (cfg.mode == V72SearchMode::Rung0 ||
         (cfg.mode == V72SearchMode::Rung2BNet && bnet_opt != nullptr));
    V72ForwardOutput fout_a{};
    v72_model_forward(actor, ws_actor_, fin_a, fout_a, false, stream);
    return fout_a;
}

void V72SearchEngine::sample_and_validate_worlds_impl_(
    const V72ForwardOutput& fout_a,
    const BNetV72Params* bnet_opt,
    const V72SearchStateInput& state,
    const V72SearchConfig& cfg,
    int num_worlds,
    cudaStream_t stream
) {
    // 2. Sample K conserved hidden worlds (Rung-1 B1_CD1 OR Rung-2 CUDA-Graphed B-Net v7.2)
    if (cfg.mode == V72SearchMode::Rung2BNet && bnet_opt != nullptr) {
        BNetSampleInput bsin{};
        bsin.num_worlds = num_worlds;
        bsin.broadcast_single_state = true;
        bsin.enc_final_bf16 = fout_a.encoded_bf16;
        bsin.row_sums_4 = state.row_sums_4;
        bsin.col_sums_37 = state.col_sums_37;
        bsin.forbid_4x37_opt = state.forbid_4x37_opt;
        bsin.temperature = cfg.world_temp;
        bsin.rng_seed = cfg.rng_seed;
        bsin.worlds_out_4x37 = d_worlds_4x37_;
        v72_bnet_sample_worlds(*bnet_opt, ws_bnet_, bsin, stream);
    } else {
        const float inv_wt = (cfg.world_temp > 1.0e-4F) ? (1.0F / cfg.world_temp) : 1.0F;
        v72_search_b1_sample_worlds_kernel<<<
            static_cast<unsigned int>((num_worlds + 31) / 32),
            32U,
            0U,
            stream>>>(
            {fout_a.b1_probs,
             state.row_sums_4,
             state.col_sums_37,
             state.forbid_4x37_opt,
             d_worlds_4x37_,
             num_worlds,
             inv_wt,
             cfg.rng_seed}
        );
    }

    // 2b. Enforce exact tile-conserved declared-riichi tenpai legality across all K worlds
    //     (zero overhead when no opponent declared riichi; leaves already-tenpai hands untouched!).
    v72_search_enforce_riichi_tenpai_kernel<<<
        static_cast<unsigned int>((num_worlds + 3) / 4),
        128U,
        0U,
        stream>>>(
        {d_tables_,
         state.tok_v72_pub_bf16,
         state.forbid_4x37_opt,
         d_worlds_4x37_,
         d_world_valid_,
         num_worlds,
         cfg.rng_seed ^ 0xA24BAED4963EE407ULL}
    );
}

int V72SearchEngine::sample_worlds_only(
    const V72ModelParams& actor,
    const BNetV72Params* bnet_opt,
    const V72SearchStateInput& state,
    const V72SearchConfig& cfg,
    cudaStream_t stream
) {
    if (cfg.mode == V72SearchMode::Rung0 || cfg.num_worlds <= 0) {
        last_q_kxa_ = nullptr;
        return 0;
    }
    const int evlen = std::clamp(state.event_len, 0, kV72MaxEvents);
    // World sampling (B-Net on encoded_bf16 or B1_CD1 on b1_probs) depends only on public state
    // tokens and events, never on candidate descriptors; pass num_actions = 1 so Actor skips
    // extra candidate scoring while leaving encoded_bf16 / b1_probs bit-identical.
    const V72ForwardOutput fout_a =
        run_actor_forward_single_(actor, bnet_opt, state, cfg, 1, evlen, stream);
    const int K = std::clamp(cfg.num_worlds, 1, max_worlds_);
    sample_and_validate_worlds_impl_(fout_a, bnet_opt, state, cfg, K, stream);
    last_q_kxa_ = nullptr;
    ck(cudaMemcpyAsync(
           h_world_valid_pin_,
           d_world_valid_,
           static_cast<Sz>(K) * sizeof(std::uint8_t),
           cudaMemcpyDeviceToHost,
           stream
       ),
       "search d2h world valid");
    ck(cudaStreamSynchronize(stream), "search sync world valid");
    int invalid = 0;
    for (int k = 0; k < K; ++k) {
        if (h_world_valid_pin_[k] == 0U) {
            ++invalid;
        }
    }
    return invalid;
}

V72SearchResult V72SearchEngine::search_decision(
    const V72ModelParams& actor,
    const V72ModelParams* privq_opt,
    const BNetV72Params* bnet_opt,
    const V72SearchStateInput& state,
    const V72SearchConfig& cfg,
    cudaStream_t stream
) {
    const int A = std::clamp(state.legal_count, 1, kMaxAct);
    const int evlen = std::clamp(state.event_len, 0, kV72MaxEvents);

    const V72ForwardOutput fout_a =
        run_actor_forward_single_(actor, bnet_opt, state, cfg, A, evlen, stream);

    const float* eff_eq_logits = (state.eq_logits_opt != nullptr)
        ? state.eq_logits_opt
        : ((cfg.beta > 0.0F) ? fout_a.action_logits : nullptr);

    if (cfg.mode == V72SearchMode::Rung0 || privq_opt == nullptr || cfg.num_worlds <= 0) {
        last_q_kxa_ = nullptr;
        return eval_god_equation_from_q(
            nullptr,
            fout_a.action_logits,
            eff_eq_logits,
            state.desc_i8,
            0,
            A,
            cfg.tau,
            cfg.beta,
            stream
        );
    }

    const int K = std::clamp(cfg.num_worlds, 1, max_worlds_);
    sample_and_validate_worlds_impl_(fout_a, bnet_opt, state, cfg, K, stream);

    const bool fact_a = mahcu::cuda_detail::get_packet_v72_priv_factorization_a_tls() ||
        model_cfg_has_fact_a(privq_opt);

    // 3. Inject all K worlds into [K, 39, 144] (exact SWAR can_win_mask, opp_shanten, ura, furiten!)
    v72_search_inject_worlds_kernel<<<static_cast<unsigned int>((K + 3) / 4), 128U, 0U, stream>>>(
        {d_tables_,
         state.tok_v72_pub_bf16,
         d_worlds_4x37_,
         d_tok_priv_k_,
         K,
         cfg.rng_seed ^ 0x517CC1B727220A95ULL,
         fact_a}
    );

    // 4. Tile descriptors [A, 16] and public events [evlen] across K worlds
    const int tot_tile = std::max(K * A, K * std::max(1, evlen));
    v72_search_tile_desc_events_kernel<<<
        static_cast<unsigned int>((tot_tile + 255) / 256),
        256U,
        0U,
        stream>>>(
        {state.desc_i8,
         d_desc_k_,
         d_offs_k_,
         d_lc_k_,
         state.events_u32,
         d_events_k_,
         d_evlens_k_,
         K,
         A,
         evlen}
    );

    // 5. Batched 1-ply PrivQCritic forward across all K worlds simultaneously -> Q_priv[K, A]
    V72ForwardInput fin_q{};
    fin_q.batch = K;
    fin_q.total_cands = K * A;
    fin_q.tokens_bf16 = d_tok_priv_k_;
    fin_q.desc_i8 = d_desc_k_;
    fin_q.offsets = d_offs_k_;
    fin_q.legal_count = d_lc_k_;
    fin_q.events_u32 = (privq_opt->cfg.enable_event_gru && evlen > 0) ? d_events_k_ : nullptr;
    fin_q.event_lens = (privq_opt->cfg.enable_event_gru && evlen > 0) ? d_evlens_k_ : nullptr;
    fin_q.event_seq_len = (privq_opt->cfg.enable_event_gru && evlen > 0) ? evlen : 0;
    fin_q.event_stride = (privq_opt->cfg.enable_event_gru && evlen > 0) ? kV72MaxEvents : 0;
    fin_q.skip_value_head = true;
    fin_q.q_payoff = cfg.q_payoff;
    V72ForwardOutput fout_q{};
    v72_model_forward(*privq_opt, ws_privq_, fin_q, fout_q, false, stream);
    last_q_kxa_ = fout_q.action_logits;

    // 6. Anti-fusion God-Equation reduction across valid K worlds -> exact sigma*
    v72_search_god_equation_reduce_kernel<<<1U, 128U, 0U, stream>>>(
        {fout_q.action_logits,
         fout_a.action_logits,
         eff_eq_logits,
         state.desc_i8,
         d_world_valid_,
         d_out_buf_,
         K,
         A,
         cfg.tau,
         cfg.beta}
    );
    ck(cudaMemcpyAsync(
           h_out_pin_,
           d_out_buf_,
           383U * sizeof(float),
           cudaMemcpyDeviceToHost,
           stream
       ),
       "search d2h god");
    ck(cudaStreamSynchronize(stream), "search sync god");

    V72SearchResult res{};
    res.num_actions = A;
    for (int i = 0; i < A; ++i) {
        res.sigma_star[i] = h_out_pin_[i];
        res.q_bar[i] = h_out_pin_[125 + i];
        res.actor_logits[i] = h_out_pin_[250 + i];
    }
    res.best_idx = static_cast<int>(h_out_pin_[375] + 0.5F);
    res.best_mahcu_action = static_cast<int>(h_out_pin_[376] + 0.5F);
    res.v_god = h_out_pin_[377];
    res.v_clairvoyant = h_out_pin_[378];
    res.jensen_gap = res.v_clairvoyant - res.v_god;
    res.riichi_invalid_worlds = static_cast<int>(h_out_pin_[379] + 0.5F);
    return res;
}

}  // namespace hydra3::v72
