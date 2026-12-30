#include "v72_search_r34_detail.cuh"

namespace hydra3::v72 {

void V72SearchR34Engine::init(
    const V72ModelConfig& actor_cfg,
    const V72ModelConfig& privq_cfg,
    const BNetV72Config& bnet_cfg,
    const V72ModelConfig& fast_cfg,
    const mahcu::TableSet& host_tables,
    int max_worlds,
    int max_rollout_lanes
) {
    free_all();
    max_worlds_ = std::max(1, max_worlds);
    max_roll_lanes_ = std::max(1, max_rollout_lanes);
    host_tables_view_ = host_tables.view;
    fast_cfg_ = fast_cfg;
    privq_cfg_ = privq_cfg;

    base_.init(actor_cfg, privq_cfg, bnet_cfg, host_tables, max_worlds_);

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    batch_root1_ = std::make_unique<mahcu::CudaBatch>(host_tables.view, ecfg, 1, 72701ULL, false);
    batch_worlds_ =
        std::make_unique<mahcu::CudaBatch>(host_tables.view, ecfg, max_worlds_, 72702ULL, false);
    mahcu::EngineConfig ecfg_roll = ecfg;
    ecfg_roll.crn_round_wall_key = true;
    ecfg_roll.per_seat_draw_queues = true;
    batch_roll_ = std::make_unique<mahcu::CudaBatch>(
        host_tables.view,
        ecfg_roll,
        max_roll_lanes_,
        72703ULL,
        false
    );

    ws_fast_.allocate(fast_cfg_, max_roll_lanes_, max_roll_lanes_ * mahcu::kMaxActions, true);
    ws_leaf_q_.allocate(privq_cfg_, max_roll_lanes_, max_roll_lanes_ * mahcu::kMaxActions, true);

    const Sz K = static_cast<Sz>(max_worlds_);
    const Sz L = static_cast<Sz>(max_roll_lanes_);
    auto mal = [](auto*& p, Sz n) {
        ck(cudaMalloc(&p, n * sizeof(*p)), "r34 mal");
        ck(cudaMemset(p, 0, n * sizeof(*p)), "r34 memset");
    };
    mal(d_root_tok71_, 39U * 64U);
    mal(d_root_tok72_, static_cast<Sz>(kV72PublicWireFloats));
    mal(d_root_desc_d_, static_cast<Sz>(kMaxAct) * 16U);
    mal(d_root_desc_c_, static_cast<Sz>(kMaxAct) * 16U);
    mal(d_root_ev_, 72U);
    mal(d_root_evl_, 1U);
    mal(d_root_rows4_, 4U);
    mal(d_root_cols37_, 37U);
    mal(d_root_forbid_, 148U);
    mal(d_root_eq_logits_, static_cast<Sz>(kMaxAct));

    mal(d_opp_hands_, K * 102U);
    mal(d_opp_aka_, K * 9U);
    mal(d_wall_bag_, K * 34U);
    mal(d_wall_aka_, K * 3U);
    mal(d_world_seeds_, K);
    mal(d_world_perm_, K);
    ck(cudaMallocHost(&h_world_valid_pin_, K * sizeof(std::uint8_t)), "r34 pin wvalid");
    mal(d_dealin34_, 1U);
    mal(d_oorasu_, 1U);
    mal(d_r3_q_in_, static_cast<Sz>(kMaxAct));
    mal(d_r3_actor_in_, static_cast<Sz>(kMaxAct));
    mal(d_r3_desc_in_, static_cast<Sz>(kMaxAct) * 16U);
    mal(d_r3_q_out_, static_cast<Sz>(kMaxAct));
    mal(d_r3_sigma_out_, static_cast<Sz>(kMaxAct));
    mal(d_r3_meta_out_, 4U);

    mal(d_roll_tok71_, L * 39U * 64U);
    mal(d_roll_tok72_, L * static_cast<Sz>(kV72PublicWireFloats));
    mal(d_roll_priv_, L * static_cast<Sz>(kV72PrivWireFloats));
    mal(d_roll_desc_d_, L * static_cast<Sz>(kMaxAct) * 16U);
    mal(d_roll_desc_c_, L * static_cast<Sz>(mahcu::kMaxActions) * 16U);
    mal(d_roll_offs_, L);
    mal(d_roll_lc_, L);
    mal(d_roll_tc2_, 2U);
    mal(d_roll_ev_, L * 72U);
    mal(d_roll_evl_, L);
    mal(d_roll_acts_, L);
    mal(d_cand_mahcu_, 16U);
    mal(d_roll_meta_, L);
    mal(d_latched_priv_, L * static_cast<Sz>(kV72PrivWireFloats));
    mal(d_latched_meta_, L);
    mal(d_latched_ev_, L * 72U);
    mal(d_latched_evl_, L);
    mal(d_lane_latched_, L);
    mal(d_roll_done_, L);
    mal(d_roll_world_orig_, K);
    mal(d_latch_cnt_, 2U);
    mal(d_leaf_util_, L);
    mal(d_bayes_ll_, K);
    mal(d_bayes_w_, K);
    mal(d_bayes_meta2_, 2U);
    mal(d_bayes_tgt_act_, L);
    mal(d_bayes_world_idx_, L);
    ck(cudaMallocHost(&h_tc2_pin_, 2U * sizeof(U32)), "r34 pin tc2");
    ck(cudaMallocHost(&h_latch_cnt_pin_, 2U * sizeof(U32)), "r34 pin lcnt");
    ck(cudaMallocHost(&h_leaf_util_pin_, L * sizeof(float)), "r34 pin leaf");
    ck(cudaMallocHost(&h_q_kxa_pin_, K * static_cast<Sz>(kMaxAct) * sizeof(float)), "r34 pin qkxa");
    ck(cudaMallocHost(&h_bayes_w_pin_, K * sizeof(float)), "r34 pin bw");
    ck(cudaMallocHost(&h_bayes_meta2_pin_, 2U * sizeof(float)), "r34 pin bm2");
    ck(cudaMallocHost(&h_worlds_pin_, K * 148U * sizeof(std::uint8_t)), "r34 pin worlds");
    ck(cudaMallocHost(&h_stage_pin_, 16384U), "r34 pin stage");
}

void V72SearchR34Engine::free_all() noexcept {
    base_.free_all();
    ws_fast_.free_all();
    ws_leaf_q_.free_all();
    batch_root1_.reset();
    batch_worlds_.reset();
    batch_roll_.reset();
    auto fr = [](auto*& p) {
        if (p != nullptr) {
            (void)cudaFree(p);
            p = nullptr;
        }
    };
    fr(d_root_tok71_);
    fr(d_root_tok72_);
    fr(d_root_desc_d_);
    fr(d_root_desc_c_);
    fr(d_root_ev_);
    fr(d_root_evl_);
    fr(d_root_rows4_);
    fr(d_root_cols37_);
    fr(d_root_forbid_);
    fr(d_root_eq_logits_);
    fr(d_opp_hands_);
    fr(d_opp_aka_);
    fr(d_wall_bag_);
    fr(d_wall_aka_);
    fr(d_world_seeds_);
    fr(d_world_perm_);
    fr(d_dealin34_);
    fr(d_oorasu_);
    fr(d_r3_q_in_);
    fr(d_r3_actor_in_);
    fr(d_r3_desc_in_);
    fr(d_r3_q_out_);
    fr(d_r3_sigma_out_);
    fr(d_r3_meta_out_);
    fr(d_roll_tok71_);
    fr(d_roll_tok72_);
    fr(d_roll_priv_);
    fr(d_roll_desc_d_);
    fr(d_roll_desc_c_);
    fr(d_roll_offs_);
    fr(d_roll_lc_);
    fr(d_roll_tc2_);
    fr(d_roll_ev_);
    fr(d_roll_evl_);
    fr(d_roll_acts_);
    fr(d_cand_mahcu_);
    fr(d_roll_meta_);
    fr(d_latched_priv_);
    fr(d_latched_meta_);
    fr(d_latched_ev_);
    fr(d_latched_evl_);
    fr(d_lane_latched_);
    fr(d_roll_done_);
    fr(d_roll_world_orig_);
    fr(d_latch_cnt_);
    fr(d_leaf_util_);
    fr(d_bayes_ll_);
    fr(d_bayes_w_);
    fr(d_bayes_meta2_);
    fr(d_bayes_tgt_act_);
    fr(d_bayes_world_idx_);
    if (h_world_valid_pin_ != nullptr) {
        (void)cudaFreeHost(h_world_valid_pin_);
        h_world_valid_pin_ = nullptr;
    }
    if (h_tc2_pin_ != nullptr) {
        (void)cudaFreeHost(h_tc2_pin_);
        h_tc2_pin_ = nullptr;
    }
    if (h_latch_cnt_pin_ != nullptr) {
        (void)cudaFreeHost(h_latch_cnt_pin_);
        h_latch_cnt_pin_ = nullptr;
    }
    if (h_leaf_util_pin_ != nullptr) {
        (void)cudaFreeHost(h_leaf_util_pin_);
        h_leaf_util_pin_ = nullptr;
    }
    if (h_q_kxa_pin_ != nullptr) {
        (void)cudaFreeHost(h_q_kxa_pin_);
        h_q_kxa_pin_ = nullptr;
    }
    if (h_bayes_w_pin_ != nullptr) {
        (void)cudaFreeHost(h_bayes_w_pin_);
        h_bayes_w_pin_ = nullptr;
    }
    if (h_bayes_meta2_pin_ != nullptr) {
        (void)cudaFreeHost(h_bayes_meta2_pin_);
        h_bayes_meta2_pin_ = nullptr;
    }
    if (h_worlds_pin_ != nullptr) {
        (void)cudaFreeHost(h_worlds_pin_);
        h_worlds_pin_ = nullptr;
    }
    if (h_stage_pin_ != nullptr) {
        (void)cudaFreeHost(h_stage_pin_);
        h_stage_pin_ = nullptr;
    }
    max_worlds_ = 0;
    max_roll_lanes_ = 0;
}

V72SearchR34Result V72SearchR34Engine::eval_rung3_oorasu_direct(
    const V72OorasuState& oorasu,
    const mahcu::DealInTable34& dealin34,
    const float* h_q_base,
    const float* h_actor_logits,
    const std::int8_t* h_desc_i8,
    int num_actions,
    const V72SearchR34Config& cfg,
    cudaStream_t stream
) {
    const int A = std::clamp(num_actions, 1, kMaxAct);
    ck(cudaMemcpyAsync(d_oorasu_, &oorasu, sizeof(V72OorasuState), cudaMemcpyHostToDevice, stream),
       "r3 oo h2d");
    ck(cudaMemcpyAsync(
           d_dealin34_,
           &dealin34,
           sizeof(mahcu::DealInTable34),
           cudaMemcpyHostToDevice,
           stream
       ),
       "r3 di h2d");
    ck(cudaMemcpyAsync(
           d_r3_q_in_,
           h_q_base,
           static_cast<Sz>(A) * 4U,
           cudaMemcpyHostToDevice,
           stream
       ),
       "r3 q h2d");
    ck(cudaMemcpyAsync(
           d_r3_actor_in_,
           h_actor_logits,
           static_cast<Sz>(A) * 4U,
           cudaMemcpyHostToDevice,
           stream
       ),
       "r3 a h2d");
    ck(cudaMemcpyAsync(
           d_r3_desc_in_,
           h_desc_i8,
           static_cast<Sz>(A) * 16U,
           cudaMemcpyHostToDevice,
           stream
       ),
       "r3 d h2d");

    const float* d_eq_ptr = nullptr;
    if (cfg.beta > 0.0F && cfg.eq_logits_host_opt != nullptr) {
        ck(cudaMemcpyAsync(
               d_root_eq_logits_,
               cfg.eq_logits_host_opt,
               static_cast<Sz>(A) * 4U,
               cudaMemcpyHostToDevice,
               stream
           ),
           "r3 eq h2d");
        d_eq_ptr = d_root_eq_logits_;
    }

    const V72PayoffVec payoff_vec = v72_payoff_vec(cfg.utility_mode, cfg.uma_lambda);
    v72_r3_apply_dealin_and_oorasu_kernel<<<1U, 128U, 0U, stream>>>(
        {d_oorasu_,
         d_dealin34_,
         d_r3_q_in_,
         d_r3_actor_in_,
         d_eq_ptr,
         d_r3_desc_in_,
         d_r3_q_out_,
         d_r3_sigma_out_,
         d_r3_meta_out_,
         payoff_vec,
         A,
         cfg.dealin_blend,
         cfg.tau,
         cfg.beta,
         cfg.oorasu_tau,
         cfg.enable_agari_certified}
    );

    V72SearchR34Result out{};
    out.base.num_actions = A;
    out.dealin34 = dealin34;
    float meta4[4]{};
    ck(cudaMemcpyAsync(
           out.q_r3,
           d_r3_q_out_,
           static_cast<Sz>(A) * 4U,
           cudaMemcpyDeviceToHost,
           stream
       ),
       "r3 q d2h");
    ck(cudaMemcpyAsync(
           out.base.sigma_star,
           d_r3_sigma_out_,
           static_cast<Sz>(A) * 4U,
           cudaMemcpyDeviceToHost,
           stream
       ),
       "r3 s d2h");
    ck(cudaMemcpyAsync(meta4, d_r3_meta_out_, 16U, cudaMemcpyDeviceToHost, stream), "r3 m d2h");
    ck(cudaStreamSynchronize(stream), "r3 sync");
    for (int i = 0; i < A; ++i) {
        out.base.q_bar[i] = out.q_r3[i];
        out.base.actor_logits[i] = h_actor_logits[i];
    }
    out.base.best_idx = static_cast<int>(meta4[0] + 0.5F);
    out.base.best_mahcu_action = static_cast<int>(meta4[1] + 0.5F);
    out.base.v_god = meta4[2];
    out.base.v_clairvoyant = meta4[2];
    out.oorasu_active = (meta4[3] > 0.5F);
    if (cfg.enable_agari_certified) {
        for (int i = 0; i < A; ++i) {
            const int kind = static_cast<int>(
                h_desc_i8[static_cast<Sz>(i) * 16U + mahcu::token_wire_detail::kActionKind]
            );
            if (kind == mahcu::token_wire_detail::kKindRon &&
                oorasu.ron_cert == static_cast<std::uint8_t>(AgariCert::CertTop)) {
                out.agari_cert_applied = static_cast<std::uint8_t>(AgariCert::CertTop);
                break;
            }
            if (kind == mahcu::token_wire_detail::kKindTsumo) {
                if (oorasu.tsumo_cert == static_cast<std::uint8_t>(AgariCert::CertTop)) {
                    out.agari_cert_applied = static_cast<std::uint8_t>(AgariCert::CertTop);
                    break;
                }
                if (A >= 2 && oorasu.live_wall > 0U &&
                    oorasu.tsumo_cert == static_cast<std::uint8_t>(AgariCert::CertBottom)) {
                    out.agari_cert_applied = static_cast<std::uint8_t>(AgariCert::CertBottom);
                }
            }
        }
    }
    return out;
}

}  // namespace hydra3::v72
