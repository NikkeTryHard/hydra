#include "v72_search_r34_state.cuh"

namespace hydra3::v72 {

void SearchR34Run::run_bayes_reweight() {
    // 4b. Opt-in Partial-History Residual ESS-Tempered Bayesian Reweighting:
    //     Reconstruct causally airtight pre-event states (frozen Riichi decl / latest non-Riichi
    //     discard with 0 intermediate draws), subtract exact B1_CD1 partial-history log-ratio
    //     (log q_B1(w_k|H_post(e)) - log q_B1(w_k|H_pre(e))) to prevent double-counting observed
    //     public actions already conditioned on by B-Net/B1, accumulate v7.2-Fast opponent-action
    //     log-likelihoods strictly over valid worlds (invalid worlds hard-masked to -INFINITY),
    //     auto-temper via 1-warp 12-step bisection s.t. ESS(beta*) >= bayes_ess_floor * K_valid,
    //     reweight Rung-2/3 Q, and systematically resample strictly from valid worlds for CRN!
    if (cfg.enable_bayes_reweight && K >= 2 && base_.last_worlds_dev() != nullptr) {
        const V72ModelParams* ll_model = (fast_opt != nullptr && cfg_matches_fast(fast_opt->cfg))
            ? fast_opt
            : (cfg_matches_fast(actor.cfg) ? &actor : nullptr);
        const auto crit_events =
            select_causal_bayes_events(root_state, hero_seat_i, cfg.bayes_max_events);
        if (ll_model != nullptr && !crit_events.empty()) {
            const auto t_b0 = std::chrono::steady_clock::now();
            const int n_ev = static_cast<int>(crit_events.size());
            ck(cudaMemcpyAsync(
                   h_worlds_pin_,
                   base_.last_worlds_dev(),
                   static_cast<Sz>(K) * 148U,
                   cudaMemcpyDeviceToHost,
                   stream
               ),
               "bayes worlds d2h");
            if (base_.last_world_valid_dev() != nullptr) {
                ck(cudaMemcpyAsync(
                       h_world_valid_pin_,
                       base_.last_world_valid_dev(),
                       static_cast<Sz>(K) * sizeof(std::uint8_t),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "bayes wvalid d2h");
            }
            ck(cudaStreamSynchronize(stream), "bayes worlds sync");

            std::vector<int> valid_world_ids;
            valid_world_ids.reserve(static_cast<Sz>(K));
            for (int k = 0; k < K; ++k) {
                const bool is_ok =
                    (base_.last_world_valid_dev() == nullptr) || (h_world_valid_pin_[k] != 0U);
                if (is_ok) {
                    valid_world_ids.push_back(k);
                }
            }

            if (!valid_world_ids.empty()) {
                // Step A: Partial-History Residual prior-delta pass over 2 * n_ev <= 6 states.
                // Evaluates B1_CD1 wall-referenced log-potential delta strictly across each event
                // H_pre(e) -> H_post(e) using `actor` (the model that sampled the worlds) whenever
                // `actor` fits `ws_fast_`, falling back to `ll_model` only on cross-arch splits.
                std::vector<float> h_prior_delta(static_cast<Sz>(K), 0.0F);
                const V72ModelParams* prior_b1_model =
                    (!actor.cfg.is_priv_qcritic && cfg_matches_fast(actor.cfg)) ? &actor : ll_model;
                const int pair_n = 2 * n_ev;
                if (!prior_b1_model->cfg.is_priv_qcritic && pair_n <= max_roll_lanes_) {
                    std::vector<mahcu::State> pair_states(static_cast<Sz>(pair_n));
                    for (int e_i = 0; e_i < n_ev; ++e_i) {
                        const auto& ev = crit_events[static_cast<Sz>(e_i)];
                        mahcu::State pre_h = ev.pre_state;
                        prepare_bayes_hero_public_state(pre_h, hero_seat_i);
                        pair_states[static_cast<Sz>(2 * e_i)] = pre_h;

                        mahcu::State post_h{};
                        build_bayes_post_event_state(ev, root_state, post_h);
                        prepare_bayes_hero_public_state(post_h, hero_seat_i);
                        pair_states[static_cast<Sz>(2 * e_i + 1)] = post_h;
                    }
                    batch_roll_->upload_states_async(pair_states.data(), pair_n, stream);
                    mahcu::PacketV72DenseViews ppv{};
                    ppv.tok_v71_bf16 = d_roll_tok71_;
                    ppv.desc_i8 = d_roll_desc_d_;
                    ppv.tok_v72_pub_bf16 = d_roll_tok72_;
                    ppv.events_u32 = prior_b1_model->cfg.enable_event_gru ? d_roll_ev_ : nullptr;
                    ppv.event_lens = prior_b1_model->cfg.enable_event_gru ? d_roll_evl_ : nullptr;
                    batch_roll_->encode_packet_v72_dense_async(ppv, stream, pair_n);
                    ck(cudaMemsetAsync(d_roll_tc2_, 0, 8U, stream), "bayes prior ztc");
                    const U32 p_cap =
                        static_cast<U32>(pair_n) * static_cast<U32>(mahcu::kMaxActions);
                    v72_r4_compact_desc_kernel<<<
                        static_cast<unsigned int>((pair_n + 3) / 4),
                        128U,
                        0U,
                        stream>>>(
                        {d_roll_desc_d_,
                         prior_b1_model->cfg.enable_event_gru ? d_roll_evl_ : nullptr,
                         nullptr,
                         nullptr,
                         d_roll_desc_c_,
                         d_roll_offs_,
                         d_roll_lc_,
                         d_roll_tc2_,
                         pair_n,
                         p_cap}
                    );
                    ck(cudaMemcpyAsync(h_tc2_pin_, d_roll_tc2_, 8U, cudaMemcpyDeviceToHost, stream),
                       "bayes prior tc d2h");
                    ck(cudaStreamSynchronize(stream), "bayes prior tc sync");
                    const int p_tc = static_cast<int>(std::min<U32>(h_tc2_pin_[0], p_cap));
                    if (p_tc > 0) {
                        const int p_ev =
                            std::min<int>(kV72MaxEvents, static_cast<int>(h_tc2_pin_[1]));
                        V72ForwardInput fin_p{};
                        fin_p.batch = pair_n;
                        fin_p.total_cands = p_tc;
                        fin_p.tokens_bf16 = reinterpret_cast<const Bf16*>(d_roll_tok72_);
                        fin_p.desc_i8 = d_roll_desc_c_;
                        fin_p.offsets = d_roll_offs_;
                        fin_p.legal_count = d_roll_lc_;
                        fin_p.events_u32 = (prior_b1_model->cfg.enable_event_gru && p_ev > 0)
                            ? d_roll_ev_
                            : nullptr;
                        fin_p.event_lens = (prior_b1_model->cfg.enable_event_gru && p_ev > 0)
                            ? d_roll_evl_
                            : nullptr;
                        fin_p.event_seq_len =
                            (prior_b1_model->cfg.enable_event_gru && p_ev > 0) ? p_ev : 0;
                        fin_p.event_stride =
                            (prior_b1_model->cfg.enable_event_gru && p_ev > 0) ? kV72MaxEvents : 0;
                        fin_p.skip_value_head = true;
                        fin_p.skip_belief_heads = false;
                        V72ForwardOutput fout_p{};
                        v72_model_forward(*prior_b1_model, ws_fast_, fin_p, fout_p, false, stream);
                        if (fout_p.b1_logits != nullptr) {
                            std::vector<float> h_b1_pair(static_cast<Sz>(pair_n) * 148U, 0.0F);
                            ck(cudaMemcpyAsync(
                                   h_b1_pair.data(),
                                   fout_p.b1_logits,
                                   h_b1_pair.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost,
                                   stream
                               ),
                               "bayes prior b1 d2h");
                            ck(cudaStreamSynchronize(stream), "bayes prior b1 sync");
                            const double inv_wt =
                                1.0 / static_cast<double>(std::max(cfg.world_temp, 0.05F));
                            for (int e_i = 0; e_i < n_ev; ++e_i) {
                                const int opp = crit_events[static_cast<Sz>(e_i)].opp & 3;
                                const int rel_z = ((opp - hero_seat_i + 4) & 3) - 1;
                                if (rel_z < 0 || rel_z >= 3) {
                                    continue;
                                }
                                const float* pre_l =
                                    h_b1_pair.data() + static_cast<Sz>(2 * e_i) * 148U;
                                const float* post_l =
                                    h_b1_pair.data() + static_cast<Sz>(2 * e_i + 1) * 148U;
                                double dtheta[37]{};
                                for (int f = 0; f < 37; ++f) {
                                    const double pre_r =
                                        static_cast<double>(pre_l[rel_z * 37 + f]) -
                                        static_cast<double>(pre_l[3 * 37 + f]);
                                    const double post_r =
                                        static_cast<double>(post_l[rel_z * 37 + f]) -
                                        static_cast<double>(post_l[3 * 37 + f]);
                                    const double d = inv_wt * (post_r - pre_r);
                                    dtheta[f] = std::isfinite(d) ? d : 0.0;
                                }
                                for (const int wk : valid_world_ids) {
                                    const std::uint8_t* wz = h_worlds_pin_ +
                                        static_cast<Sz>(wk) * 148U + static_cast<Sz>(rel_z) * 37U;
                                    double dq = 0.0;
                                    for (int f = 0; f < 37; ++f) {
                                        if (wz[f] != 0U) {
                                            dq += static_cast<double>(wz[f]) * dtheta[f];
                                        }
                                    }
                                    if (std::isfinite(dq)) {
                                        h_prior_delta[static_cast<Sz>(wk)] -=
                                            static_cast<float>(dq);
                                    }
                                }
                            }
                        }
                    }
                }

                // Upload Partial-History Residual baseline via free `d_bayes_w_` scratch and
                // hard-mask invalid Riichi worlds to -INFINITY in `d_bayes_ll_`.
                ck(cudaMemcpyAsync(
                       d_bayes_w_,
                       h_prior_delta.data(),
                       static_cast<Sz>(K) * sizeof(float),
                       cudaMemcpyHostToDevice,
                       stream
                   ),
                   "bayes prior delta h2d");
                v72_r34_bayes_init_ll_kernel<<<
                    static_cast<unsigned int>((K + 255) / 256),
                    256U,
                    0U,
                    stream>>>({base_.last_world_valid_dev(), d_bayes_w_, d_bayes_ll_, K});

                // Step B: Evaluate causal opponent-action log-likelihoods strictly on valid worlds.
                const int n_valid = static_cast<int>(valid_world_ids.size());
                const int total_evals = n_ev * n_valid;
                std::vector<mahcu::State> chunk_states;
                std::vector<std::int32_t> chunk_tgts;
                std::vector<int> chunk_widx;
                chunk_states.reserve(static_cast<Sz>(std::min(total_evals, max_roll_lanes_)));
                chunk_tgts.reserve(static_cast<Sz>(std::min(total_evals, max_roll_lanes_)));
                chunk_widx.reserve(static_cast<Sz>(std::min(total_evals, max_roll_lanes_)));

                for (int off = 0; off < total_evals; off += max_roll_lanes_) {
                    const int chunk_n = std::min(max_roll_lanes_, total_evals - off);
                    chunk_states.resize(static_cast<Sz>(chunk_n));
                    chunk_tgts.resize(static_cast<Sz>(chunk_n));
                    chunk_widx.resize(static_cast<Sz>(chunk_n));
                    for (int i = 0; i < chunk_n; ++i) {
                        const int flat = off + i;
                        const int e_i = flat / n_valid;
                        const int wk = valid_world_ids[static_cast<Sz>(flat - e_i * n_valid)];
                        populate_bayes_pre_event_world_state(
                            crit_events[static_cast<Sz>(e_i)],
                            h_worlds_pin_ + static_cast<Sz>(wk) * 148U,
                            hero_seat_i,
                            host_tables_view_,
                            chunk_states[static_cast<Sz>(i)]
                        );
                        chunk_tgts[static_cast<Sz>(i)] = static_cast<std::int32_t>(
                            crit_events[static_cast<Sz>(e_i)].target_mahcu_act
                        );
                        chunk_widx[static_cast<Sz>(i)] = wk;
                    }
                    batch_roll_->upload_states_async(chunk_states.data(), chunk_n, stream);
                    mahcu::PacketV72DenseViews bpv{};
                    bpv.tok_v71_bf16 = d_roll_tok71_;
                    bpv.desc_i8 = d_roll_desc_d_;
                    bpv.tok_v72_pub_bf16 = d_roll_tok72_;
                    bpv.events_u32 = ll_model->cfg.enable_event_gru ? d_roll_ev_ : nullptr;
                    bpv.event_lens = ll_model->cfg.enable_event_gru ? d_roll_evl_ : nullptr;
                    batch_roll_->encode_packet_v72_dense_async(bpv, stream, chunk_n);
                    ck(cudaMemsetAsync(d_roll_tc2_, 0, 8U, stream), "bayes ztc");
                    const U32 b_cap =
                        static_cast<U32>(chunk_n) * static_cast<U32>(mahcu::kMaxActions);
                    v72_r4_compact_desc_kernel<<<
                        static_cast<unsigned int>((chunk_n + 3) / 4),
                        128U,
                        0U,
                        stream>>>(
                        {d_roll_desc_d_,
                         ll_model->cfg.enable_event_gru ? d_roll_evl_ : nullptr,
                         nullptr,
                         nullptr,
                         d_roll_desc_c_,
                         d_roll_offs_,
                         d_roll_lc_,
                         d_roll_tc2_,
                         chunk_n,
                         b_cap}
                    );
                    ck(cudaMemcpyAsync(
                           d_bayes_tgt_act_,
                           chunk_tgts.data(),
                           static_cast<Sz>(chunk_n) * sizeof(std::int32_t),
                           cudaMemcpyHostToDevice,
                           stream
                       ),
                       "bayes tgt h2d");
                    ck(cudaMemcpyAsync(
                           d_bayes_world_idx_,
                           chunk_widx.data(),
                           static_cast<Sz>(chunk_n) * sizeof(int),
                           cudaMemcpyHostToDevice,
                           stream
                       ),
                       "bayes widx h2d");
                    ck(cudaMemcpyAsync(h_tc2_pin_, d_roll_tc2_, 8U, cudaMemcpyDeviceToHost, stream),
                       "bayes tc d2h");
                    ck(cudaStreamSynchronize(stream), "bayes tc sync");
                    const int b_tc = static_cast<int>(std::min<U32>(h_tc2_pin_[0], b_cap));
                    if (b_tc > 0) {
                        const int b_ev =
                            std::min<int>(kV72MaxEvents, static_cast<int>(h_tc2_pin_[1]));
                        V72ForwardInput fin_b{};
                        fin_b.batch = chunk_n;
                        fin_b.total_cands = b_tc;
                        fin_b.tokens_bf16 = reinterpret_cast<const Bf16*>(d_roll_tok72_);
                        fin_b.desc_i8 = d_roll_desc_c_;
                        fin_b.offsets = d_roll_offs_;
                        fin_b.legal_count = d_roll_lc_;
                        fin_b.events_u32 =
                            (ll_model->cfg.enable_event_gru && b_ev > 0) ? d_roll_ev_ : nullptr;
                        fin_b.event_lens =
                            (ll_model->cfg.enable_event_gru && b_ev > 0) ? d_roll_evl_ : nullptr;
                        fin_b.event_seq_len =
                            (ll_model->cfg.enable_event_gru && b_ev > 0) ? b_ev : 0;
                        fin_b.event_stride =
                            (ll_model->cfg.enable_event_gru && b_ev > 0) ? kV72MaxEvents : 0;
                        fin_b.skip_value_head = true;
                        fin_b.skip_belief_heads = true;
                        V72ForwardOutput fout_b{};
                        v72_model_forward(*ll_model, ws_fast_, fin_b, fout_b, false, stream);
                        v72_r34_bayes_accum_ll_kernel<<<
                            static_cast<unsigned int>((chunk_n + 255) / 256),
                            256U,
                            0U,
                            stream>>>(
                            {fout_b.action_logits,
                             d_roll_desc_c_,
                             d_roll_offs_,
                             d_roll_lc_,
                             d_bayes_tgt_act_,
                             d_bayes_world_idx_,
                             d_bayes_ll_,
                             chunk_n,
                             cfg.bayes_eps_opp}
                        );
                    }
                }

                // Step C: Hard-excluded ESS auto-tempering over valid worlds only.
                v72_bayes_auto_temper_gpu(
                    d_bayes_ll_,
                    K,
                    cfg.bayes_ess_floor,
                    d_bayes_w_,
                    d_bayes_meta2_,
                    stream
                );
                ck(cudaMemcpyAsync(
                       h_bayes_w_pin_,
                       d_bayes_w_,
                       static_cast<Sz>(K) * sizeof(float),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "bayes w d2h");
                ck(cudaMemcpyAsync(
                       h_bayes_meta2_pin_,
                       d_bayes_meta2_,
                       2U * sizeof(float),
                       cudaMemcpyDeviceToHost,
                       stream
                   ),
                   "bayes m2 d2h");
                if (base_.last_q_kxa_dev() != nullptr) {
                    ck(cudaMemcpyAsync(
                           h_q_kxa_pin_,
                           base_.last_q_kxa_dev(),
                           static_cast<Sz>(K) * static_cast<Sz>(A) * sizeof(float),
                           cudaMemcpyDeviceToHost,
                           stream
                       ),
                       "bayes qkxa d2h");
                    q_kxa_downloaded = true;
                }
                ck(cudaStreamSynchronize(stream), "bayes final sync");

                // Build strictly valid FP64-normalized resampling pool (0.0% invalid mass always!).
                std::vector<int> pool_idx;
                std::vector<double> pool_w;
                pool_idx.reserve(valid_world_ids.size());
                pool_w.reserve(valid_world_ids.size());
                double w_valid_sum = 0.0;
                for (const int wk : valid_world_ids) {
                    const double wv = static_cast<double>(h_bayes_w_pin_[wk]);
                    if (std::isfinite(wv) && wv > 0.0) {
                        pool_idx.push_back(wk);
                        pool_w.push_back(wv);
                        w_valid_sum += wv;
                    }
                }
                if (pool_idx.empty() || !(w_valid_sum > 1.0e-30)) {
                    pool_idx = valid_world_ids;
                    pool_w.assign(pool_idx.size(), 1.0 / static_cast<double>(pool_idx.size()));
                } else {
                    const double inv_ws = 1.0 / w_valid_sum;
                    for (double& wv : pool_w) {
                        wv *= inv_ws;
                    }
                }

                // Weighted expectation Q_hat_R23(a) = sum_{k valid} w_k(beta*) * Q_priv(w_k, a)
                if (q_kxa_downloaded) {
                    for (int a = 0; a < A; ++a) {
                        double acc = 0.0;
                        for (Sz p = 0U; p < pool_idx.size(); ++p) {
                            const int wk = pool_idx[p];
                            acc += pool_w[p] *
                                static_cast<double>(h_q_kxa_pin_
                                                        [static_cast<Sz>(wk) * static_cast<Sz>(A) +
                                                         static_cast<Sz>(a)]);
                        }
                        res.base.q_bar[a] = static_cast<float>(acc);
                    }
                    // Recompute exact God-Equation policy over weighted Q_bar.
                    const float tb = std::max(cfg.tau + std::max(0.0F, cfg.beta), 1.0e-6F);
                    const float w_pi_b = cfg.tau / tb;
                    const float w_eq_b = std::max(0.0F, cfg.beta) / tb;
                    const float inv_tb_b = 1.0F / tb;
                    float mp_b = res.base.actor_logits[0];
                    float me_b = (cfg.eq_logits_host_opt != nullptr) ? cfg.eq_logits_host_opt[0]
                                                                     : res.base.actor_logits[0];
                    for (int a = 1; a < A; ++a) {
                        mp_b = std::max(mp_b, res.base.actor_logits[a]);
                        const float e_v = (cfg.eq_logits_host_opt != nullptr)
                            ? cfg.eq_logits_host_opt[a]
                            : res.base.actor_logits[a];
                        me_b = std::max(me_b, e_v);
                    }
                    float sp_b = 0.0F;
                    float se_b = 0.0F;
                    for (int a = 0; a < A; ++a) {
                        sp_b += std::exp(res.base.actor_logits[a] - mp_b);
                        const float e_v = (cfg.eq_logits_host_opt != nullptr)
                            ? cfg.eq_logits_host_opt[a]
                            : res.base.actor_logits[a];
                        se_b += std::exp(e_v - me_b);
                    }
                    const float lzp_b = mp_b + std::log(std::max(sp_b, 1.0e-30F));
                    const float lze_b = me_b + std::log(std::max(se_b, 1.0e-30F));
                    float sc_b[kMaxAct]{};
                    float mx_b = -1.0e30F;
                    int best_b = 0;
                    for (int a = 0; a < A; ++a) {
                        const float e_v = (cfg.eq_logits_host_opt != nullptr)
                            ? cfg.eq_logits_host_opt[a]
                            : res.base.actor_logits[a];
                        sc_b[a] = w_pi_b * (res.base.actor_logits[a] - lzp_b) +
                            w_eq_b * (e_v - lze_b) + res.base.q_bar[a] * inv_tb_b;
                        if (sc_b[a] > mx_b) {
                            mx_b = sc_b[a];
                            best_b = a;
                        }
                    }
                    float sm_b = 0.0F;
                    for (int a = 0; a < A; ++a) {
                        res.base.sigma_star[a] = std::exp(std::max(-60.0F, sc_b[a] - mx_b));
                        sm_b += res.base.sigma_star[a];
                    }
                    const float inv_smb = 1.0F / std::max(sm_b, 1.0e-30F);
                    for (int a = 0; a < A; ++a) {
                        res.base.sigma_star[a] *= inv_smb;
                    }
                    res.base.best_idx = best_b;
                    res.base.best_mahcu_action = cand_mahcu_all[best_b];
                    res.base.v_god = tb * (mx_b + std::log(std::max(sm_b, 1.0e-30F)));
                }

                // Systematic stratified resampling strictly over valid worlds (preserves Bug-2B
                // valid-world exclusion invariant with zero invalid-world resurrection!).
                const int K_resamp = std::clamp(cfg.num_worlds, 1, K);
                const int pool_n = static_cast<int>(pool_idx.size());
                std::mt19937_64 s_rng(cfg.rng_seed ^ 0xBADC0FFEE1234567ULL);
                std::uniform_real_distribution<double> u_dist(
                    0.0,
                    1.0 / static_cast<double>(K_resamp)
                );
                const double u0 = u_dist(s_rng);
                std::vector<int> resamp(static_cast<Sz>(K_resamp), pool_idx[0]);
                double cdf = pool_w[0];
                int cur_p = 0;
                for (int i = 0; i < K_resamp; ++i) {
                    const double target_u =
                        u0 + static_cast<double>(i) / static_cast<double>(K_resamp);
                    while (cur_p + 1 < pool_n && cdf < target_u) {
                        ++cur_p;
                        cdf += pool_w[static_cast<Sz>(cur_p)];
                    }
                    resamp[static_cast<Sz>(i)] = pool_idx[static_cast<Sz>(cur_p)];
                }
                K_eff = K_resamp;
                valid_worlds = std::move(resamp);
                ck(cudaMemcpyAsync(
                       d_world_perm_,
                       valid_worlds.data(),
                       static_cast<Sz>(K_eff) * sizeof(int),
                       cudaMemcpyHostToDevice,
                       stream
                   ),
                   "bayes perm h2d");
                d_valid_perm = d_world_perm_;
                bayes_reweighted = true;

                res.bayes_beta_star = h_bayes_meta2_pin_[0];
                res.bayes_ess_ratio = h_bayes_meta2_pin_[1];
                res.bayes_n_events = n_ev;
                res.bayes_ms = static_cast<float>(std::chrono::duration<double, std::milli>(
                                                      std::chrono::steady_clock::now() - t_b0
                )
                                                      .count());
            }
        }
    }
}

}  // namespace hydra3::v72
