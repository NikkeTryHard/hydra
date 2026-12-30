#include "v72_bc_rank_ctx.cuh"

namespace hydra3::v72 {

#ifdef HYDRA3_HAS_BC_RUST

void BcRankCtx::BcEncodedSlot::init(
    const BcRankCtx& parent,
    const mahcu::Tables& tables,
    U64 seed,
    bool need_events
) {
    ck(cudaEventCreateWithFlags(&h2d_done_ev, cudaEventDisableTiming), "bc slot h2d ev");
    ck(cudaEventCreateWithFlags(&tc2_ready_ev, cudaEventDisableTiming), "bc slot tc2 ev");
    ck(cudaEventCreateWithFlags(&encode_done_ev, cudaEventDisableTiming), "bc slot encode ev");
    ck(cudaEventCreateWithFlags(&consume_done_ev, cudaEventDisableTiming), "bc slot consume ev");
    h2d_pending = false;
    encode_pending = false;
    consume_pending = false;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    batch = std::make_unique<mahcu::CudaBatch>(
        tables,
        ecfg,
        parent.batch_size,
        mix_u64_bc(seed ^ static_cast<U64>(parent.rank + 1)),
        false
    );

    const Sz b = static_cast<Sz>(parent.batch_size);
    const Sz cc = static_cast<Sz>(parent.cap_cands);

    halloc(h_states_pin, b);
    halloc(h_meta.chosen_aid, b);
    halloc(h_meta.forced, b);
    halloc(h_meta.critic_keep, b);
    halloc(h_meta.actor_seat, b);
    halloc(h_meta.term_ranks4, b * 4U);
    halloc(h_meta.actor_weight, b);
    halloc(h_meta.kyoku_delta_pts, b);
    halloc(h_tc2_pin, 2U);
    h_tc2_pin[0] = 0U;
    h_tc2_pin[1] = 0U;

    dalloc(tok71_bf16, b * static_cast<Sz>(mahcu::kTokenFloatsV71));
    dalloc(desc_dense, b * static_cast<Sz>(kMaxActV71) * 16U);
    dalloc(desc_compact, cc * 16U);
    dalloc(offsets, b);
    dalloc(lc, b);
    dalloc(d_tc2, 2U);
    dalloc(tok72_pub, b * static_cast<Sz>(kV72PublicWireFloats));
    if (parent.train_privq) {
        dalloc(tok72_priv, b * static_cast<Sz>(kV72PrivWireFloats));
    }
    if (parent.need_v73) {
        dalloc(tok_ext, b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols));
        dalloc(cand_feat_c, cc * static_cast<Sz>(kV73CandFeatCols));
    }
    if (need_events) {
        dalloc(events_u32, b * static_cast<Sz>(parent.ev_stride));
        dalloc(ev_lens, b);
    }
    if (parent.need_b1) {
        dalloc(b1_counts, b * 148U);
        dalloc(b1_rows, b * 4U);
        dalloc(b1_cols, b * 37U);
    }
    if (parent.need_b2) {
        dalloc(b2_wait_u64, b * 3U);
        dalloc(b2_danger_u64, b * 3U);
        dalloc(b2_wait, b * 102U);
        dalloc(b2_danger, b * 102U);
    }
    if (parent.need_reading) {
        dalloc(reading_opp, b * 3U * static_cast<Sz>(kV73ReadingOppDim));
        dalloc(reading_tile, b * 34U * static_cast<Sz>(kV73ReadingTileDim));
    }

    dalloc(d_chosen_aid, b);
    dalloc(d_forced, b);
    dalloc(d_critic_keep, b);
    dalloc(d_actor_seat, b);
    dalloc(d_term_ranks4, b * 4U);
    dalloc(d_actor_weight, b);
    dalloc(d_kyoku_delta_pts, b);
    dalloc(d_chosen_idx, b);
    dalloc(d_rank4_rel, b * 4U);
    dalloc(d_hlgauss_mask, b);
    if (parent.train_privq) {
        dalloc(d_q_rk4_soft, cc * 4U);
        dalloc(d_q_rk4_mask, cc);
        dalloc(d_q_targets, cc);
        dalloc(d_q_mask, cc);
        if (parent.qboost_4seat) {
            dalloc(d_q_rk4_opp_soft, cc * 12U);
            dalloc(d_q_rk4_opp_mask, cc);
        }
    }
    if (parent.need_cand_target) {
        dalloc(d_cand_target, cc * static_cast<Sz>(kV73CandTargetDim));
        dalloc(d_cand_target_mask, cc);
    }
}

void BcRankCtx::BcEncodedSlot::free_all() noexcept {
    batch.reset();

    hfree(h_states_pin);
    hfree(h_meta.chosen_aid);
    hfree(h_meta.forced);
    hfree(h_meta.critic_keep);
    hfree(h_meta.actor_seat);
    hfree(h_meta.term_ranks4);
    hfree(h_meta.actor_weight);
    hfree(h_meta.kyoku_delta_pts);
    hfree(h_tc2_pin);

    dfree(tok71_bf16);
    dfree(desc_dense);
    dfree(desc_compact);
    dfree(offsets);
    dfree(lc);
    dfree(d_tc2);
    dfree(tok72_pub);
    dfree(tok72_priv);
    dfree(tok_ext);
    dfree(cand_feat_c);
    dfree(events_u32);
    dfree(ev_lens);
    dfree(b1_counts);
    dfree(b1_rows);
    dfree(b1_cols);
    dfree(b2_wait_u64);
    dfree(b2_danger_u64);
    dfree(b2_wait);
    dfree(b2_danger);
    dfree(reading_opp);
    dfree(reading_tile);

    dfree(d_chosen_aid);
    dfree(d_forced);
    dfree(d_critic_keep);
    dfree(d_actor_seat);
    dfree(d_term_ranks4);
    dfree(d_actor_weight);
    dfree(d_kyoku_delta_pts);
    dfree(d_chosen_idx);
    dfree(d_rank4_rel);
    dfree(d_hlgauss_mask);
    dfree(d_q_rk4_soft);
    dfree(d_q_rk4_mask);
    dfree(d_q_targets);
    dfree(d_q_mask);
    dfree(d_q_rk4_opp_soft);
    dfree(d_q_rk4_opp_mask);
    dfree(d_cand_target);
    dfree(d_cand_target_mask);

    ev_destroy(h2d_done_ev);
    ev_destroy(tc2_ready_ev);
    ev_destroy(encode_done_ev);
    ev_destroy(consume_done_ev);
    h2d_pending = false;
    encode_pending = false;
    consume_pending = false;
}

void BcRankCtx::init(
    int r,
    int d,
    const V72BcConfig& cfg,
    const V72ModelConfig& acfg,
    const V72ModelConfig& qcfg,
    const mahcu::Tables& tables
) {
    rank = r;
    dev = d;
    batch_size = cfg.batch_size;
    cap_cands = static_cast<U32>(batch_size) * 64U;
    train_privq = cfg.train_privq;
    need_privq_q =
        cfg.train_privq && (cfg.q_rk4_weight > 0.0F || cfg.q_mse_weight > 0.0F || cfg.qboost_4seat);
    use_muon = cfg.use_muon;
    need_v73 = acfg.is_v73_wire() || (train_privq && qcfg.is_v73_wire());
    need_b1 = (cfg.b1_weight > 0.0F);
    need_b2 = (cfg.b2_weight > 0.0F);
    need_cand_target = (cfg.cand_target_weight > 0.0F && acfg.enable_cand_target);
    need_reading = (cfg.read_target_weight > 0.0F && acfg.enable_reading_heads);
    qboost_4seat = (train_privq && cfg.qboost_4seat);
    ev_stride = std::max(
        acfg.effective_max_events(),
        train_privq ? qcfg.effective_max_events() : kV72MaxEvents
    );

    ck(cudaSetDevice(dev), "bc init setDevice");
    initialized = true;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "bc init stream");
    ck(cudaStreamCreateWithFlags(&enc_stream, cudaStreamNonBlocking), "bc init enc_stream");

    const bool need_events = acfg.enable_event_gru || (train_privq && qcfg.enable_event_gru);
    for (int s = 0; s < 2; ++s) {
        slots[s].init(*this, tables, cfg.seed, need_events);
    }

    actor.allocate_and_init(acfg, cfg.seed, true, false);
    ws_a.allocate(acfg, batch_size, static_cast<int>(cap_cands), false, false);
    if (train_privq) {
        privq.allocate_and_init(
            qcfg,
            mix_u64_bc(cfg.seed ^ 0x517CC1B727220A95ULL),
            true,
            qboost_4seat
        );
        ws_q.allocate(qcfg, batch_size, static_cast<int>(cap_cands), false, qboost_4seat);
    }

    if (use_muon) {
        opt_a.allocate(actor);
        if (train_privq) {
            opt_q.allocate(privq);
        }
    } else {
        dalloc(am, actor.total_numel);
        dalloc(av, actor.total_numel);
        dalloc(agn, 8U);
        dalloc(anf, 2U);
        const auto amask = v72_build_adam_wd_mask(actor);
        dalloc(a_wd_mask, amask.size());
        ck(cudaMemcpyAsync(a_wd_mask, amask.data(), amask.size(), cudaMemcpyHostToDevice, stream),
           "bc h2d a_wd_mask");
        if (train_privq) {
            dalloc(qm, privq.total_numel);
            dalloc(qv, privq.total_numel);
            dalloc(qgn, 8U);
            dalloc(qnf, 2U);
            const auto qmask = v72_build_adam_wd_mask(privq);
            dalloc(q_wd_mask, qmask.size());
            ck(cudaMemcpyAsync(
                   q_wd_mask,
                   qmask.data(),
                   qmask.size(),
                   cudaMemcpyHostToDevice,
                   stream
               ),
               "bc h2d q_wd_mask");
        }
    }

    const Sz cc = static_cast<Sz>(cap_cands);
    halloc(h_ce_stats_pin, 7U);
    halloc(h_al7_pin, 7U);
    halloc(h_ql7_pin, 7U);
    halloc(h_val4_pin, 4U);
    halloc(h_mismatch_pin, 1U);
    halloc(h_gn_pin, 2U);

    dalloc(d_logits, cc);
    dalloc(d_ce_stats7, 7U);
    dalloc(d_al7, 7U);
    dalloc(d_ql7, 7U);
    dalloc(d_val4, 4U);
    dalloc(d_mismatch, 1U);
}

void BcRankCtx::free_all() noexcept {
    if (initialized) {
        (void)cudaSetDevice(dev);
        if (enc_stream != nullptr) {
            (void)cudaStreamSynchronize(enc_stream);
        }
        if (stream != nullptr) {
            (void)cudaStreamSynchronize(stream);
        }
    }
    ws_q.free_all();
    ws_a.free_all();
    opt_q.free_all();
    opt_a.free_all();
    privq.free_all();
    actor.free_all();

    for (int s = 0; s < 2; ++s) {
        slots[s].free_all();
    }

    dfree(am);
    dfree(av);
    dfree(agn);
    dfree(anf);
    dfree(a_wd_mask);
    dfree(qm);
    dfree(qv);
    dfree(qgn);
    dfree(qnf);
    dfree(q_wd_mask);

    hfree(h_ce_stats_pin);
    hfree(h_al7_pin);
    hfree(h_ql7_pin);
    hfree(h_val4_pin);
    hfree(h_mismatch_pin);
    hfree(h_gn_pin);

    dfree(d_logits);
    dfree(d_ce_stats7);
    dfree(d_al7);
    dfree(d_ql7);
    dfree(d_val4);
    dfree(d_mismatch);

    if (enc_stream != nullptr) {
        (void)cudaStreamDestroy(enc_stream);
        enc_stream = nullptr;
    }
    if (stream != nullptr) {
        (void)cudaStreamDestroy(stream);
        stream = nullptr;
    }
    initialized = false;
}

void wait_slot_reusable(BcRankCtx& rk, BcRankCtx::BcEncodedSlot& sl) {
    ck(cudaSetDevice(rk.dev), "bc wait slot dev");
    if (sl.consume_pending) {
        ck(cudaEventSynchronize(sl.consume_done_ev), "bc wait slot consume");
        sl.consume_pending = false;
        sl.encode_pending = false;
        sl.h2d_pending = false;
    } else if (sl.encode_pending) {
        ck(cudaEventSynchronize(sl.encode_done_ev), "bc wait slot encode");
        sl.encode_pending = false;
        sl.h2d_pending = false;
    } else if (sl.h2d_pending) {
        ck(cudaEventSynchronize(sl.h2d_done_ev), "bc wait slot h2d");
        sl.h2d_pending = false;
    }
}

void pad_slot_tail(
    BcRankCtx::BcEncodedSlot& sl,
    int valid_n,
    int B,
    const mahcu::State& dummy_state
) {
    if (valid_n >= B) {
        return;
    }
    const mahcu::State& pad_ref = (valid_n > 0) ? sl.h_states_pin[0] : dummy_state;
    for (int i = valid_n; i < B; ++i) {
        const Sz iu = static_cast<Sz>(i);
        sl.h_states_pin[iu] = pad_ref;
        sl.h_meta.chosen_aid[iu] = 255U;
        sl.h_meta.forced[iu] = 1U;
        sl.h_meta.critic_keep[iu] = 0U;
        sl.h_meta.actor_seat[iu] = 0U;
        sl.h_meta.actor_weight[iu] = 0.0F;
        sl.h_meta.kyoku_delta_pts[iu] = 0.0F;
        const Sz b4 = iu * 4U;
        for (int p = 0; p < 4; ++p) {
            sl.h_meta.term_ranks4[b4 + static_cast<Sz>(p)] = 255U;
        }
    }
}

#endif

}  // namespace hydra3::v72
