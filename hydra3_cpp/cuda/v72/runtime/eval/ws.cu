#include "v72_eval_context.cuh"

namespace hydra3::v72 {

EvalRunContext::EvalRunContext(const V72EvalConfig& c) : cfg(c) {
    validate_eval_config(cfg);
    gpu_tgt = v72_require_gpu_target();
    is_hopper = (gpu_tgt == V72GpuTarget::Gh200 || gpu_tgt == V72GpuTarget::H100);
    eff_batch_games = cfg.batch_games;
    if (cfg.auto_batch_games && cfg.search_rung == 0) {
        if (gpu_tgt == V72GpuTarget::Gh200) {
            eff_batch_games = 2048;
        }
    }
    need_v71 = (cfg.cand_type == "v71" || cfg.opp_type == "v71");
    need_v72 = (cfg.cand_type == "v72" || cfg.opp_type == "v72");
    cand_is_hydra = (cfg.cand_type == "v71" || cfg.cand_type == "v72");
    opp_is_hydra = (cfg.opp_type == "v71" || cfg.opp_type == "v72");
    inv_t_c = (cfg.cand_temp > 1.0e-4F) ? (1.0F / cfg.cand_temp) : 0.0F;
    inv_t_o = (cfg.opp_temp > 1.0e-4F) ? (1.0F / cfg.opp_temp) : 0.0F;
    if ((!cand_is_hydra && inv_t_c > 0.0F) || (!opp_is_hydra && inv_t_o > 0.0F)) {
        throw std::invalid_argument(
            "run_v72_paired_eval: non-zero temperature is only supported for Hydra v71/v72 models"
        );
    }
    dir_games = cfg.bidirectional ? std::max(4, (cfg.games + 1) / 2) : cfg.games;
    dir_quads = std::max(1, (dir_games + 3) / 4);
    // Rank 3 + ES-02: unify 1v3 + 3v1 into ONE continuous-refill batch when --bidirectional,
    // continuous refill, and greedy temp (0.0) are active -> preserves distinct (0,1)/(2,3) RNG
    // streams for stochastic temp>0 while giving full B=2048 & 50/50 overlap on greedy evals!
    use_unified_bidir = cfg.bidirectional && cfg.continuous_refill && (cfg.search_rung == 0) &&
        (dir_quads >= 1) && (inv_t_c == 0.0F) && (inv_t_o == 0.0F);
    total_quads_pool = use_unified_bidir ? (dir_quads * 2) : dir_quads;
    wave_quads = std::max(1, std::min(total_quads_pool, (eff_batch_games + 3) / 4));
    B = wave_quads * 4;
    // Rank 5.2: fuse identical greedy v7.2 self-play mirrors (e.g. S1 vs S1) into 1 forward/tick!
    // Must disable when Hero-only 0-ply AgariOrder.CERTIFIED (or dual report) is enabled!
    agari_0ply_possible =
        (cfg.enable_agari_certified_0ply || cfg.dual_agari_report) && (cfg.search_rung == 0);
    fused_v72_mirror =
        (cfg.cand_type == "v72" && cfg.opp_type == "v72" && cfg.cand_arch == cfg.opp_arch &&
         !cfg.cand_ckpt.empty() && cfg.cand_ckpt != "__synthetic__" &&
         cfg.cand_ckpt == cfg.opp_ckpt && inv_t_c == 0.0F && inv_t_o == 0.0F &&
         cfg.search_rung == 0 && !agari_0ply_possible);
    opp_is_hydra_exec = opp_is_hydra && !fused_v72_mirror;

    std::string tbl_err;
    if (!mahcu::load_tables(cfg.assets_dir, tables_owner, tbl_err)) {
        throw std::runtime_error("run_v72_paired_eval: load_tables failed: " + tbl_err);
    }
    ecfg.fused_riichi = true;
    ecfg.crn_round_wall_key = true;
    batch = std::make_unique<mahcu::CudaBatch>(tables_owner.view, ecfg, B, cfg.seed, false);

    compact_b_cap = (is_hopper && need_v72) ? bucket_hydra_batch_hopper(B) : B;
    cap_cands = (is_hopper && need_v72) ? std::max(B * 64, 256) : (B * 64);
    cand_m.init(
        cfg.cand_type,
        cfg.cand_arch,
        cfg.cand_ckpt,
        cfg.cand_fp32,
        cfg.cand_prec,
        B,
        compact_b_cap,
        cap_cands,
        is_hopper,
        cfg.seed + 7ULL
    );
    if (!fused_v72_mirror) {
        opp_m.init(
            cfg.opp_type,
            cfg.opp_arch,
            cfg.opp_ckpt,
            cfg.opp_fp32,
            cfg.opp_prec,
            B,
            compact_b_cap,
            cap_cands,
            is_hopper,
            cfg.seed + 31ULL
        );
    }
    need_events = (cand_m.family == "v72" && cand_m.v72_cfg.enable_event_gru) ||
        (!fused_v72_mirror && opp_m.family == "v72" && opp_m.v72_cfg.enable_event_gru);
    cand_is_v73 = (cand_m.family == "v72" && cand_m.v72_cfg.is_v73_wire());
    opp_is_v73 = (!fused_v72_mirror && opp_m.family == "v72" && opp_m.v72_cfg.is_v73_wire());
    need_v73_wire = cand_is_v73 || opp_is_v73;
    eval_max_events = std::max(
        (cand_m.family == "v72") ? cand_m.v72_cfg.effective_max_events() : kV72MaxEvents,
        (!fused_v72_mirror && opp_m.family == "v72") ? opp_m.v72_cfg.effective_max_events()
                                                     : kV72MaxEvents
    );

    buf.allocate(
        B,
        compact_b_cap,
        cap_cands,
        need_v71,
        need_v72,
        cand_is_hydra,
        opp_is_hydra_exec,
        cfg.use_aivat,
        cand_is_v73,
        opp_is_v73,
        eval_max_events
    );
    h_seeds.resize(static_cast<Sz>(B));
    h_rng_keys.resize(static_cast<Sz>(B));
    h_lane_swap.assign(static_cast<Sz>(B), 0U);
    h_ranks.resize(static_cast<Sz>(B));
    h_scores.resize(static_cast<Sz>(B));
    if (cfg.use_aivat) {
        h_aivat.resize(static_cast<Sz>(B));
    }

    ck(cudaStreamCreate(&es.stream), "eval stream");
    if (cand_is_hydra != opp_is_hydra) {
        ck(cudaStreamCreateWithFlags(&es.stream_opp, cudaStreamNonBlocking), "eval opp stream");
        ck(cudaEventCreateWithFlags(&es.ev_infer_start, cudaEventDisableTiming), "eval ev start");
        ck(cudaEventCreateWithFlags(&es.ev_opp_done, cudaEventDisableTiming), "eval ev done");
    }
    stream = es.stream;
    stream_opp = es.stream_opp;
    ev_infer_start = es.ev_infer_start;
    ev_opp_done = es.ev_opp_done;

    resolved_scfg = resolve_eval_search_cfg(cfg, false);
    if (cfg.search_rung > 0) {
        if (cand_m.family != "v72") {
            throw std::invalid_argument(
                "run_v72_paired_eval: --search-rung >= 1 requires --cand-type v72"
            );
        }
        if (cfg.cand_privq_ckpt.empty()) {
            throw std::invalid_argument(
                "run_v72_paired_eval: --search-rung >= 1 requires --cand-privq <ckpt> (or "
                "__synthetic__)"
            );
        }
        if (cfg.search_rung >= 2 && cfg.cand_bnet_ckpt.empty()) {
            throw std::invalid_argument(
                "run_v72_paired_eval: --search-rung >= 2 requires --cand-bnet <ckpt> (or "
                "__synthetic__)"
            );
        }
        const bool omit_fast_ataraxos = cfg.search_ataraxos_core && cfg.cand_fast_ckpt.empty();
        if (cfg.search_rung >= 4 && !omit_fast_ataraxos && cfg.cand_fast_ckpt.empty()) {
            throw std::invalid_argument(
                "run_v72_paired_eval: --search-rung >= 4 requires --cand-fast <ckpt> (or "
                "__synthetic__)"
            );
        }
        V72ModelConfig q_cfg = v72_privq_config_from_names(cfg.cand_privq_arch, cfg.cand_arch);
        q_cfg.enable_dist_q_rank4 = cfg.dist_q_rank4;
        if (!cfg.cand_privq_ckpt.empty() && cfg.cand_privq_ckpt != "__synthetic__") {
            apply_v72_safetensors_meta(cfg.cand_privq_ckpt, q_cfg);
        }
        s_privq = std::make_unique<V72ModelParams>();
        s_privq->allocate_and_init(q_cfg, cfg.seed + 41ULL, false);
        if (cfg.cand_privq_ckpt != "__synthetic__") {
            s_privq->load_safetensors(cfg.cand_privq_ckpt, false);
        }
        // Respect checkpoint __metadata__["privq_factorization_a"] auto-detected during load.
        q_cfg.privq_factorization_a =
            cfg.privq_factorization_a || s_privq->cfg.privq_factorization_a;
        resolved_scfg = resolve_eval_search_cfg(cfg, s_privq->cfg.privq_factorization_a);
        BNetV72Config b_cfg{};
        b_cfg.enc_width = cand_m.v72_cfg.width;
        if (cfg.search_rung >= 2) {
            s_bnet = std::make_unique<BNetV72Params>();
            s_bnet->allocate_and_init(b_cfg, cfg.seed + 43ULL);
            if (cfg.cand_bnet_ckpt != "__synthetic__") {
                s_bnet->load_safetensors(cfg.cand_bnet_ckpt);
            }
        }
        const bool alias_fast_to_actor =
            omit_fast_ataraxos || (cfg.search_rung < 4 && cfg.cand_fast_ckpt.empty());
        V72ModelConfig f_cfg = alias_fast_to_actor
            ? cand_m.v72_cfg
            : v72_fast_config_from_names(
                  cfg.cand_fast_arch,
                  cand_m.v72_cfg,
                  !cfg.cand_fast_ckpt.empty() && cfg.cand_fast_ckpt == cfg.cand_ckpt
              );
        if ((cfg.search_rung >= 4 ||
             (resolved_scfg.enable_bayes_reweight && !cfg.cand_fast_ckpt.empty())) &&
            !alias_fast_to_actor) {
            if (!cfg.cand_fast_ckpt.empty() && cfg.cand_fast_ckpt != "__synthetic__") {
                apply_v72_safetensors_meta(cfg.cand_fast_ckpt, f_cfg);
            }
            s_fast = std::make_unique<V72ModelParams>();
            s_fast->allocate_and_init(f_cfg, cfg.seed + 47ULL, false);
            if (cfg.cand_fast_ckpt != "__synthetic__") {
                s_fast->load_safetensors(cfg.cand_fast_ckpt, false);
            }
        }
        const int kw_base = resolved_scfg.enable_bayes_reweight ? (2 * resolved_scfg.num_worlds)
                                                                : resolved_scfg.num_worlds;
        const int kw = std::max({1, kw_base, resolved_scfg.screen_worlds});
        const int rl = std::max({
            kw,
            256,
            resolved_scfg.ataraxos_core ? std::min(512, 4 * kw) : kw,
            2 * resolved_scfg.confirm_worlds,
        });
        s_eng = std::make_unique<V72SearchR34Engine>();
        s_eng->init(cand_m.v72_cfg, q_cfg, b_cfg, f_cfg, tables_owner, kw, rl);
        h_meta.resize(static_cast<Sz>(B));
        h_lc.resize(static_cast<Sz>(B));
        h_latched.resize(static_cast<Sz>(B));
        h_merged_act.resize(static_cast<Sz>(B));
        h_states.resize(static_cast<Sz>(B));
    }

    blk_b = static_cast<unsigned int>((B + 255) / 256);
    cmp_blks = static_cast<unsigned int>((B + 3) / 4);
    active_agari_0ply =
        (!cfg.dual_agari_report) && cfg.enable_agari_certified_0ply && (cfg.search_rung == 0);
}

}  // namespace hydra3::v72
