#include "v72_eval_detail.cuh"

namespace hydra3::v72 {

namespace eval_detail {

thread_local std::uint32_t g_cli_explicit_search_flags = 0U;

std::uint32_t swap_cli_explicit_search_flags(std::uint32_t mask) noexcept {
    const std::uint32_t prev = g_cli_explicit_search_flags;
    g_cli_explicit_search_flags = mask;
    return prev;
}

}  // namespace eval_detail

namespace {

bool parse_meta_bool(const std::string& raw, bool& out) noexcept {
    std::string v = raw;
    for (char& ch : v) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (v == "1" || v == "true" || v == "yes") {
        out = true;
        return true;
    }
    if (v == "0" || v == "false" || v == "no") {
        out = false;
        return true;
    }
    return false;
}

}  // namespace

// Auto-read Hydra3 v7.2 / v7.3-Mini (+7.4) architecture flags from safetensors __metadata__
// (with tensor presence/shape fallbacks) BEFORE allocate_and_init() so 5m / 5m_clean / 4m / 6m
// and wire-v7 checkpoints load seamlessly without manual CLI flags.
void apply_v72_safetensors_meta(const std::string& ckpt, V72ModelConfig& cfg) {
    if (ckpt.empty() || ckpt == "__synthetic__") {
        return;
    }
    const hydra3::SafeTensorsFile st(ckpt);
    const auto& md = st.metadata();
    auto find_bool = [&](const char* k1, const char* k2, bool& dst) {
        auto it = md.find(k1);
        if (it == md.end() && k2 != nullptr) {
            it = md.find(k2);
        }
        if (it != md.end()) {
            bool b = dst;
            if (parse_meta_bool(it->second, b)) {
                dst = b;
            }
        }
    };
    if (const auto it = md.find("wire_version"); it != md.end() && !it->second.empty()) {
        cfg.wire_version = std::stoi(it->second);
    }
    if (st.has_tensor("stem.w_ext") || st.has_tensor("scorer.w_cand_feat")) {
        cfg.wire_version = std::max(cfg.wire_version, 7);
    }
    if (const auto it = md.find("max_events"); it != md.end() && !it->second.empty()) {
        cfg.max_events = std::stoi(it->second);
    } else if (cfg.wire_version >= 7) {
        cfg.max_events = kV73MaxEvents;
    }
    find_bool("enable_event_gru", nullptr, cfg.enable_event_gru);
    if (md.find("enable_event_gru") == md.end() && !st.has_tensor("event_gru.emb_table")) {
        cfg.enable_event_gru = false;
    }
    find_bool("directed_graph_bias", nullptr, cfg.directed_graph_bias);
    if (st.has_tensor("layers.0.b_graph")) {
        const auto& sh = st.info("layers.0.b_graph").shape;
        if (sh.size() == 2U) {
            if (sh[1] == static_cast<Sz>(kV73GraphEdgeTypesDirected)) {
                cfg.directed_graph_bias = true;
            } else if (sh[1] == static_cast<Sz>(kV72GraphEdgeTypes)) {
                cfg.directed_graph_bias = false;
            }
        }
    }
    find_bool("enable_s3_equiv", "s3_equiv", cfg.enable_s3_equiv);
    find_bool("privq_factorization_a", nullptr, cfg.privq_factorization_a);
    if (st.has_tensor("attnres.q.0")) {
        cfg.enable_attn_res = true;
    } else if (md.find("enable_attn_res") == md.end()) {
        cfg.enable_attn_res = false;
    } else {
        find_bool("enable_attn_res", nullptr, cfg.enable_attn_res);
    }
    if (!cfg.is_priv_qcritic) {
        find_bool("enable_cand_direct", "cand_direct", cfg.enable_cand_direct);
        if (st.has_tensor("scorer.w_cand_direct")) {
            cfg.enable_cand_direct = true;
        }
        find_bool("enable_cand_target", nullptr, cfg.enable_cand_target);
        if (st.has_tensor("cand_target.w")) {
            cfg.enable_cand_target = true;
        }
        find_bool("enable_reading_heads", nullptr, cfg.enable_reading_heads);
        if (st.has_tensor("reading.w_opp_seat")) {
            cfg.enable_reading_heads = true;
        }
    }
}

V72SearchR34Config resolve_eval_search_cfg(
    const V72EvalConfig& cfg,
    bool privq_fact_a_detected
) noexcept {
    V72SearchR34Config scfg{};
    scfg.rung = static_cast<V72Rung>(std::clamp(cfg.search_rung, 0, 4));
    scfg.num_worlds = cfg.search_worlds;
    scfg.uma_lambda = cfg.uma_lambda;
    scfg.utility_mode = cfg.utility_mode;
    if (cfg.search_ataraxos_core) {
        // Apply Ataraxos-Core defaults FIRST, then overlay ONLY explicitly-set CLI overrides (or
        // non-default struct fields from direct C++ callers) so Ataraxos-Core never clobbers
        // explicit --search-sparta-guard / --search-confirm-worlds / --search-depth 4 / etc.
        v72_apply_ataraxos_core_defaults(scfg);
        const std::uint32_t em = eval_detail::g_cli_explicit_search_flags;
        if ((em & eval_detail::kExplicitDepth) != 0U || cfg.search_depth != 4) {
            scfg.rollout_depth = cfg.search_depth;
        }
        if ((em & eval_detail::kExplicitTau) != 0U ||
            std::abs(cfg.search_tau - kV72DefaultSearchTau) > 1.0e-6F) {
            scfg.tau = cfg.search_tau;
        }
        if ((em & eval_detail::kExplicitOorasuTau) != 0U || cfg.search_oorasu_tau >= 0.0F) {
            scfg.oorasu_tau = cfg.search_oorasu_tau;
        }
        if ((em & eval_detail::kExplicitSpartaGuard) != 0U || cfg.search_sparta_guard) {
            scfg.use_sparta_guard = cfg.search_sparta_guard;
            scfg.sparta_z = cfg.search_sparta_z;
        }
        if ((em & eval_detail::kExplicitSpartaZ) != 0U ||
            std::abs(cfg.search_sparta_z - 2.0F) > 1.0e-6F) {
            scfg.sparta_z = cfg.search_sparta_z;
        }
        if ((em & eval_detail::kExplicitScreenWorlds) != 0U || cfg.search_screen_worlds > 0) {
            scfg.screen_worlds = cfg.search_screen_worlds;
        }
        if ((em & eval_detail::kExplicitConfirmWorlds) != 0U || cfg.search_confirm_worlds > 0) {
            scfg.confirm_worlds = cfg.search_confirm_worlds;
        }
        if ((em & eval_detail::kExplicitPolicyPortfolio) != 0U || cfg.search_policy_portfolio) {
            scfg.enable_policy_portfolio = cfg.search_policy_portfolio;
        }
    } else {
        scfg.rollout_depth = cfg.search_depth;
        scfg.tau = cfg.search_tau;
        if (cfg.search_oorasu_tau >= 0.0F) {
            scfg.oorasu_tau = cfg.search_oorasu_tau;
        }
        scfg.use_sparta_guard = cfg.search_sparta_guard;
        scfg.sparta_z = cfg.search_sparta_z;
        scfg.screen_worlds = cfg.search_screen_worlds;
        scfg.confirm_worlds = cfg.search_confirm_worlds;
        scfg.enable_policy_portfolio = cfg.search_policy_portfolio;
    }
    if (cfg.search_rollout_to_kyoku_end) {
        scfg.rollout_to_kyoku_end = true;
    }
    scfg.enable_bayes_reweight = cfg.search_bayes_reweight;
    scfg.bayes_ess_floor = cfg.search_bayes_ess_floor;
    scfg.privq_factorization_a = cfg.privq_factorization_a || privq_fact_a_detected;
    scfg.enable_agari_certified = cfg.enable_agari_certified;
    return scfg;
}

void validate_eval_slot_config(
    const std::string& type,
    const std::string& arch,
    const std::string& ckpt,
    bool fp32,
    const std::string& prec_str
) {
    if (fp32 && prec_str != "auto" && prec_str != "fp32") {
        throw std::invalid_argument(
            "run_v72_paired_eval: conflicting fp32 flag with precision: " + prec_str
        );
    }
    if (type == "v72") {
        if (fp32 || (prec_str != "auto" && prec_str != "bf16")) {
            const std::string eff_prec =
                (fp32 && prec_str == "auto") ? std::string("fp32") : prec_str;
            throw std::invalid_argument(
                "run_v72_paired_eval: unsupported v72 precision (only bf16/auto supported): " +
                eff_prec
            );
        }
        (void)v72_actor_config_from_name(arch);
    } else if (type == "v71") {
        if (prec_str != "fp32" && prec_str != "tf32" && prec_str != "bf16" && prec_str != "auto") {
            throw std::invalid_argument(
                "run_v72_paired_eval: unsupported v71 precision: " + prec_str
            );
        }
    } else if (type == "mortal0308") {
        if (ckpt.empty()) {
            throw std::invalid_argument(
                "run_v72_paired_eval: mortal0308 requires exported safetensors path"
            );
        }
        if (prec_str != "fp32" && prec_str != "tf32" && prec_str != "bf16" && prec_str != "auto") {
            throw std::invalid_argument(
                "run_v72_paired_eval: unsupported mortal0308 precision: " + prec_str
            );
        }
    } else if (type == "epsilon760") {
        if (ckpt.empty()) {
            throw std::invalid_argument(
                "run_v72_paired_eval: epsilon760 requires DJL weights.bin path"
            );
        }
        if (prec_str != "bf16" && prec_str != "fp32" && prec_str != "tf32" && prec_str != "auto") {
            throw std::invalid_argument(
                "run_v72_paired_eval: unsupported epsilon760 precision: " + prec_str
            );
        }
    } else {
        throw std::invalid_argument("run_v72_paired_eval: unsupported model type: " + type);
    }
}

void validate_eval_config(const V72EvalConfig& cfg) {
    if (cfg.games <= 0 || cfg.batch_games <= 0) {
        throw std::invalid_argument("run_v72_paired_eval: games and batch_games must be > 0");
    }
    validate_eval_slot_config(
        cfg.cand_type,
        cfg.cand_arch,
        cfg.cand_ckpt,
        cfg.cand_fp32,
        cfg.cand_prec
    );
    validate_eval_slot_config(cfg.opp_type, cfg.opp_arch, cfg.opp_ckpt, cfg.opp_fp32, cfg.opp_prec);
    const bool cand_is_hydra = (cfg.cand_type == "v71" || cfg.cand_type == "v72");
    const bool opp_is_hydra = (cfg.opp_type == "v71" || cfg.opp_type == "v72");
    if ((!cand_is_hydra && cfg.cand_temp > 1.0e-4F) || (!opp_is_hydra && cfg.opp_temp > 1.0e-4F)) {
        throw std::invalid_argument(
            "run_v72_paired_eval: non-zero temperature is only supported for Hydra v71/v72 models"
        );
    }
    if (cfg.search_rung > 0) {
        if (cfg.cand_type != "v72") {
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
        if (cfg.search_rung >= 4 && !cfg.search_ataraxos_core && cfg.cand_fast_ckpt.empty()) {
            throw std::invalid_argument(
                "run_v72_paired_eval: --search-rung >= 4 requires --cand-fast <ckpt> (or "
                "__synthetic__)"
            );
        }
        (void)v72_privq_config_from_names(cfg.cand_privq_arch, cfg.cand_arch);
        const V72ModelConfig cand_v72_cfg = v72_actor_config_from_name(cfg.cand_arch);
        if (!(cfg.search_ataraxos_core && cfg.cand_fast_ckpt.empty())) {
            (void)v72_fast_config_from_names(
                cfg.cand_fast_arch,
                cand_v72_cfg,
                !cfg.cand_fast_ckpt.empty() && cfg.cand_fast_ckpt == cfg.cand_ckpt
            );
        }
    }
}

}  // namespace hydra3::v72
