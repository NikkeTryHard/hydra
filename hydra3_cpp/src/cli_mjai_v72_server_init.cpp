#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "cli_mjai_v72_internal.hpp"
#include "hydra3/v71/mjai_rung1_bridge.hpp"

namespace hydra3::v72::mjai_v72_detail {

#ifdef HYDRA3_HAS_BC_RUST

namespace {

template <typename T>
bool model_cfg_has_fact_a_cli(const T* p) noexcept {
    if constexpr (requires { p->cfg.privq_factorization_a; }) {
        return p != nullptr && p->cfg.privq_factorization_a;
    } else {
        (void)p;
        return false;
    }
}

}  // namespace

MjaiV72Server::MjaiV72Server(ServeV72Options o, std::ostream& out_stream)
    : opt_(std::move(o)), out_(out_stream) {
    if (opt_.search_rung >= 1 && opt_.privq_ckpt.empty()) {
        throw std::invalid_argument(
            "mjai-serve-v72: --search-rung >= 1 requires --privq <ckpt> (or __synthetic__)"
        );
    }
    if (opt_.search_rung >= 2 && opt_.bnet_ckpt.empty()) {
        throw std::invalid_argument(
            "mjai-serve-v72: --search-rung >= 2 requires --bnet <ckpt> (or __synthetic__)"
        );
    }
    if (opt_.search_rung >= 4 && !opt_.search_ataraxos_core && opt_.fast_ckpt.empty()) {
        throw std::invalid_argument(
            "mjai-serve-v72: --search-rung >= 4 requires --fast <ckpt> (or __synthetic__)"
        );
    }
    if (opt_.rollout_lanes <= 0) {
        const int flat_lanes = opt_.search_ataraxos_core
            ? std::min(512, std::max(1, opt_.search_shortlist) * std::max(1, opt_.search_worlds))
            : 256;
        opt_.rollout_lanes = std::max({opt_.search_worlds, 256, flat_lanes});
    }
    std::string err;
    if (!mahcu::load_tables(opt_.assets_dir, tables_, err)) {
        throw std::runtime_error("mjai-serve-v72 load_tables: " + err);
    }
    acfg_ = v72_actor_config_from_name(opt_.arch);
    qcfg_ = v72_privq_config_from_names(opt_.privq_arch, opt_.arch);
    qcfg_.enable_dist_q_rank4 = opt_.dist_q_rank4;
    // Alias fcfg_ to acfg_ whenever --fast is omitted on Rung 1..3 (so --search-bayes-reweight
    // can evaluate opponent likelihoods with `actor` instead of silently skipping!) or under
    // --search-ataraxos-core.
    const bool omit_fast_use_actor =
        (opt_.search_rung < 4 || opt_.search_ataraxos_core) && opt_.fast_ckpt.empty();
    const bool same_fast_ckpt = !opt_.fast_ckpt.empty() && opt_.fast_ckpt == opt_.cand_ckpt;
    const bool alias_fast_to_actor =
        omit_fast_use_actor || (same_fast_ckpt && opt_.fast_ckpt != "__synthetic__");
    fcfg_ = alias_fast_to_actor ? acfg_
                                : v72_fast_config_from_names(opt_.fast_arch, acfg_, same_fast_ckpt);
    bcfg_.enc_width = acfg_.width;

    actor_.allocate_and_init(acfg_, opt_.seed + 1ULL, false);
    if (opt_.cand_ckpt != "__synthetic__") {
        actor_.load_safetensors(opt_.cand_ckpt, false);
    }
    if (opt_.search_rung >= 1 && !opt_.privq_ckpt.empty()) {
        privq_ = std::make_unique<V72ModelParams>();
        privq_->allocate_and_init(qcfg_, opt_.seed + 2ULL, false);
        if (opt_.privq_ckpt != "__synthetic__") {
            privq_->load_safetensors(opt_.privq_ckpt, false);
            if (!opt_.privq_fact_a_explicit && detect_safetensors_privq_fact_a(opt_.privq_ckpt)) {
                opt_.privq_factorization_a = true;
            }
        }
        if (!opt_.privq_fact_a_explicit && model_cfg_has_fact_a_cli(privq_.get())) {
            opt_.privq_factorization_a = true;
        }
    }
    if (opt_.search_rung >= 2 && !opt_.bnet_ckpt.empty()) {
        bnet_ = std::make_unique<BNetV72Params>();
        bnet_->allocate_and_init(bcfg_, opt_.seed + 3ULL);
        if (opt_.bnet_ckpt != "__synthetic__") {
            bnet_->load_safetensors(opt_.bnet_ckpt);
        }
    }
    const bool need_fast_model =
        opt_.search_rung >= 4 || (opt_.search_bayes_reweight && !opt_.fast_ckpt.empty());
    if (need_fast_model) {
        if (alias_fast_to_actor) {
            fast_ptr_ = &actor_;
        } else if (!opt_.fast_ckpt.empty()) {
            fast_ = std::make_unique<V72ModelParams>();
            fast_->allocate_and_init(fcfg_, opt_.seed + 4ULL, false);
            if (opt_.fast_ckpt != "__synthetic__") {
                fast_->load_safetensors(opt_.fast_ckpt, false);
            }
            fast_ptr_ = fast_.get();
        }
    }
    if (!opt_.override_log_path.empty()) {
        override_log_.open(opt_.override_log_path, std::ios::out | std::ios::app);
        if (!override_log_.is_open()) {
            throw std::runtime_error(
                "mjai-serve-v72: failed to open --override-log " + opt_.override_log_path
            );
        }
    }

    use_r0_fast_ = (opt_.search_rung <= 0) && opt_.override_log_path.empty();
    if (use_r0_fast_) {
        r0_.init(acfg_, tables_, opt_.rules);
    } else {
        const int init_max_worlds = std::max(
            {1,
             opt_.search_bayes_reweight ? (2 * opt_.search_worlds) : opt_.search_worlds,
             opt_.screen_worlds}
        );
        ponder_.init(
            acfg_,
            qcfg_,
            bcfg_,
            fcfg_,
            tables_,
            init_max_worlds,
            std::max({1, opt_.rollout_lanes, 2 * opt_.confirm_worlds})
        );
    }
    session_ = h3_mjai_session_new_v71(opt_.assets_dir.c_str());
    if (session_ == nullptr) {
        throw std::runtime_error(h3_bc_last_error());
    }
}

MjaiV72Server::~MjaiV72Server() {
    if (use_r0_fast_) {
        r0_.free_all();
    } else {
        ponder_.shutdown();
    }
    if (session_ != nullptr) {
        h3_mjai_session_free(session_);
        session_ = nullptr;
    }
}

#endif  // HYDRA3_HAS_BC_RUST

}  // namespace hydra3::v72::mjai_v72_detail
