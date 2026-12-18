#pragma once

#include "mahcu/agari_order_certified.hpp"

namespace hydra3::v72 {

using mahcu::agari_ceil100;
using mahcu::agari_cert_rules_from_rule_config;
using mahcu::agari_certify_win;
using mahcu::agari_compute_rank;
using mahcu::agari_dora_next_face;
using mahcu::agari_game_ends;
using mahcu::agari_pack_init_wind;
using mahcu::agari_reachable_ura_mask;
using mahcu::AgariCert;
using mahcu::AgariCertInput;
using mahcu::AgariCertRuleParams;

inline mahcu::RuleConfig& active_agari_rule_config_tls_slot() noexcept {
    static thread_local mahcu::RuleConfig tls_rc = mahcu::RuleConfig::tenhou_houou();
    return tls_rc;
}

inline const mahcu::RuleConfig& get_active_agari_rule_config_tls() noexcept {
    return active_agari_rule_config_tls_slot();
}

inline void set_active_agari_rule_config_tls(const mahcu::RuleConfig& rc) noexcept {
    active_agari_rule_config_tls_slot() = rc;
}

struct ScopedActiveAgariRuleConfig {
    mahcu::RuleConfig prev{};

    explicit ScopedActiveAgariRuleConfig(const mahcu::RuleConfig& rc) noexcept
        : prev(get_active_agari_rule_config_tls()) {
        set_active_agari_rule_config_tls(rc);
    }

    ~ScopedActiveAgariRuleConfig() noexcept {
        set_active_agari_rule_config_tls(prev);
    }

    ScopedActiveAgariRuleConfig(const ScopedActiveAgariRuleConfig&) = delete;
    ScopedActiveAgariRuleConfig& operator=(const ScopedActiveAgariRuleConfig&) = delete;
    ScopedActiveAgariRuleConfig(ScopedActiveAgariRuleConfig&&) = delete;
    ScopedActiveAgariRuleConfig& operator=(ScopedActiveAgariRuleConfig&&) = delete;
};

}  // namespace hydra3::v72
