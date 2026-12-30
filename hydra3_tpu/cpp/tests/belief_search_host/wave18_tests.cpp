#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool test_wave18_open_yaku_constructive_tenpai_and_red5_b1(const std::string& tables_dir) {
    BeliefSearchPool sp(tables_dir, 64, 4);

    const Tables& tb = sp.tables();

    const RuleConfig& rules = sp.rules();
    std::vector<State> arch_states(7);
    constexpr int K_arch = 64;
    int total_checked = 0;
    int con_red5_hits = 0;
    int con_5m_hands = 0;
    int raw_red5_hits = 0;
    int parity_worlds_checked = 0;
    int non_riichi_cmask_hits = 0;
    if (!verify_wave18_open_yaku_archetypes(
            tables_dir,
            sp,
            tb,
            rules,
            arch_states,
            total_checked,
            con_red5_hits,
            con_5m_hands,
            raw_red5_hits
        )) {
        return false;
    }
    if (!verify_wave18_wave21a_wave22b_regressions(tb, rules)) {
        return false;
    }
    if (!verify_wave18_wave24_speed_kernels(
            sp,
            tb,
            rules,
            arch_states,
            parity_worlds_checked,
            non_riichi_cmask_hits
        )) {
        return false;
    }

    std::printf(
        "[TEST 28] Wave-18 10-template open/Dama constructive tenpai (%d/%d conserved+tenpai+"
        "non-furiten+legal-yaku across 7 archetypes), Red-5 wb1_o[rf] (con=%d/%d raw=%d/200), "
        "constructive_tenpai=false 0-byte legacy parity, Wave-22B km==3 Sanshoku-Chi/Pon "
        "+ cap64 + pow_b1/verify_yaku guards, and Wave-24 sinkhorn early-exit + hoisted b1/b2 "
        "+ constructed_mask 0-byte parity (%d/%d worlds, cmask_hits=%d) OK\n",
        total_checked,
        7 * K_arch,
        con_red5_hits,
        con_5m_hands,
        raw_red5_hits,
        parity_worlds_checked,
        parity_worlds_checked,
        non_riichi_cmask_hits
    );
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
