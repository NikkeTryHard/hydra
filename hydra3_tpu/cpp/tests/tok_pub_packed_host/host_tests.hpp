#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "mahcu/tables_io.hpp"
#include "mahcu_tpu_wire_packed.hpp"

namespace hydra3_tpu_tests::tok_pub_packed_host {
using namespace hydra3::tpu_host;

struct ParityOpts {
    bool public_view = false;
    bool check_v8_ext = false;
    bool check_v73_shared = false;
    bool check_s3_green = false;
    const char* tag = "parity";
};

struct ParityStats {
    int max_dama_slots = 0;
    int dama_active_states = 0;
    u64 last_best_disc_mask = 0ULL;
};

void req(bool cond, const char* msg);
std::string resolve_tables_dir(int argc, char** argv);
void set_hand_37(State& st, int seat, const std::vector<int>& tiles) noexcept;
void verify_parity(
    const Tables& tables,
    const State& st,
    const RuleConfig& rules,
    const V72EncodeMeta& meta,
    const ParityOpts& opts,
    ParityStats& stats
);
void test_1_memset_zero();
void test_2_exhaustive_domains();
void test_3_extreme_corner_states(const Tables& tables);
int pick_diverse_action(const State& st, u64 best_disc_mask, WallRng& rng) noexcept;
void test_4_simulated_10k_states(const Tables& tables);
}  // namespace hydra3_tpu_tests::tok_pub_packed_host
