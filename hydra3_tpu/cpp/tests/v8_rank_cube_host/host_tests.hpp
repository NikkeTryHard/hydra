#pragma once

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "v8_rank_cube_batch.hpp"

namespace hydra3_tpu_tests::v8_rank_cube_host {
using namespace hydra3::tpu::v8;

struct BatchData {
    std::vector<double> p, phi;
    std::vector<std::uint8_t> valid, rare;
    int G = 0, K = 0, D = 0;
};

struct RunOut {
    std::vector<std::int32_t> idx, rank;
    std::vector<double> w, err;
};

void req(bool ok, const char* msg);
double u01(std::uint64_t& st) noexcept;
void invoke(
    const BatchData& b,
    int kt,
    int flg,
    std::uint64_t s,
    int t,
    RunOut& o,
    double tol = 1e-12
);
RunOut run_b(const BatchData& b, int kt, int flg, std::uint64_t s, int t, double tol = 1e-12);
BatchData make_batch(int G, int K, int D, std::uint64_t seed);
double test_moments(const BatchData& b, int kt);
double test_unbiasedness();
void test_det_and_lean169(const BatchData& b, int kt);
void test_edges();
std::pair<double, double> test_audit_regressions();
std::uint16_t f32_to_bf16_u16(float x) noexcept;
double bf16_val_f64(std::uint16_t bits) noexcept;
void set_tok_root(
    std::vector<std::uint16_t>& tok_h,
    int g,
    const float scores[4],
    const bool opp_dealer[3],
    float round_prog,
    int honba,
    int kyotaku
);
void set_phys_opp(
    std::vector<std::uint32_t>& phys,
    int g,
    int w,
    int o,
    int K_prop,
    std::uint64_t ron_mask,
    std::uint32_t bp_div10
);
double ref_soft_utility(const double s[4], double rp, const double pay[4]) noexcept;
double ref_settlement_ctrl_entry(
    const std::uint32_t* pw,
    const std::uint16_t* tok_g,
    std::int32_t face,
    const double pay[4]
) noexcept;
std::pair<double, double> ref_ess_slot_hid(const std::int32_t* idx, const double* w, int k_len);
double test_stage0_settlement_and_moments();
void test_stage2_recompression();
}  // namespace hydra3_tpu_tests::v8_rank_cube_host
