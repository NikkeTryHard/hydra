#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "v8_root_gate_batch.hpp"

namespace hydra3_tpu_tests::v8_root_gate_host {
using namespace hydra3::tpu::v8;
using namespace hydra3::tpu::v8::root_gate_detail;

struct OutputStore {
    int B = 0;
    int m = 4;
    std::vector<std::int32_t> chosen;
    std::vector<std::int32_t> hard_slots;
    std::vector<std::int32_t> cands;
    std::vector<std::int32_t> cand_cnt;
    std::vector<double> log_pis;
    std::vector<std::uint8_t> genbutsu_hard;
    std::vector<float> cand_tile_mask;
    std::vector<std::int32_t> sl_faces;
    std::vector<std::uint8_t> sl_has_non_discard;
    std::vector<std::uint8_t> is_s4w_hard;
    std::vector<std::int32_t> hero_seats;

    void init(int b_sz, int shortlist_m) {
        B = b_sz;
        m = shortlist_m;
        const auto bu = static_cast<std::size_t>(std::max(1, b_sz));
        const auto mu = static_cast<std::size_t>(shortlist_m);
        chosen.assign(bu, -1);
        hard_slots.assign(bu, -1);
        cands.assign(bu * mu, -9);
        cand_cnt.assign(bu, -1);
        log_pis.assign(bu * mu, -999.0);
        genbutsu_hard.assign(bu * 3U * 34U, 0xAAU);
        cand_tile_mask.assign(bu * 34U, -1.0F);
        sl_faces.assign(bu * mu, -9);
        sl_has_non_discard.assign(bu, 0xAAU);
        is_s4w_hard.assign(bu, 0xAAU);
        hero_seats.assign(bu, -9);
    }

    RootGateOutputs view() noexcept {
        RootGateOutputs o{};
        o.chosen = chosen.data();
        o.hard_slots = hard_slots.data();
        o.cands = cands.data();
        o.cand_cnt = cand_cnt.data();
        o.log_pis = log_pis.data();
        o.genbutsu_hard = genbutsu_hard.data();
        o.cand_tile_mask = cand_tile_mask.data();
        o.sl_faces = sl_faces.data();
        o.sl_has_non_discard = sl_has_non_discard.data();
        o.is_s4w_hard = is_s4w_hard.data();
        o.hero_seats = hero_seats.data();
        return o;
    }
};

std::uint16_t f32_to_bf16(float v) noexcept;
void set_tok(std::vector<std::uint16_t>& tok, int b, int row, int col, float val) noexcept;
void set_desc(
    std::vector<std::int8_t>& desc,
    int b,
    int slot,
    int kind,
    int face,
    int red = 0,
    int from_draw = 0
) noexcept;
bool near(double a, double b, double eps = 1.0e-6) noexcept;
bool test_1_negative_guards();
bool test_2_agari_and_twin_and_red5();
bool test_3_threat_gate_zero_risk_stratify_and_inject();
bool test_4_determinism_1t_vs_4t();
bool test_5_extra_edge_cases();
bool test_6_nonfinite_logits_guard();

template <typename Ex, typename Fn>
bool expect_throws(Fn&& fn, const char* label) {
    try {
        fn();
    } catch (const Ex&) {
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s threw wrong exception: %s\n", label, e.what());
        return false;
    }
    std::fprintf(stderr, "FAIL: %s did not throw\n", label);
    return false;
}
}  // namespace hydra3_tpu_tests::v8_root_gate_host
