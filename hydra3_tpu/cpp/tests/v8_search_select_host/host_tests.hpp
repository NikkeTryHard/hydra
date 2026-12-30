#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include "v8_search_select_batch.hpp"

namespace hydra3_tpu_tests::v8_search_select_host {
using namespace hydra3::tpu::v8;

struct FinalOutBuf {
    std::vector<std::int32_t> pos;
    std::vector<double> ess, jensen, se, kl, leak;
    std::vector<std::uint8_t> blk, flip;

    explicit FinalOutBuf(int G)
        : pos(static_cast<std::size_t>(G), -9),
          ess(static_cast<std::size_t>(G), -1.0),
          jensen(static_cast<std::size_t>(G), -1.0),
          se(static_cast<std::size_t>(G), -1.0),
          kl(static_cast<std::size_t>(G), -1.0),
          leak(static_cast<std::size_t>(G), -1.0),
          blk(static_cast<std::size_t>(G), 9U),
          flip(static_cast<std::size_t>(G), 9U) {}

    SearchFinalSelectOut view() noexcept {
        return {
            pos.data(),
            ess.data(),
            jensen.data(),
            se.data(),
            kl.data(),
            leak.data(),
            blk.data(),
            flip.data()
        };
    }

    bool operator==(const FinalOutBuf& o) const noexcept {
        return pos == o.pos && ess == o.ess && jensen == o.jensen && se == o.se && kl == o.kl &&
            leak == o.leak && blk == o.blk && flip == o.flip;
    }
};

void req(bool ok, const char* msg);
double u01_test(std::uint64_t& st) noexcept;
void test_halving_survivors();
void test_final_actions_all_regimes();
void bench_and_mt_determinism();
}  // namespace hydra3_tpu_tests::v8_search_select_host
