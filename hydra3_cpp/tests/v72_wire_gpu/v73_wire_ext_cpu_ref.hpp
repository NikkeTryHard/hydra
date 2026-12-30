#pragma once

#include <cstdint>
#include <vector>

#include "wire_gpu_test_support.hpp"

struct V73CpuRefs {
    std::vector<std::vector<mahcu::u16>> tok72;
    std::vector<std::vector<mahcu::u16>> ext;
    std::vector<std::vector<mahcu::u16>> cf;
    std::vector<std::vector<float>> ropp;
    std::vector<std::vector<float>> rtile;
    std::vector<std::vector<mahcu::u32>> ev96;
    std::vector<int> ev_len;
    std::vector<mahcu::i8> desc_dense;
    std::vector<mahcu::i8> desc_compact;
    std::vector<std::uint32_t> offsets;
    std::vector<std::uint8_t> lc;
};

std::vector<mahcu::State> build_v73_fixture_states(const mahcu::TableSet& ts);
V73CpuRefs build_v73_cpu_refs(const mahcu::TableSet& ts, const std::vector<mahcu::State>& h_states);

void verify_v73_dense_packet(
    const mahcu::TableSet& ts,
    const std::vector<mahcu::State>& h_states,
    const V73CpuRefs& refs
);
void verify_v73_public_state(
    const mahcu::Tables& dev_tables,
    const std::vector<mahcu::State>& h_states,
    const V73CpuRefs& refs
);
void verify_v73_s3_equivariance(
    const mahcu::TableSet& ts,
    const std::vector<mahcu::State>& h_states
);
