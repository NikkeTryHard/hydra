#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/seed.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire.hpp"

namespace {

int g_failures = 0;

void check_cond(bool cond, const char* label) {
    if (!cond) {
        std::printf("FAIL: %s\n", label);
        ++g_failures;
    }
}

void ck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

// Deterministic GPU test policy: pick the first (or hash-selected) legal action
// from each active lane's compacted int8 descriptors, and write a sentinel -77
// into terminated lanes, to prove that kCohort ignores them completely.
__global__ void pick_legal_from_archive_kernel(
    const mahcu::CompactArchiveViews arch,
    int games,
    std::uint32_t turn_salt,
    mahcu::i32* __restrict__ out_actions
) {
    const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= games) {
        return;
    }
    const std::int32_t dec = arch.turn_dec_map[g];
    if (dec < 0) {
        out_actions[g] = -77;  // sentinel illegal action that a terminated lane must ignore
        return;
    }
    const std::uint32_t off = arch.offsets[dec];
    const std::uint32_t lc = arch.legal_count[dec];
    const std::uint32_t pick =
        (lc > 0U) ? ((static_cast<std::uint32_t>(g) * 131U + turn_salt) % lc) : 0U;
    out_actions[g] = static_cast<mahcu::i32>(arch.desc_i8[(off + pick) * 16U]);
}

struct DevArchive {
    mahcu::CompactArchiveViews v{};

    DevArchive(int games, std::uint32_t cap_dec, std::uint32_t cap_act) {
        v.cap_dec = cap_dec;
        v.cap_act = cap_act;
        ck(cudaMalloc(&v.tokens, static_cast<std::size_t>(cap_dec) * mahcu::kTokenFloats * 2U),
           "malloc tokens");
        ck(cudaMalloc(&v.desc_i8, static_cast<std::size_t>(cap_act) * 16U), "malloc desc_i8");
        ck(cudaMalloc(&v.offsets, static_cast<std::size_t>(cap_dec) * sizeof(std::uint32_t)),
           "malloc offsets");
        ck(cudaMalloc(&v.legal_count, static_cast<std::size_t>(cap_dec)), "malloc legal_count");
        ck(cudaMalloc(&v.slot, static_cast<std::size_t>(cap_dec) * sizeof(std::uint16_t)),
           "malloc slot");
        ck(cudaMalloc(&v.seat, static_cast<std::size_t>(cap_dec)), "malloc seat");
        ck(cudaMalloc(&v.round_id, static_cast<std::size_t>(cap_dec)), "malloc round_id");
        ck(cudaMalloc(&v.step_flags, static_cast<std::size_t>(cap_dec)), "malloc step_flags");
        ck(cudaMalloc(&v.max_readout, static_cast<std::size_t>(cap_dec)), "malloc max_readout");
        ck(cudaMalloc(&v.turn_dec_map, static_cast<std::size_t>(games) * sizeof(std::int32_t)),
           "malloc turn_dec_map");
        ck(cudaMalloc(&v.d_dec_cursor, sizeof(std::uint32_t)), "malloc d_dec_cursor");
        ck(cudaMalloc(&v.d_act_cursor, sizeof(std::uint32_t)), "malloc d_act_cursor");
        ck(cudaMalloc(&v.d_turn_active, sizeof(std::uint32_t)), "malloc d_turn_active");
        zero_cursors(nullptr);
    }

    ~DevArchive() {
        cudaFree(v.tokens);
        cudaFree(v.desc_i8);
        cudaFree(v.offsets);
        cudaFree(v.legal_count);
        cudaFree(v.slot);
        cudaFree(v.seat);
        cudaFree(v.round_id);
        cudaFree(v.step_flags);
        cudaFree(v.max_readout);
        cudaFree(v.turn_dec_map);
        cudaFree(v.d_dec_cursor);
        cudaFree(v.d_act_cursor);
        cudaFree(v.d_turn_active);
    }

    void zero_cursors(cudaStream_t s) {
        ck(cudaMemsetAsync(v.d_dec_cursor, 0, sizeof(std::uint32_t), s), "zero dec_cursor");
        ck(cudaMemsetAsync(v.d_act_cursor, 0, sizeof(std::uint32_t), s), "zero act_cursor");
        ck(cudaMemsetAsync(v.d_turn_active, 0, sizeof(std::uint32_t), s), "zero turn_active");
    }
};

void test_compact_packet_parity(const mahcu::Tables& tables) {
    constexpr int kGames = 64;
    mahcu::EngineConfig cfg{};
    mahcu::CudaBatch batch(tables, cfg, kGames, 0x12345678ULL);
    batch.reset();
    batch.self_play(24);  // Advance into mid-round with rivers, melds, claims, riichi.

    // Reference full packet (bf16 tokens + [87,16] int32 descriptors)
    batch.encode_packet();
    std::vector<std::uint16_t> ref_tok(static_cast<std::size_t>(kGames) * mahcu::kTokenFloats);
    std::vector<std::int32_t> ref_desc(
        static_cast<std::size_t>(kGames) * mahcu::kActionDescriptorInts
    );
    batch.download_packet(ref_tok.data(), ref_desc.data());

    std::vector<mahcu::u8> ref_term(static_cast<std::size_t>(kGames));
    std::vector<mahcu::i8> ref_cur(static_cast<std::size_t>(kGames));
    batch.download_terminated(ref_term.data());
    batch.download_current_players(ref_cur.data());

    // Compacted archive packet
    DevArchive arch(
        kGames,
        static_cast<std::uint32_t>(kGames * 4),
        static_cast<std::uint32_t>(kGames * 128)
    );
    batch.encode_packet_compact_async(arch.v);
    batch.synchronize();

    std::uint32_t h_dec = 0, h_act = 0, h_active = 0;
    ck(cudaMemcpy(&h_dec, arch.v.d_dec_cursor, sizeof(h_dec), cudaMemcpyDeviceToHost), "copy dec");
    ck(cudaMemcpy(&h_act, arch.v.d_act_cursor, sizeof(h_act), cudaMemcpyDeviceToHost), "copy act");
    ck(cudaMemcpy(&h_active, arch.v.d_turn_active, sizeof(h_active), cudaMemcpyDeviceToHost),
       "copy active");

    std::vector<std::uint16_t> got_tok(static_cast<std::size_t>(h_dec) * mahcu::kTokenFloats);
    std::vector<std::int8_t> got_desc(static_cast<std::size_t>(h_act) * 16U);
    std::vector<std::uint32_t> got_off(h_dec);
    std::vector<std::uint8_t> got_lc(h_dec);
    std::vector<std::uint16_t> got_slot(h_dec);
    std::vector<std::uint8_t> got_seat(h_dec);
    std::vector<std::uint8_t> got_readout(h_dec);
    std::vector<std::int32_t> got_map(static_cast<std::size_t>(kGames));

    ck(cudaMemcpy(got_tok.data(), arch.v.tokens, got_tok.size() * 2U, cudaMemcpyDeviceToHost),
       "dl tok");
    ck(cudaMemcpy(got_desc.data(), arch.v.desc_i8, got_desc.size(), cudaMemcpyDeviceToHost),
       "dl desc");
    ck(cudaMemcpy(got_off.data(), arch.v.offsets, h_dec * 4U, cudaMemcpyDeviceToHost), "dl off");
    ck(cudaMemcpy(got_lc.data(), arch.v.legal_count, h_dec, cudaMemcpyDeviceToHost), "dl lc");
    ck(cudaMemcpy(got_slot.data(), arch.v.slot, h_dec * 2U, cudaMemcpyDeviceToHost), "dl slot");
    ck(cudaMemcpy(got_seat.data(), arch.v.seat, h_dec, cudaMemcpyDeviceToHost), "dl seat");
    ck(cudaMemcpy(got_readout.data(), arch.v.max_readout, h_dec, cudaMemcpyDeviceToHost), "dl ro");
    ck(cudaMemcpy(
           got_map.data(),
           arch.v.turn_dec_map,
           static_cast<std::size_t>(kGames) * 4U,
           cudaMemcpyDeviceToHost
       ),
       "dl map");

    std::uint32_t expected_active = 0;
    bool all_exact = true;
    for (int g = 0; g < kGames; ++g) {
        if (ref_term[static_cast<std::size_t>(g)] != 0U) {
            if (got_map[static_cast<std::size_t>(g)] != -1) {
                all_exact = false;
            }
            continue;
        }
        ++expected_active;
        const std::int32_t d = got_map[static_cast<std::size_t>(g)];
        if (d < 0 || static_cast<std::uint32_t>(d) >= h_dec) {
            all_exact = false;
            continue;
        }
        const auto du = static_cast<std::size_t>(d);
        if (got_slot[du] != static_cast<std::uint16_t>(g) ||
            got_seat[du] != static_cast<std::uint8_t>(ref_cur[static_cast<std::size_t>(g)])) {
            all_exact = false;
        }
        if (std::memcmp(
                got_tok.data() + du * mahcu::kTokenFloats,
                ref_tok.data() + static_cast<std::size_t>(g) * mahcu::kTokenFloats,
                mahcu::kTokenFloats * sizeof(std::uint16_t)
            ) != 0) {
            all_exact = false;
        }
        // Build expected compacted descriptors & touched readout count on host
        std::vector<std::int8_t> exp_rows;
        std::uint64_t exp_touched = (1ULL << 34U) | (1ULL << 38U);
        const std::int32_t* rbase =
            ref_desc.data() + static_cast<std::size_t>(g) * mahcu::kActionDescriptorInts;
        for (int a = 0; a < mahcu::kMaxActions; ++a) {
            const std::int32_t* row = rbase + a * 16;
            if (row[0] < 0) {
                continue;
            }
            for (int c = 0; c < 16; ++c) {
                exp_rows.push_back(static_cast<std::int8_t>(row[c]));
            }
            if (row[2] >= 0 && row[2] < 4) {
                exp_touched |= (1ULL << static_cast<unsigned>(34 + row[2]));
            }
            if (row[3] >= 0 && row[3] < 34) {
                exp_touched |= (1ULL << static_cast<unsigned>(row[3]));
            }
            for (int j = 7; j <= 10; ++j) {
                if (row[j] >= 0 && row[j] < 34) {
                    exp_touched |= (1ULL << static_cast<unsigned>(row[j]));
                }
            }
        }
        const auto exp_lc = static_cast<std::uint8_t>(exp_rows.size() / 16U);
        if (got_lc[du] != exp_lc) {
            all_exact = false;
        } else if (
            std::memcmp(
                got_desc.data() + static_cast<std::size_t>(got_off[du]) * 16U,
                exp_rows.data(),
                exp_rows.size()
            ) != 0
        ) {
            all_exact = false;
        }
        const auto exp_ro = static_cast<std::uint8_t>(__builtin_popcountll(exp_touched));
        if (got_readout[du] != exp_ro) {
            all_exact = false;
        }
    }
    check_cond(
        h_dec == expected_active && h_active == expected_active,
        "compact packet active count matches non-terminated lanes"
    );
    check_cond(all_exact, "compact packet tokens + int8 descriptors + max_readout bit-exact");
}

void test_cohort_completion_graph_and_outcomes(const mahcu::Tables& tables) {
    constexpr int kGames = 64;
    mahcu::EngineConfig cfg{};
    mahcu::CudaBatch batch(tables, cfg, kGames, 0xCAFEBABEULL);
    batch.reset();

    DevArchive arch(
        kGames,
        static_cast<std::uint32_t>(kGames * 2048),
        static_cast<std::uint32_t>(kGames * 24576)
    );
    mahcu::DeviceViews views = batch.device_views();
    auto stream = static_cast<cudaStream_t>(views.stream);

    // Capture a full rollout turn into a CUDA Graph: compact packet, policy pick,
    // then cohort step.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    batch.encode_packet_compact_async(arch.v, stream);
    pick_legal_from_archive_kernel<<<(kGames + 63) / 64, 64, 0, stream>>>(
        arch.v,
        kGames,
        17U,
        views.ext_actions
    );
    batch.step_cohort_async(views.ext_actions, stream);
    ck(cudaStreamEndCapture(stream, &graph), "end capture");
    ck(cudaGraphInstantiate(&exec, graph, 0), "instantiate graph");
    ck(cudaGraphDestroy(graph), "destroy graph");

    // Replay in 32-turn chunks until all 64 hanchan games finish.
    std::uint32_t h_active = kGames;
    int turns = 0;
    while (h_active > 0U && turns < 4096) {
        for (int r = 0; r < 32; ++r) {
            ck(cudaGraphLaunch(exec, stream), "graph launch");
        }
        turns += 32;
        ck(cudaMemcpyAsync(
               &h_active,
               arch.v.d_turn_active,
               sizeof(h_active),
               cudaMemcpyDeviceToHost,
               stream
           ),
           "poll turn_active");
        ck(cudaStreamSynchronize(stream), "sync poll");
    }
    ck(cudaGraphExecDestroy(exec), "destroy graph exec");

    check_cond(h_active == 0U, "all 64 hanchan games reached completion via CUDA Graph");

    // Verify step_cohort_async ignores terminated lanes (run 4 more steps with -77 sentinel!)
    std::uint32_t dec_before = 0;
    ck(cudaMemcpy(&dec_before, arch.v.d_dec_cursor, sizeof(dec_before), cudaMemcpyDeviceToHost),
       "dec_before");
    for (int i = 0; i < 4; ++i) {
        batch.encode_packet_compact_async(arch.v, stream);
        batch.step_cohort_async(views.ext_actions, stream);
    }
    batch.synchronize();
    std::uint32_t dec_after = 0;
    ck(cudaMemcpy(&dec_after, arch.v.d_dec_cursor, sizeof(dec_after), cudaMemcpyDeviceToHost),
       "dec_after");
    check_cond(
        dec_before == dec_after && dec_before > 10000U,
        "kCohort emits 0 decisions and never restarts after completion"
    );

    // Compare GPU ColdMeta outcomes vs unpacked CPU State rank_order + final_score
    std::vector<mahcu::i32> gpu_scores(static_cast<std::size_t>(kGames) * 4U);
    std::vector<mahcu::u8> gpu_ranks(static_cast<std::size_t>(kGames) * 4U);
    batch.download_outcomes(gpu_scores.data(), gpu_ranks.data());

    std::vector<mahcu::State> states(static_cast<std::size_t>(kGames));
    batch.download_states(states.data());
    bool outcomes_match = true;
    for (int g = 0; g < kGames; ++g) {
        const mahcu::State& st = states[static_cast<std::size_t>(g)];
        if (st.terminated == 0U || st.truncated != 0U) {
            outcomes_match = false;
            continue;
        }
        int order[4];
        mahcu::rank_order(st.round, order);
        mahcu::u8 exp_ranks[4]{};
        for (int r = 0; r < 4; ++r) {
            exp_ranks[order[r]] = static_cast<mahcu::u8>(r + 1);
        }
        for (int p = 0; p < 4; ++p) {
            const std::size_t idx = static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(p);
            if (gpu_scores[idx] != st.round.score[p] * 100 || gpu_ranks[idx] != exp_ranks[p]) {
                outcomes_match = false;
            }
        }
    }
    check_cond(outcomes_match, "GPU ColdMeta outcomes match CPU rank_order and settled scores");
}

void test_duplicate_deal_per_lane_seeding(const mahcu::Tables& tables) {
    constexpr int kBlocks = 8;
    constexpr int kGames = kBlocks * 4;
    std::vector<mahcu::u64> h_seeds(static_cast<std::size_t>(kGames));
    for (int g = 0; g < kGames; ++g) {
        h_seeds[static_cast<std::size_t>(g)] =
            hydra3::derive_seed(999ULL, "eval/wall", static_cast<std::uint64_t>(g >> 2));
    }

    mahcu::EngineConfig cfg{};
    mahcu::CudaBatch batch(tables, cfg, kGames, 0ULL);
    batch.reset_with_host_seeds(h_seeds.data());

    // Check initial deal bit-equality across all 4 rotations of each wall block
    mahcu::DeviceViews views = batch.device_views();
    auto stream = static_cast<cudaStream_t>(views.stream);
    batch.synchronize();
    std::vector<mahcu::State> states0(static_cast<std::size_t>(kGames));
    batch.download_states(states0.data());
    bool init_identical = true;
    for (int blk = 0; blk < kBlocks; ++blk) {
        const mahcu::State& ref = states0[static_cast<std::size_t>(blk * 4)];
        for (int rot = 1; rot < 4; ++rot) {
            const mahcu::State& cur = states0[static_cast<std::size_t>(blk * 4 + rot)];
            if (cur.round.dealer != ref.round.dealer ||
                std::memcmp(cur.round.deck, ref.round.deck, sizeof(ref.round.deck)) != 0) {
                init_identical = false;
            }
        }
    }
    check_cond(init_identical, "duplicate-deal lane_seeds yield identical walls and dealers");

    // Advance 300 decisions with the same action 0 (the lowest legal action) in all
    // four lanes of every block. This crosses several round resets and checks that
    // fast_round_reset_kernel also honours lane_seeds.
    batch.reset_with_host_seeds(h_seeds.data());
    std::vector<mahcu::i32> h_acts(static_cast<std::size_t>(kGames), 0);
    std::vector<mahcu::u8> h_masks(static_cast<std::size_t>(kGames) * mahcu::kMaxActions);
    std::vector<mahcu::u8> h_term(static_cast<std::size_t>(kGames));
    for (int t = 0; t < 300; ++t) {
        batch.download_legal_masks(h_masks.data());
        batch.download_terminated(h_term.data());
        bool any = false;
        for (int g = 0; g < kGames; ++g) {
            if (h_term[static_cast<std::size_t>(g)] != 0U) {
                h_acts[static_cast<std::size_t>(g)] = -77;
                continue;
            }
            any = true;
            const mahcu::u8* m = h_masks.data() + static_cast<std::size_t>(g) * mahcu::kMaxActions;
            mahcu::i32 chosen = 0;
            for (int a = 0; a < mahcu::kMaxActions; ++a) {
                if (m[a] != 0U) {
                    chosen = a;
                    break;
                }
            }
            h_acts[static_cast<std::size_t>(g)] = chosen;
        }
        if (!any) {
            break;
        }
        ck(cudaMemcpyAsync(
               views.ext_actions,
               h_acts.data(),
               static_cast<std::size_t>(kGames) * sizeof(mahcu::i32),
               cudaMemcpyHostToDevice,
               stream
           ),
           "copy dup acts");
        batch.step_cohort_async(views.ext_actions, stream);
    }
    batch.synchronize();
    std::vector<mahcu::State> states1(static_cast<std::size_t>(kGames));
    batch.download_states(states1.data());
    bool multi_round_identical = true;
    int max_round_seen = 0;
    for (int blk = 0; blk < kBlocks; ++blk) {
        const mahcu::State& ref = states1[static_cast<std::size_t>(blk * 4)];
        if (ref.round.round > max_round_seen) {
            max_round_seen = ref.round.round;
        }
        for (int rot = 1; rot < 4; ++rot) {
            const mahcu::State& cur = states1[static_cast<std::size_t>(blk * 4 + rot)];
            if (cur.round.round != ref.round.round || cur.round.dealer != ref.round.dealer ||
                std::memcmp(cur.round.deck, ref.round.deck, sizeof(ref.round.deck)) != 0 ||
                std::memcmp(cur.round.score, ref.round.score, sizeof(ref.round.score)) != 0) {
                multi_round_identical = false;
            }
        }
    }
    check_cond(
        max_round_seen >= 1 && multi_round_identical,
        "duplicate-deal lane_seeds stay bit-identical across multi-round resets"
    );
}

}  // namespace

int main(int argc, char** argv) {
    const std::string tables_dir = (argc > 1) ? argv[1] : "mahcu/assets";
    mahcu::TableSet tables{};
    std::string error;
    if (!mahcu::load_tables(tables_dir, tables, error)) {
        std::printf("FAIL: load_tables(%s): %s\n", tables_dir.c_str(), error.c_str());
        return 1;
    }
    test_compact_packet_parity(tables.view);
    test_cohort_completion_graph_and_outcomes(tables.view);
    test_duplicate_deal_per_lane_seeding(tables.view);
    if (g_failures == 0) {
        std::printf("OK: hydra3_test_phase1 passed\n");
        return 0;
    }
    std::printf("FAIL: hydra3_test_phase1 had %d failures\n", g_failures);
    return 1;
}
