// Bit-exact parity verification tool for native 100% GPU mahcu adapters:
//   - mortal-net: verify MortalV4GpuEngine::forward_net_async vs libriichi+PyTorch
//   - epsilon-net: verify EpsilonPrismGpuEngine::forward_tokenized_row_sync vs EpsilonJAX/Prism
//   - dump-mahcu-trace: run real mahcu games, emit exact MJAI JSONL + GPU Mortal/Epsilon decisions
//     for 1,000-state end-to-end verification against libriichi+PyTorch AND Epsilon-Prism v760 JAR!
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/ext/epsilon_prism_gpu.hpp"
#include "hydra3/ext/mortal_v4_gpu.hpp"
#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables_io.hpp"

namespace {

using namespace mahcu;
using hydra3::ext::EpsilonPrecision;
using hydra3::ext::EpsilonPrismConfig;
using hydra3::ext::EpsilonPrismGpuEngine;
using hydra3::ext::EpsilonTokenizedRowView;
using hydra3::ext::MortalPrecision;
using hydra3::ext::MortalV4Config;
using hydra3::ext::MortalV4GpuEngine;

void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
    }
}

template <typename T>
struct CudaDevBuf {
    T* ptr = nullptr;

    CudaDevBuf() = default;
    CudaDevBuf(const CudaDevBuf&) = delete;
    CudaDevBuf& operator=(const CudaDevBuf&) = delete;

    void alloc(std::size_t count, const char* msg) {
        reset();
        ck(cudaMalloc(&ptr, count * sizeof(T)), msg);
    }

    void reset() noexcept {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
        }
    }

    ~CudaDevBuf() {
        reset();
    }
};

void read_exact(std::ifstream& f, void* dst, std::size_t bytes, const char* what) {
    if (bytes == 0U) {
        return;
    }
    if (!f.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error(std::string("unexpected EOF reading ") + what);
    }
}

std::string tile37_mjai(int t) {
    static constexpr const char* kNames[37] = {"1m", "2m", "3m",  "4m",  "5m", "6m", "7m", "8m",
                                               "9m", "1p", "2p",  "3p",  "4p", "5p", "6p", "7p",
                                               "8p", "9p", "1s",  "2s",  "3s", "4s", "5s", "6s",
                                               "7s", "8s", "9s",  "E",   "S",  "W",  "N",  "P",
                                               "F",  "C",  "5mr", "5pr", "5sr"};
    if (t < 0 || t >= 37) {
        return "?";
    }
    return kNames[t];
}

int run_mortal_net(
    const std::string& weights,
    const std::string& in_path,
    const std::string& prec_s
) {
    std::ifstream f(in_path, std::ios::binary);
    if (!f) {
        std::cerr << "Failed to open " << in_path << "\n";
        return 1;
    }
    std::int32_t n = 0;
    if (!f.read(reinterpret_cast<char*>(&n), sizeof(n)) || n <= 0) {
        std::cerr << "Invalid N=" << n << "\n";
        return 1;
    }
    const std::size_t obs_stride = 1012U * 34U;
    std::vector<float> obs(static_cast<std::size_t>(n) * obs_stride);
    std::vector<std::uint8_t> mask(static_cast<std::size_t>(n) * 46U);
    std::vector<float> ref_q(static_cast<std::size_t>(n) * 46U);
    std::vector<std::int32_t> ref_act(static_cast<std::size_t>(n));
    read_exact(f, obs.data(), obs.size() * sizeof(float), "mortal obs");
    read_exact(f, mask.data(), mask.size(), "mortal mask");
    read_exact(f, ref_q.data(), ref_q.size() * sizeof(float), "mortal ref_q");
    read_exact(f, ref_act.data(), ref_act.size() * sizeof(std::int32_t), "mortal ref_act");

    MortalV4Config cfg{};
    cfg.weights_safetensors = weights;
    cfg.precision = (prec_s == "bf16")
        ? MortalPrecision::Bf16
        : ((prec_s == "tf32") ? MortalPrecision::Tf32 : MortalPrecision::Fp32);
    const int chunk = std::min(n, 128);
    MortalV4GpuEngine eng(cfg, chunk);

    CudaDevBuf<float> d_obs;
    CudaDevBuf<std::uint8_t> d_mask;
    CudaDevBuf<float> d_q;
    CudaDevBuf<std::int32_t> d_act;
    d_obs.alloc(static_cast<std::size_t>(chunk) * obs_stride, "m d_obs");
    d_mask.alloc(static_cast<std::size_t>(chunk) * 46U, "m d_mask");
    d_q.alloc(static_cast<std::size_t>(chunk) * 46U, "m d_q");
    d_act.alloc(static_cast<std::size_t>(chunk), "m d_act");

    std::vector<float> got_q(static_cast<std::size_t>(chunk) * 46U);
    std::vector<std::int32_t> got_act(static_cast<std::size_t>(chunk));

    double max_diff = 0.0;
    double mean_abs_diff = 0.0;
    std::size_t legal_entries = 0U;
    int agree = 0;
    int mismatches = 0;
    for (int off = 0; off < n; off += chunk) {
        const int b = std::min(chunk, n - off);
        ck(cudaMemcpy(
               d_obs.ptr,
               obs.data() + static_cast<std::size_t>(off) * obs_stride,
               static_cast<std::size_t>(b) * obs_stride * sizeof(float),
               cudaMemcpyHostToDevice
           ),
           "h2d obs");
        ck(cudaMemcpy(
               d_mask.ptr,
               mask.data() + static_cast<std::size_t>(off) * 46U,
               static_cast<std::size_t>(b) * 46U,
               cudaMemcpyHostToDevice
           ),
           "h2d mask");
        eng.forward_net_async(d_obs.ptr, d_mask.ptr, b, d_q.ptr, d_act.ptr, nullptr);
        ck(cudaDeviceSynchronize(), "sync");
        ck(cudaMemcpy(
               got_q.data(),
               d_q.ptr,
               static_cast<std::size_t>(b) * 46U * sizeof(float),
               cudaMemcpyDeviceToHost
           ),
           "d2h q");
        ck(cudaMemcpy(
               got_act.data(),
               d_act.ptr,
               static_cast<std::size_t>(b) * sizeof(std::int32_t),
               cudaMemcpyDeviceToHost
           ),
           "d2h act");
        for (int i = 0; i < b; ++i) {
            const int g = off + i;
            if (got_act[static_cast<std::size_t>(i)] == ref_act[static_cast<std::size_t>(g)]) {
                ++agree;
            } else {
                if (mismatches < 5) {
                    std::cout << "  mismatch[" << g
                              << "] got=" << got_act[static_cast<std::size_t>(i)]
                              << " ref=" << ref_act[static_cast<std::size_t>(g)] << "\n";
                }
                ++mismatches;
            }
            for (int a = 0; a < 46; ++a) {
                if (mask[static_cast<std::size_t>(g) * 46U + static_cast<std::size_t>(a)] == 0U) {
                    continue;
                }
                const double d = std::abs(
                    static_cast<double>(
                        got_q[static_cast<std::size_t>(i) * 46U + static_cast<std::size_t>(a)]
                    ) -
                    static_cast<double>(
                        ref_q[static_cast<std::size_t>(g) * 46U + static_cast<std::size_t>(a)]
                    )
                );
                if (d > max_diff)
                    max_diff = d;
                mean_abs_diff += d;
                ++legal_entries;
            }
        }
    }
    const double pct = 100.0 * static_cast<double>(agree) / static_cast<double>(n);
    std::cout << "MORTAL_NET_PARITY prec=" << prec_s << " n=" << n << " agree=" << agree << "/" << n
              << " (" << pct << "%) max_q_diff=" << max_diff << " mean_q_diff="
              << (legal_entries > 0 ? mean_abs_diff / static_cast<double>(legal_entries) : 0.0)
              << "\n";
    return 0;
}

int run_epsilon_net(
    const std::string& weights,
    const std::string& in_path,
    const std::string& prec_s
) {
    std::ifstream f(in_path, std::ios::binary);
    if (!f) {
        std::cerr << "Failed to open " << in_path << "\n";
        return 1;
    }
    std::int32_t n = 0;
    if (!f.read(reinterpret_cast<char*>(&n), sizeof(n)) || n <= 0) {
        std::cerr << "Invalid N=" << n << "\n";
        return 1;
    }
    EpsilonPrismConfig cfg{};
    cfg.weights_bin = weights;
    cfg.precision = (prec_s == "bf16") ? EpsilonPrecision::Bf16 : EpsilonPrecision::Fp32;
    EpsilonPrismGpuEngine eng(cfg, 4);

    double max_diff = 0.0;
    int agree = 0;
    int mismatches = 0;
    for (int i = 0; i < n; ++i) {
        std::int32_t hdr[4] = {};  // n_events, n_trans, n_actions, ref_chosen
        read_exact(f, hdr, sizeof(hdr), "epsilon row header");
        const int ne = hdr[0], nt = hdr[1], na = hdr[2], ref_ch = hdr[3];
        if (ne < 0 || ne > 112 || nt <= 0 || na <= 0) {
            throw std::runtime_error(
                "invalid epsilon row header at i=" + std::to_string(i) + " ne=" +
                std::to_string(ne) + " nt=" + std::to_string(nt) + " na=" + std::to_string(na)
            );
        }
        if (ref_ch < 0 || ref_ch >= na) {
            throw std::runtime_error(
                "epsilon ref_ch out of range at i=" + std::to_string(i) +
                " ref_ch=" + std::to_string(ref_ch) + " na=" + std::to_string(na)
            );
        }
        const int S = 39 + ne;
        std::vector<std::int32_t> rc(21), sc(4 * 21), tc(34 * 18),
            ec(static_cast<std::size_t>(ne) * 12U);
        std::vector<float> rs(1), ss(4 * 2), es(static_cast<std::size_t>(ne));
        std::vector<std::int16_t> rel(
            static_cast<std::size_t>(S) * static_cast<std::size_t>(S) * 2U
        );
        std::vector<std::int32_t> tcat(static_cast<std::size_t>(nt) * 18U);
        std::vector<float> tscl(static_cast<std::size_t>(nt) * 6U);
        std::vector<std::int32_t> tcode(static_cast<std::size_t>(nt) * 39U);
        std::vector<float> de(static_cast<std::size_t>(nt) * 8U);
        std::vector<std::int32_t> acol(static_cast<std::size_t>(na) * 6U);
        std::vector<float> aex(static_cast<std::size_t>(na) * 10U);
        std::vector<float> prior(static_cast<std::size_t>(na));
        std::vector<float> ref_sc(static_cast<std::size_t>(na));
        auto rd = [&](auto& v) {
            read_exact(f, v.data(), v.size() * sizeof(v[0]), "epsilon row payload");
        };
        rd(rc);
        rd(rs);
        rd(sc);
        rd(ss);
        rd(tc);
        rd(ec);
        rd(es);
        rd(rel);
        rd(tcat);
        rd(tscl);
        rd(tcode);
        rd(de);
        rd(acol);
        rd(aex);
        rd(prior);
        rd(ref_sc);

        EpsilonTokenizedRowView v{};
        v.round_cat = rc.data();
        v.round_scalar = rs.data();
        v.seat_cat = sc.data();
        v.seat_scalar = ss.data();
        v.tile_cat = tc.data();
        v.event_cat = ec.data();
        v.event_scalar = es.data();
        v.rel_codes = rel.data();
        v.trans_cat = tcat.data();
        v.trans_scalar = tscl.data();
        v.trans_code = tcode.data();
        v.discard_exact = de.data();
        v.action_col = acol.data();
        v.action_exact = aex.data();
        v.prior = prior.data();
        v.n_events = ne;
        v.n_trans = nt;
        v.n_actions = na;

        std::vector<float> got_sc(static_cast<std::size_t>(na));
        const int got_ch = eng.forward_tokenized_row_sync(v, got_sc.data(), nullptr);
        if (got_ch == ref_ch) {
            ++agree;
        } else {
            if (mismatches < 5) {
                const float got_s = (got_ch >= 0 && got_ch < na)
                    ? got_sc[static_cast<std::size_t>(got_ch)]
                    : -1.0e30F;
                std::cout << "  eps mismatch[" << i << "] got=" << got_ch << " ref=" << ref_ch
                          << " got_s=" << got_s
                          << " ref_s=" << ref_sc[static_cast<std::size_t>(ref_ch)] << "\n";
            }
            ++mismatches;
        }
        for (int a = 0; a < na; ++a) {
            const double d = std::abs(
                static_cast<double>(got_sc[static_cast<std::size_t>(a)]) -
                static_cast<double>(ref_sc[static_cast<std::size_t>(a)])
            );
            if (d > max_diff)
                max_diff = d;
        }
    }
    const double pct = 100.0 * static_cast<double>(agree) / static_cast<double>(n);
    std::cout << "EPSILON_NET_PARITY prec=" << prec_s << " n=" << n << " agree=" << agree << "/"
              << n << " (" << pct << "%) max_score_diff=" << max_diff << "\n";
    return 0;
}

void emit_start_kyoku_json(std::ostream& out, const State& s) {
    static constexpr const char* kWinds[4] = {"E", "S", "W", "N"};
    const int rw = clamp_int(static_cast<int>(s.round.round) / 4, 0, 3);
    const int ky = (static_cast<int>(s.round.round) % 4) + 1;
    out << "{\"type\":\"start_kyoku\",\"bakaze\":\"" << kWinds[rw] << "\",\"dora_marker\":\""
        << tile37_mjai(s.round.dora_indicators[0]) << "\",\"kyoku\":" << ky
        << ",\"honba\":" << s.round.honba << ",\"kyotaku\":" << static_cast<int>(s.round.kyotaku)
        << ",\"oya\":" << static_cast<int>(s.round.dealer) << ",\"scores\":["
        << (s.round.score[0] * 100) << "," << (s.round.score[1] * 100) << ","
        << (s.round.score[2] * 100) << "," << (s.round.score[3] * 100) << "],\"tehais\":[";
    for (int p = 0; p < 4; ++p) {
        if (p > 0)
            out << ",";
        out << "[";
        int cnt[37];
        for (int t = 0; t < 37; ++t)
            cnt[t] = static_cast<int>(s.players.hand_with_red[p][t]);
        if (p == static_cast<int>(s.round.dealer) && s.round.last_draw >= 0 &&
            s.round.last_draw < 37) {
            cnt[s.round.last_draw] -= 1;
        }
        bool first = true;
        for (int t = 0; t < 34; ++t) {
            int red_t = -1;
            if (t == 4)
                red_t = 34;
            else if (t == 13)
                red_t = 35;
            else if (t == 22)
                red_t = 36;
            if (red_t >= 0) {
                for (int k = 0; k < cnt[red_t]; ++k) {
                    if (!first)
                        out << ",";
                    out << "\"" << tile37_mjai(red_t) << "\"";
                    first = false;
                }
            }
            for (int k = 0; k < cnt[t]; ++k) {
                if (!first)
                    out << ",";
                out << "\"" << tile37_mjai(t) << "\"";
                first = false;
            }
        }
        out << "]";
    }
    out << "]}\n";
    if (s.round.last_draw >= 0) {
        out << "{\"type\":\"tsumo\",\"actor\":" << static_cast<int>(s.round.dealer) << ",\"pai\":\""
            << tile37_mjai(s.round.last_draw) << "\"}\n";
    }
}

struct TraceDecHeader {
    std::int32_t game_id;
    std::int32_t event_idx;  // 1-based count of MJAI lines emitted BEFORE this decision
    std::int32_t actor;
    std::int32_t mortal_act;
    std::int32_t eps_act;
    std::int32_t last_draw;
    std::int32_t target;
    std::uint32_t em0;
    std::uint32_t em1;
    std::uint32_t em2;
};

int run_dump_mahcu_trace(
    const std::string& assets_dir,
    const std::string& mortal_w,
    const std::string& eps_w,
    const std::string& prec_s,
    int n_games,
    int max_decisions,
    const std::string& out_prefix
) {
    TableSet ts{};
    std::string err;
    if (!load_tables(assets_dir, ts, err)) {
        throw std::runtime_error("load_tables failed: " + err);
    }
    EngineConfig ecfg{};
    ecfg.fused_riichi = true;

    MortalV4Config mcfg{};
    mcfg.weights_safetensors = mortal_w;
    mcfg.precision = (prec_s == "bf16")
        ? MortalPrecision::Bf16
        : ((prec_s == "tf32") ? MortalPrecision::Tf32 : MortalPrecision::Fp32);
    MortalV4GpuEngine mortal_eng(mcfg, 1);

    EpsilonPrismConfig pcfg{};
    pcfg.weights_bin = eps_w;
    pcfg.precision = (prec_s == "bf16")
        ? EpsilonPrecision::Bf16
        : ((prec_s == "tf32") ? EpsilonPrecision::Tf32 : EpsilonPrecision::Fp32);
    EpsilonPrismGpuEngine eps_eng(pcfg, 1);

    CudaBatch batch(ts.view, ecfg, 1, 777001ULL, false);

    CudaDevBuf<float> d_obs;
    CudaDevBuf<std::uint8_t> d_mask;
    CudaDevBuf<float> d_q;
    CudaDevBuf<std::int32_t> d_m_act;
    CudaDevBuf<std::int32_t> d_e_act;
    CudaDevBuf<std::int32_t> d_step_act;
    d_obs.alloc(1012U * 34U, "t d_obs");
    d_mask.alloc(46U, "t d_mask");
    d_q.alloc(46U, "t d_q");
    d_m_act.alloc(1U, "t d_m_act");
    d_e_act.alloc(1U, "t d_e_act");
    d_step_act.alloc(1U, "t d_step_act");

    std::vector<float> h_obs(1012U * 34U);
    std::vector<std::uint8_t> h_mask(46U);
    std::vector<float> h_q(46U);

    std::ofstream dec_out(out_prefix + "_decisions.bin", std::ios::binary);
    if (!dec_out) {
        throw std::runtime_error("failed to open " + out_prefix + "_decisions.bin for writing");
    }
    std::int32_t placeholder_n = 0;
    dec_out.write(reinterpret_cast<const char*>(&placeholder_n), sizeof(placeholder_n));

    int total_dec = 0;
    for (int gid = 0; gid < n_games && total_dec < max_decisions; ++gid) {
        State cur{};
        for (int tries = 0; tries < 64; ++tries) {
            const u64 seed = static_cast<u64>(910000) +
                static_cast<u64>(gid) * static_cast<u64>(131) +
                static_cast<u64>(tries) * static_cast<u64>(997);
            batch.reset_with_host_seeds(&seed);
            batch.download_states(&cur);
            if (cur.round.dealer == 0)
                break;
        }

        std::ofstream mjai_out(out_prefix + "_g" + std::to_string(gid) + ".jsonl");
        if (!mjai_out) {
            throw std::runtime_error(
                "failed to open " + out_prefix + "_g" + std::to_string(gid) + ".jsonl for writing"
            );
        }
        int ev_idx = 0;
        auto emit_line = [&](const std::string& line) {
            mjai_out << line << "\n";
            ++ev_idx;
        };
        emit_line("{\"type\":\"start_game\"}");
        {
            std::ostringstream oss;
            emit_start_kyoku_json(oss, cur);
            std::string line;
            std::istringstream iss(oss.str());
            while (std::getline(iss, line)) {
                if (!line.empty())
                    emit_line(line);
            }
        }

        int pending_riichi_actor = -1;
        int emitted_kan_doras = 0;
        // Track each player's open PON tiles so KAKAN can emit exact `consumed`!
        std::array<std::array<std::array<int, 3>, 34>, 4> pon_tiles{};
        for (int step = 0; step < 3000 && !cur.terminated && total_dec < max_decisions; ++step) {
            // Check legal actions
            int legal_cnt = 0;
            u32 em0 = 0U, em1 = 0U, em2 = 0U;
            for (int a = 0; a < kMaxActions; ++a) {
                if (cur.legal_action_mask[a] != 0U) {
                    ++legal_cnt;
                    if (a < 32)
                        em0 |= (1U << static_cast<u32>(a));
                    else if (a < 64)
                        em1 |= (1U << static_cast<u32>(a - 32));
                    else
                        em2 |= (1U << static_cast<u32>(a - 64));
                }
            }
            const bool is_dummy = (cur.legal_action_mask[kActionDummy] != 0U);
            int chosen_act = kActionDummy;
            if (!is_dummy) {
                mortal_eng
                    .encode_obs_from_batch_async(batch, d_obs.ptr, d_mask.ptr, false, nullptr);
                mortal_eng.forward_net_async(d_obs.ptr, d_mask.ptr, 1, d_q.ptr, nullptr, nullptr);
                mortal_eng.infer_batch_actions_async(batch, nullptr, d_m_act.ptr, nullptr);
                eps_eng.infer_batch_actions_async(batch, nullptr, d_e_act.ptr, nullptr);
                ck(cudaDeviceSynchronize(), "t sync");
                std::int32_t m_act = 0, e_act = 0;
                ck(cudaMemcpy(&m_act, d_m_act.ptr, sizeof(m_act), cudaMemcpyDeviceToHost), "d2h m");
                ck(cudaMemcpy(&e_act, d_e_act.ptr, sizeof(e_act), cudaMemcpyDeviceToHost), "d2h e");
                ck(cudaMemcpy(
                       h_obs.data(),
                       d_obs.ptr,
                       h_obs.size() * sizeof(float),
                       cudaMemcpyDeviceToHost
                   ),
                   "d2h obs");
                ck(cudaMemcpy(h_mask.data(), d_mask.ptr, 46U, cudaMemcpyDeviceToHost), "d2h mask");
                ck(cudaMemcpy(h_q.data(), d_q.ptr, 46U * sizeof(float), cudaMemcpyDeviceToHost),
                   "d2h q");

                // Record every genuine decision (legal_cnt >= 2, or riichi turn with choices)
                if (legal_cnt >= 2) {
                    TraceDecHeader hdr{};
                    hdr.game_id = gid;
                    hdr.event_idx = ev_idx;
                    hdr.actor = static_cast<std::int32_t>(cur.current_player);
                    hdr.mortal_act = m_act;
                    hdr.eps_act = e_act;
                    hdr.last_draw = static_cast<std::int32_t>(cur.round.last_draw);
                    hdr.target = static_cast<std::int32_t>(cur.round.target);
                    hdr.em0 = em0;
                    hdr.em1 = em1;
                    hdr.em2 = em2;
                    dec_out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
                    dec_out.write(
                        reinterpret_cast<const char*>(h_obs.data()),
                        static_cast<std::streamsize>(h_obs.size() * sizeof(float))
                    );
                    dec_out.write(reinterpret_cast<const char*>(h_mask.data()), 46);
                    dec_out.write(
                        reinterpret_cast<const char*>(h_q.data()),
                        static_cast<std::streamsize>(46U * sizeof(float))
                    );
                    ++total_dec;
                }
                // Alternate driving games with Mortal and Epsilon so trajectories cover both styles!
                chosen_act = ((gid & 1) == 0) ? m_act : e_act;
            }

            // Step mahcu
            const std::int32_t act_i32 = chosen_act;
            ck(cudaMemcpy(d_step_act.ptr, &act_i32, sizeof(act_i32), cudaMemcpyHostToDevice),
               "h2d act");
            batch.step_cohort_async(d_step_act.ptr, nullptr, true);
            ck(cudaDeviceSynchronize(), "t step sync");
            State nxt{};
            batch.download_states(&nxt);

            // Emit MJAI events corresponding to (cur, chosen_act) -> nxt
            const int p = static_cast<int>(cur.current_player);
            const bool kyoku_changed = nxt.terminated || (nxt.round.round != cur.round.round) ||
                (nxt.round.honba != cur.round.honba) ||
                (nxt.round.round_step < cur.round.round_step);

            if (!is_dummy) {
                if (is_fused_riichi_action(chosen_act)) {
                    emit_line("{\"type\":\"reach\",\"actor\":" + std::to_string(p) + "}");
                    const int d_act = fused_riichi_discard_action(chosen_act);
                    const bool is_tg = (d_act == kActionTsumogiri);
                    const int t37 = is_tg ? static_cast<int>(cur.round.last_draw) : d_act;
                    emit_line(
                        "{\"type\":\"dahai\",\"actor\":" + std::to_string(p) + ",\"pai\":\"" +
                        tile37_mjai(t37) + "\",\"tsumogiri\":" + (is_tg ? "true" : "false") + "}"
                    );
                    pending_riichi_actor = p;
                } else if (
                    (chosen_act >= 0 && chosen_act < kTileTypesWithRed) ||
                    chosen_act == kActionTsumogiri
                ) {
                    const bool is_tg = (chosen_act == kActionTsumogiri);
                    const int t37 = is_tg ? static_cast<int>(cur.round.last_draw) : chosen_act;
                    emit_line(
                        "{\"type\":\"dahai\",\"actor\":" + std::to_string(p) + ",\"pai\":\"" +
                        tile37_mjai(t37) + "\",\"tsumogiri\":" + (is_tg ? "true" : "false") + "}"
                    );
                } else if (is_chi_action(chosen_act)) {
                    if (pending_riichi_actor >= 0) {
                        emit_line(
                            "{\"type\":\"reach_accepted\",\"actor\":" +
                            std::to_string(pending_riichi_actor) + "}"
                        );
                        pending_riichi_actor = -1;
                    }
                    const int tgt = static_cast<int>(cur.round.target);
                    const int ci = chi_index(chosen_act);
                    const int lo = to_tile_type(tgt) - ci;
                    const bool use_r = is_red_chi_action(chosen_act);
                    int c[2] = {}, nc = 0;
                    for (int k = 0; k < 3; ++k) {
                        const int f = lo + k;
                        if (f == to_tile_type(tgt))
                            continue;
                        c[nc++] = (use_r && is_five_type(f)) ? to_red(f) : f;
                    }
                    emit_line(
                        "{\"type\":\"chi\",\"actor\":" + std::to_string(p) +
                        ",\"target\":" + std::to_string(static_cast<int>(cur.round.last_player)) +
                        ",\"pai\":\"" + tile37_mjai(tgt) + "\",\"consumed\":[\"" +
                        tile37_mjai(c[0]) + "\",\"" + tile37_mjai(c[1]) + "\"]}"
                    );
                } else if (chosen_act == kActionPon || chosen_act == kActionPonRed) {
                    if (pending_riichi_actor >= 0) {
                        emit_line(
                            "{\"type\":\"reach_accepted\",\"actor\":" +
                            std::to_string(pending_riichi_actor) + "}"
                        );
                        pending_riichi_actor = -1;
                    }
                    const int tgt = static_cast<int>(cur.round.target);
                    const int f = to_tile_type(tgt);
                    const bool use_r = (chosen_act == kActionPonRed);
                    const int c0 = use_r ? to_red(f) : f;
                    const int c1 = f;
                    pon_tiles[static_cast<std::size_t>(p)][static_cast<std::size_t>(f)] = {
                        tgt,
                        c0,
                        c1
                    };
                    emit_line(
                        "{\"type\":\"pon\",\"actor\":" + std::to_string(p) +
                        ",\"target\":" + std::to_string(static_cast<int>(cur.round.last_player)) +
                        ",\"pai\":\"" + tile37_mjai(tgt) + "\",\"consumed\":[\"" + tile37_mjai(c0) +
                        "\",\"" + tile37_mjai(c1) + "\"]}"
                    );
                } else if (chosen_act == kActionOpenKan) {
                    if (pending_riichi_actor >= 0) {
                        emit_line(
                            "{\"type\":\"reach_accepted\",\"actor\":" +
                            std::to_string(pending_riichi_actor) + "}"
                        );
                        pending_riichi_actor = -1;
                    }
                    const int tgt = static_cast<int>(cur.round.target);
                    const int f = to_tile_type(tgt);
                    const int c0 = (is_five_type(f) && !is_red_tile(tgt)) ? to_red(f) : f;
                    emit_line(
                        "{\"type\":\"daiminkan\",\"actor\":" + std::to_string(p) +
                        ",\"target\":" + std::to_string(static_cast<int>(cur.round.last_player)) +
                        ",\"pai\":\"" + tile37_mjai(tgt) + "\",\"consumed\":[\"" + tile37_mjai(c0) +
                        "\",\"" + tile37_mjai(f) + "\",\"" + tile37_mjai(f) + "\"]}"
                    );
                } else if (is_self_kan_action(chosen_act)) {
                    const int f = chosen_act - kTileTypesWithRed;
                    if (cur.players.pon[p][f] > 0U) {
                        const auto& pt =
                            pon_tiles[static_cast<std::size_t>(p)][static_cast<std::size_t>(f)];
                        const bool has_r =
                            is_five_type(f) && cur.players.hand_with_red[p][to_red(f)] > 0;
                        const int add_t = has_r ? to_red(f) : f;
                        emit_line(
                            "{\"type\":\"kakan\",\"actor\":" + std::to_string(p) + ",\"pai\":\"" +
                            tile37_mjai(add_t) + "\",\"consumed\":[\"" + tile37_mjai(pt[0]) +
                            "\",\"" + tile37_mjai(pt[1]) + "\",\"" + tile37_mjai(pt[2]) + "\"]}"
                        );
                    } else {
                        const int c0 = is_five_type(f) ? to_red(f) : f;
                        emit_line(
                            "{\"type\":\"ankan\",\"actor\":" + std::to_string(p) +
                            ",\"consumed\":[\"" + tile37_mjai(c0) + "\",\"" + tile37_mjai(f) +
                            "\",\"" + tile37_mjai(f) + "\",\"" + tile37_mjai(f) + "\"]}"
                        );
                    }
                }
            }

            if (kyoku_changed) {
                emit_line("{\"type\":\"end_kyoku\"}");
                pending_riichi_actor = -1;
                emitted_kan_doras = 0;
                if (!nxt.terminated) {
                    std::ostringstream oss;
                    emit_start_kyoku_json(oss, nxt);
                    std::string line;
                    std::istringstream iss(oss.str());
                    while (std::getline(iss, line)) {
                        if (!line.empty())
                            emit_line(line);
                    }
                }
            } else {
                // Same kyoku: check reach_accepted, new kan-dora (emitted once drew!), and new tsumo!
                const bool drew =
                    (nxt.round.next_deck_ix != cur.round.next_deck_ix ||
                     nxt.round.last_deck_ix != cur.round.last_deck_ix);
                if (pending_riichi_actor >= 0 && drew) {
                    emit_line(
                        "{\"type\":\"reach_accepted\",\"actor\":" +
                        std::to_string(pending_riichi_actor) + "}"
                    );
                    pending_riichi_actor = -1;
                }
                if (drew && nxt.round.n_kan_doras > emitted_kan_doras) {
                    for (int k = emitted_kan_doras + 1; k <= nxt.round.n_kan_doras; ++k) {
                        emit_line(
                            "{\"type\":\"dora\",\"dora_marker\":\"" +
                            tile37_mjai(nxt.round.dora_indicators[k]) + "\"}"
                        );
                    }
                    emitted_kan_doras = nxt.round.n_kan_doras;
                }
                if (drew && nxt.round.last_draw >= 0) {
                    emit_line(
                        "{\"type\":\"tsumo\",\"actor\":" +
                        std::to_string(static_cast<int>(nxt.current_player)) + ",\"pai\":\"" +
                        tile37_mjai(nxt.round.last_draw) + "\"}"
                    );
                }
            }
            cur = nxt;
        }
        emit_line("{\"type\":\"end_game\"}");
    }

    dec_out.seekp(0);
    const std::int32_t final_n = total_dec;
    dec_out.write(reinterpret_cast<const char*>(&final_n), sizeof(final_n));
    dec_out.close();

    std::cout << "DUMP_TRACE_OK decisions=" << total_dec << " prefix=" << out_prefix << "\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr
            << "Usage: hydra3_ext_parity_tool <mortal-net|epsilon-net|dump-mahcu-trace> ...\n";
        return 1;
    }
    const std::string mode = argv[1];
    try {
        if (mode == "mortal-net") {
            if (argc < 5)
                return 1;
            return run_mortal_net(argv[2], argv[3], argv[4]);
        }
        if (mode == "epsilon-net") {
            if (argc < 5)
                return 1;
            return run_epsilon_net(argv[2], argv[3], argv[4]);
        }
        if (mode == "dump-mahcu-trace") {
            if (argc < 9)
                return 1;
            return run_dump_mahcu_trace(
                argv[2],
                argv[3],
                argv[4],
                argv[5],
                std::stoi(argv[6]),
                std::stoi(argv[7]),
                argv[8]
            );
        }
    } catch (const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << "\n";
        return 2;
    }
    return 1;
}
