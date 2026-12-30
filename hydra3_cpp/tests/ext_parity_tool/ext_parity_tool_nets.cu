#include "ext_parity_tool_support.hpp"

void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
    }
}

void read_exact(std::ifstream& f, void* dst, std::size_t bytes, const char* what) {
    if (bytes == 0U) {
        return;
    }
    if (!f.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error(std::string("unexpected EOF reading ") + what);
    }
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
