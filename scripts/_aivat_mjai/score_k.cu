#include "types.cuh"
#include "util.cuh"

namespace hydra3::aivat {

// Run chunked GPU PrivQCritic inference over queued PrivQJobItem vector and accumulate into recs
void evaluate_privq_jobs_gpu(
    const hydra3::v72::V72ModelParams& privq,
    hydra3::v72::V72ModelWorkspace& ws,
    int max_batch,
    const std::vector<PrivQJobItem>& jobs,
    std::vector<GameRecord>& recs,
    cudaStream_t stream
) {
    if (jobs.empty())
        return;
    const int n_jobs = static_cast<int>(jobs.size());
    constexpr int kTokFloats = mahcu::kPrivTokenFloatsV72;
    constexpr int kMaxEv = mahcu::kMaxEventsV72;

    U16* d_tok = nullptr;
    U32* d_ev = nullptr;
    std::int32_t* d_evl = nullptr;
    ck_cuda(
        cudaMalloc(&d_tok, static_cast<Sz>(max_batch) * kTokFloats * sizeof(U16)),
        "aivat d_tok"
    );
    ck_cuda(cudaMalloc(&d_ev, static_cast<Sz>(max_batch) * kMaxEv * sizeof(U32)), "aivat d_ev");
    ck_cuda(cudaMalloc(&d_evl, static_cast<Sz>(max_batch) * sizeof(std::int32_t)), "aivat d_evl");

    std::vector<U16> h_tok(static_cast<Sz>(max_batch) * kTokFloats);
    std::vector<U32> h_ev(static_cast<Sz>(max_batch) * kMaxEv);
    std::vector<std::int32_t> h_evl(static_cast<Sz>(max_batch));
    std::vector<float> h_rk4(static_cast<Sz>(max_batch) * 16U);

    for (int beg = 0; beg < n_jobs; beg += max_batch) {
        const int b = std::min(max_batch, n_jobs - beg);
        int max_ev_len = 0;
        for (int i = 0; i < b; ++i) {
            const auto& it = jobs[static_cast<Sz>(beg + i)];
            std::memcpy(
                h_tok.data() + static_cast<Sz>(i) * kTokFloats,
                it.tok.data(),
                static_cast<Sz>(kTokFloats) * sizeof(U16)
            );
            std::memcpy(
                h_ev.data() + static_cast<Sz>(i) * kMaxEv,
                it.evs.data(),
                static_cast<Sz>(kMaxEv) * sizeof(U32)
            );
            h_evl[static_cast<Sz>(i)] = it.ev_len;
            max_ev_len = std::max(max_ev_len, it.ev_len);
        }
        ck_cuda(
            cudaMemcpyAsync(
                d_tok,
                h_tok.data(),
                static_cast<Sz>(b) * kTokFloats * sizeof(U16),
                cudaMemcpyHostToDevice,
                stream
            ),
            "aivat h2d tok"
        );
        if (privq.cfg.enable_event_gru && max_ev_len > 0) {
            ck_cuda(
                cudaMemcpyAsync(
                    d_ev,
                    h_ev.data(),
                    static_cast<Sz>(b) * kMaxEv * sizeof(U32),
                    cudaMemcpyHostToDevice,
                    stream
                ),
                "aivat h2d ev"
            );
            ck_cuda(
                cudaMemcpyAsync(
                    d_evl,
                    h_evl.data(),
                    static_cast<Sz>(b) * sizeof(std::int32_t),
                    cudaMemcpyHostToDevice,
                    stream
                ),
                "aivat h2d evl"
            );
        }

        hydra3::v72::V72ForwardInput fin{};
        fin.batch = b;
        fin.total_cands = 0;
        fin.tokens_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_tok);
        fin.events_u32 = (privq.cfg.enable_event_gru && max_ev_len > 0) ? d_ev : nullptr;
        fin.event_lens = (privq.cfg.enable_event_gru && max_ev_len > 0) ? d_evl : nullptr;
        fin.event_seq_len = (privq.cfg.enable_event_gru && max_ev_len > 0) ? max_ev_len : 0;
        fin.event_stride = (privq.cfg.enable_event_gru && max_ev_len > 0) ? kMaxEv : 0;
        fin.skip_belief_heads = true;
        hydra3::v72::V72ForwardOutput fout{};
        hydra3::v72::v72_model_forward(privq, ws, fin, fout, false, stream);

        ck_cuda(
            cudaMemcpyAsync(
                h_rk4.data(),
                fout.rank4_logits,
                static_cast<Sz>(b) * 16U * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "aivat d2h rk4"
        );
        ck_cuda(cudaStreamSynchronize(stream), "aivat sync");

        for (int i = 0; i < b; ++i) {
            const auto& it = jobs[static_cast<Sz>(beg + i)];
            const float* lg = h_rk4.data() + static_cast<Sz>(i) * 16U;
            // Convert all 4 relative seats' rank4 logits -> utilities and apply exact 4-seat zero-sum centering!
            Util4 s_u[4];
            Util4 avg{};
            for (int s = 0; s < 4; ++s) {
                const float* row = lg + s * 4;
                const float mx = std::max({row[0], row[1], row[2], row[3]});
                double ex[4];
                double sm = 0.0;
                for (int r = 0; r < 4; ++r) {
                    ex[r] = std::exp(static_cast<double>(row[r] - mx));
                    sm += ex[r];
                }
                const double inv_s = 1.0 / std::max(sm, 1.0e-30);
                Util4 u{};
                for (int r = 0; r < 4; ++r) {
                    const double pr = ex[r] * inv_s;
                    u.u7d += pr * kW7d[r];
                    u.u9d += pr * kW9d[r];
                    u.umr += pr * kWMr[r];
                    u.upl += pr * kWPl[r];
                }
                s_u[s] = u;
                avg += u * 0.25;
            }
            // Exact 4-seat zero-sum centered utility for hero_rel!
            const Util4& hu = s_u[it.hero_rel];
            const Util4 centered{
                hu.u7d - avg.u7d + kMean7d,
                hu.u9d - avg.u9d + kMean9d,
                hu.umr - avg.umr + kMeanMr,
                hu.upl - avg.upl + kMeanPl,
            };
            auto& rec = recs[static_cast<Sz>(it.game_idx)];
            if (it.kind == 0) {
                rec.c_privq_deal += centered * it.weight;
            } else {
                rec.c_privq_draw += centered * it.weight;
            }
        }
    }

    (void)cudaFree(d_tok);
    (void)cudaFree(d_ev);
    (void)cudaFree(d_evl);
}

void run_self_test() {
    // 1. Exact hypergeometric Ura-Dora DP vs brute-force enumeration on small pool
    int unseen34[34] = {};
    unseen34[0] = 3;  // ind 1m -> dora 2m (winner has 2 copies -> +2 hits)
    unseen34[1] = 2;  // ind 2m -> dora 3m (winner has 1 copy -> +1 hit)
    unseen34[2] = 4;  // ind 3m -> dora 4m (winner has 0 copies -> 0 hits)
    unseen34[3] = 1;  // ind 4m -> dora 5m (winner has 3 copies -> +3 hits)
    // Total 10 unseen tiles, draw D = 3 indicators -> C(10, 3) = 120 subsets
    int winner34[34] = {};
    winner34[1] = 2;
    winner34[2] = 1;
    winner34[4] = 3;
    double dp_p[21] = {};
    exact_uradora_hit_dist(unseen34, winner34, 3, dp_p);

    std::vector<int> pool;
    for (int f = 0; f < 34; ++f) {
        for (int c = 0; c < unseen34[f]; ++c)
            pool.push_back(f);
    }
    double bf_p[21] = {};
    int total_sub = 0;
    for (Sz i = 0; i < pool.size(); ++i) {
        for (Sz j = i + 1; j < pool.size(); ++j) {
            for (Sz k = j + 1; k < pool.size(); ++k) {
                const int hits = winner34[dora_next_face(pool[i])] +
                    winner34[dora_next_face(pool[j])] + winner34[dora_next_face(pool[k])];
                bf_p[hits] += 1.0;
                ++total_sub;
            }
        }
    }
    double max_err = 0.0;
    double sum_p = 0.0;
    for (int h = 0; h < 21; ++h) {
        bf_p[h] /= static_cast<double>(total_sub);
        max_err = std::max(max_err, std::abs(dp_p[h] - bf_p[h]));
        sum_p += dp_p[h];
    }
    if (max_err > 1.0e-12 || std::abs(sum_p - 1.0) > 1.0e-12) {
        throw std::runtime_error(
            "Self-test FAILED: hypergeometric ura DP max_err=" + std::to_string(max_err)
        );
    }
    std::cout << "[SELF-TEST PASS] exact_uradora_hit_dist matches 120-subset brute force (max_err="
              << max_err << ", sum_p=" << sum_p << ")\n";
}

void write_style_json(
    const std::string& path,
    const StyleCounts& ch,
    const StyleCounts& cp,
    const std::string& dir
) {
    auto emit_obj = [](std::ostream& os, const StyleCounts& s) {
        const double r = static_cast<double>(std::max(1LL, s.rounds));
        const double w = static_cast<double>(std::max(1LL, s.wins));
        const double di = static_cast<double>(std::max(1LL, s.deal_ins));
        const double ow = static_cast<double>(std::max(1LL, s.open_wins));
        const double dw = static_cast<double>(std::max(1LL, s.dama_wins));
        const double ed = static_cast<double>(std::max(1LL, s.exhaustive_draws));
        const double ka = static_cast<double>(std::max(1LL, s.kyuushu_avail));
        const double ri = static_cast<double>(std::max(1LL, s.riichi));
        const double ca = static_cast<double>(std::max(1LL, s.calls));
        const double tg = static_cast<double>(std::max(1LL, s.total_games));
        os << std::fixed << std::setprecision(6) << "{\n"
           << "    \"rounds\": " << s.rounds << ",\n"
           << "    \"win_rate\": " << (static_cast<double>(s.wins) / r) << ",\n"
           << "    \"dealin_rate\": " << (static_cast<double>(s.deal_ins) / r) << ",\n"
           << "    \"riichi_rate\": " << (static_cast<double>(s.riichi) / r) << ",\n"
           << "    \"call_rate\": " << (static_cast<double>(s.calls) / r) << ",\n"
           << "    \"tenpai_at_draw_rate\": " << (static_cast<double>(s.tenpai_at_draw) / ed)
           << ",\n"
           << "    \"kyuushu_taken_rate\": " << (static_cast<double>(s.kyuushu_taken) / ka) << ",\n"
           << "    \"kyuushu_avail\": " << s.kyuushu_avail << ",\n"
           << "    \"avg_win_pts\": " << (static_cast<double>(s.win_pts_sum) / w) << ",\n"
           << "    \"avg_open_win_pts\": " << (static_cast<double>(s.open_win_pts_sum) / ow)
           << ",\n"
           << "    \"avg_dama_win_pts\": " << (static_cast<double>(s.dama_win_pts_sum) / dw)
           << ",\n"
           << "    \"avg_dealin_pts\": " << (static_cast<double>(s.dealin_pts_sum) / di) << ",\n"
           << "    \"mangan_plus_share\": " << (static_cast<double>(s.mangan_plus) / w) << ",\n"
           << "    \"post_riichi_win_rate\": " << (static_cast<double>(s.post_riichi_wins) / ri)
           << ",\n"
           << "    \"post_riichi_dealin_rate\": "
           << (static_cast<double>(s.post_riichi_dealins) / ri) << ",\n"
           << "    \"post_riichi_avg_delta\": "
           << (static_cast<double>(s.post_riichi_score_delta) / ri) << ",\n"
           << "    \"post_call_win_rate\": " << (static_cast<double>(s.post_call_wins) / ca)
           << ",\n"
           << "    \"post_call_dealin_rate\": " << (static_cast<double>(s.post_call_dealins) / ca)
           << ",\n"
           << "    \"busted_rate\": " << (static_cast<double>(s.busted_games) / tg) << "\n"
           << "  }";
    };
    std::ofstream os(path);
    os << "{\n"
       << "  \"direction\": \"" << dir << "\",\n"
       << "  \"challenger\": ";
    emit_obj(os, ch);
    os << ",\n  \"champion\": ";
    emit_obj(os, cp);
    os << "\n}\n";
}

}  // namespace hydra3::aivat
