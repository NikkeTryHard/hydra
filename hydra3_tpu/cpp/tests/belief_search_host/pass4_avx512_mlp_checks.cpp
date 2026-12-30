#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool check_pass4_avx512_mlp_parity(const H3Grp2Mlp& vgrp) {
    const std::vector<u8> raw_bytes = vgrp.save_bytes();

    H3Grp2Mlp vgrp_copy = vgrp;

    H3Grp2Mlp vgrp_reloaded;

    vgrp_reloaded.load_bytes(raw_bytes.data(), raw_bytes.size());

    std::array<float, kH3Grp2PayloadFloats> w_ref{};

    std::memcpy(w_ref.data(), raw_bytes.data() + kH3Grp2HeaderBytes, kH3Grp2PayloadFloats * 4U);

    auto ref_eval_mlp = [&](const i32 sc_pts[4],
                            const u8 init_wind[4],
                            int gk,
                            int honba,
                            int kyo,
                            const float payoff[4],
                            const AgariCertRuleParams& r) -> GrpEvalResult {
        GrpEvalResult res{};
        u8 iw[4];
        H3Grp2Mlp::sanitize_iw(init_wind, iw);
        float x[25], h1[128], h2[128], lg[24];
        H3Grp2Mlp::encode_features(sc_pts, iw, gk, honba, kyo, r, x);
        auto lin_ref = [](const float* in,
                          const float* w,
                          const float* b,
                          float* o,
                          int ni,
                          int no,
                          bool act) {
            for (int j = 0; j < no; ++j) {
                float s = b[j];
                const float* row = w + static_cast<std::size_t>(j) * static_cast<std::size_t>(ni);
                for (int i = 0; i < ni; ++i) {
                    s += row[i] * in[i];
                }
                o[j] = act ? (s / (1.0F + std::exp(-s))) : s;
            }
        };
        lin_ref(
            x,
            w_ref.data() + H3Grp2Mlp::kOffW1,
            w_ref.data() + H3Grp2Mlp::kOffB1,
            h1,
            25,
            128,
            true
        );
        lin_ref(
            h1,
            w_ref.data() + H3Grp2Mlp::kOffW2,
            w_ref.data() + H3Grp2Mlp::kOffB2,
            h2,
            128,
            128,
            true
        );
        lin_ref(
            h2,
            w_ref.data() + H3Grp2Mlp::kOffW3,
            w_ref.data() + H3Grp2Mlp::kOffB3,
            lg,
            128,
            24,
            false
        );
        const float mx = *std::max_element(lg, lg + 24);
        float p24[24];
        float sum = 0.0F;
        for (int o = 0; o < 24; ++o) {
            p24[o] = std::exp(lg[o] - mx);
            sum += p24[o];
        }
        const float inv = (sum > 0.0F) ? (1.0F / sum) : (1.0F / 24.0F);
        for (int o = 0; o < 24; ++o) {
            p24[o] *= inv;
        }
        float miw[4][4] = {};
        for (int p = 0; p < 24; ++p) {
            for (int rk = 0; rk < 4; ++rk) {
                miw[kPerms24[p][rk]][rk] += p24[p];
            }
        }
        for (int ph = 0; ph < 4; ++ph) {
            for (int rk = 0; rk < 4; ++rk) {
                res.probs[ph][rk] = miw[iw[ph]][rk];
                res.util[ph] += res.probs[ph][rk] * payoff[rk];
            }
        }
        return res;
    };

    for (int tc = 0; tc < 256; ++tc) {
        const u64 h0 = splitmix64(0x19A0100ULL + static_cast<u64>(tc));
        i32 sc[4];
        i32 rem = 100000;
        for (int p = 0; p < 3; ++p) {
            const int delta =
                static_cast<int>((h0 >> static_cast<u32>(p * 16)) & 0xFFU) * 200 - 25000;
            sc[p] = 25000 + delta;
            rem -= sc[p];
        }
        sc[3] = rem;
        const u8* iw = kPerms24[tc % 24];
        const int gk = tc % 12;
        const int honba = (tc / 12) % 9;
        const int kyo = (tc / 37) % 5;
        AgariCertRuleParams cr{};
        cr.west_round_enabled = ((tc & 1) == 0);
        cr.round_limit = ((tc & 2) == 0) ? 7 : 3;

        const GrpEvalResult ref = ref_eval_mlp(sc, iw, gk, honba, kyo, kDefaultPayoffPl120, cr);
        const GrpEvalResult got =
            vgrp.eval_mlp_only(sc, iw, gk, honba, kyo, kDefaultPayoffPl120, cr);
        const GrpEvalResult got_c =
            vgrp_copy.eval_mlp_only(sc, iw, gk, honba, kyo, kDefaultPayoffPl120, cr);
        const GrpEvalResult got_r =
            vgrp_reloaded.eval_mlp_only(sc, iw, gk, honba, kyo, kDefaultPayoffPl120, cr);
        if (std::memcmp(&got_c.probs, &got.probs, sizeof(got.probs)) != 0 ||
            std::memcmp(&got_c.util, &got.util, sizeof(got.util)) != 0 ||
            std::memcmp(&got_r.probs, &got.probs, sizeof(got.probs)) != 0 ||
            std::memcmp(&got_r.util, &got.util, sizeof(got.util)) != 0) {
            std::fprintf(
                stderr,
                "FAIL[19]: transposed H3Grp2Mlp copy/reload bit mismatch at tc=%d\n",
                tc
            );
            return false;
        }
        float max_p_err = 0.0F;
        float max_u_err = 0.0F;
        for (int ph = 0; ph < 4; ++ph) {
            max_u_err = std::max(max_u_err, std::fabs(got.util[ph] - ref.util[ph]));
            for (int rk = 0; rk < 4; ++rk) {
                max_p_err = std::max(max_p_err, std::fabs(got.probs[ph][rk] - ref.probs[ph][rk]));
            }
        }
        if (max_p_err > 1.0e-6F || max_u_err > 1.0e-6F) {
            std::fprintf(
                stderr,
                "FAIL[19]: transposed H3Grp2Mlp error > 1e-6 at tc=%d p_err=%.3e u_err=%.3e\n",
                tc,
                max_p_err,
                max_u_err
            );
            return false;
        }
    }
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
