#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool approx(float a, float b, float tol) noexcept {
    return std::fabs(a - b) <= tol;
}

H3Grp2Mlp make_test_vgrp() {
    std::vector<float> flat(kH3Grp2PayloadFloats, 0.0F);
    for (std::size_t i = 0U; i < flat.size(); ++i) {
        const u64 h = splitmix64(0x483347525032ULL + static_cast<u64>(i));
        const float u = static_cast<float>(h >> 40U) * (1.0F / 16777216.0F) - 0.5F;
        flat[i] = u * 0.15F;
    }
    H3Grp2Mlp m;
    m.set_flat_weights(flat.data(), flat.size());
    return m;
}

bool check_conservation_and_riichi(
    const Tables& tables,
    const State& st,
    const SampledWorldsResult& res
) {
    for (int kw = 0; kw < res.K; ++kw) {
        const std::size_t base = static_cast<std::size_t>(kw) * 148U;
        for (int t = 0; t < 37; ++t) {
            const auto tu = static_cast<std::size_t>(t);
            const int sum = res.worlds_4x37[base + tu] + res.worlds_4x37[base + 37U + tu] +
                res.worlds_4x37[base + 74U + tu] + res.worlds_4x37[base + 111U + tu];
            if (sum != res.unseen_37[t]) {
                std::fprintf(
                    stderr,
                    "FAIL[2]: tile conservation mismatch kw=%d t=%d got=%d exp=%d\n",
                    kw,
                    t,
                    sum,
                    res.unseen_37[t]
                );
                return false;
            }
        }
        for (int z = 0; z < 4; ++z) {
            int zsum = 0;
            const std::size_t zoff = base + static_cast<std::size_t>(z) * 37U;
            for (int t = 0; t < 37; ++t) {
                zsum += res.worlds_4x37[zoff + static_cast<std::size_t>(t)];
            }
            if (zsum != res.zone_sz[z]) {
                std::fprintf(
                    stderr,
                    "FAIL[2]: zone size mismatch kw=%d z=%d got=%d exp=%d\n",
                    kw,
                    z,
                    zsum,
                    res.zone_sz[z]
                );
                return false;
            }
        }
        if (res.world_valid[static_cast<std::size_t>(kw)] != 0U) {
            const int hero = st.current_player & 3;
            for (int o = 0; o < 3; ++o) {
                const int op = (hero + 1 + o) & 3;
                if (!st.players.riichi[op] && !st.players.riichi_declared[op]) {
                    continue;
                }
                u8 oz[37];
                const std::size_t ooff = base + static_cast<std::size_t>(o) * 37U;
                for (int t = 0; t < 37; ++t) {
                    oz[t] = res.worlds_4x37[ooff + static_cast<std::size_t>(t)];
                }
                u8 h34[34];
                const int tot = belief_detail::fold34(oz, h34);
                const int mc = clamp_int((13 - tot + 1) / 3, 0, 4);
                const int sh = belief_detail::shanten_u8(tables, h34, mc);
                const u64 cw = belief_detail::tenpai_mask_u8(tables, h34, mc);
                if (sh != 0 || cw == 0ULL) {
                    std::fprintf(
                        stderr,
                        "FAIL[2]: valid world kw=%d opp=%d not legal tenpai (sh=%d cw=%llu)\n",
                        kw,
                        o,
                        sh,
                        static_cast<unsigned long long>(cw)
                    );
                    return false;
                }
            }
        }
    }
    return true;
}

bool compare_flat_pub_lanes(
    const FlatPartBuffer& fb,
    const SearchSlotBank& ref_bk,
    int bucket,
    int n_ref_lanes,
    const char* tag
) {
    const FlatPartLayout exp_L = compute_flat_part_layout(bucket, 0);
    if (fb.layout.total_words != exp_L.total_words) {
        std::fprintf(
            stderr,
            "FAIL[%s]: layout total_words=%zu expected %zu\n",
            tag,
            fb.layout.total_words,
            exp_L.total_words
        );
        return false;
    }
    const u32* base = fb.flat_u32.ptr;
    const auto bu = static_cast<std::size_t>(bucket);
    const auto* tok_p = reinterpret_cast<const u16*>(base + exp_L.maj_tok_u16.start);
    const u32* ev_p = base + exp_L.maj_ev_u32.start;
    const auto* db_p = reinterpret_cast<const i8*>(base + exp_L.maj_desc_bk_i8.start);
    const auto* el_p = reinterpret_cast<const i32*>(base + exp_L.meta_i32.start);
    const auto* lc_p = reinterpret_cast<const i32*>(base + exp_L.meta_i32.start + bu);

    for (int lane = 0; lane < bucket; ++lane) {
        const auto lu = static_cast<std::size_t>(lane);
        if (lane < n_ref_lanes) {
            if (std::memcmp(
                    tok_p + lu * 39U * 128U,
                    ref_bk.tok_pub_u16.ptr + lu * 39U * 128U,
                    39U * 128U * sizeof(u16)
                ) != 0) {
                std::fprintf(stderr, "FAIL[%s]: tok_pub mismatch lane=%d\n", tag, lane);
                return false;
            }
            if (std::memcmp(ev_p + lu * 72U, ref_bk.events_u32.ptr + lu * 72U, 72U * sizeof(u32)) !=
                0) {
                std::fprintf(stderr, "FAIL[%s]: events_u32 mismatch lane=%d\n", tag, lane);
                return false;
            }
            if (std::memcmp(
                    db_p + lu * 32U * 16U,
                    ref_bk.desc_bk.ptr + lu * 32U * 16U,
                    32U * 16U
                ) != 0) {
                std::fprintf(stderr, "FAIL[%s]: desc_bk mismatch lane=%d\n", tag, lane);
                return false;
            }
            if (el_p[lu] != ref_bk.event_lens.ptr[lu] || lc_p[lu] != ref_bk.legal_counts.ptr[lu]) {
                std::fprintf(
                    stderr,
                    "FAIL[%s]: meta mismatch lane=%d el=(%d vs %d) lc=(%d vs %d)\n",
                    tag,
                    lane,
                    el_p[lu],
                    ref_bk.event_lens.ptr[lu],
                    lc_p[lu],
                    ref_bk.legal_counts.ptr[lu]
                );
                return false;
            }
        } else {
            for (std::size_t i = 0U; i < 39U * 128U; ++i) {
                if (tok_p[lu * 39U * 128U + i] != 0U) {
                    std::fprintf(stderr, "FAIL[%s]: pad tok_pub non-zero lane=%d\n", tag, lane);
                    return false;
                }
            }
            for (std::size_t i = 0U; i < 72U; ++i) {
                if (ev_p[lu * 72U + i] != 0U) {
                    std::fprintf(stderr, "FAIL[%s]: pad events_u32 non-zero lane=%d\n", tag, lane);
                    return false;
                }
            }
            for (std::size_t i = 0U; i < 32U * 16U; ++i) {
                if (db_p[lu * 32U * 16U + i] != 0) {
                    std::fprintf(stderr, "FAIL[%s]: pad desc_bk non-zero lane=%d\n", tag, lane);
                    return false;
                }
            }
            if (el_p[lu] != 0 || lc_p[lu] != 1) {
                std::fprintf(
                    stderr,
                    "FAIL[%s]: pad meta mismatch lane=%d el=%d lc=%d\n",
                    tag,
                    lane,
                    el_p[lu],
                    lc_p[lu]
                );
                return false;
            }
        }
    }
    return true;
}

UnpackedWorldPhys unpack_world_phys(const u32* w) noexcept {
    UnpackedWorldPhys p{};
    p.can_win_34 = static_cast<u64>(w[0]) | (static_cast<u64>(w[2] & 1U) << 32U) |
        (static_cast<u64>((w[2] >> 1U) & 1U) << 33U);
    p.legal_ron_34 = static_cast<u64>(w[1]) | (static_cast<u64>((w[2] >> 2U) & 1U) << 32U) |
        (static_cast<u64>((w[2] >> 3U) & 1U) << 33U);
    p.is_tenpai = ((w[2] >> 4U) & 1U) != 0U;
    p.is_furiten = ((w[2] >> 5U) & 1U) != 0U;
    p.has_ron_yaku = ((w[2] >> 6U) & 1U) != 0U;
    p.is_riichi = ((w[2] >> 7U) & 1U) != 0U;
    p.shanten = static_cast<int>((w[2] >> 8U) & 0xFFU);
    p.wait_live = static_cast<int>((w[2] >> 16U) & 0xFFU);
    p.dora_plus_red = static_cast<int>((w[2] >> 24U) & 0xFFU);
    p.w3 = w[3];
    return p;
}

}  // namespace hydra3_tpu_tests::belief_search_host
