#include "tests/tok_pub_packed_host/host_tests.hpp"

namespace hydra3_tpu_tests::tok_pub_packed_host {

void req(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

std::string resolve_tables_dir(int argc, char** argv) {
    if (argc > 1) {
        return argv[1];
    }
    const char* candidates[] = {
        "mahcu/assets",
        "../mahcu/assets",
        "../../mahcu/assets",
        "../../../mahcu/assets",
    };
    for (const char* dir : candidates) {
        if (std::filesystem::exists(std::string(dir) + "/hand_cache.bin")) {
            return dir;
        }
    }
    return "mahcu/assets";
}

void set_hand_37(State& st, int seat, const std::vector<int>& tiles) noexcept {
    i8 h37[kTileTypesWithRed] = {};
    for (const int t : tiles) {
        ++h37[t];
    }
    set_player_hand(st.players, seat, h37);
}

void verify_parity(
    const Tables& tables,
    const State& st,
    const RuleConfig& rules,
    const V72EncodeMeta& meta,
    const ParityOpts& opts,
    ParityStats& stats
) {
    u16 ref_bf16[kTpuTokenFloatsV72];
    u16 ref_ext[kTpuTokExtFloatsV8];
    ShantenOutV71 ref_sh{};
    V72SharedForV73 ref_v73{};
    encode_actor_tokens_v72_fast(
        tables,
        st,
        rules,
        meta,
        opts.public_view,
        ref_bf16,
        &ref_sh,
        opts.check_v73_shared ? &ref_v73 : nullptr,
        opts.check_v8_ext ? ref_ext : nullptr
    );

    u32 packed_tile[kTokTileU32Words];
    u16 packed_meta[kTokMetaU16Elems];
    u16 got_ext[kTpuTokExtFloatsV8];
    ShantenOutV71 got_sh{};
    V72SharedForV73 got_v73{};
    encode_actor_tokens_v72_packed(
        tables,
        st,
        rules,
        meta,
        opts.public_view,
        packed_tile,
        packed_meta,
        &got_sh,
        opts.check_v73_shared ? &got_v73 : nullptr,
        opts.check_v8_ext ? got_ext : nullptr
    );

    const u32* const s2 = packed_tile + kTokTileS2Offset;
    for (int i = 101; i <= 103; ++i) {
        req(s2[i] == 0U, "S2[101..103] must be strictly zero");
    }
    for (int i = 121; i <= 127; ++i) {
        req(s2[i] == 0U, "S2[121..127] must be strictly zero");
    }

    int used_dama = 0;
    bool seen_unused = false;
    u64 dama_seen_mask = 0ULL;
    for (int k = 0; k < kTokDamaMaxSlots; ++k) {
        const u32 id =
            (s2[kTokTileS2DamaRowIdsOff + (k >> 2)] >> static_cast<u32>((k & 3) * 8)) & 0xFFU;
        if (id == 0xFFU) {
            seen_unused = true;
            for (int blk = 0; blk < 5; ++blk) {
                req(s2[kTokTileS2DamaOff + blk * kTokTileS2DamaStride + k] == 0U,
                    "unused dama slot must be zero");
            }
        } else {
            req(!seen_unused, "dama slots must be tightly packed before 0xFF");
            req(id < static_cast<u32>(kTileTypes), "dama row id out of range 0..33");
            req(((dama_seen_mask >> id) & 1ULL) == 0ULL, "duplicate dama row id");
            dama_seen_mask |= 1ULL << id;
            ++used_dama;
        }
    }
    if (used_dama > 0) {
        ++stats.dama_active_states;
        stats.max_dama_slots = std::max(stats.max_dama_slots, used_dama);
    }

    u16 unpacked_bf16[kTpuTokenFloatsV72];
    unpack_actor_tokens_v72_packed_ref(packed_tile, packed_meta, unpacked_bf16, false);
    for (int r = 0; r < kTpuTokenCountV72; ++r) {
        for (int c = 0; c < kTpuTokenWidthV72; ++c) {
            const int idx = r * kTpuTokenWidthV72 + c;
            if (unpacked_bf16[idx] != ref_bf16[idx]) {
                std::fprintf(
                    stderr,
                    "FAIL [%s]: BF16 mismatch row=%d col=%d pub=%d ref=0x%04X got=0x%04X\n",
                    opts.tag,
                    r,
                    c,
                    opts.public_view ? 1 : 0,
                    static_cast<unsigned>(ref_bf16[idx]),
                    static_cast<unsigned>(unpacked_bf16[idx])
                );
                std::exit(1);
            }
        }
    }
    stats.last_best_disc_mask = 0ULL;
    for (int r = 0; r < kTileTypes; ++r) {
        if (ref_bf16[r * kTpuTokenWidthV72 + 22] != 0U) {
            stats.last_best_disc_mask |= 1ULL << r;
        }
        const u16 d112 = read_tok_packed_col112_bf16(packed_tile, r);
        req(d112 == ref_bf16[r * kTpuTokenWidthV72 + 112], "dense S2 col112 mismatch");
    }
    req(std::memcmp(&ref_sh, &got_sh, sizeof(ShantenOutV71)) == 0, "ShantenOutV71 mismatch");
    if (opts.check_v8_ext) {
        req(std::memcmp(ref_ext, got_ext, sizeof(ref_ext)) == 0, "v8 tok_ext mismatch");
    }
    if (opts.check_v73_shared) {
        req(std::memcmp(&ref_v73, &got_v73, sizeof(V72SharedForV73)) == 0,
            "V72SharedForV73 mismatch");
    }
    if (opts.check_s3_green) {
        u16 s3_bf16[kTpuTokenFloatsV72];
        unpack_actor_tokens_v72_packed_ref(packed_tile, packed_meta, s3_bf16, true);
        for (int r = 0; r < kTpuTokenCountV72; ++r) {
            for (int c = 0; c < kTpuTokenWidthV72; ++c) {
                const int idx = r * kTpuTokenWidthV72 + c;
                const u16 exp = (r < 27 && c == 95) ? kBf16Zero : ref_bf16[idx];
                req(s3_bf16[idx] == exp, "s3_zero_suited_green unpack mismatch");
            }
        }
    }
}

int pick_diverse_action(const State& st, u64 best_disc_mask, WallRng& rng) noexcept {
    if (st.legal_action_mask[kActionTsumo] != 0U && rng_below(rng, 4U) != 0U) {
        return kActionTsumo;
    }
    if (st.legal_action_mask[kActionRon] != 0U && rng_below(rng, 4U) != 0U) {
        return kActionRon;
    }
    if (st.legal_action_mask[kActionRiichi] != 0U) {
        return kActionRiichi;
    }
    const bool closed_seat = (st.current_player & 1) == 0;
    if (!closed_seat && rng_below(rng, 2U) == 0U) {
        for (int a = kActionPon; a <= kActionChiRRed; ++a) {
            if (st.legal_action_mask[a] != 0U) {
                return a;
            }
        }
        for (int a = kTileTypesWithRed; a < kActionTsumogiri; ++a) {
            if (st.legal_action_mask[a] != 0U) {
                return a;
            }
        }
    }
    if (closed_seat && st.legal_action_mask[kActionPass] != 0U) {
        return kActionPass;
    }
    if (closed_seat && best_disc_mask != 0ULL) {
        for (int a = 0; a < kTileTypesWithRed; ++a) {
            if (st.legal_action_mask[a] == 0U) {
                continue;
            }
            const int f = (a >= kTileTypes) ? ((a - kTileTypes) * 9 + 4) : a;
            if (((best_disc_mask >> f) & 1ULL) != 0ULL) {
                return a;
            }
        }
    }
    return choose_self_play_action(st, rng);
}

}  // namespace hydra3_tpu_tests::tok_pub_packed_host
