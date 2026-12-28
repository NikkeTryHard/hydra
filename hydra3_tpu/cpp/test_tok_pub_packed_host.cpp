// Pure-CPU bit-exact verification for Hydra3 v7.2 packed tok_pub wire (2,816 B/lane):
//   1. ABI size invariants + memset(0) cleared lane -> exact all-zero [39, 128].
//   2. Exhaustive 0-ULP arithmetic/LUT domains: div7, rec18, div3, TurnLut[0..31],
//      StepLut[0..255], col63 (0..136 x 1..136), col108, col104, and s3_zero_suited_green.
//   3. Extreme corner states: 13-wait Kokushi, 9-wait Chuuren, 4-kan, South-4/West/Oorasu,
//      public_view, terminal, v8 tok_ext, and V72SharedForV73 parity.
//   4. 10,000+ real simulated game states asserting 0 bit mismatches across >= 49,920,000 BF16s.

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "mahcu/tables_io.hpp"
#include "mahcu_tpu_wire_packed.hpp"

using namespace hydra3::tpu_host;

namespace {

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

struct ParityOpts {
    bool public_view = false;
    bool check_v8_ext = false;
    bool check_v73_shared = false;
    bool check_s3_green = false;
    const char* tag = "parity";
};

struct ParityStats {
    int max_dama_slots = 0;
    int dama_active_states = 0;
    u64 last_best_disc_mask = 0ULL;
};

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

void test_1_memset_zero() {
    u32 zero_tile[kTokTileU32Words];
    u16 zero_meta[kTokMetaU16Elems];
    std::memset(zero_tile, 0, sizeof(zero_tile));
    std::memset(zero_meta, 0, sizeof(zero_meta));
    for (const bool s3_green : {false, true}) {
        u16 out[kTpuTokenFloatsV72];
        std::memset(out, 0xA5, sizeof(out));
        unpack_actor_tokens_v72_packed_ref(zero_tile, zero_meta, out, s3_green);
        for (int i = 0; i < kTpuTokenFloatsV72; ++i) {
            req(out[i] == kBf16Zero, "memset(0) packed lane must unpack to exact all-zero");
        }
    }
    std::printf("[TEST 1] ABI & memset(0) cleared lane -> exact all-zero [39, 128] OK\n");
}

void test_2_exhaustive_domains() {
    using token_wire_detail::float_to_bfloat16_bits;
    using v71_detail::clampf;
    using v71_detail::fdiv_exact;
    using v71_detail::fmin_f32;

    u32 tile[kTokTileU32Words];
    u16 meta[kTokMetaU16Elems];
    u16 out[kTpuTokenFloatsV72];
    std::memset(meta, 0, sizeof(meta));

    // div7 across 0..7 via cols {18, 19, 20, 21}.
    std::memset(tile, 0, sizeof(tile));
    for (int k = 0; k <= 7; ++k) {
        const u32 ku = static_cast<u32>(k);
        tile[tok_tile_word_index(0, k)] = 1U | (ku << 12U);
        tile[tok_tile_word_index(2, k)] = (ku << 15U) | (ku << 18U) | (ku << 21U);
    }
    unpack_actor_tokens_v72_packed_ref(tile, meta, out, false);
    for (int k = 0; k <= 7; ++k) {
        const u16 exp = float_to_bfloat16_bits(fdiv_exact(static_cast<float>(k), 7.0F));
        for (const int col : {18, 19, 20, 21}) {
            req(out[k * kTpuTokenWidthV72 + col] == exp, "div7 0-ULP mismatch");
        }
    }

    // rec18 across fs in 0..23 via cols {67, 68, 69, 80, 82, 84}.
    std::memset(tile, 0, sizeof(tile));
    for (int fs = 0; fs <= 23; ++fs) {
        const u32 k = static_cast<u32>(clamp_int(18 - fs, 0, 18));
        tile[tok_tile_word_index(0, fs)] = 1U;
        tile[tok_tile_word_index(5, fs)] =
            k | (k << 5U) | (k << 10U) | (k << 15U) | (k << 20U) | (k << 25U);
    }
    unpack_actor_tokens_v72_packed_ref(tile, meta, out, false);
    for (int fs = 0; fs <= 23; ++fs) {
        const u16 exp =
            float_to_bfloat16_bits(clampf(1.0F - static_cast<float>(fs) / 18.0F, 0.0F, 1.0F));
        for (const int col : {67, 68, 69, 80, 82, 84}) {
            req(out[fs * kTpuTokenWidthV72 + col] == exp, "rec18 0-ULP mismatch");
        }
    }

    // div3 across 0..3 via cols {103, 120}.
    std::memset(tile, 0, sizeof(tile));
    for (int k = 0; k <= 3; ++k) {
        const u32 ku = static_cast<u32>(k);
        tile[tok_tile_word_index(0, k)] = 1U;
        tile[tok_tile_word_index(3, k)] = ku << 27U;
        tile[tok_tile_word_index(5, k)] = ku << 30U;
    }
    unpack_actor_tokens_v72_packed_ref(tile, meta, out, false);
    for (int k = 0; k <= 3; ++k) {
        const u16 exp = float_to_bfloat16_bits(fdiv_exact(static_cast<float>(k), 3.0F));
        req(out[k * kTpuTokenWidthV72 + 103] == exp, "div3 col103 0-ULP mismatch");
        req(out[k * kTpuTokenWidthV72 + 120] == exp, "div3 col120 0-ULP mismatch");
    }

    // TurnLut[0..31] + absent code 0 via cols {30, 31, 36, 37, 42, 43, 61}.
    std::memset(tile, 0, sizeof(tile));
    for (int code = 0; code <= 32; ++code) {
        const u32 cu = static_cast<u32>(code);
        tile[tok_tile_word_index(0, code)] = 1U;
        tile[tok_tile_word_index(6, code)] =
            cu | (cu << 6U) | (cu << 12U) | (cu << 18U) | (cu << 24U);
        tile[tok_tile_word_index(7, code)] = cu | (cu << 6U);
    }
    unpack_actor_tokens_v72_packed_ref(tile, meta, out, false);
    for (int code = 0; code <= 32; ++code) {
        const u16 exp = (code == 0) ? kBf16Zero : kRecencyTurnLut[code - 1];
        for (const int col : {30, 31, 36, 37, 42, 43, 61}) {
            req(out[code * kTpuTokenWidthV72 + col] == exp, "TurnLut binary-exp 0-ULP mismatch");
        }
    }

    // StepLut[0..255] + absent code 0 via col 60 (batched in chunks of 34 rows).
    for (int base = 0; base <= 256; base += kTileTypes) {
        std::memset(tile, 0, sizeof(tile));
        const int n = std::min(kTileTypes, 257 - base);
        for (int r = 0; r < n; ++r) {
            tile[tok_tile_word_index(0, r)] = 1U;
            tile[tok_tile_word_index(7, r)] = static_cast<u32>(base + r) << 12U;
        }
        unpack_actor_tokens_v72_packed_ref(tile, meta, out, false);
        for (int r = 0; r < n; ++r) {
            const int code = base + r;
            const u16 exp = (code == 0) ? kBf16Zero : kRecencyStepLut[code - 1];
            req(out[r * kTpuTokenWidthV72 + 60] == exp, "StepLut binary-exp 0-ULP mismatch");
        }
    }

    // col63 exhaustive across u in 0..136 x du in 1..136 (18,632 pairs) + col24/col106.
    for (int du = 1; du <= 136; ++du) {
        const u32 inv_du_bits = std::bit_cast<u32>(1.0F / static_cast<float>(du));
        for (int ubase = 0; ubase <= 136; ubase += kTileTypes) {
            std::memset(tile, 0, sizeof(tile));
            tile[kTokTileS2Offset + kTokTileS2InvDuOff] = inv_du_bits;
            const int n = std::min(kTileTypes, 137 - ubase);
            for (int r = 0; r < n; ++r) {
                tile[tok_tile_word_index(0, r)] = 1U | (static_cast<u32>(ubase + r) << 4U);
            }
            unpack_actor_tokens_v72_packed_ref(tile, meta, out, false);
            for (int r = 0; r < n; ++r) {
                const float uf = static_cast<float>(ubase + r);
                const u16 exp63 =
                    float_to_bfloat16_bits(fmin_f32(1.5F, fdiv_exact(uf, static_cast<float>(du))));
                const u16 exp24 = float_to_bfloat16_bits(fmin_f32(1.5F, uf * (1.0F / 32.0F)));
                const u16 exp106 = float_to_bfloat16_bits(fmin_f32(1.0F, uf * (1.0F / 32.0F)));
                req(out[r * kTpuTokenWidthV72 + 63] == exp63, "col63 0-ULP mismatch");
                req(out[r * kTpuTokenWidthV72 + 24] == exp24, "col24 0-ULP mismatch");
                req(out[r * kTpuTokenWidthV72 + 106] == exp106, "col106 0-ULP mismatch");
            }
        }
    }

    // col108 across all 5 codes 0..4 + col104 derived truth table.
    std::memset(tile, 0, sizeof(tile));
    const float exp108[5] = {0.0F, 0.15F, 0.25F, 0.5F, 1.0F};
    for (int k = 0; k < 5; ++k) {
        tile[tok_tile_word_index(0, k)] = 1U;
        tile[tok_tile_word_index(7, k)] = static_cast<u32>(k) << 21U;
    }
    unpack_actor_tokens_v72_packed_ref(tile, meta, out, false);
    for (int k = 0; k < 5; ++k) {
        req(out[k * kTpuTokenWidthV72 + 108] == float_to_bfloat16_bits(exp108[k]),
            "col108 0-ULP mismatch");
    }
    for (int c16 = 0; c16 <= 1; ++c16) {
        for (int seen = 0; seen <= 4; ++seen) {
            for (const int uke : {0, 1, 48}) {
                std::memset(tile, 0, sizeof(tile));
                for (int c18 = 0; c18 <= 7; ++c18) {
                    tile[tok_tile_word_index(0, c18)] = 1U | (static_cast<u32>(seen) << 1U) |
                        (static_cast<u32>(uke) << 4U) | (static_cast<u32>(c18) << 12U) |
                        (static_cast<u32>(c16) << 15U);
                }
                unpack_actor_tokens_v72_packed_ref(tile, meta, out, false);
                for (int c18 = 0; c18 <= 7; ++c18) {
                    const float ev = (c16 != 0 && seen < 4)
                        ? 1.0F
                        : ((uke > 0 && c18 == 7) ? 1.0F : ((uke > 0 && c18 == 6) ? 0.5F : 0.0F));
                    req(out[c18 * kTpuTokenWidthV72 + 104] == float_to_bfloat16_bits(ev),
                        "col104 derived formula mismatch");
                }
            }
        }
    }
    std::printf(
        "[TEST 2] Exhaustive domains (div7, rec18, div3, TurnLut[0..31], StepLut[0..255], "
        "col63 137x136, col108, col104) 0-ULP OK\n"
    );
}

void test_3_extreme_corner_states(const Tables& tables) {
    EngineConfig cfg{};
    cfg.rules.enable_west_round = true;
    cfg.rules.enable_agariyame = true;
    cfg.rules.enable_kiriage_mangan = true;
    cfg.rules.enable_tobi = true;
    V72EncodeMeta meta{};
    meta.lambda_id = 2;
    meta.lambda_val = 8.5F;
    ParityStats stats{};

    auto make_base = [&](u64 seed) -> State {
        State st{};
        u32 deal = 0U;
        reset_with_seed(tables, st, seed, deal, cfg);
        return st;
    };

    // 3a. 13-wait Kokushi Musou (13 sparse Dama slots) + 14-tile discard.
    {
        State st = make_base(1001ULL);
        const int p = static_cast<int>(st.current_player);
        set_hand_37(st, p, {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33});
        std::memset(st.legal_action_mask, 0, sizeof(st.legal_action_mask));
        st.legal_action_mask[kActionPass] = 1U;
        st.round.target = 0;
        st.round.last_player = static_cast<i8>((p + 3) & 3);
        verify_parity(tables, st, cfg.rules, meta, {false, true, true, true, "kokushi_13w"}, stats);
        req(stats.max_dama_slots >= 13, "expected 13 dama slots on 13-wait Kokushi");

        set_hand_37(st, p, {0, 0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33});
        std::memset(st.legal_action_mask, 0, sizeof(st.legal_action_mask));
        for (const int t : {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33}) {
            st.legal_action_mask[t] = 1U;
        }
        st.legal_action_mask[kActionRiichi] = 1U;
        st.round.target = -1;
        verify_parity(tables, st, cfg.rules, meta, {false, true, true, true, "kokushi_14d"}, stats);
    }

    // 3b. 9-wait Chuuren Poutou (9 sparse Dama slots) + 14-tile discard.
    {
        State st = make_base(1002ULL);
        const int p = static_cast<int>(st.current_player);
        set_hand_37(st, p, {0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8});
        std::memset(st.legal_action_mask, 0, sizeof(st.legal_action_mask));
        st.legal_action_mask[kActionPass] = 1U;
        st.round.target = 10;
        st.round.last_player = static_cast<i8>((p + 3) & 3);
        verify_parity(tables, st, cfg.rules, meta, {false, true, true, true, "chuuren_9w"}, stats);

        set_hand_37(st, p, {0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 27});
        std::memset(st.legal_action_mask, 0, sizeof(st.legal_action_mask));
        for (int t = 0; t <= 8; ++t) {
            st.legal_action_mask[t] = 1U;
        }
        st.legal_action_mask[27] = 1U;
        st.round.target = -1;
        verify_parity(tables, st, cfg.rules, meta, {false, true, true, true, "chuuren_14d"}, stats);
    }

    // 3c. 4-kan (5 dora indicators) + South-4/Oorasu col120 in {1/3, 2/3, 3/3} + public + terminal.
    {
        State st = make_base(1003ULL);
        const int p = static_cast<int>(st.current_player);
        st.round.round = 7;
        st.round.n_kan_doras = 4;
        st.round.dora_indicators[0] = 0;
        st.round.dora_indicators[1] = 0;
        st.round.dora_indicators[2] = 0;
        st.round.dora_indicators[3] = 0;
        st.round.dora_indicators[4] = 34;
        st.players.n_kan[p] = 2;
        st.players.n_kan[(p + 1) & 3] = 2;
        set_hand_37(st, p, {1, 2, 3, 4, 5, 6, 10, 11, 12, 19, 19, 22, 23, 27});
        std::memset(st.legal_action_mask, 0, sizeof(st.legal_action_mask));
        for (int f = 0; f < kTileTypes; ++f) {
            if (st.players.hand[p][f] > 0 && f != 27) {
                st.legal_action_mask[f] = 1U;
            }
        }
        const i32 score_cases[3][4] = {
            {250, 245, 230, 220},
            {250, 245, 244, 220},
            {250, 245, 244, 243},
        };
        for (const auto& sc : score_cases) {
            for (int r = 0; r < 4; ++r) {
                st.round.score[(p + r) & 3] = sc[r];
            }
            verify_parity(
                tables,
                st,
                cfg.rules,
                meta,
                {false, true, true, true, "4kan_oorasu"},
                stats
            );
        }
        verify_parity(tables, st, cfg.rules, meta, {true, true, true, true, "4kan_pub"}, stats);
        st.round.round = 8;
        st.terminated = 1;
        verify_parity(tables, st, cfg.rules, meta, {false, true, true, true, "west_term"}, stats);
    }
    std::printf(
        "[TEST 3] Extreme corners (Kokushi-13, Chuuren-9, 4-kan, Oorasu, West, public, terminal) "
        "OK (max_dama_slots=%d)\n",
        stats.max_dama_slots
    );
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

void test_4_simulated_10k_states(const Tables& tables) {
    constexpr int kTargetStates = 10000;
    int total_states = 0;
    int discard_states = 0;
    int claim_states = 0;
    int riichi_states = 0;
    int open_meld_states = 0;
    int south4_or_west_states = 0;
    ParityStats stats{};

    u64 next_seed = 2026122801ULL;
    WallRng act_rng = dealer_rng_init(0xA5A5123456789ABCULL);

    while (total_states < kTargetStates) {
        const u64 game_seed = next_seed++;
        EngineConfig cfg{};
        cfg.rules.enable_west_round = true;
        cfg.rules.enable_agariyame = (game_seed & 1ULL) == 0ULL;
        cfg.rules.enable_kiriage_mangan = (game_seed & 2ULL) == 0ULL;
        cfg.rules.enable_tobi = (game_seed & 4ULL) == 0ULL;
        V72EncodeMeta meta{};
        meta.lambda_id = static_cast<int>(game_seed % kLambdaChoicesV72);
        meta.lambda_val = 4.0F + static_cast<float>(game_seed % 11ULL);

        State st{};
        u32 deal = 0U;
        reset_with_seed(tables, st, game_seed, deal, cfg);

        for (int step_i = 0; total_states < kTargetStates && step_i < 4000; ++step_i) {
            const bool is_disc =
                token_wire_detail::any_action_legal(st, 0, kTileTypesWithRed - 1) ||
                st.legal_action_mask[kActionTsumogiri] != 0U;
            discard_states += is_disc ? 1 : 0;
            claim_states += is_disc ? 0 : 1;
            bool any_r = false;
            bool any_m = false;
            for (int p = 0; p < kPlayers; ++p) {
                any_r = any_r || (st.players.riichi[p] != 0);
                any_m = any_m || (st.players.meld_counts[p] > 0);
            }
            riichi_states += any_r ? 1 : 0;
            open_meld_states += any_m ? 1 : 0;
            south4_or_west_states += (st.round.round >= 7) ? 1 : 0;

            const ParityOpts opts{
                false,
                (total_states % 10) == 0,
                (total_states % 10) == 5,
                (total_states % 50) == 0,
                "sim10k",
            };
            verify_parity(tables, st, cfg.rules, meta, opts, stats);
            if ((total_states % 20) == 0) {
                const ParityOpts pub_opts{true, false, false, false, "sim10k_pub"};
                verify_parity(tables, st, cfg.rules, meta, pub_opts, stats);
            }
            ++total_states;
            if (st.terminated != 0 || st.truncated != 0) {
                break;
            }
            step_with_seed(
                tables,
                st,
                pick_diverse_action(st, stats.last_best_disc_mask, act_rng),
                game_seed,
                deal,
                cfg
            );
        }
    }

    const std::uint64_t total_bf16 =
        static_cast<std::uint64_t>(total_states) * static_cast<std::uint64_t>(kTpuTokenFloatsV72);
    std::printf(
        "[TEST 4] Simulated %d states (%llu BF16 elems): 0 mismatches! "
        "(disc=%d claim=%d riichi=%d meld=%d dama=%d max_dama=%d s4_west=%d)\n",
        total_states,
        static_cast<unsigned long long>(total_bf16),
        discard_states,
        claim_states,
        riichi_states,
        open_meld_states,
        stats.dama_active_states,
        stats.max_dama_slots,
        south4_or_west_states
    );
    req(discard_states > 0 && claim_states > 0 && riichi_states > 0 && open_meld_states > 0 &&
            stats.dama_active_states > 0 && south4_or_west_states > 0,
        "simulation must exercise discard, claim, riichi, melds, dama, and south4/west");
}

}  // namespace

int main(int argc, char** argv) {
    const std::string tables_dir = resolve_tables_dir(argc, argv);
    TableSet tset;
    std::string err;
    if (!load_tables(tables_dir, tset, err)) {
        std::fprintf(stderr, "FAIL: load_tables(%s): %s\n", tables_dir.c_str(), err.c_str());
        return 1;
    }

    test_1_memset_zero();
    test_2_exhaustive_domains();
    test_3_extreme_corner_states(tset.view);
    test_4_simulated_10k_states(tset.view);
    std::printf("ALL TOK_PUB_PACKED HOST TESTS PASSED!\n");
    return 0;
}
