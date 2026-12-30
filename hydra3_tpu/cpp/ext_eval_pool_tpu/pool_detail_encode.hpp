#pragma once

namespace hydra3::tpu_ext {
namespace ext_pool_detail {
inline void encode_v72_single_slot(
    const mahcu::Tables& tables,
    const mahcu::State& st,
    const mahcu::RuleConfig& rules,
    const mahcu::V72EncodeMeta& meta,
    mahcu::u16* tok_pad128_dst,
    mahcu::u32* events_dst,
    mahcu::i32* event_len_dst,
    mahcu::i8* desc_bk_dst,
    std::int32_t* cand_actions_dst,
    mahcu::i32* legal_count_dst,
    int wire_version = mahcu::kWireVersionV72,
    mahcu::u16* tok_ext_dst = nullptr,
    mahcu::u16* cand_feat_dst = nullptr,
    std::atomic<std::uint64_t>* cand_overflow_out = nullptr
) noexcept {
    static_assert(
        kTpuTokenWidthV72 == 128 && kTpuTokenFloatsV72 == 39 * 128,
        "encode_v72_single_slot expects 128-wide v7.2 public wire"
    );
    mahcu::ShantenOutV71 sh{};
    const bool is_v73 = (wire_version == mahcu::kWireVersionV73);
    const bool is_v8 = (wire_version == hydra3::tpu_host::kTpuWireVersionV8);
    hydra3::tpu_host::V72SharedForV73 v73_shared{};
    hydra3::tpu_host::V72SharedForV73* v73_shared_ptr = is_v73 ? &v73_shared : nullptr;
    mahcu::u16* v8_ext_dst = is_v8 ? tok_ext_dst : nullptr;
    hydra3::tpu_host::encode_actor_tokens_v72_fast(
        tables,
        st,
        rules,
        meta,
        false,
        tok_pad128_dst,
        &sh,
        v73_shared_ptr,
        v8_ext_dst
    );

    int ev_len = 0;
    if (is_v73) {
        mahcu::PublicEventV72 ev_tmp[mahcu::kMaxEventsV73];
        ev_len = mahcu::encode_public_events_v73(st, ev_tmp);
        for (int i = 0; i < ev_len; ++i) {
            mahcu::u32 bits = 0U;
            std::memcpy(&bits, &ev_tmp[i], sizeof(mahcu::u32));
            events_dst[i] = bits;
        }
        if (ev_len < mahcu::kMaxEventsV73) {
            std::memset(
                events_dst + ev_len,
                0,
                static_cast<std::size_t>(mahcu::kMaxEventsV73 - ev_len) * sizeof(mahcu::u32)
            );
        }
    } else {
        mahcu::PublicEventV72 ev_tmp[mahcu::kMaxEventsV72];
        ev_len = mahcu::encode_public_events_v72(st, ev_tmp);
        for (int i = 0; i < ev_len; ++i) {
            mahcu::u32 bits = 0U;
            std::memcpy(&bits, &ev_tmp[i], sizeof(mahcu::u32));
            events_dst[i] = bits;
        }
        if (ev_len < mahcu::kMaxEventsV72) {
            std::memset(
                events_dst + ev_len,
                0,
                static_cast<std::size_t>(mahcu::kMaxEventsV72 - ev_len) * sizeof(mahcu::u32)
            );
        }
    }
    *event_len_dst = static_cast<mahcu::i32>(ev_len);

    mahcu::i8 d_tmp[mahcu::kNumActionsV71 * 16];
    const int raw_lc =
        mahcu::encode_action_descriptors_v71(st, sh.riichi_tenpai_mask, nullptr, d_tmp);
    if (raw_lc > kExtV72MaxCands && cand_overflow_out != nullptr) {
        cand_overflow_out->fetch_add(1ULL, std::memory_order_release);
    }
    const int lc = std::clamp(raw_lc, 0, kExtV72MaxCands);
    *legal_count_dst = static_cast<mahcu::i32>(lc);
    if (lc > 0) {
        std::memcpy(desc_bk_dst, d_tmp, static_cast<std::size_t>(lc) * 16U);
    }
    if (lc < kExtV72MaxCands) {
        std::memset(
            desc_bk_dst + static_cast<std::size_t>(lc) * 16U,
            0,
            static_cast<std::size_t>(kExtV72MaxCands - lc) * 16U
        );
    }
    if (is_v73) {
        hydra3::tpu_host::encode_v73_ext_and_cand_feat(
            tables,
            st,
            rules,
            meta,
            sh,
            desc_bk_dst,
            lc,
            ev_len,
            false,
            tok_ext_dst,
            cand_feat_dst,
            v73_shared_ptr
        );
    }
    for (int i = 0; i < lc; ++i) {
        cand_actions_dst[i] = static_cast<std::int32_t>(static_cast<mahcu::u8>(d_tmp[i * 16]));
    }
    for (int i = lc; i < kExtV72MaxCands; ++i) {
        cand_actions_dst[i] = -1;
    }
}

inline void pad_v72_tail(
    int n_active,
    int b_pad,
    mahcu::u16* tok_pad128,
    mahcu::u32* events_u32,
    mahcu::i32* event_lens,
    mahcu::i8* desc_bk,
    mahcu::i32* legal_counts,
    int wire_version = mahcu::kWireVersionV72,
    mahcu::u16* tok_ext = nullptr,
    mahcu::u16* cand_feat = nullptr,
    int max_events_override = -1
) noexcept {
    if (b_pad <= n_active) {
        return;
    }
    const std::size_t off = static_cast<std::size_t>(std::max(0, n_active));
    const std::size_t tail = static_cast<std::size_t>(b_pad) - off;
    const std::size_t evu = static_cast<std::size_t>(
        (max_events_override > 0) ? max_events_override
                                  : hydra3::tpu_host::max_events_for_wire(wire_version)
    );
    std::memset(tok_pad128 + off * 39U * 128U, 0, tail * 39U * 128U * sizeof(mahcu::u16));
    if (tok_ext != nullptr) {
        std::memset(
            tok_ext + off * static_cast<std::size_t>(hydra3::tpu_host::kTpuTokExtFloatsV73),
            0,
            tail * static_cast<std::size_t>(hydra3::tpu_host::kTpuTokExtFloatsV73) *
                sizeof(mahcu::u16)
        );
    }
    if (cand_feat != nullptr) {
        std::memset(
            cand_feat + off * static_cast<std::size_t>(hydra3::tpu_host::kTpuCandFeatFloatsV73),
            0,
            tail * static_cast<std::size_t>(hydra3::tpu_host::kTpuCandFeatFloatsV73) *
                sizeof(mahcu::u16)
        );
    }
    std::memset(events_u32 + off * evu, 0, tail * evu * sizeof(mahcu::u32));
    std::memset(event_lens + off, 0, tail * sizeof(mahcu::i32));
    std::memset(desc_bk + off * 32U * 16U, 0, tail * 32U * 16U);
    std::fill_n(legal_counts + off, tail, static_cast<mahcu::i32>(1));
}

inline void pad_mortal_tail(
    int n_active,
    int b_pad,
    float* obs_nlc,
    std::uint8_t* mask46
) noexcept {
    if (b_pad <= n_active) {
        return;
    }
    const std::size_t off = static_cast<std::size_t>(std::max(0, n_active));
    const std::size_t tail = static_cast<std::size_t>(b_pad) - off;
    std::memset(
        obs_nlc + off * static_cast<std::size_t>(kMortalObsFloats),
        0,
        tail * static_cast<std::size_t>(kMortalObsFloats) * sizeof(float)
    );
    std::uint8_t* m_ptr = mask46 + off * static_cast<std::size_t>(kMortalActSpace);
    std::memset(m_ptr, 0, tail * static_cast<std::size_t>(kMortalActSpace));
    for (std::size_t i = 0U; i < tail; ++i) {
        m_ptr[i * static_cast<std::size_t>(kMortalActSpace) + 45U] = 1U;
    }
}

inline void pad_mortal_packed_tail(
    int n_active,
    int b_pad,
    std::uint32_t* obs_bin,
    float* obs_cont,
    std::uint8_t* mask46
) noexcept {
    if (b_pad <= n_active) {
        return;
    }
    const std::size_t off = static_cast<std::size_t>(std::max(0, n_active));
    const std::size_t tail = static_cast<std::size_t>(b_pad) - off;
    std::memset(
        obs_bin + off * static_cast<std::size_t>(kMortalPackedBinU32s),
        0,
        tail * static_cast<std::size_t>(kMortalPackedBinU32s) * sizeof(std::uint32_t)
    );
    std::memset(
        obs_cont + off * static_cast<std::size_t>(kMortalPackedContFloats),
        0,
        tail * static_cast<std::size_t>(kMortalPackedContFloats) * sizeof(float)
    );
    std::uint8_t* m_ptr = mask46 + off * static_cast<std::size_t>(kMortalActSpace);
    std::memset(m_ptr, 0, tail * static_cast<std::size_t>(kMortalActSpace));
    for (std::size_t i = 0U; i < tail; ++i) {
        m_ptr[i * static_cast<std::size_t>(kMortalActSpace) + 45U] = 1U;
    }
}

// Bit-exact match for Python `_pack_v71_cands_4words_u32`: packs one slot's [40, 16] i8
// descriptors + valid bit into the [4, b_opp, 40] uint32 planar layout (plane_stride = b_opp * 40).
inline void pack_v71_cand_words_u32_slot(
    const mahcu::i8* cands_i8_40x16,
    int n_legal,
    std::size_t slot,
    std::size_t plane_stride,
    std::uint32_t* out_words_4xBx40
) noexcept {
    constexpr std::size_t kCands = static_cast<std::size_t>(kV71MaxLegalCands);
    const std::size_t base = slot * kCands;
    std::uint32_t* w0_dst = out_words_4xBx40 + base;
    std::uint32_t* w1_dst = w0_dst + plane_stride;
    std::uint32_t* w2_dst = w1_dst + plane_stride;
    std::uint32_t* w3_dst = w2_dst + plane_stride;

    auto pack_byte = [](mahcu::i8 v) noexcept -> std::uint32_t {
        const int clamped = std::clamp(static_cast<int>(v), -1, 63);
        return static_cast<std::uint32_t>(
            static_cast<std::uint8_t>(static_cast<std::int8_t>(clamped))
        );
    };

    for (int k = 0; k < kV71MaxLegalCands; ++k) {
        const mahcu::i8* row =
            cands_i8_40x16 + static_cast<std::size_t>(k) * static_cast<std::size_t>(kV71CandWidth);
        const std::uint32_t valid_bit = (k < n_legal) ? 1U : 0U;
        const auto ku = static_cast<std::size_t>(k);
        w0_dst[ku] = valid_bit | (pack_byte(row[1]) << 8U) | (pack_byte(row[2]) << 16U) |
            (pack_byte(row[3]) << 24U);
        w1_dst[ku] = pack_byte(row[4]) | (pack_byte(row[5]) << 8U) | (pack_byte(row[6]) << 16U) |
            (pack_byte(row[7]) << 24U);
        w2_dst[ku] = pack_byte(row[8]) | (pack_byte(row[9]) << 8U) | (pack_byte(row[10]) << 16U) |
            (pack_byte(row[11]) << 24U);
        w3_dst[ku] = pack_byte(row[12]) | (pack_byte(row[13]) << 8U) | (pack_byte(row[14]) << 16U) |
            (pack_byte(row[15]) << 24U);
    }
}

inline void pad_v71_cand_words_u32_tail(
    int n_active,
    int b_pad,
    std::uint32_t* out_words_4xBx40
) noexcept {
    if (b_pad <= n_active || out_words_4xBx40 == nullptr) {
        return;
    }
    constexpr std::size_t kCands = static_cast<std::size_t>(kV71MaxLegalCands);
    const std::size_t start = static_cast<std::size_t>(std::max(0, n_active));
    const std::size_t tail = static_cast<std::size_t>(b_pad) - start;
    const std::size_t plane_stride = static_cast<std::size_t>(b_pad) * kCands;
    const std::size_t tail_off = start * kCands;
    const std::size_t tail_bytes = tail * kCands * sizeof(std::uint32_t);
    for (std::size_t p = 0U; p < 4U; ++p) {
        std::memset(out_words_4xBx40 + p * plane_stride + tail_off, 0, tail_bytes);
    }
}
}  // namespace ext_pool_detail
}  // namespace hydra3::tpu_ext
