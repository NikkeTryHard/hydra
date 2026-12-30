#pragma once

#include "worlds_dealin.hpp"

namespace hydra3::tpu_host {

struct FlatBootLayout {
    int bsz = 0;
    int wire_version = kWireVersionV72;
    int max_events = kMaxEventsV72;
    bool packed_tok_pub = false;
    SliceU32 tok_pub_u16;
    SliceU32 tok_meta_u16;
    SliceU32 priv_extra_u16;
    SliceU32 tok_ext_u16;
    SliceU32 tok_tile_u32;
    SliceU32 ev_u32;
    SliceU32 meta_i32;  // [0..bsz): event_lens, [bsz..2*bsz): rel_hero
    std::size_t total_words = 0;

    [[nodiscard]] std::size_t split_tail_u32() const noexcept {
        return packed_tok_pub ? tok_tile_u32.start : ev_u32.start;
    }
};

inline FlatBootLayout compute_flat_boot_layout(
    int bsz,
    int wire_version = kWireVersionV72,
    bool packed_tok_pub = false
) {
    if (bsz <= 0) {
        throw std::invalid_argument("flat_boot_slices: bsz must be positive");
    }
    const int wv = validate_wire_version(wire_version);
    validate_packed_tok_pub(wv, packed_tok_pub);
    const int max_ev = max_events_for_wire(wv);
    FlatBootLayout L{};
    L.bsz = bsz;
    L.wire_version = wv;
    L.max_events = max_ev;
    L.packed_tok_pub = packed_tok_pub;
    const std::size_t bu = static_cast<std::size_t>(bsz);
    std::size_t cur = 0U;
    auto take = [&](std::size_t raw_words) -> SliceU32 {
        const std::size_t s = cur;
        const std::size_t e = cur + align128_u32(raw_words);
        cur = e;
        return SliceU32{s, e};
    };
    if (packed_tok_pub) {
        L.tok_pub_u16 = SliceU32{0U, 0U};
        L.tok_meta_u16 = take(bu * static_cast<std::size_t>(kTokMetaU32Words));
    } else {
        L.tok_pub_u16 = take(bu * 39U * 64U);
        L.tok_meta_u16 = SliceU32{0U, 0U};
    }
    L.priv_extra_u16 = take(bu * 39U * 8U);
    if (wire_has_tok_ext(wv)) {
        L.tok_ext_u16 = take(bu * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2));
    } else {
        L.tok_ext_u16 = SliceU32{cur, cur};
    }
    if (packed_tok_pub) {
        L.tok_tile_u32 = take(bu * static_cast<std::size_t>(kTokTileU32Words));
    } else {
        L.tok_tile_u32 = SliceU32{cur, cur};
    }
    L.ev_u32 = take(bu * static_cast<std::size_t>(max_ev));
    L.meta_i32 = take(2U * bu);
    L.total_words = cur;
    return L;
}

struct FlatBootBuffer {
    FlatBootLayout layout{};
    AlignedSlab<u32> flat_u32;

    void init(int bsz, int wire_version = kWireVersionV72, bool packed_tok_pub = false) {
        layout = compute_flat_boot_layout(bsz, wire_version, packed_tok_pub);
        flat_u32.allocate(layout.total_words);
    }
};

struct SearchSlotBank {
    int capacity = 512, active_pub_bucket = 512, n_lanes = 0, n_active = 0, priv_dirty_lanes = 0;
    int n_compacted = 0;
    int n_roots = 0;
    bool compact_mode = false;
    bool packed_tok_pub = false;
    int wire_version = kWireVersionV72;
    int max_events = kMaxEventsV72;
    std::vector<State> states;
    std::vector<u64> seeds;
    std::vector<u32> deals;
    std::vector<int> work_gids;
    std::vector<i32> root_active_cnt;
    std::vector<u8> root_done_emitted;
    std::vector<i32> newly_done_roots;
    FlatPartBuffer flat_pub;
    FlatPartBuffer* cur_pub_buf = nullptr;
    std::vector<std::unique_ptr<FlatPartBuffer>> bucket_pub_cache;
    std::vector<std::unique_ptr<FlatBootBuffer>> bucket_boot_cache;
    AlignedSlab<u16> tok_pub_u16, tok_meta_u16, priv_extra_u16, tok_ext_u16, cand_feat_u16;
    AlignedSlab<u32> tok_tile_u32, events_u32;
    AlignedSlab<i8> desc_bk;
    AlignedSlab<i32> event_lens, legal_counts, cand_action_id_bk, root_seat, actor_seat;
    AlignedSlab<i32> max_ply, ply_done, scratch_act_ids, active_orig_idx, lane_root_local;
    AlignedSlab<u8> active, latched, latched_term;
    AlignedSlab<float> leaf_util, leaf_util4, leaf_rank4;

    void bind_pub_layout(int eff_bucket) {
        if (eff_bucket <= 0 || eff_bucket > capacity) {
            throw std::out_of_range("SearchSlotBank::bind_pub_layout: bucket out of range");
        }
        active_pub_bucket = eff_bucket;
        cur_pub_buf = &flat_pub;
        compact_mode = false;
        flat_pub.layout = compute_flat_part_layout(eff_bucket, 0, wire_version, packed_tok_pub);
        const auto& L = flat_pub.layout;
        const auto bu = static_cast<std::size_t>(eff_bucket);
        const auto evu = static_cast<std::size_t>(max_events);
        u32* base = flat_pub.flat_u32.ptr;
        if (packed_tok_pub) {
            tok_pub_u16.reset();
            tok_meta_u16.alias(
                flat_pub.flat_u32.owner,
                reinterpret_cast<u16*>(base + L.maj_tok_meta_u16.start),
                bu * static_cast<std::size_t>(kTokMetaU16Elems)
            );
            tok_tile_u32.alias(
                flat_pub.flat_u32.owner,
                base + L.maj_tok_tile_u32.start,
                bu * static_cast<std::size_t>(kTokTileU32Words)
            );
        } else {
            tok_meta_u16.reset();
            tok_tile_u32.reset();
            tok_pub_u16.alias(
                flat_pub.flat_u32.owner,
                reinterpret_cast<u16*>(base + L.maj_tok_u16.start),
                bu * 39U * 128U
            );
        }
        const bool has_ext = wire_has_tok_ext(wire_version);
        const bool has_cf = wire_has_cand_feat(wire_version);
        if (has_ext) {
            tok_ext_u16.alias(
                flat_pub.flat_u32.owner,
                reinterpret_cast<u16*>(base + L.maj_tok_ext_u16.start),
                bu * static_cast<std::size_t>(kTpuTokExtFloatsV73)
            );
        } else {
            tok_ext_u16.reset();
        }
        if (has_cf) {
            cand_feat_u16.alias(
                flat_pub.flat_u32.owner,
                reinterpret_cast<u16*>(base + L.maj_cand_feat_u16.start),
                bu * static_cast<std::size_t>(kTpuCandFeatFloatsV73)
            );
        } else {
            cand_feat_u16.reset();
        }
        events_u32.alias(flat_pub.flat_u32.owner, base + L.maj_ev_u32.start, bu * evu);
        desc_bk.alias(
            flat_pub.flat_u32.owner,
            reinterpret_cast<i8*>(base + L.maj_desc_bk_i8.start),
            bu * 32U * 16U
        );
        event_lens
            .alias(flat_pub.flat_u32.owner, reinterpret_cast<i32*>(base + L.meta_i32.start), bu);
        legal_counts.alias(
            flat_pub.flat_u32.owner,
            reinterpret_cast<i32*>(base + L.meta_i32.start + bu),
            bu
        );
        auto zero_pad = [&](SliceU32 sl, std::size_t raw_words) noexcept {
            if (sl.start + raw_words < sl.end) {
                std::memset(
                    base + sl.start + raw_words,
                    0,
                    (sl.end - (sl.start + raw_words)) * sizeof(u32)
                );
            }
        };
        if (packed_tok_pub) {
            zero_pad(L.maj_tok_meta_u16, bu * static_cast<std::size_t>(kTokMetaU32Words));
            zero_pad(L.maj_tok_tile_u32, bu * static_cast<std::size_t>(kTokTileU32Words));
        } else {
            zero_pad(L.maj_tok_u16, bu * 39U * 64U);
        }
        if (has_ext) {
            zero_pad(L.maj_tok_ext_u16, bu * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2));
        }
        if (has_cf) {
            zero_pad(
                L.maj_cand_feat_u16,
                bu * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2)
            );
        }
        zero_pad(L.maj_ev_u32, bu * evu);
        zero_pad(L.maj_desc_bk_i8, bu * 32U * 4U);
        zero_pad(L.meta_i32, 2U * bu);
    }

    void init(int cap, int wv = kWireVersionV72, bool packed = false) {
        wire_version = validate_wire_version(wv);
        validate_packed_tok_pub(wire_version, packed);
        packed_tok_pub = packed;
        max_events = max_events_for_wire(wire_version);
        capacity = cap;
        n_lanes = 0;
        n_active = 0;
        n_compacted = 0;
        n_roots = 0;
        compact_mode = false;
        priv_dirty_lanes = 0;
        const auto cu = static_cast<std::size_t>(cap);
        states.resize(cu);
        seeds.assign(cu, 0ULL);
        deals.assign(cu, 0U);
        work_gids.resize(cu);
        root_active_cnt.clear();
        root_done_emitted.clear();
        newly_done_roots.clear();
        flat_pub.init(cap, 0, wire_version, packed_tok_pub);
        bucket_pub_cache.clear();
        bucket_boot_cache.clear();
        bind_pub_layout(cap);
        priv_extra_u16.allocate(cu * 39U * 16U);
        cand_action_id_bk.allocate(cu * 32U);
        root_seat.allocate(cu);
        actor_seat.allocate(cu);
        max_ply.allocate(cu);
        ply_done.allocate(cu);
        scratch_act_ids.allocate(cu);
        active_orig_idx.allocate(cu);
        lane_root_local.allocate(cu);
        std::fill_n(lane_root_local.ptr, cu, -1);
        active.allocate(cu);
        latched.allocate(cu);
        latched_term.allocate(cu);
        leaf_util.allocate(cu);
        leaf_util4.allocate(cu * 4U);
        leaf_rank4.allocate(cu * 4U);
    }

    FlatPartBuffer& get_bucket_pub_buf(int bucket) {
        for (auto& entry : bucket_pub_cache) {
            if (entry->layout.b_maj == bucket && entry->layout.b_min == 0 &&
                entry->layout.wire_version == wire_version &&
                entry->layout.packed_tok_pub == packed_tok_pub) {
                return *entry;
            }
        }
        auto buf = std::make_unique<FlatPartBuffer>();
        buf->init(bucket, 0, wire_version, packed_tok_pub);
        // flat_u32 is zero-initialized by AlignedSlab::allocate; seed
        // legal_counts[0..bucket) = 1 so all padded tail lanes [dirty_maj..bucket)
        // already hold valid all-zero payloads with legal_counts == 1 on first pack
        // and after every shrinking dirty_maj repack.
        auto* lc_d = reinterpret_cast<i32*>(
            buf->flat_u32.ptr + buf->layout.meta_i32.start + static_cast<std::size_t>(bucket)
        );
        std::fill_n(lc_d, static_cast<std::size_t>(bucket), 1);
        buf->dirty_maj = 0;
        FlatPartBuffer& ref = *buf;
        bucket_pub_cache.push_back(std::move(buf));
        return ref;
    }

    FlatBootBuffer& get_bucket_boot_buf(int bucket) {
        for (auto& entry : bucket_boot_cache) {
            if (entry->layout.bsz == bucket && entry->layout.wire_version == wire_version &&
                entry->layout.packed_tok_pub == packed_tok_pub) {
                return *entry;
            }
        }
        auto buf = std::make_unique<FlatBootBuffer>();
        buf->init(bucket, wire_version, packed_tok_pub);
        FlatBootBuffer& ref = *buf;
        bucket_boot_cache.push_back(std::move(buf));
        return ref;
    }
};

struct Stage2WaveInput {
    const State* root_states = nullptr;
    int G = 0, m = 0, K = 0;
    const u8* worlds_g_k_4x37 = nullptr;
    const i32* cand_actions_g_m = nullptr;
    const u8* world_valid_g_k = nullptr;
    const i32* src_kw_g_k = nullptr;
    const i32* copy_idx_g_k = nullptr;
    u64 wave_seed = 1ULL;
    const float* payoff = kDefaultPayoffPl120;
};

struct Stage2WaveRaggedInput {
    const State* root_states = nullptr;
    int G = 0;
    int K = 0;
    int n_pairs = 0;
    const u8* worlds_g_k_4x37 = nullptr;
    const i32* pair_root_idx = nullptr;
    const i32* pair_cand_actions = nullptr;
    const u8* world_valid_g_k = nullptr;
    const i32* pair_max_ply = nullptr;
    const i32* src_kw_g_k = nullptr;
    const i32* copy_idx_g_k = nullptr;
    u64 wave_seed = 1ULL;
    const float* payoff = kDefaultPayoffPl120;
};

struct StepAndPackResult {
    int n_active = 0;
    int bucket = 0;
    bool is_indexed = false;
    FlatPartBuffer* flat_buf = nullptr;
    const i32* act_ids = nullptr;  // valid for [0..n_active) when is_indexed == true
    int n_newly_done_roots = 0;
};

struct FusedStepGroupResult {
    int n_active[3]{0, 0, 0};
    int slot_bucket[3]{0, 0, 0};
    int n_newly_done_roots[3]{0, 0, 0};
    int fused_bucket = 0;
    bool fused_ok = false;
};

}  // namespace hydra3::tpu_host
