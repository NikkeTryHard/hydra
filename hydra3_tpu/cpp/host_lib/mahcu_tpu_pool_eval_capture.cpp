#include "mahcu_tpu_pool.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

FlatPartBuffer& MahCuTpuPool::pack_eval_step_flat_u32(
    int cohort,
    const u8* use_minor,
    const u8* done_mask,
    int b_maj,
    int b_min
) {
    check_cohort(cohort);
    auto& bf = bufs_[cohort];
    auto& fb = bf.get_flat_part_buf(b_maj, b_min);

    int n_maj = 0;
    int n_min = 0;
    int n_alive = 0;
    for (int g = 0; g < batch_; ++g) {
        if (done_mask[g] != 0U || bf.legal_counts.ptr[g] <= 0) {
            continue;
        }
        ++n_alive;
        if (use_minor[g] == 0U) {
            const int j = n_maj++;
            if (j < b_maj) {
                fb.maj_gids.ptr[j] = g;
            }
        } else {
            const int j = n_min++;
            if (j < b_min) {
                fb.min_gids.ptr[j] = g;
            }
        }
    }
    const bool overflow = (n_maj > b_maj) || (n_min > b_min);
    fb.last_n_maj = n_maj;
    fb.last_n_min = n_min;
    fb.last_n_alive = n_alive;
    fb.last_overflow = overflow;
    if (overflow) {
        return fb;
    }
    pack_flat_part_payload(bf, fb, n_maj, n_min);
    return fb;
}

// Convenience helper for single-policy flat 1D u32 H2D (e.g. fork actor steps [0..b_len))
// using the exact `flat_part_slices(b_len, 0)` layout (no padding modification on active lanes).
FlatPartBuffer& MahCuTpuPool::pack_slice_actor_flat_u32(int cohort, int b_len) {
    check_cohort(cohort);
    if (b_len < 0 || b_len > batch_) {
        throw std::invalid_argument(
            "pack_slice_actor_flat_u32: b_len out of [0, batch_per_cohort]"
        );
    }
    auto& bf = bufs_[cohort];
    auto& fb = bf.get_flat_part_buf(b_len, 0);
    for (int g = 0; g < b_len; ++g) {
        fb.maj_gids.ptr[g] = g;
    }
    fb.last_n_maj = b_len;
    fb.last_n_min = 0;
    fb.last_n_alive = b_len;
    fb.last_overflow = false;
    pack_flat_part_payload(bf, fb, b_len, 0);
    return fb;
}

// Fast L1-cached G1-TV Bernoulli capture selector (stratified or uniform_train=true).
// Eliminates ~21-33 ms/gen Python/NumPy per-step allocation + cold tok_pub cache scans.
std::vector<i32> MahCuTpuPool::select_tv_capture(
    int cohort,
    float c_tv,
    float p_calib,
    int crn_group,
    int total_lanes,
    u64 step_seed,
    const u8* hero_mask,
    bool uniform_train
) const {
    check_cohort(cohort);
    const auto& bf = bufs_[cohort];
    std::vector<i32> selected;
    selected.reserve(16U);
    const int base = cohort * batch_;
    const int ho_mode = tv_heldout_mode(crn_group, total_lanes);
    for (int g = 0; g < batch_; ++g) {
        float lane_w = 1.0F;
        if (tv_lane_selected(
                bf,
                g,
                base,
                ho_mode,
                c_tv,
                p_calib,
                step_seed,
                hero_mask,
                uniform_train,
                &lane_w
            )) {
            selected.push_back(static_cast<i32>(g));
        }
    }
    return selected;
}

// Wave-52 Seam 2: Zero-allocation C++ TV capture (uniform_train or stratified) writing
// selected indices, weights, and wire payloads directly into caller's preallocated buffers.
int MahCuTpuPool::select_tv_capture_into(
    int cohort,
    const TvCaptureParams& params,
    const TvCaptureOutBufs& out
) const {
    check_cohort(cohort);
    if (out.capacity < 0) {
        throw std::invalid_argument("select_tv_capture_into: capacity must be non-negative");
    }
    const bool has_ext = wire_has_tok_ext(wire_version_);
    const bool has_cf = wire_has_cand_feat(wire_version_);
    const bool need_ch =
        (out.out_ch_desc != nullptr) || (out.out_ch_cand_feat != nullptr && has_cf);
    if (need_ch && out.ch_local == nullptr) {
        throw std::invalid_argument(
            "select_tv_capture_into: ch_local is required when out_ch_desc or out_ch_cand_feat "
            "is set"
        );
    }

    const auto& bf = bufs_[cohort];
    if ((out.out_tok_tile_u32 != nullptr || out.out_tok_meta_u16 != nullptr) &&
        !bf.packed_tok_pub) {
        throw std::invalid_argument(
            "select_tv_capture_into: out_tok_tile_u32/out_tok_meta_u16 require "
            "packed_tok_pub=true pool"
        );
    }
    const int base = cohort * batch_;
    const int ho_mode = tv_heldout_mode(params.crn_group, params.total_lanes);
    const std::size_t evu = static_cast<std::size_t>(max_events_);
    int n_sel = 0;
    for (int g = 0; g < batch_; ++g) {
        float lane_w = 1.0F;
        if (!tv_lane_selected(
                bf,
                g,
                base,
                ho_mode,
                params.c_tv,
                params.p_calib,
                params.step_seed,
                params.hero_mask,
                params.uniform_train,
                &lane_w
            )) {
            continue;
        }
        if (n_sel >= out.capacity) {
            throw std::length_error(
                "select_tv_capture_into: output buffer capacity exceeded (use capacity >= "
                "batch_per_cohort)"
            );
        }
        const std::size_t ku = static_cast<std::size_t>(n_sel);
        const std::size_t gu = static_cast<std::size_t>(g);
        int ch = 0;
        if (need_ch) {
            ch = static_cast<int>(out.ch_local[g]);
            if (ch < 0 || ch >= 32) {
                throw std::out_of_range("select_tv_capture_into: ch_local[g] must be in [0, 32)");
            }
        }
        if (out.out_game_id != nullptr) {
            out.out_game_id[ku] = static_cast<i32>(g);
        }
        if (out.out_tok_pub != nullptr) {
            if (bf.packed_tok_pub) {
                unpack_actor_tokens_v72_packed_ref(
                    bf.tok_tile_u32.ptr + gu * static_cast<std::size_t>(kTokTileU32Words),
                    bf.tok_meta_u16.ptr + gu * static_cast<std::size_t>(kTokMetaU16Elems),
                    out.out_tok_pub + ku * static_cast<std::size_t>(kTpuTokenFloatsV72),
                    false
                );
            } else {
                std::memcpy(
                    out.out_tok_pub + ku * static_cast<std::size_t>(kTpuTokenFloatsV72),
                    bf.tok_pub.ptr + gu * static_cast<std::size_t>(kTpuTokenFloatsV72),
                    static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                );
            }
        }
        if (out.out_tok_tile_u32 != nullptr) {
            copy_packed_row_256b<static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)>(
                out.out_tok_tile_u32 + ku * static_cast<std::size_t>(kTokTileU32Words),
                bf.tok_tile_u32.ptr + gu * static_cast<std::size_t>(kTokTileU32Words)
            );
        }
        if (out.out_tok_meta_u16 != nullptr) {
            copy_packed_row_256b<static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)>(
                out.out_tok_meta_u16 + ku * static_cast<std::size_t>(kTokMetaU16Elems),
                bf.tok_meta_u16.ptr + gu * static_cast<std::size_t>(kTokMetaU16Elems)
            );
        }
        if (out.out_priv_extra != nullptr) {
            std::memcpy(
                out.out_priv_extra +
                    ku * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                bf.priv_extra.ptr +
                    gu * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
            );
        }
        if (out.out_events != nullptr) {
            std::memcpy(out.out_events + ku * evu, bf.events_u32.ptr + gu * evu, evu * sizeof(u32));
        }
        if (out.out_event_lens != nullptr) {
            out.out_event_lens[ku] = bf.event_lens.ptr[gu];
        }
        if (out.out_ch_desc != nullptr) {
            std::memcpy(
                out.out_ch_desc + ku * 16U,
                bf.desc_bk.ptr + (gu * 32U + static_cast<std::size_t>(ch)) * 16U,
                16U
            );
        }
        if (out.out_seat_i8 != nullptr) {
            out.out_seat_i8[ku] = static_cast<i8>(bf.actor_seat.ptr[gu]);
        }
        if (out.out_seat_i32 != nullptr) {
            out.out_seat_i32[ku] = bf.actor_seat.ptr[gu];
        }
        if (out.out_weight != nullptr) {
            out.out_weight[ku] = lane_w;
        }
        if (out.out_tok_ext != nullptr) {
            if (has_ext && bf.tok_ext.ptr != nullptr) {
                std::memcpy(
                    out.out_tok_ext + ku * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                    bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                    static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                );
            } else {
                std::memset(
                    out.out_tok_ext + ku * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                    0,
                    static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                );
            }
        }
        if (out.out_ch_cand_feat != nullptr) {
            const std::size_t cf_cols = static_cast<std::size_t>(kTpuCandFeatColsV73);
            if (has_cf && bf.cand_feat.ptr != nullptr) {
                std::memcpy(
                    out.out_ch_cand_feat + ku * cf_cols,
                    bf.cand_feat.ptr + (gu * 32U + static_cast<std::size_t>(ch)) * cf_cols,
                    cf_cols * sizeof(u16)
                );
            } else {
                std::memset(out.out_ch_cand_feat + ku * cf_cols, 0, cf_cols * sizeof(u16));
            }
        }
        ++n_sel;
    }
    return n_sel;
}

int MahCuTpuPool::select_tv_uniform_into(
    int cohort,
    TvCaptureParams params,
    const TvCaptureOutBufs& out
) const {
    params.uniform_train = true;
    return select_tv_capture_into(cohort, params, out);
}

// Wave-8.5C Method 3: C++ double-buffered raw-K rollout staging into 1D uint32 flat slabs.
void MahCuTpuPool::init_raw_k_staging(int k_steps, int num_slots) {
    if (k_steps <= 0 || num_slots <= 0 || num_slots > 64) {
        throw std::invalid_argument("init_raw_k_staging: invalid k_steps or num_slots");
    }
    raw_k_default_k_ = k_steps;
    if (static_cast<int>(raw_k_bufs_.size()) < num_slots) {
        raw_k_bufs_.resize(static_cast<std::size_t>(num_slots));
    }
    for (int s = 0; s < num_slots; ++s) {
        if (!raw_k_bufs_[static_cast<std::size_t>(s)]) {
            raw_k_bufs_[static_cast<std::size_t>(s)] = std::make_unique<RawKFlatBuffer>();
        }
        raw_k_bufs_[static_cast<std::size_t>(s)]
            ->ensure(k_steps, batch_, wire_version_, packed_tok_pub_);
    }
}

void MahCuTpuPool::stage_raw_tick(
    int cohort,
    int buf_slot,
    int tick_in_k,
    int k_steps,
    bool skip_belief_targets
) {
    check_cohort(cohort);
    RawKFlatBuffer* rk =
        prepare_raw_k_slot(RawKStageSpec{buf_slot, tick_in_k, k_steps, skip_belief_targets});
    const std::size_t tick_base_g =
        static_cast<std::size_t>(tick_in_k) * static_cast<std::size_t>(batch_);
    stage_raw_tick_into(bufs_[cohort], *rk, tick_base_g, skip_belief_targets);
}

RawKFlatBuffer& MahCuTpuPool::raw_k_buffer(int buf_slot) {
    if (buf_slot < 0 || buf_slot >= static_cast<int>(raw_k_bufs_.size()) ||
        !raw_k_bufs_[static_cast<std::size_t>(buf_slot)] ||
        raw_k_bufs_[static_cast<std::size_t>(buf_slot)]->flat_u32.ptr == nullptr) {
        throw std::out_of_range(
            "get_raw_k_flat_u32: buf_slot not initialized (call stage_raw_tick first)"
        );
    }
    return *raw_k_bufs_[static_cast<std::size_t>(buf_slot)];
}

CohortBuffers& MahCuTpuPool::buffers(int cohort) {
    check_cohort(cohort);
    return bufs_[cohort];
}

const CohortBuffers& MahCuTpuPool::buffers(int cohort) const {
    check_cohort(cohort);
    return bufs_[cohort];
}

const State& MahCuTpuPool::state(int cohort, int g) const {
    check_cohort(cohort);
    if (g < 0 || g >= batch_) {
        throw std::out_of_range("Invalid game index");
    }
    return states_[cohort][g];
}

const Tables& MahCuTpuPool::tables() const noexcept {
    return tables_;
}

const RuleConfig& MahCuTpuPool::rules() const noexcept {
    return rules_;
}

const V72EncodeMeta& MahCuTpuPool::meta() const noexcept {
    return meta_;
}

int MahCuTpuPool::batch_per_cohort() const noexcept {
    return batch_;
}

int MahCuTpuPool::num_cohorts() const noexcept {
    return num_cohorts_;
}

int MahCuTpuPool::num_threads() const noexcept {
    return pool_.num_threads();
}

void MahCuTpuPool::set_rollout_spin_us(int us) noexcept {
    pool_.set_rollout_spin_us(us);
}

int MahCuTpuPool::rollout_spin_us() const noexcept {
    return pool_.rollout_spin_us();
}

bool MahCuTpuPool::privq_factorization_a() const noexcept {
    return meta_.privq_factorization_a;
}

int MahCuTpuPool::crn_group() const noexcept {
    return crn_group_;
}

bool MahCuTpuPool::fork_per_seat_draw_queues() const noexcept {
    return fork_per_seat_draw_queues_;
}

bool MahCuTpuPool::enable_aivat_vr2() const noexcept {
    return enable_aivat_vr2_;
}

void MahCuTpuPool::set_imag_deal_anti(bool on) noexcept {
    imag_deal_anti_ = on;
}

bool MahCuTpuPool::imag_deal_anti() const noexcept {
    return imag_deal_anti_;
}

void MahCuTpuPool::set_aivat_v28(bool on, const std::string& vgrp_path) {
    if (!on) {
        aivat_v28_ = false;
        aivat_use_vgrp_ = false;
        aivat_v28_cfg_.vgrp = nullptr;
        ++aivat_v28_cfg_.vgrp_gen;
        for (int c = 0; c < num_cohorts_; ++c) {
            bufs_[c].release_aivat_v28();
        }
        return;
    }
    if (!vgrp_path.empty()) {
        hydra3::vgrp::H3Grp2Mlp tmp;
        tmp.load_file(vgrp_path);
        vgrp_mlp_ = std::move(tmp);
        aivat_use_vgrp_ = true;
        aivat_v28_cfg_.vgrp = &vgrp_mlp_;
    } else {
        vgrp_mlp_.reset();
        aivat_use_vgrp_ = false;
        aivat_v28_cfg_.vgrp = nullptr;
    }
    aivat_v28_cfg_.vgrp_rules = vr2_detail::vgrp_rules_from_rule_config(rules_, 7);
    aivat_v28_cfg_.use_red_fives = rules_.use_red_fives;
    ++aivat_v28_cfg_.vgrp_gen;

    const bool first_alloc = !aivat_v28_;
    aivat_v28_ = true;
    if (aivat_states_.empty()) {
        aivat_states_.resize(static_cast<std::size_t>(num_cohorts_));
        aivat_util_cache_.resize(static_cast<std::size_t>(num_cohorts_));
        for (int c = 0; c < num_cohorts_; ++c) {
            aivat_states_[c].resize(static_cast<std::size_t>(batch_) * 4U);
            aivat_util_cache_[c].assign(
                static_cast<std::size_t>(batch_),
                vr2_detail::AivatScoreUtilCache{}
            );
        }
    }
    if (first_alloc && !enable_aivat_vr2_) {
        for (int c = 0; c < num_cohorts_; ++c) {
            for (int g = 0; g < batch_; ++g) {
                AivatLaneState* av4 = aivat_states_[c].data() +
                    static_cast<std::size_t>(g) * static_cast<std::size_t>(kPlayers);
                vr2_detail::sync_aivat_lane_state(states_[c][g], deals_[c][g], av4);
            }
        }
    }
    if (first_alloc) {
        for (int c = 0; c < num_cohorts_; ++c) {
            bufs_[c].allocate_aivat_v28();
        }
    }
}

void MahCuTpuPool::set_aivat_u4(const float u4_4[4]) {
    if (u4_4 == nullptr) {
        throw std::invalid_argument("set_aivat_u4: u4_4 must not be null");
    }
    for (int r = 0; r < 4; ++r) {
        if (!std::isfinite(u4_4[r])) {
            throw std::invalid_argument("set_aivat_u4: non-finite payoff");
        }
    }
    aivat_v28_cfg_.set_uniform_u4(u4_4);
}

}  // namespace hydra3::tpu_host
