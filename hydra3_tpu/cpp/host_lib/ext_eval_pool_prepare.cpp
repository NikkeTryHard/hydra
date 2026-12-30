#include "ext_eval_pool_tpu.hpp"

namespace hydra3::tpu_ext {

void ExtEvalPool::prepare_cohort_loop_locked(
    ExtCohort& coh,
    const std::vector<int>& b_hero_buckets,
    const std::vector<int>& b_opp_buckets
) {
    constexpr int kMaxQuickIters = 512;
    for (int iter = 0; iter < kMaxQuickIters; ++iter) {
        prepare_cohort_once_locked(coh, b_hero_buckets, b_opp_buckets);
        if (coh.cohort_done || coh.n_hero > 0 || coh.n_opp > 0 || coh.n_quick_bypass == 0) {
            return;
        }
        step_commit_refill_locked(coh);
    }
    prepare_cohort_once_locked(coh, b_hero_buckets, b_opp_buckets);
}

void ExtEvalPool::ensure_eps_scratch_locked() {
    if (static_cast<int>(eps_scratch_.size()) >= num_threads_) {
        return;
    }
    eps_scratch_.resize(static_cast<std::size_t>(num_threads_));
}

void ExtEvalPool::ensure_mortal_caches_locked() {
    if (static_cast<int>(mortal_caches_.size()) >= num_threads_) {
        return;
    }
    mortal_caches_.resize(static_cast<std::size_t>(num_threads_));
    pool_.parallel_for_indexed(num_threads_, 1, [&](int wid, int lo, int hi) {
        (void)lo;
        (void)hi;
        const auto wu = static_cast<std::size_t>(wid);
        if (!mortal_caches_[wu]) {
            mortal_caches_[wu] =
                std::make_unique<MortalThreadCache>(MortalThreadCache::kDefaultCacheBits);
        }
    });
    for (int t = 0; t < num_threads_; ++t) {
        const auto tu = static_cast<std::size_t>(t);
        if (!mortal_caches_[tu]) {
            mortal_caches_[tu] =
                std::make_unique<MortalThreadCache>(MortalThreadCache::kDefaultCacheBits);
        }
    }
}

ExtOppKind ExtEvalPool::prepare_cohort_classify_locked(ExtCohort& coh) {
    coh.hero_nn_lanes.clear();
    coh.hero_slot_policy.clear();
    coh.opp_active_lanes.clear();
    coh.n_alive = 0;
    coh.n_paused = 0;
    coh.n_quick_bypass = 0;
    coh.n_hero = 0;
    coh.b_hero = 0;
    coh.n_opp = 0;
    coh.b_opp = 0;
    coh.n_opp_main = 0;
    coh.n_opp_strag = 0;
    coh.b_opp_strag = 0;
    coh.n_pass2 = 0;
    coh.b_pass2 = 0;
    coh.eps_active_bucket = 0;
    coh.eps_strag_bucket = -1;
    coh.mortal_p1_checked = false;

    const ExtOppKind ok = opp_kind_.load(std::memory_order_acquire);
    if (ok == ExtOppKind::kEpsilon || ok == ExtOppKind::kMortal) {
        const int b = coh.batch;
        const auto bu = static_cast<std::size_t>(b);
        lane_cls_scratch_.resize(bu);
        if (ok == ExtOppKind::kEpsilon) {
            eps_lane_ev_est_.resize(bu);
        }
        auto classify_range = [&](int lo, int hi) noexcept {
            for (int g = lo; g < hi; ++g) {
                const auto gu = static_cast<std::size_t>(g);
                coh.lane_action[gu] = -1;
                const mahcu::State& st = coh.states[gu];
                if (coh.lane_quad[gu] < 0 || coh.latched_done[gu] != 0U || st.terminated) {
                    coh.lane_alive[gu] = 0U;
                    lane_cls_scratch_[gu] = 0U;
                    continue;
                }
                if (coh.lane_paused[gu] != 0U) {
                    coh.lane_alive[gu] = 1U;
                    lane_cls_scratch_[gu] = 5U;
                    continue;
                }
                coh.lane_alive[gu] = 1U;
                bool has_any = false;
                const int qa = ext_pool_detail::scan_legal_bypass(st, has_any);
                if (qa >= 0) {
                    coh.lane_action[gu] = qa;
                    lane_cls_scratch_[gu] = 3U;
                    continue;
                }
                const int cur = static_cast<int>(st.current_player) & 3;
                bool is_hero_turn = false;
                std::uint8_t hero_pol = 1U;
                if (mixed_mode_) {
                    hero_pol = coh.lane_seat_policy[gu][static_cast<std::size_t>(cur)];
                    is_hero_turn = (hero_pol != 0U);
                } else {
                    const int hero_seat = coh.lane_seat[gu];
                    const bool sw = (coh.lane_dir[gu] != 0);
                    is_hero_turn = ((cur == hero_seat) != sw);
                }
                if (is_hero_turn) {
                    lane_cls_scratch_[gu] = (hero_pol == 2U) ? 4U : 1U;
                } else if (ok == ExtOppKind::kEpsilon) {
                    if (!has_any || st.legal_action_mask[mahcu::kActionDummy] != 0U) {
                        coh.lane_action[gu] = mahcu::kActionDummy;
                        lane_cls_scratch_[gu] = 3U;
                    } else {
                        const int rstep =
                            std::min(static_cast<int>(st.round.round_step), kEpsMaxEvents);
                        const int nkd =
                            mahcu::clamp_int(static_cast<int>(st.round.n_kan_doras), 0, 4);
                        eps_lane_ev_est_[gu] =
                            static_cast<std::uint8_t>(std::min(rstep + nkd, kEpsMaxEvents));
                        lane_cls_scratch_[gu] = 2U;
                    }
                } else {
                    const int mqa = mortal_try_quick_eval(st, true);
                    if (mqa >= 0) {
                        coh.lane_action[gu] = mqa;
                        lane_cls_scratch_[gu] = 3U;
                    } else {
                        lane_cls_scratch_[gu] = 2U;
                    }
                }
            }
        };
        if (b >= 64) {
            pool_.parallel_for_dynamic(b, 16, classify_range);
        } else {
            classify_range(0, b);
        }
        for (int g = 0; g < b; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            const std::uint8_t cls = lane_cls_scratch_[gu];
            if (cls == 0U) {
                continue;
            }
            ++coh.n_alive;
            if (cls == 5U) {
                ++coh.n_paused;
            } else if (cls == 1U || cls == 4U) {
                coh.hero_nn_lanes.push_back(g);
                if (mixed_mode_) {
                    coh.hero_slot_policy.push_back((cls == 4U) ? 2U : 1U);
                }
            } else if (cls == 2U) {
                coh.opp_active_lanes.push_back(g);
            } else {
                ++coh.n_quick_bypass;
            }
        }
    } else {
        for (int g = 0; g < coh.batch; ++g) {
            const auto gu = static_cast<std::size_t>(g);
            coh.lane_action[gu] = -1;
            const mahcu::State& st = coh.states[gu];
            if (coh.lane_quad[gu] < 0 || coh.latched_done[gu] != 0U || st.terminated) {
                coh.lane_alive[gu] = 0U;
                continue;
            }
            if (coh.lane_paused[gu] != 0U) {
                coh.lane_alive[gu] = 1U;
                ++coh.n_alive;
                ++coh.n_paused;
                continue;
            }
            coh.lane_alive[gu] = 1U;
            ++coh.n_alive;

            const int qa = ext_pool_detail::try_single_legal_bypass(st);
            if (qa >= 0) {
                coh.lane_action[gu] = qa;
                ++coh.n_quick_bypass;
                continue;
            }

            const int cur = static_cast<int>(st.current_player) & 3;
            bool is_hero_turn = false;
            std::uint8_t hero_pol = 1U;
            if (mixed_mode_) {
                hero_pol = coh.lane_seat_policy[gu][static_cast<std::size_t>(cur)];
                is_hero_turn = (hero_pol != 0U);
            } else {
                const int hero_seat = coh.lane_seat[gu];
                const bool sw = (coh.lane_dir[gu] != 0);
                is_hero_turn = ((cur == hero_seat) != sw);
            }
            if (is_hero_turn) {
                coh.hero_nn_lanes.push_back(g);
                if (mixed_mode_) {
                    coh.hero_slot_policy.push_back(hero_pol);
                }
            } else {
                coh.opp_active_lanes.push_back(g);
            }
        }
    }
    return ok;
}

void ExtEvalPool::encode_hero_slot_locked(ExtCohort& coh, int slot) {
    const auto su = static_cast<std::size_t>(slot);
    const auto h_evu = static_cast<std::size_t>(coh.hero_max_events);
    const int g = coh.hero_nn_lanes[su];
    const std::uint8_t pol = mixed_mode_ ? coh.hero_slot_policy[su] : 1U;
    const int slot_wv = (mixed_mode_ && pol == 2U) ? hero_b_wire_version_ : coh.hero_wire_version;
    mahcu::u16* const ext_slot_ptr = (coh.hero_tok_ext.ptr != nullptr)
        ? (coh.hero_tok_ext.ptr +
           su * static_cast<std::size_t>(hydra3::tpu_host::kTpuTokExtFloatsV73))
        : nullptr;
    mahcu::u16* const cf_slot_ptr = (coh.hero_cand_feat.ptr != nullptr)
        ? (coh.hero_cand_feat.ptr +
           su * static_cast<std::size_t>(hydra3::tpu_host::kTpuCandFeatFloatsV73))
        : nullptr;
    mahcu::u16* const pass_ext =
        hydra3::tpu_host::wire_has_tok_ext(slot_wv) ? ext_slot_ptr : nullptr;
    mahcu::u16* const pass_cf =
        hydra3::tpu_host::wire_has_cand_feat(slot_wv) ? cf_slot_ptr : nullptr;
    if (ext_slot_ptr != nullptr && pass_ext == nullptr) {
        std::memset(
            ext_slot_ptr,
            0,
            static_cast<std::size_t>(hydra3::tpu_host::kTpuTokExtFloatsV73) * sizeof(mahcu::u16)
        );
    }
    if (cf_slot_ptr != nullptr && pass_cf == nullptr) {
        std::memset(
            cf_slot_ptr,
            0,
            static_cast<std::size_t>(hydra3::tpu_host::kTpuCandFeatFloatsV73) * sizeof(mahcu::u16)
        );
    }
    mahcu::u32* const ev_slot_ptr = coh.hero_events_u32.ptr + su * h_evu;
    ext_pool_detail::encode_v72_single_slot(
        tables_,
        coh.states[static_cast<std::size_t>(g)],
        rules_,
        meta_,
        coh.hero_tok_pad128.ptr + su * 39U * 128U,
        ev_slot_ptr,
        coh.hero_event_lens.ptr + su,
        coh.hero_desc_bk.ptr + su * 32U * 16U,
        coh.hero_cand_actions.data() + su * 32U,
        coh.hero_legal_counts.ptr + su,
        slot_wv,
        pass_ext,
        pass_cf,
        &cand_overflow_total_
    );
    const std::size_t slot_evu =
        static_cast<std::size_t>(hydra3::tpu_host::max_events_for_wire(slot_wv));
    if (h_evu > slot_evu) {
        std::memset(ev_slot_ptr + slot_evu, 0, (h_evu - slot_evu) * sizeof(mahcu::u32));
    }
}

void ExtEvalPool::pad_hero_if_needed_locked(ExtCohort& coh, int n_hero, int b_h) {
    if (n_hero > 0) {
        ext_pool_detail::pad_v72_tail(
            n_hero,
            b_h,
            coh.hero_tok_pad128.ptr,
            coh.hero_events_u32.ptr,
            coh.hero_event_lens.ptr,
            coh.hero_desc_bk.ptr,
            coh.hero_legal_counts.ptr,
            coh.hero_wire_version,
            coh.hero_tok_ext.ptr,
            coh.hero_cand_feat.ptr,
            coh.hero_max_events
        );
    }
}

void ExtEvalPool::prepare_cohort_mortal_locked(
    ExtCohort& coh,
    int n_hero,
    int b_h,
    int n_opp_raw,
    const std::vector<int>& b_opp_buckets
) {
    const bool packed = packed_mortal_.load(std::memory_order_acquire);
    const bool agari_guard = enable_agari_guard_.load(std::memory_order_acquire);
    const int n_nn = n_opp_raw;
    for (int i = 0; i < n_nn; ++i) {
        coh.opp_nn_lanes[static_cast<std::size_t>(i)] =
            coh.opp_active_lanes[static_cast<std::size_t>(i)];
    }
    coh.n_opp = n_nn;
    coh.n_opp_main = n_nn;
    int b_o = 0;
    if (n_nn > 0) {
        b_o = ext_pool_detail::select_bucket(n_nn, b_opp_buckets);
        coh.ensure_mortal_cap(b_o, packed);
        coh.b_opp = b_o;
    }

    ext_pool_detail::MortalEncodeTarget mt{};
    mt.lanes = coh.opp_nn_lanes.data();
    mt.n_nn = n_nn;
    mt.obs_bin = coh.mortal_obs_bin.ptr;
    mt.obs_cont = coh.mortal_obs_cont.ptr;
    mt.obs_unpacked = coh.mortal_obs.ptr;
    mt.mask46 = coh.mortal_mask46.ptr;

    ext_pool_detail::HeroEncodeTarget ht{};
    ht.lanes = coh.hero_nn_lanes.data();
    ht.slot_policy = mixed_mode_ ? coh.hero_slot_policy.data() : nullptr;
    ht.n_hero = n_hero;
    ht.wire_version = coh.hero_wire_version;
    ht.wire_version_b = hero_b_wire_version_;
    ht.max_events = coh.hero_max_events;
    ht.tok_pad128 = coh.hero_tok_pad128.ptr;
    ht.tok_ext = coh.hero_tok_ext.ptr;
    ht.cand_feat = coh.hero_cand_feat.ptr;
    ht.events_u32 = coh.hero_events_u32.ptr;
    ht.event_lens = coh.hero_event_lens.ptr;
    ht.desc_bk = coh.hero_desc_bk.ptr;
    ht.cand_actions = coh.hero_cand_actions.data();
    ht.legal_counts = coh.hero_legal_counts.ptr;

    encode_mortal_and_hero_slots_locked(coh, mt, ht, packed, agari_guard);

    pad_hero_if_needed_locked(coh, n_hero, b_h);
    if (n_nn > 0) {
        if (packed) {
            ext_pool_detail::pad_mortal_packed_tail(
                n_nn,
                b_o,
                coh.mortal_obs_bin.ptr,
                coh.mortal_obs_cont.ptr,
                coh.mortal_mask46.ptr
            );
        } else {
            ext_pool_detail::pad_mortal_tail(n_nn, b_o, coh.mortal_obs.ptr, coh.mortal_mask46.ptr);
        }
    }
}

void ExtEvalPool::prepare_cohort_v72_locked(
    ExtCohort& coh,
    int n_hero,
    int b_h,
    int n_opp_raw,
    int opp_cap_hint,
    const std::vector<int>& b_opp_buckets
) {
    coh.ensure_opp_v72_cap(opp_cap_hint);
    for (int i = 0; i < n_opp_raw; ++i) {
        coh.opp_nn_lanes[static_cast<std::size_t>(i)] =
            coh.opp_active_lanes[static_cast<std::size_t>(i)];
    }
    coh.n_opp = n_opp_raw;
    coh.n_opp_main = n_opp_raw;
    const int b_o = ext_pool_detail::select_bucket(n_opp_raw, b_opp_buckets);
    coh.b_opp = b_o;
    const int total_items = n_hero + n_opp_raw;
    pool_.parallel_for_dynamic(total_items, 4, [&](int lo, int hi) {
        for (int idx = lo; idx < hi; ++idx) {
            if (idx < n_hero) {
                encode_hero_slot_locked(coh, idx);
            } else {
                const auto su = static_cast<std::size_t>(idx - n_hero);
                const auto o_evu = static_cast<std::size_t>(coh.opp_max_events);
                const int g = coh.opp_nn_lanes[su];
                ext_pool_detail::encode_v72_single_slot(
                    tables_,
                    coh.states[static_cast<std::size_t>(g)],
                    rules_,
                    meta_,
                    coh.opp_v72_tok_pad128.ptr + su * 39U * 128U,
                    coh.opp_v72_events_u32.ptr + su * o_evu,
                    coh.opp_v72_event_lens.ptr + su,
                    coh.opp_v72_desc_bk.ptr + su * 32U * 16U,
                    coh.opp_v72_cand_actions.data() + su * 32U,
                    coh.opp_v72_legal_counts.ptr + su,
                    coh.opp_wire_version,
                    (coh.opp_v72_tok_ext.ptr != nullptr)
                        ? (coh.opp_v72_tok_ext.ptr +
                           su * static_cast<std::size_t>(hydra3::tpu_host::kTpuTokExtFloatsV73))
                        : nullptr,
                    (coh.opp_v72_cand_feat.ptr != nullptr)
                        ? (coh.opp_v72_cand_feat.ptr +
                           su * static_cast<std::size_t>(hydra3::tpu_host::kTpuCandFeatFloatsV73))
                        : nullptr,
                    &cand_overflow_total_
                );
            }
        }
    });
    pad_hero_if_needed_locked(coh, n_hero, b_h);
    ext_pool_detail::pad_v72_tail(
        n_opp_raw,
        b_o,
        coh.opp_v72_tok_pad128.ptr,
        coh.opp_v72_events_u32.ptr,
        coh.opp_v72_event_lens.ptr,
        coh.opp_v72_desc_bk.ptr,
        coh.opp_v72_legal_counts.ptr,
        coh.opp_wire_version,
        coh.opp_v72_tok_ext.ptr,
        coh.opp_v72_cand_feat.ptr
    );
}

void ExtEvalPool::prepare_cohort_once_locked(
    ExtCohort& coh,
    const std::vector<int>& b_hero_buckets,
    const std::vector<int>& b_opp_buckets
) {
    const ExtOppKind ok = prepare_cohort_classify_locked(coh);

    coh.cohort_done = (coh.n_alive == 0);
    if (coh.cohort_done) {
        return;
    }

    const int n_hero = static_cast<int>(coh.hero_nn_lanes.size());
    const int n_opp_raw = static_cast<int>(coh.opp_active_lanes.size());
    coh.n_hero = n_hero;
    int b_h = 0;
    if (n_hero > 0) {
        b_h = ext_pool_detail::select_bucket(n_hero, b_hero_buckets);
        coh.ensure_hero_cap(b_h);
        coh.b_hero = b_h;
    }

    if (n_opp_raw <= 0) {
        if (n_hero > 0) {
            pool_.parallel_for_dynamic(n_hero, 4, [&](int lo, int hi) {
                for (int slot = lo; slot < hi; ++slot) {
                    encode_hero_slot_locked(coh, slot);
                }
            });
            pad_hero_if_needed_locked(coh, n_hero, b_h);
        }
        return;
    }

    const int opp_cap_hint = ext_pool_detail::select_bucket(n_opp_raw, b_opp_buckets);

    if (ok == ExtOppKind::kMortal) {
        prepare_cohort_mortal_locked(coh, n_hero, b_h, n_opp_raw, b_opp_buckets);
    } else if (ok == ExtOppKind::kEpsilon) {
        prepare_cohort_epsilon_locked(coh, n_hero, b_h, n_opp_raw, opp_cap_hint, b_opp_buckets);
    } else if (ok == ExtOppKind::kV71) {
        prepare_cohort_v71_locked(coh, n_hero, b_h, n_opp_raw, opp_cap_hint, b_opp_buckets);
    } else {
        prepare_cohort_v72_locked(coh, n_hero, b_h, n_opp_raw, opp_cap_hint, b_opp_buckets);
    }
}

}  // namespace hydra3::tpu_ext
