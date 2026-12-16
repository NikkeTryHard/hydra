#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ranges>
#include <vector>

#include "mahcu/action.hpp"
#include "mahcu/mask.hpp"
#include "mahcu/river.hpp"
#include "v71_rung1_search_internal.hpp"

namespace hydra3::v71 {

using rung1_detail::cp_async;
using rung1_detail::crn_unit_uniform;
using rung1_detail::kTokFloats;
using rung1_detail::ObsOppInfo;
using rung1_detail::RootEvalOut;

mahcu::DealInTable34 V71Rung1SearchRunner::Impl::sample_inject_and_dealin(
    const mahcu::State& root,
    int hero,
    const RootEvalOut& re,
    std::uint64_t turn_seed,
    int cur_k,
    V71Rung1SearchStats& stats
) {
    using Clock = std::chrono::steady_clock;
    const auto t_ws0 = Clock::now();
    const int eff_k = std::clamp(cur_k, 1, max_k);
    sample_v71_belief_worlds_host(
        root,
        hero,
        re.has_beliefs ? re.b1.data() : nullptr,
        re.has_beliefs ? re.b2a.data() : nullptr,
        re.has_beliefs ? re.b2b.data() : nullptr,
        eff_k,
        turn_seed,
        sampled
    );
    upload_and_inject_sampled_worlds(root, hero, eff_k);
    stats.world_sample_ms +=
        std::chrono::duration<double, std::milli>(Clock::now() - t_ws0).count();

    const auto t_di0 = Clock::now();
    worlds_batch.compute_analytical_dealin_table_async(hero, eff_k, d_dealin, stream);
    mahcu::DealInTable34 h_dealin{};
    cp_async(&h_dealin, d_dealin, sizeof(h_dealin), cudaMemcpyDeviceToHost, stream);
    cuda_check(cudaStreamSynchronize(stream), "r1 dealin sync");
    stats.dealin_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_di0).count();
    return h_dealin;
}

std::uint32_t V71Rung1SearchRunner::Impl::gather_roll_rows_sync(
    const std::vector<std::uint32_t>& rows
) {
    const auto nr = static_cast<int>(rows.size());
    if (nr <= 0) {
        return 0U;
    }
    cp_async(
        d_seq_idx,
        rows.data(),
        rows.size() * sizeof(std::uint32_t),
        cudaMemcpyHostToDevice,
        stream
    );
    cuda_check(
        cudaMemsetAsync(roll_gv.dst_total_cands, 0, 2U * sizeof(std::uint32_t), stream),
        "r1 gather zero"
    );
    kernels::launch_v71_bc_gather_minibatch(
        {nr, static_cast<int>(kTokFloats), roll_act_cap},
        roll_gv,
        stream
    );
    std::uint32_t na = 0U;
    cp_async(&na, roll_gv.dst_total_cands, sizeof(na), cudaMemcpyDeviceToHost, stream);
    cuda_check(cudaStreamSynchronize(stream), "r1 gather na sync");
    if (na == 0U) {
        return 0U;
    }
    const auto nr_u = static_cast<std::size_t>(nr);
    const auto na_u = static_cast<std::size_t>(na);
    cp_async(
        h_roll_off.data(),
        roll_gv.dst_off,
        nr_u * sizeof(std::uint32_t),
        cudaMemcpyDeviceToHost,
        stream
    );
    cp_async(h_roll_lc.data(), roll_gv.dst_lc, nr_u, cudaMemcpyDeviceToHost, stream);
    cp_async(
        h_roll_desc.data(),
        roll_gv.dst_desc,
        na_u * kActionWidth,
        cudaMemcpyDeviceToHost,
        stream
    );
    cuda_check(cudaStreamSynchronize(stream), "r1 gather desc sync");
    return na;
}

namespace {

[[nodiscard]] std::vector<ObsOppInfo> collect_obs_opps(
    const mahcu::State& root,
    int hero,
    bool include_tedashi
) {
    std::vector<ObsOppInfo> out;
    out.reserve(3U);
    for (int rel = 0; rel < 3; ++rel) {
        const int opp = (hero + 1 + rel) & 3;
        const int dc = std::clamp<int>(root.players.discard_counts[opp], 0, mahcu::kMaxRiverTiles);
        if (dc <= 0) {
            continue;
        }
        if (root.players.riichi[opp] != 0) {
            if (root.players.n_kan[opp] > 0) {
                continue;
            }
            ObsOppInfo info{};
            info.opp = opp;
            info.rel = rel;
            info.is_riichi = true;
            for (int r = 0; r < dc; ++r) {
                const mahcu::u16 e = root.players.river[opp][r];
                if (e != mahcu::kEmptyRiver && mahcu::river_is_riichi(e)) {
                    info.r_idx = r;
                    info.obs_t37 = mahcu::river_tile(e);
                    info.obs_tsumo = mahcu::river_is_tsumogiri(e);
                    break;
                }
            }
            if (info.r_idx >= 0 && info.obs_t37 >= 0 && info.obs_t37 < mahcu::kTileTypesWithRed) {
                info.post_turns = std::max(0, dc - info.r_idx);
                out.push_back(info);
            }
        } else if (include_tedashi) {
            const mahcu::u16 last_e = root.players.river[opp][dc - 1];
            if (last_e == mahcu::kEmptyRiver || mahcu::river_is_tsumogiri(last_e)) {
                continue;
            }
            const int t37 = mahcu::river_tile(last_e);
            if (t37 >= 0 && t37 < mahcu::kTileTypesWithRed) {
                ObsOppInfo info{};
                info.opp = opp;
                info.rel = rel;
                info.is_riichi = false;
                info.r_idx = dc - 1;
                info.obs_t37 = t37;
                info.obs_tsumo = false;
                info.post_turns = 0;
                out.push_back(info);
            }
        }
    }
    return out;
}

}  // namespace

void V71Rung1SearchRunner::Impl::build_obs_pre_states(
    const mahcu::State& root,
    const V71BeliefSampleResult& worlds_src,
    const ObsOppInfo& info,
    std::size_t k_sz,
    const mahcu::RuleConfig& rules,
    std::vector<mahcu::State>& pre_states
) const {
    const int obs_face = mahcu::to_tile_type(info.obs_t37);
    const bool obs_red = mahcu::is_red_tile(info.obs_t37);
    pre_states.assign(k_sz, root);
    for (std::size_t k = 0U; k < k_sz; ++k) {
        mahcu::State& st = pre_states[k];
        st.current_player = static_cast<mahcu::i8>(info.opp);
        st.round.target = -1;
        st.round.last_player = -1;
        st.round.is_haitei = false;
        st.round.can_after_kan = false;
        if (info.is_riichi) {
            st.round.next_deck_ix = std::min<mahcu::i32>(
                mahcu::kFirstDrawIndex,
                std::max<mahcu::i32>(
                    st.round.next_deck_ix + 4 * info.post_turns,
                    static_cast<mahcu::i32>(st.round.last_deck_ix) + 4
                )
            );
            st.players.riichi[info.opp] = 0;
            st.players.ippatsu[info.opp] = 0;
            st.round.score[info.opp] = static_cast<mahcu::i32>(st.round.score[info.opp] + 10);
            if (st.round.kyotaku > 0) {
                --st.round.kyotaku;
            }
        }
        for (int r = info.r_idx; r < mahcu::kMaxRiverTiles; ++r) {
            st.players.river[info.opp][r] = mahcu::kEmptyRiver;
        }
        st.players.discard_counts[info.opp] = static_cast<mahcu::i8>(info.r_idx);

        std::fill_n(st.players.hand[info.opp], mahcu::kTileTypes, static_cast<mahcu::i8>(0));
        std::fill_n(
            st.players.hand_with_red[info.opp],
            mahcu::kTileTypesWithRed,
            static_cast<mahcu::i8>(0)
        );
        const std::size_t h_base =
            (k * 3U + static_cast<std::size_t>(info.rel)) * mahcu::kTileTypes;
        const std::size_t a_base = (k * 3U + static_cast<std::size_t>(info.rel)) * 3U;
        for (int f = 0; f < mahcu::kTileTypes; ++f) {
            const auto cnt = static_cast<mahcu::i8>(
                worlds_src.opp_hands_3x34[h_base + static_cast<std::size_t>(f)]
            );
            st.players.hand[info.opp][f] = cnt;
            st.players.hand_with_red[info.opp][f] = cnt;
        }
        static constexpr std::array<int, 3> kR5{4, 13, 22};
        for (int s_i = 0; s_i < 3; ++s_i) {
            if (worlds_src.opp_aka_3x3[a_base + static_cast<std::size_t>(s_i)] != 0U &&
                st.players.hand_with_red[info.opp][kR5[static_cast<std::size_t>(s_i)]] > 0) {
                --st.players.hand_with_red[info.opp][kR5[static_cast<std::size_t>(s_i)]];
                st.players.hand_with_red[info.opp][mahcu::kTileTypes + s_i] = 1;
            }
        }
        if (st.players.hand[info.opp][obs_face] < 4) {
            ++st.players.hand[info.opp][obs_face];
            if (obs_red && st.players.hand_with_red[info.opp][info.obs_t37] == 0) {
                ++st.players.hand_with_red[info.opp][info.obs_t37];
            } else {
                ++st.players.hand_with_red[info.opp][obs_face];
            }
        }

        int draw_t37 = info.obs_t37;
        if (!info.obs_tsumo) {
            for (int t = 0; t < mahcu::kTileTypesWithRed; ++t) {
                if (t != info.obs_t37 && st.players.hand_with_red[info.opp][t] > 0) {
                    draw_t37 = t;
                    break;
                }
            }
        }
        st.round.last_draw = static_cast<mahcu::i8>(draw_t37);
        const int live_left = std::max(
            info.is_riichi ? 4 : 1,
            static_cast<int>(st.round.next_deck_ix) - static_cast<int>(st.round.last_deck_ix) + 1
        );
        mahcu::mask_after_draw(
            *tables_ptr,
            st,
            st.players.hand_with_red[info.opp],
            info.opp,
            draw_t37,
            rules,
            live_left,
            st.legal_action_mask
        );
        std::copy_n(
            st.legal_action_mask,
            mahcu::kMaxActions,
            st.players.legal_action_mask[info.opp]
        );
    }
}

// Scores sum_o log P_actor(a_o^obs | world_k) across all cur_k worlds in worlds_src.
std::vector<double> V71Rung1SearchRunner::Impl::eval_obs_loglik_batch(
    const mahcu::State& root,
    const V71BeliefSampleResult& worlds_src,
    int cur_k,
    const std::vector<ObsOppInfo>& obs_opps
) {
    const auto k_sz = static_cast<std::size_t>(cur_k);
    std::vector<double> logw(k_sz, 0.0);
    const mahcu::RuleConfig default_rules{};
    std::vector<mahcu::State> pre_states;
    std::vector<std::uint32_t> sir_rows;
    std::vector<int> sir_slots;

    for (const ObsOppInfo& info : obs_opps) {
        const int target_act =
            info.is_riichi ? (mahcu::kActionRiichiDiscardFirst + info.obs_t37) : info.obs_t37;
        build_obs_pre_states(root, worlds_src, info, k_sz, default_rules, pre_states);
        tiled_batch.upload_states_async(pre_states.data(), cur_k, stream);
        cuda_check(
            cudaMemsetAsync(roll_turn.d_dec_cursor, 0, 3U * sizeof(std::uint32_t), stream),
            "r1 obs zero"
        );
        tiled_batch.encode_packet_v71_async(roll_turn, stream);
        cp_async(
            h_bcur_pin.data(),
            roll_turn.d_dec_cursor,
            3U * sizeof(std::uint32_t),
            cudaMemcpyDeviceToHost,
            stream
        );
        cp_async(
            h_roll_slot.data(),
            roll_turn.slot,
            k_sz * sizeof(std::uint16_t),
            cudaMemcpyDeviceToHost,
            stream
        );
        cuda_check(cudaStreamSynchronize(stream), "r1 obs cur+slot sync");
        const int nd = std::min(cur_k, static_cast<int>(h_bcur_pin[0]));
        if (nd <= 0) {
            continue;
        }
        sir_rows.clear();
        sir_slots.clear();
        sir_rows.reserve(static_cast<std::size_t>(nd));
        sir_slots.reserve(static_cast<std::size_t>(nd));
        for (int d = 0; d < nd; ++d) {
            const int sl = static_cast<int>(h_roll_slot[static_cast<std::size_t>(d)]);
            if (sl >= 0 && sl < cur_k) {
                sir_rows.push_back(static_cast<std::uint32_t>(d));
                sir_slots.push_back(sl);
            }
        }
        const std::uint32_t na = gather_roll_rows_sync(sir_rows);
        if (na == 0U) {
            continue;
        }
        roll_ws.bind_for(*actor);
        V71ForwardInputs sfi{};
        sfi.tokens_f32 = roll_gv.dst_tok_f32;
        sfi.desc_i8 = roll_gv.dst_desc;
        sfi.offsets = roll_gv.dst_off;
        sfi.legal_count = roll_gv.dst_lc;
        sfi.batch = static_cast<int>(sir_rows.size());
        sfi.total_cands = static_cast<int>(na);
        sfi.cand_cap = static_cast<int>(na);
        sfi.expect_backward = false;
        sfi.run_critic = false;
        sfi.run_value_hl = false;
        V71ForwardOutputs sfo{};
        sfo.logits_out = d_roll_logits;
        runner.forward(*actor, roll_ws.workspace(), sfi, sfo, stream);
        cp_async(
            h_roll_logits.data(),
            d_roll_logits,
            static_cast<std::size_t>(na) * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        );
        cuda_check(cudaStreamSynchronize(stream), "r1 obs fwd sync");

        std::vector<double> world_p(k_sz, 1.0e-4);
        const auto nr = static_cast<int>(sir_rows.size());
        for (int r = 0; r < nr; ++r) {
            const auto ru = static_cast<std::size_t>(r);
            const int sl = sir_slots[ru];
            const auto off = static_cast<std::size_t>(h_roll_off[ru]);
            const int dlc = static_cast<int>(h_roll_lc[ru]);
            float mz = -std::numeric_limits<float>::infinity();
            for (int c = 0; c < dlc; ++c) {
                const float z = h_roll_logits[off + static_cast<std::size_t>(c)];
                if (std::isfinite(z)) {
                    mz = std::max(mz, z);
                }
            }
            if (!std::isfinite(mz)) {
                continue;
            }
            double sum_e = 0.0;
            double tgt_e = 0.0;
            for (int c = 0; c < dlc; ++c) {
                const float z = h_roll_logits[off + static_cast<std::size_t>(c)];
                if (!std::isfinite(z)) {
                    continue;
                }
                const double e = std::exp(static_cast<double>(z - mz));
                sum_e += e;
                const int aid = static_cast<int>(static_cast<std::uint8_t>(
                    h_roll_desc[(off + static_cast<std::size_t>(c)) * kActionWidth]
                ));
                if (aid == target_act ||
                    (info.is_riichi && info.obs_tsumo && aid == mahcu::kActionRiichiTsumogiri)) {
                    tgt_e += e;
                }
            }
            if (sum_e > 0.0) {
                world_p[static_cast<std::size_t>(sl)] = std::max(tgt_e / sum_e, 1.0e-4);
            }
        }
        for (std::size_t k = 0U; k < k_sz; ++k) {
            logw[k] += std::log(world_p[k]);
        }
    }
    return logw;
}

// Hybrid Independent-MH + physical RingSwap Metropolis-Hastings belief refiner (arXiv:2311.14651)
// with Obscuro B.3.2 defensive prior-anchor worlds. Refines `sampled` in place and re-injects.
void V71Rung1SearchRunner::Impl::refine_worlds_mcmc(
    const mahcu::State& root,
    int hero,
    const RootEvalOut& re,
    std::uint64_t seed,
    int cur_k,
    const V71Rung1SearchConfig& cfg,
    V71Rung1SearchStats& stats
) {
    if (cfg.mcmc_steps <= 0 || cur_k < 4 || tables_ptr == nullptr) {
        return;
    }
    const std::vector<ObsOppInfo> obs_opps = collect_obs_opps(root, hero, cfg.mcmc_tedashi);
    if (obs_opps.empty()) {
        return;
    }
    std::vector<int> tedashi_rels;
    std::uint8_t non_rii_mask = 0U;
    for (int rel = 0; rel < 3; ++rel) {
        const int opp = (hero + 1 + rel) & 3;
        if (root.players.riichi[opp] == 0) {
            non_rii_mask |= static_cast<std::uint8_t>(1U << static_cast<unsigned int>(rel));
        }
    }
    for (const ObsOppInfo& o : obs_opps) {
        if (!o.is_riichi) {
            tedashi_rels.push_back(o.rel);
        }
    }

    const int anchor_k = std::clamp(
        static_cast<int>(
            std::floor(std::clamp(cfg.mcmc_anchor_frac, 0.0F, 0.9F) * static_cast<float>(cur_k))
        ),
        0,
        cur_k - 1
    );
    const int anchor_stride = (anchor_k > 0) ? std::max(1, cur_k / anchor_k) : 0;
    auto is_anchor_world = [&](int k) noexcept -> bool {
        return anchor_stride > 0 && (k % anchor_stride) == 0;
    };
    std::vector<double> cur_ll = eval_obs_loglik_batch(root, sampled, cur_k, obs_opps);
    V71BeliefSampleResult prop{};
    std::vector<float> log_pr(static_cast<std::size_t>(cur_k), 0.0F);
    bool any_accepted = false;

    for (int step = 0; step < cfg.mcmc_steps; ++step) {
        const std::uint64_t sseed =
            seed ^ (static_cast<std::uint64_t>(step + 1) * std::uint64_t{0x94D049BB133111EB});
        const bool do_ringswap = ((step & 1) == 1) && !tedashi_rels.empty();
        std::ranges::fill(log_pr, 0.0F);
        if (!do_ringswap) {
            // Exact Independent-MH prior re-proposal: q(w') = P_prior(w') cancels analytically!
            sample_v71_belief_worlds_host(
                root,
                hero,
                re.has_beliefs ? re.b1.data() : nullptr,
                re.has_beliefs ? re.b2a.data() : nullptr,
                re.has_beliefs ? re.b2b.data() : nullptr,
                cur_k,
                sseed,
                prop
            );
        } else {
            // Exact physical-slot RingSwap local move on non-Riichi tedashi opponent(s).
            prop = sampled;
            const int tgt_rel =
                tedashi_rels[static_cast<std::size_t>(step / 2) % tedashi_rels.size()];
            for (int k = 0; k < cur_k; ++k) {
                if (is_anchor_world(k)) {
                    continue;
                }
                const auto ku = static_cast<std::size_t>(k);
                log_pr[ku] = propose_v71_ringswap_world(
                    sampled,
                    k,
                    tgt_rel,
                    non_rii_mask,
                    re.has_beliefs ? re.b1.data() : nullptr,
                    sseed ^ (static_cast<std::uint64_t>(k) * std::uint64_t{0xBF58476D1CE4E5B9}),
                    prop.opp_hands_3x34.data() + ku * 3U * mahcu::kTileTypes,
                    prop.opp_aka_3x3.data() + ku * 3U * 3U,
                    prop.wall_bag_34.data() + ku * mahcu::kTileTypes,
                    prop.wall_aka_3.data() + ku * 3U
                );
            }
        }
        const std::vector<double> prop_ll = eval_obs_loglik_batch(root, prop, cur_k, obs_opps);
        for (int k = 0; k < cur_k; ++k) {
            if (is_anchor_world(k)) {
                continue;
            }
            const auto ku = static_cast<std::size_t>(k);
            ++stats.mcmc_proposals;
            const double log_a = (prop_ll[ku] - cur_ll[ku]) + static_cast<double>(log_pr[ku]);
            const double u = std::max(crn_unit_uniform(sseed, k, step, hero), 1.0e-12);
            if (log_a >= 0.0 || std::log(u) < log_a) {
                std::copy_n(
                    prop.opp_hands_3x34.data() + ku * 3U * mahcu::kTileTypes,
                    3U * mahcu::kTileTypes,
                    sampled.opp_hands_3x34.data() + ku * 3U * mahcu::kTileTypes
                );
                std::copy_n(
                    prop.opp_aka_3x3.data() + ku * 3U * 3U,
                    3U * 3U,
                    sampled.opp_aka_3x3.data() + ku * 3U * 3U
                );
                std::copy_n(
                    prop.wall_bag_34.data() + ku * mahcu::kTileTypes,
                    mahcu::kTileTypes,
                    sampled.wall_bag_34.data() + ku * mahcu::kTileTypes
                );
                std::copy_n(
                    prop.wall_aka_3.data() + ku * 3U,
                    3U,
                    sampled.wall_aka_3.data() + ku * 3U
                );
                cur_ll[ku] = prop_ll[ku];
                ++stats.mcmc_accepts;
                any_accepted = true;
            }
        }
    }
    ++stats.mcmc_turns;
    if (any_accepted) {
        upload_and_inject_sampled_worlds(root, hero, cur_k);
    }
}

// Exact Bayesian Policy-Likelihood belief reweighting (Defensive IS) for Riichi (+ optional
// non-Riichi latest tedashi) opponents.
std::vector<float> V71Rung1SearchRunner::Impl::compute_sir_riichi_weights(
    const mahcu::State& root,
    int hero,
    int cur_k,
    const V71Rung1SearchConfig& cfg,
    V71Rung1SearchStats& stats
) {
    const auto k_sz = static_cast<std::size_t>(cur_k);
    std::vector<float> w_out(k_sz, 1.0F / static_cast<float>(cur_k));
    if ((!cfg.enable_sir_riichi && !cfg.enable_sir_tedashi) || cur_k <= 1 ||
        tables_ptr == nullptr) {
        return w_out;
    }
    const std::vector<ObsOppInfo> obs_opps = collect_obs_opps(root, hero, cfg.enable_sir_tedashi);
    if (obs_opps.empty()) {
        return w_out;
    }
    const std::vector<double> logw = eval_obs_loglik_batch(root, sampled, cur_k, obs_opps);
    double mean_lw = 0.0;
    for (double lw : logw) {
        mean_lw += lw;
    }
    mean_lw /= static_cast<double>(cur_k);
    const auto lo = static_cast<double>(std::max(cfg.sir_clip_lo, 1.0e-3F));
    const auto hi = static_cast<double>(std::max(cfg.sir_clip_hi, cfg.sir_clip_lo));
    double sum_w = 0.0;
    for (std::size_t k = 0U; k < k_sz; ++k) {
        const double r = std::clamp(std::exp(logw[k] - mean_lw), lo, hi);
        w_out[k] = static_cast<float>(r);
        sum_w += r;
    }
    const float inv =
        (sum_w > 0.0) ? static_cast<float>(1.0 / sum_w) : (1.0F / static_cast<float>(cur_k));
    const float mix = std::clamp(cfg.sir_prior_mix, 0.0F, 1.0F);
    const float unif = 1.0F / static_cast<float>(cur_k);
    for (float& w : w_out) {
        w = (1.0F - mix) * (w * inv) + mix * unif;
    }
    ++stats.sir_reweighted_turns;
    return w_out;
}

}  // namespace hydra3::v71
