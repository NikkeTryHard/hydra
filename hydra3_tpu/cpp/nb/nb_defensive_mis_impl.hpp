#pragma once

#include "mahcu_tpu_belief_search.hpp"
#include "nb_common.hpp"
#include "nb_defensive_mis_worker.hpp"
#include "nb_parse_common.hpp"
#include "nb_parse_state.hpp"
#include "nb_parse_wtrue.hpp"
#include "nb_views.hpp"
#include "v8_defensive_mis_sampler.hpp"

namespace hydra3::tpu_nb {

inline nb::dict sample_defensive_mis_worlds_batch_py(
    hydra3::tpu_host::BeliefSearchPool& sp,
    const nb::object& state_bytes_list,
    const nb::object& b1_probs,
    const nb::object& b2_probs,
    const nb::object& shortlist_tile_faces,
    int k_ordinary,
    int k_marked_ron,
    int k_marked_hv,
    std::uint64_t seed,
    const nb::object& genbutsu_3x34,
    float b2_logit_bias,
    bool b2_is_nwm,
    double alpha_bag,
    double alpha_tenpai,
    const nb::object& beta_bag_34,
    const nb::object& beta_tenpai_34,
    bool use_a2_mixture,
    double scarcity_delta,
    bool non_riichi_genbutsu,
    const nb::object& w_true_u8,
    const nb::object& root_seeds_u64
) {
    const std::vector<mahcu::State> roots =
        parse_state_bytes_list(state_bytes_list, "sample_defensive_mis_worlds_batch");
    const int G = static_cast<int>(roots.size());
    const auto gu = static_cast<std::size_t>(G);

    if (k_ordinary < 1) {
        throw std::invalid_argument("sample_defensive_mis_worlds_batch: k_ordinary must be >= 1");
    }
    if (k_marked_ron < 0) {
        throw std::invalid_argument("sample_defensive_mis_worlds_batch: k_marked_ron must be >= 0");
    }
    if (k_marked_hv < 0) {
        throw std::invalid_argument("sample_defensive_mis_worlds_batch: k_marked_hv must be >= 0");
    }
    const std::int64_t k_tot64 = static_cast<std::int64_t>(k_ordinary) +
        static_cast<std::int64_t>(k_marked_ron) + static_cast<std::int64_t>(k_marked_hv);
    if (k_tot64 <= 0 || k_tot64 > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "sample_defensive_mis_worlds_batch: total K out of valid range"
        );
    }
    const int K = static_cast<int>(k_tot64);
    if (!std::isfinite(scarcity_delta) || scarcity_delta <= 0.0 || scarcity_delta > 1.0) {
        throw std::invalid_argument(
            "sample_defensive_mis_worlds_batch: scarcity_delta must be in (0, 1]"
        );
    }
    if (!std::isfinite(b2_logit_bias) || !std::isfinite(alpha_bag) ||
        !std::isfinite(alpha_tenpai)) {
        throw std::invalid_argument(
            "sample_defensive_mis_worlds_batch: b2_logit_bias, alpha_bag, and alpha_tenpai must "
            "be finite"
        );
    }

    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_b1, h_b2, h_gb, h_w_true, h_rseeds;
    const float* p_b1 = parse_opt_f32_flat(b1_probs, gu * 148U, "b1_probs", h_b1);
    const float* p_b2 = parse_opt_f32_flat(b2_probs, gu * 102U, "b2_probs", h_b2);
    const std::uint8_t* p_gb = parse_opt_u8_flat(genbutsu_3x34, gu * 102U, "genbutsu_3x34", h_gb);
    const std::uint64_t* p_root_seeds =
        parse_opt_root_seeds_u64(root_seeds_u64, gu, "sample_defensive_mis_worlds_batch", h_rseeds);
    const ParsedWTrueU8 parsed_w_true =
        parse_opt_w_true_u8(w_true_u8, G, "sample_defensive_mis_worlds_batch", h_w_true);
    if (parsed_w_true.present && parsed_w_true.width == 34U && k_marked_hv > 0) {
        throw std::invalid_argument(
            "sample_defensive_mis_worlds_batch: w_true_u8 must be 37-wide when k_marked_hv > 0"
        );
    }

    std::vector<std::uint64_t> req_masks;
    parse_opt_shortlist_masks(shortlist_tile_faces, G, req_masks);

    std::array<double, kJointDfaFaces> beta_bag{};
    std::array<double, kJointDfaFaces> beta_tenpai{};
    parse_opt_f64_34(beta_bag_34, "beta_bag_34", beta_bag);
    parse_opt_f64_34(beta_tenpai_34, "beta_tenpai_34", beta_tenpai);

    const auto ku = static_cast<std::size_t>(K);
    const std::size_t gk = gu * ku;
    auto worlds_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gk * 148U));
    auto valid_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gk));
    auto log_w_mis_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gk));
    auto log_w_base_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gk));
    auto branch_id_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gk));
    auto in_e_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gk));
    auto in_v_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gk));
    auto p_e_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto p_v_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto target_seat_buf = std::make_unique<std::int32_t[]>(std::max<std::size_t>(1U, gu));
    auto eff_g_mask_buf = std::make_unique<std::uint64_t[]>(std::max<std::size_t>(1U, gu));
    auto lam_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu * 3U));
    std::unique_ptr<double[]> w_true_log_w_base_buf;
    std::unique_ptr<double[]> w_true_log_w_mis_buf;
    std::unique_ptr<std::uint8_t[]> w_true_valid_buf;
    std::unique_ptr<std::uint8_t[]> w_true_in_e_buf;
    std::unique_ptr<std::uint8_t[]> w_true_in_v_buf;
    if (parsed_w_true.present) {
        w_true_log_w_base_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
        w_true_log_w_mis_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
        w_true_valid_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu));
        w_true_in_e_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu));
        w_true_in_v_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu));
    }

    std::atomic<std::int64_t> dead_end_total{0};
    std::atomic<std::int64_t> fallback_total{0};
    std::atomic<std::int64_t> raw_riichi_invalid_total{0};

    if (G > 0) {
        std::vector<int> lpt_order;
        std::vector<std::uint8_t> lpt_key;
        if (G > 1 && sp.num_threads() > 1) {
            lpt_order.resize(gu);
            lpt_key.resize(gu);
            for (int g = 0; g < G; ++g) {
                const auto g_idx = static_cast<std::size_t>(g);
                lpt_order[g_idx] = g;
                const mahcu::State& st = roots[g_idx];
                const int hero = static_cast<int>(st.current_player) & 3;
                int n_rii = 0;
                for (int s = 0; s < kJointDfaOpps; ++s) {
                    const int op = (hero + 1 + s) & 3;
                    if (st.players.riichi[op] || st.players.riichi_declared[op]) {
                        ++n_rii;
                    }
                }
                const int has_req = ((req_masks[g_idx] & kJointDfaMask34) != 0ULL) ? 1 : 0;
                lpt_key[g_idx] = static_cast<std::uint8_t>((n_rii << 1) | has_req);
            }
            std::sort(lpt_order.begin(), lpt_order.end(), [&](int a, int b) noexcept {
                const std::uint8_t ka = lpt_key[static_cast<std::size_t>(a)];
                const std::uint8_t kb = lpt_key[static_cast<std::size_t>(b)];
                return (ka != kb) ? (ka > kb) : (a < b);
            });
        }

        DefensiveMisWorldsBatchWorker worker{};
        worker.roots = roots.data();
        worker.rules = &sp.rules();
        worker.b1_ptr = p_b1;
        worker.b2_ptr = p_b2;
        worker.gb_ptr = p_gb;
        worker.req_masks_ptr = req_masks.data();
        worker.root_seeds_ptr = p_root_seeds;
        worker.root_order_ptr = lpt_order.empty() ? nullptr : lpt_order.data();
        if (parsed_w_true.present) {
            worker.w_true_ptr = parsed_w_true.ptr;
            worker.w_true_width = parsed_w_true.width;
            worker.w_true_stride = parsed_w_true.stride;
            worker.out_w_true_log_w_base = w_true_log_w_base_buf.get();
            worker.out_w_true_log_w_mis = w_true_log_w_mis_buf.get();
            worker.out_w_true_valid = w_true_valid_buf.get();
            worker.out_w_true_in_e = w_true_in_e_buf.get();
            worker.out_w_true_in_v = w_true_in_v_buf.get();
        }
        worker.out_worlds = worlds_buf.get();
        worker.out_valid = valid_buf.get();
        worker.out_log_w_mis = log_w_mis_buf.get();
        worker.out_log_w_base = log_w_base_buf.get();
        worker.out_branch_id = branch_id_buf.get();
        worker.out_in_e = in_e_buf.get();
        worker.out_in_v = in_v_buf.get();
        worker.out_p_e = p_e_buf.get();
        worker.out_p_v = p_v_buf.get();
        worker.out_target_seat = target_seat_buf.get();
        worker.out_eff_g_mask = eff_g_mask_buf.get();
        worker.out_lam = lam_buf.get();
        worker.dead_end_total = &dead_end_total;
        worker.fallback_total = &fallback_total;
        worker.raw_riichi_invalid_total = &raw_riichi_invalid_total;
        worker.k_ordinary = k_ordinary;
        worker.k_marked_ron = k_marked_ron;
        worker.k_marked_hv = k_marked_hv;
        worker.K = K;
        worker.seed = seed;
        worker.b2_logit_bias = b2_logit_bias;
        worker.b2_is_nwm = b2_is_nwm;
        worker.alpha_bag = alpha_bag;
        worker.alpha_tenpai = alpha_tenpai;
        worker.beta_bag = beta_bag;
        worker.beta_tenpai = beta_tenpai;
        worker.use_a2_mixture = use_a2_mixture;
        worker.scarcity_delta = scarcity_delta;
        worker.non_riichi_genbutsu = non_riichi_genbutsu;

        nb::gil_scoped_release release;
        (void)hydra3::v8_dfa::UnifiedTenpaiAutomaton::global();
        (void)hydra3::v8_joint_dfa::MarkedGenbutsuAutomaton::global();
        (void)hydra3::v8_joint_dfa::HalfSuitGenbutsuWitness::global();
        if (sp.num_threads() <= 1 || G <= 1) {
            worker(0, G);
        } else {
            sp.pool().parallel_for_dynamic(G, 1, worker);
        }
    }

    nb::dict out;
    out["worlds_4x37"] = wrap_owned_nd(worlds_buf, {gu, ku, 4U, 37U});
    out["world_valid"] = wrap_owned_nd(valid_buf, {gu, ku});
    out["log_w_mis_f64"] = wrap_owned_nd(log_w_mis_buf, {gu, ku});
    out["log_w_base_f64"] = wrap_owned_nd(log_w_base_buf, {gu, ku});
    out["branch_id_u8"] = wrap_owned_nd(branch_id_buf, {gu, ku});
    out["in_e_u8"] = wrap_owned_nd(in_e_buf, {gu, ku});
    out["in_v_u8"] = wrap_owned_nd(in_v_buf, {gu, ku});
    out["p_e_f64"] = wrap_owned_nd(p_e_buf, {gu});
    out["p_v_f64"] = wrap_owned_nd(p_v_buf, {gu});
    out["target_seat_i32"] = wrap_owned_nd(target_seat_buf, {gu});
    out["eff_g_mask_u64"] = wrap_owned_nd(eff_g_mask_buf, {gu});
    out["lam_f64"] = wrap_owned_nd(lam_buf, {gu, 3U});
    if (parsed_w_true.present) {
        out["w_true_log_w_base_f64"] = wrap_owned_nd(w_true_log_w_base_buf, {gu});
        out["w_true_log_w_mis_f64"] = wrap_owned_nd(w_true_log_w_mis_buf, {gu});
        out["w_true_valid_u8"] = wrap_owned_nd(w_true_valid_buf, {gu});
        out["w_true_in_e_u8"] = wrap_owned_nd(w_true_in_e_buf, {gu});
        out["w_true_in_v_u8"] = wrap_owned_nd(w_true_in_v_buf, {gu});
    }
    out["dead_end_count"] = nb::int_(dead_end_total.load(std::memory_order_relaxed));
    out["fallback_count"] = nb::int_(fallback_total.load(std::memory_order_relaxed));
    out["raw_riichi_invalid"] = nb::int_(raw_riichi_invalid_total.load(std::memory_order_relaxed));
    return out;
}

}  // namespace hydra3::tpu_nb
