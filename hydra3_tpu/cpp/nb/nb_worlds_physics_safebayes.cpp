// clang-format off
#include "nb_common.hpp"
// clang-format on

#include "mahcu_tpu_belief_search.hpp"
#include "nb_parse_common.hpp"
#include "nb_parse_state.hpp"
#include "nb_views.hpp"
#include "nb_world_dicts.hpp"

using namespace hydra3::tpu_nb;
using hydra3::tpu::RiichiSnapSlot;
using hydra3::tpu_host::BeliefSearchPool;
using hydra3::tpu_host::compute_true_ron_settlement_batch;
using hydra3::tpu_host::compute_world_physics_batch;
using hydra3::tpu_host::encode_safebayes_riichi_batch;
using hydra3::tpu_host::eval_live_wall_le3_batch;
using hydra3::tpu_host::extract_true_worlds_batch;
using hydra3::tpu_host::ExtractTrueWorldsBatchResult;
using hydra3::tpu_host::LiveWallLe3BatchResult;
using hydra3::tpu_host::SafeBayesRiichiBatchResult;
using hydra3::tpu_host::sample_conserved_worlds_b1_b2_batch;
using hydra3::tpu_host::SampleWorldsBatchOpts;
using hydra3::tpu_host::SampleWorldsBatchResult;
using hydra3::tpu_host::TrueRonSettlementBatchResult;
using hydra3::tpu_host::WorldPhysicsBatchResult;

void bind_worlds_b(nb::module_& m) {
    m.def(
        "eval_live_wall_le3_batch",
        [](BeliefSearchPool& sp,
           const nb::object& state_bytes_list,
           nb::ndarray<const std::uint8_t, nb::shape<-1, -1, 4, 37>, nb::c_contig, nb::device::cpu>
               worlds_4x37,
           const nb::object& world_valid,
           std::uint64_t seed,
           const nb::object& payoff) {
            const std::vector<mahcu::State> roots =
                parse_state_bytes_list(state_bytes_list, "eval_live_wall_le3_batch");
            const int G = static_cast<int>(roots.size());
            const int K = static_cast<int>(worlds_4x37.shape(1));
            if (static_cast<int>(worlds_4x37.shape(0)) != G) {
                throw std::invalid_argument(
                    "eval_live_wall_le3_batch: G mismatch between state_bytes_list and worlds_4x37"
                );
            }
            nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_wv;
            const std::uint8_t* p_wv = parse_opt_u8_flat(
                world_valid,
                static_cast<std::size_t>(G) * static_cast<std::size_t>(K),
                "world_valid",
                h_wv
            );
            float pf[4];
            parse_payoff4(payoff, pf);
            const std::uint8_t* w_ptr = worlds_4x37.data();
            LiveWallLe3BatchResult res;
            {
                nb::gil_scoped_release release;
                res = eval_live_wall_le3_batch(sp, roots.data(), G, w_ptr, p_wv, K, seed, pf);
            }
            return live_wall_le3_batch_to_dict(res);
        },
        nb::arg("sp"),
        nb::arg("state_bytes_list"),
        nb::arg("worlds_4x37"),
        nb::arg("world_valid") = nb::none(),
        nb::arg("seed") = 0ULL,
        nb::arg("payoff") = nb::none()
    );

    m.def(
        "sample_conserved_worlds_b1_b2_batch",
        [](BeliefSearchPool& sp,
           const nb::object& state_bytes_list,
           const nb::object& b1_probs,
           const nb::object& b2_wait_probs,
           int K,
           std::uint64_t seed,
           float defensive_temp,
           int defensive_count,
           const nb::object& genbutsu_3x34,
           float defensive_anchor_frac,
           bool enable_non_riichi_shanten_match,
           float b2_logit_bias,
           bool constructive_tenpai,
           bool b2_is_nwm) {
            const std::vector<mahcu::State> roots =
                parse_state_bytes_list(state_bytes_list, "sample_conserved_worlds_b1_b2_batch");
            const int G = static_cast<int>(roots.size());
            nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_b1, h_b2, h_gb;
            const float* p_b1 =
                parse_opt_f32_flat(b1_probs, static_cast<std::size_t>(G) * 148U, "b1_probs", h_b1);
            const float* p_b2 = parse_opt_f32_flat(
                b2_wait_probs,
                static_cast<std::size_t>(G) * 102U,
                "b2_wait_probs",
                h_b2
            );
            const std::uint8_t* p_gb = parse_opt_u8_flat(
                genbutsu_3x34,
                static_cast<std::size_t>(G) * 102U,
                "genbutsu_3x34",
                h_gb
            );
            SampleWorldsBatchOpts opts{};
            opts.seed = seed;
            opts.defensive_temp = defensive_temp;
            opts.defensive_count = defensive_count;
            opts.defensive_anchor_frac = defensive_anchor_frac;
            opts.enable_non_riichi_shanten_match = enable_non_riichi_shanten_match;
            opts.b2_logit_bias = b2_logit_bias;
            opts.constructive_tenpai = constructive_tenpai;
            opts.b2_is_nwm = b2_is_nwm;
            SampleWorldsBatchResult res;
            {
                nb::gil_scoped_release release;
                res = sample_conserved_worlds_b1_b2_batch(
                    sp,
                    roots.data(),
                    G,
                    p_b1,
                    p_b2,
                    K,
                    opts,
                    p_gb
                );
            }
            return sampled_worlds_batch_to_dict(res);
        },
        nb::arg("sp"),
        nb::arg("state_bytes_list"),
        nb::arg("b1_probs") = nb::none(),
        nb::arg("b2_wait_probs") = nb::none(),
        nb::arg("K") = 32,
        nb::arg("seed") = 0ULL,
        nb::arg("defensive_temp") = 1.35F,
        nb::arg("defensive_count") = 0,
        nb::arg("genbutsu_3x34") = nb::none(),
        nb::arg("defensive_anchor_frac") = 0.15F,
        nb::arg("enable_non_riichi_shanten_match") = true,
        nb::arg("b2_logit_bias") = 0.0F,
        nb::arg("constructive_tenpai") = false,
        nb::arg("b2_is_nwm") = false
    );

    m.def(
        "extract_true_worlds_batch",
        [](const nb::object& state_bytes_list, bool use_red_fives) {
            const std::vector<mahcu::State> roots =
                parse_state_bytes_list(state_bytes_list, "extract_true_worlds_batch");
            mahcu::RuleConfig rules = mahcu::RuleConfig::tenhou_houou();
            rules.use_red_fives = use_red_fives;
            ExtractTrueWorldsBatchResult res;
            {
                nb::gil_scoped_release release;
                res = extract_true_worlds_batch(roots, rules);
            }
            return extract_true_worlds_batch_to_dict(res);
        },
        nb::arg("state_bytes_list"),
        nb::arg("use_red_fives") = true,
        "Extract exact ground-truth hidden tile counts [G, 1, 4, 37] (opp0, opp1, opp2, wall) and "
        "conservation validity [G, 1] from raw MahCu State bytes."
    );

    m.def(
        "compute_world_physics_batch",
        [](BeliefSearchPool& sp,
           const nb::object& state_bytes_list,
           nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu> worlds_4x37,
           const nb::object& world_valid,
           bool use_red_fives) {
            const std::vector<mahcu::State> roots =
                parse_state_bytes_list(state_bytes_list, "compute_world_physics_batch");
            const int G = static_cast<int>(roots.size());
            if (worlds_4x37.ndim() != 4U || static_cast<int>(worlds_4x37.shape(0)) != G ||
                worlds_4x37.shape(2) != 4U || worlds_4x37.shape(3) != 37U) {
                throw std::invalid_argument(
                    "compute_world_physics_batch: worlds_4x37 must have shape (G, K, 4, 37)"
                );
            }
            const int K = static_cast<int>(worlds_4x37.shape(1));
            const auto gu = static_cast<std::size_t>(G);
            const auto ku = static_cast<std::size_t>(K);
            nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_wv;
            const std::uint8_t* p_wv = parse_opt_u8_flat(world_valid, gu * ku, "world_valid", h_wv);
            if (!world_valid.is_none() &&
                (h_wv.ndim() != 2U || static_cast<int>(h_wv.shape(0)) != G ||
                 static_cast<int>(h_wv.shape(1)) != K)) {
                throw std::invalid_argument(
                    "compute_world_physics_batch: world_valid must have shape (G, K)"
                );
            }
            mahcu::RuleConfig rules = sp.rules();
            rules.use_red_fives = use_red_fives;
            const std::uint8_t* w_ptr = worlds_4x37.data();
            WorldPhysicsBatchResult res;
            {
                nb::gil_scoped_release release;
                res = compute_world_physics_batch(sp, roots.data(), G, w_ptr, K, p_wv, rules);
            }
            return view_nd_or_empty(res.phys_u32, {gu, ku, 3U, 4U});
        },
        nb::arg("sp"),
        nb::arg("state_bytes_list"),
        nb::arg("worlds_4x37"),
        nb::arg("world_valid") = nb::none(),
        nb::arg("use_red_fives") = true,
        "Compute zero-copy SWAR opponent physics [G, K, 3, 4] uint32 (can_win_34, legal_ron_34, "
        "flags/shanten/wait_live/dora+red, omote base-point tier/bp10) across sampled or "
        "ground-truth worlds."
    );

    m.def(
        "compute_true_ron_settlement_batch",
        [](BeliefSearchPool& sp, const nb::object& state_bytes_list, bool use_red_fives) {
            const std::vector<mahcu::State> roots =
                parse_state_bytes_list(state_bytes_list, "compute_true_ron_settlement_batch");
            const int G = static_cast<int>(roots.size());
            mahcu::RuleConfig rules = sp.rules();
            rules.use_red_fives = use_red_fives;
            TrueRonSettlementBatchResult res;
            {
                nb::gil_scoped_release release;
                res = compute_true_ron_settlement_batch(sp, roots.data(), G, rules);
            }
            return true_ron_settlement_batch_to_dict(res);
        },
        nb::arg("sp"),
        nb::arg("state_bytes_list"),
        nb::arg("use_red_fives") = true,
        "Compute exact offline omote-only Ron settlement targets (ron_tier_u8 [G,3,34], "
        "ron_pts_f32 [G,3,34], opp_is_dealer_u8 [G,3], opp_is_riichi_u8 [G,3], valid_u8 [G]) "
        "from full ground-truth MahCu states. Offline supervision/diagnostics only."
    );

    m.def(
        "encode_safebayes_riichi_batch",
        [](BeliefSearchPool& sp,
           const nb::object& state_bytes_list,
           nb::ndarray<const std::uint8_t, nb::c_contig, nb::device::cpu> snaps_bytes,
           nb::ndarray<const std::uint8_t, nb::shape<-1, -1, 4, 37>, nb::c_contig, nb::device::cpu>
               worlds_4x37,
           const nb::object& world_valid,
           std::uint64_t seed,
           bool include_last_disc,
           int last_disc_min_turn) {
            const std::vector<mahcu::State> roots =
                parse_state_bytes_list(state_bytes_list, "encode_safebayes_riichi_batch");
            const int G = static_cast<int>(roots.size());
            if (snaps_bytes.ndim() != 3U || static_cast<int>(snaps_bytes.shape(0)) != G ||
                snaps_bytes.shape(1) != 4U || snaps_bytes.shape(2) != sizeof(RiichiSnapSlot)) {
                throw std::invalid_argument(
                    "encode_safebayes_riichi_batch: snaps_bytes must have shape "
                    "(G, 4, sizeof(RiichiSnapSlot))"
                );
            }
            const int K = static_cast<int>(worlds_4x37.shape(1));
            if (static_cast<int>(worlds_4x37.shape(0)) != G) {
                throw std::invalid_argument(
                    "encode_safebayes_riichi_batch: G mismatch between state_bytes_list and "
                    "worlds_4x37"
                );
            }
            const auto gu = static_cast<std::size_t>(G);
            const auto ku = static_cast<std::size_t>(K);
            nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_wv;
            const std::uint8_t* p_wv = parse_opt_u8_flat(world_valid, gu * ku, "world_valid", h_wv);
            const std::uint8_t* s_ptr = snaps_bytes.data();
            const std::uint8_t* w_ptr = worlds_4x37.data();
            SafeBayesRiichiBatchResult res;
            {
                nb::gil_scoped_release release;
                res = encode_safebayes_riichi_batch(
                    sp,
                    roots.data(),
                    G,
                    s_ptr,
                    w_ptr,
                    p_wv,
                    K,
                    seed,
                    include_last_disc,
                    last_disc_min_turn
                );
            }
            return safebayes_riichi_batch_to_dict(res);
        },
        nb::arg("sp"),
        nb::arg("state_bytes_list"),
        nb::arg("snaps_bytes"),
        nb::arg("worlds_4x37"),
        nb::arg("world_valid") = nb::none(),
        nb::arg("seed") = 0ULL,
        nb::arg("include_last_disc") = false,
        nb::arg("last_disc_min_turn") = 8
    );
}
