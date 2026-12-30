// clang-format off
#include "nb_common.hpp"
// clang-format on

#include "mahcu_tpu_pool.hpp"
#include "nb_parse_common.hpp"
#include "nb_parse_pool.hpp"
#include "nb_views.hpp"

using namespace hydra3::tpu_nb;
using hydra3::tpu_host::kStepStatsExtCount;
using hydra3::tpu_host::MahCuTpuPool;
using hydra3::tpu_host::RawKStageSpec;
using hydra3::tpu_host::StepEncodeOpts;
using hydra3::tpu_host::StepPackFlatResult;
using hydra3::tpu_host::StepPackFlatSplitResult;
using hydra3::tpu_host::StepStatsOut;

void bind_mahcu_tpu_pool_a(nb::module_& m) {
    nb::class_<MahCuTpuPool>(m, "MahCuTpuPool")
        .def(
            nb::init<
                const std::string&,
                int,
                int,
                int,
                std::uint64_t,
                int,
                int,
                bool,
                int,
                bool,
                bool,
                int,
                bool>(),
            nb::arg("tables_dir"),
            nb::arg("batch_per_cohort"),
            nb::arg("num_cohorts") = 2,
            nb::arg("num_threads") = 0,
            nb::arg("seed") = 1ULL,
            nb::arg("rank") = 0,
            nb::arg("tc_mult") = 16,
            nb::arg("privq_factorization_a") = false,
            nb::arg("crn_group") = 1,
            nb::arg("fork_per_seat_draw_queues") = true,
            nb::arg("enable_aivat_vr2") = false,
            nb::arg("wire_version") = mahcu::kWireVersionV72,
            nb::arg("packed_tok_pub") = false
        )
        .def(
            "reset_cohort",
            [](MahCuTpuPool& self,
               int cohort,
               bool encode_priv,
               bool skip_compact,
               bool encode_belief) {
                nb::gil_scoped_release release;
                self.reset_cohort(cohort, encode_priv, skip_compact, encode_belief);
            },
            nb::arg("cohort"),
            nb::arg("encode_priv") = true,
            nb::arg("skip_compact") = false,
            nb::arg("encode_belief") = true
        )
        .def(
            "reset_eval_quads",
            [](MahCuTpuPool& self,
               int cohort,
               std::uint64_t eval_seed,
               std::uint64_t quad_offset,
               bool encode_priv,
               bool skip_compact,
               bool swap_seats,
               bool indep_dir_seeds) {
                nb::gil_scoped_release release;
                self.reset_eval_quads(
                    cohort,
                    eval_seed,
                    quad_offset,
                    encode_priv,
                    skip_compact,
                    swap_seats,
                    indep_dir_seeds
                );
            },
            nb::arg("cohort"),
            nb::arg("eval_seed"),
            nb::arg("quad_offset") = 0ULL,
            nb::arg("encode_priv") = false,
            nb::arg("skip_compact") = false,
            nb::arg("swap_seats") = false,
            nb::arg("indep_dir_seeds") = true
        )
        .def(
            "reset_cohort_from_kyoku_specs",
            [](MahCuTpuPool& self,
               int cohort,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   round_idx,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> honba,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   riichi_sticks,
               nb::ndarray<const std::int32_t, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>
                   scores_4,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   init_dealer,
               nb::ndarray<const std::uint64_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> seeds,
               bool encode_priv,
               bool skip_compact,
               bool scores_in_pts) {
                const int b = self.batch_per_cohort();
                if (static_cast<int>(round_idx.shape(0)) != b ||
                    static_cast<int>(honba.shape(0)) != b ||
                    static_cast<int>(riichi_sticks.shape(0)) != b ||
                    static_cast<int>(scores_4.shape(0)) != b ||
                    static_cast<int>(init_dealer.shape(0)) != b ||
                    static_cast<int>(seeds.shape(0)) != b) {
                    throw std::invalid_argument(
                        "reset_cohort_from_kyoku_specs: all spec arrays must have length "
                        "batch_per_cohort"
                    );
                }
                MahCuTpuPool::KyokuSpecArrays specs{};
                specs.round_idx = round_idx.data();
                specs.honba = honba.data();
                specs.riichi_sticks = riichi_sticks.data();
                specs.scores_4 = scores_4.data();
                specs.init_dealer = init_dealer.data();
                specs.seeds = seeds.data();
                specs.scores_in_pts = scores_in_pts;
                nb::gil_scoped_release release;
                self.reset_cohort_from_kyoku_specs(cohort, specs, encode_priv, skip_compact);
            },
            nb::arg("cohort"),
            nb::arg("round_idx"),
            nb::arg("honba"),
            nb::arg("riichi_sticks"),
            nb::arg("scores_4"),
            nb::arg("init_dealer"),
            nb::arg("seeds"),
            nb::arg("encode_priv") = false,
            nb::arg("skip_compact") = true,
            nb::arg("scores_in_pts") = false
        )
        .def(
            "reset_lanes_from_kyoku_specs",
            [](MahCuTpuPool& self,
               int cohort,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   lane_ids,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   round_idx,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> honba,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   riichi_sticks,
               nb::ndarray<const std::int32_t, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>
                   scores_4,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   init_dealer,
               nb::ndarray<const std::uint64_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> seeds,
               bool encode_priv,
               bool skip_compact,
               bool scores_in_pts) {
                const int n = static_cast<int>(lane_ids.shape(0));
                if (static_cast<int>(round_idx.shape(0)) != n ||
                    static_cast<int>(honba.shape(0)) != n ||
                    static_cast<int>(riichi_sticks.shape(0)) != n ||
                    static_cast<int>(scores_4.shape(0)) != n ||
                    static_cast<int>(init_dealer.shape(0)) != n ||
                    static_cast<int>(seeds.shape(0)) != n) {
                    throw std::invalid_argument(
                        "reset_lanes_from_kyoku_specs: all spec arrays must match lane_ids length"
                    );
                }
                MahCuTpuPool::KyokuSpecArrays specs{};
                specs.round_idx = round_idx.data();
                specs.honba = honba.data();
                specs.riichi_sticks = riichi_sticks.data();
                specs.scores_4 = scores_4.data();
                specs.init_dealer = init_dealer.data();
                specs.seeds = seeds.data();
                specs.scores_in_pts = scores_in_pts;
                const auto* lid_ptr = lane_ids.data();
                nb::gil_scoped_release release;
                self.reset_lanes_from_kyoku_specs(
                    cohort,
                    lid_ptr,
                    n,
                    specs,
                    encode_priv,
                    skip_compact
                );
            },
            nb::arg("cohort"),
            nb::arg("lane_ids"),
            nb::arg("round_idx"),
            nb::arg("honba"),
            nb::arg("riichi_sticks"),
            nb::arg("scores_4"),
            nb::arg("init_dealer"),
            nb::arg("seeds"),
            nb::arg("encode_priv") = false,
            nb::arg("skip_compact") = true,
            nb::arg("scores_in_pts") = false
        )
        .def(
            "step_and_encode",
            [](MahCuTpuPool& self,
               int cohort,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   actions,
               bool encode_priv,
               bool auto_reset,
               bool skip_compact,
               bool stop_at_kyoku,
               bool compute_aivat,
               bool encode_belief,
               bool ch_local_input,
               const nb::object& hero_seat_mask_obj,
               const nb::object& out_step_stats_u32_obj) {
                const int batch = self.batch_per_cohort();
                if (static_cast<int>(actions.shape(0)) != batch) {
                    throw std::invalid_argument("actions length must equal batch_per_cohort");
                }
                nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> hm_hold;
                const auto* hm_ptr = parse_opt_hero_seat_mask(hero_seat_mask_obj, batch, hm_hold);
                nb::ndarray<std::uint32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> st_hold;
                auto* st_ptr = parse_opt_out_step_stats_u32(out_step_stats_u32_obj, st_hold);
                StepStatsOut stats{};
                const auto* ptr = actions.data();
                int actual_tc = 0;
                {
                    nb::gil_scoped_release release;
                    actual_tc = self.step_and_encode(
                        cohort,
                        ptr,
                        encode_priv,
                        auto_reset,
                        skip_compact,
                        stop_at_kyoku,
                        compute_aivat,
                        encode_belief,
                        ch_local_input,
                        hm_ptr,
                        st_ptr != nullptr ? &stats : nullptr
                    );
                }
                if (st_ptr != nullptr) {
                    stats.store_to_u32(st_ptr);
                }
                return actual_tc;
            },
            nb::arg("cohort"),
            nb::arg("actions"),
            nb::arg("encode_priv") = true,
            nb::arg("auto_reset") = true,
            nb::arg("skip_compact") = false,
            nb::arg("stop_at_kyoku") = false,
            nb::arg("compute_aivat") = true,
            nb::arg("encode_belief") = true,
            nb::arg("ch_local_input") = false,
            nb::arg("hero_seat_mask") = nb::none(),
            nb::arg("out_step_stats_u32") = nb::none()
        )
        .def(
            "step_encode_and_pack_flat_u32",
            [](MahCuTpuPool& pool,
               int cohort,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   actions,
               int b_maj,
               int b_min,
               const nb::object& seat_is_minor_obj,
               bool encode_priv,
               bool auto_reset,
               bool skip_compact,
               bool stop_at_kyoku,
               bool compute_aivat,
               bool encode_belief,
               int stage_buf_slot,
               int stage_k_slot,
               int stage_k_steps,
               bool skip_belief_targets,
               const nb::object& comb_out_obj,
               bool ch_local_input,
               const nb::object& replacement_seat_is_minor_obj,
               const nb::object& hero_seat_mask_obj,
               const nb::object& out_step_stats_u32_obj,
               const nb::object& out_ev_trunc_cnt_obj) {
                const int batch = pool.batch_per_cohort();
                if (static_cast<int>(actions.shape(0)) != batch) {
                    throw std::invalid_argument("actions length must equal batch_per_cohort");
                }
                nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> sm_hold;
                bool per_seat = false;
                const auto* sm_ptr =
                    parse_opt_seat_is_minor(seat_is_minor_obj, batch, sm_hold, per_seat);
                nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> rsm_hold;
                const auto* rsm_ptr = parse_opt_replacement_seat_is_minor(
                    replacement_seat_is_minor_obj,
                    batch,
                    sm_ptr != nullptr,
                    per_seat,
                    rsm_hold
                );
                nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> hm_hold;
                const auto* hm_ptr = parse_opt_hero_seat_mask(hero_seat_mask_obj, batch, hm_hold);
                nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> comb_hold;
                auto* comb_ptr = parse_opt_comb_out(comb_out_obj, batch, comb_hold);
                nb::ndarray<std::uint32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> st_hold;
                auto* st_ptr = parse_opt_out_step_stats_u32(out_step_stats_u32_obj, st_hold);
                const bool want_stats = (st_ptr != nullptr) || (!out_ev_trunc_cnt_obj.is_none());
                StepStatsOut stats{};
                const auto* act_ptr = actions.data();
                const StepEncodeOpts opts{
                    encode_priv,
                    auto_reset,
                    skip_compact,
                    stop_at_kyoku,
                    compute_aivat,
                    encode_belief,
                    ch_local_input
                };
                const RawKStageSpec stage{
                    stage_buf_slot,
                    stage_k_slot,
                    stage_k_steps,
                    skip_belief_targets
                };
                StepPackFlatResult res{};
                {
                    nb::gil_scoped_release release;
                    res = pool.step_encode_and_pack_flat_u32(
                        cohort,
                        act_ptr,
                        sm_ptr,
                        per_seat,
                        b_maj,
                        b_min,
                        opts,
                        stage,
                        comb_ptr,
                        rsm_ptr,
                        hm_ptr,
                        want_stats ? &stats : nullptr
                    );
                }
                if (st_ptr != nullptr) {
                    stats.store_to_u32(st_ptr);
                }
                write_opt_ev_trunc_cnt(out_ev_trunc_cnt_obj, stats.ev_trunc_cnt);
                auto& fb = *res.fb;
                const std::size_t tw = fb.layout.total_words;
                const std::size_t bm = static_cast<std::size_t>(b_maj);
                const std::size_t bn = static_cast<std::size_t>(b_min);
                return nb::make_tuple(
                    nb::int_(res.actual_tc),
                    view_nd_or_empty(fb.flat_u32, {tw}),
                    nb::int_(fb.last_n_maj),
                    nb::int_(fb.last_n_min),
                    nb::bool_(fb.last_overflow),
                    view_nd_or_empty(fb.maj_gids, {bm}),
                    view_nd_or_empty(fb.min_gids, {bn})
                );
            },
            nb::arg("cohort"),
            nb::arg("actions"),
            nb::arg("b_maj"),
            nb::arg("b_min"),
            nb::arg("seat_is_minor") = nb::none(),
            nb::arg("encode_priv") = true,
            nb::arg("auto_reset") = true,
            nb::arg("skip_compact") = true,
            nb::arg("stop_at_kyoku") = false,
            nb::arg("compute_aivat") = true,
            nb::arg("encode_belief") = true,
            nb::arg("stage_buf_slot") = -1,
            nb::arg("stage_k_slot") = 0,
            nb::arg("stage_k_steps") = 0,
            nb::arg("skip_belief_targets") = false,
            nb::arg("comb_out") = nb::none(),
            nb::arg("ch_local_input") = false,
            nb::arg("replacement_seat_is_minor") = nb::none(),
            nb::arg("hero_seat_mask") = nb::none(),
            nb::arg("out_step_stats_u32") = nb::none(),
            nb::arg("out_ev_trunc_cnt") = nb::none()
        )
        .def(
            "step_encode_and_pack_flat_split",
            [](MahCuTpuPool& pool,
               int cohort,
               nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>
                   actions,
               int b_maj,
               int b_min,
               const nb::object& seat_is_minor_obj,
               bool encode_priv,
               bool auto_reset,
               bool skip_compact,
               bool stop_at_kyoku,
               bool compute_aivat,
               bool encode_belief,
               int stage_buf_slot,
               int stage_k_slot,
               int stage_k_steps,
               bool skip_belief_targets,
               const nb::object& comb_out_obj,
               bool ch_local_input,
               const nb::object& replacement_seat_is_minor_obj,
               const nb::object& hero_seat_mask_obj,
               const nb::object& out_step_stats_u32_obj,
               const nb::object& out_ev_trunc_cnt_obj) {
                const int batch = pool.batch_per_cohort();
                if (static_cast<int>(actions.shape(0)) != batch) {
                    throw std::invalid_argument("actions length must equal batch_per_cohort");
                }
                nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> sm_hold;
                bool per_seat = false;
                const auto* sm_ptr =
                    parse_opt_seat_is_minor(seat_is_minor_obj, batch, sm_hold, per_seat);
                nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> rsm_hold;
                const auto* rsm_ptr = parse_opt_replacement_seat_is_minor(
                    replacement_seat_is_minor_obj,
                    batch,
                    sm_ptr != nullptr,
                    per_seat,
                    rsm_hold
                );
                nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> hm_hold;
                const auto* hm_ptr = parse_opt_hero_seat_mask(hero_seat_mask_obj, batch, hm_hold);
                nb::ndarray<std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> comb_hold;
                auto* comb_ptr = parse_opt_comb_out(comb_out_obj, batch, comb_hold);
                nb::ndarray<std::uint32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> st_hold;
                auto* st_ptr = parse_opt_out_step_stats_u32(out_step_stats_u32_obj, st_hold);
                const bool want_stats = (st_ptr != nullptr) || (!out_ev_trunc_cnt_obj.is_none());
                StepStatsOut stats{};
                const auto* act_ptr = actions.data();
                const StepEncodeOpts opts{
                    encode_priv,
                    auto_reset,
                    skip_compact,
                    stop_at_kyoku,
                    compute_aivat,
                    encode_belief,
                    ch_local_input
                };
                const RawKStageSpec stage{
                    stage_buf_slot,
                    stage_k_slot,
                    stage_k_steps,
                    skip_belief_targets
                };
                StepPackFlatSplitResult res{};
                {
                    nb::gil_scoped_release release;
                    res = pool.step_encode_and_pack_flat_split(
                        cohort,
                        act_ptr,
                        sm_ptr,
                        per_seat,
                        b_maj,
                        b_min,
                        opts,
                        stage,
                        comb_ptr,
                        rsm_ptr,
                        hm_ptr,
                        want_stats ? &stats : nullptr
                    );
                }
                if (st_ptr != nullptr) {
                    stats.store_to_u32(st_ptr);
                }
                write_opt_ev_trunc_cnt(out_ev_trunc_cnt_obj, stats.ev_trunc_cnt);
                auto& fb = *res.view.fb;
                const std::size_t bm = static_cast<std::size_t>(b_maj);
                const std::size_t bn = static_cast<std::size_t>(b_min);
                return nb::make_tuple(
                    nb::int_(res.actual_tc),
                    view_shared_nd_or_empty(
                        res.view.bf16_u16,
                        fb.flat_u32.owner,
                        {res.view.bf16_u16_len}
                    ),
                    view_shared_nd_or_empty(
                        res.view.tail_u32,
                        fb.flat_u32.owner,
                        {res.view.tail_u32_len}
                    ),
                    nb::int_(fb.last_n_maj),
                    nb::int_(fb.last_n_min),
                    nb::bool_(fb.last_overflow),
                    view_nd_or_empty(fb.maj_gids, {bm}),
                    view_nd_or_empty(fb.min_gids, {bn})
                );
            },
            nb::arg("cohort"),
            nb::arg("actions"),
            nb::arg("b_maj"),
            nb::arg("b_min"),
            nb::arg("seat_is_minor") = nb::none(),
            nb::arg("encode_priv") = true,
            nb::arg("auto_reset") = true,
            nb::arg("skip_compact") = true,
            nb::arg("stop_at_kyoku") = false,
            nb::arg("compute_aivat") = true,
            nb::arg("encode_belief") = true,
            nb::arg("stage_buf_slot") = -1,
            nb::arg("stage_k_slot") = 0,
            nb::arg("stage_k_steps") = 0,
            nb::arg("skip_belief_targets") = false,
            nb::arg("comb_out") = nb::none(),
            nb::arg("ch_local_input") = false,
            nb::arg("replacement_seat_is_minor") = nb::none(),
            nb::arg("hero_seat_mask") = nb::none(),
            nb::arg("out_step_stats_u32") = nb::none(),
            nb::arg("out_ev_trunc_cnt") = nb::none()
        );

    m.attr("STEP_STATS_EXT_COUNT") = nb::int_(kStepStatsExtCount);
    {
        nb::dict idx;
        idx["call_opp"] = nb::int_(hydra3::tpu_host::kStepStatCallOpp);
        idx["call_ch"] = nb::int_(hydra3::tpu_host::kStepStatCallCh);
        idx["riichi_opp"] = nb::int_(hydra3::tpu_host::kStepStatRiichiOpp);
        idx["riichi_ch"] = nb::int_(hydra3::tpu_host::kStepStatRiichiCh);
        idx["win_legal"] = nb::int_(hydra3::tpu_host::kStepStatWinLegal);
        idx["win_ch"] = nb::int_(hydra3::tpu_host::kStepStatWinCh);
        idx["ron"] = nb::int_(hydra3::tpu_host::kStepStatRon);
        idx["tsumo"] = nb::int_(hydra3::tpu_host::kStepStatTsumo);
        idx["kyoku_done"] = nb::int_(hydra3::tpu_host::kStepStatKyokuDone);
        idx["term_done"] = nb::int_(hydra3::tpu_host::kStepStatTermDone);
        idx["ev_trunc_cnt"] = nb::int_(hydra3::tpu_host::kStepStatEvTrunc);
        idx["hero_kyoku"] = nb::int_(hydra3::tpu_host::kStepStatHeroKyoku);
        idx["hero_fuuro"] = nb::int_(hydra3::tpu_host::kStepStatHeroFuuro);
        idx["hero_dama_wins"] = nb::int_(hydra3::tpu_host::kStepStatHeroDamaWins);
        idx["hero_open_wins"] = nb::int_(hydra3::tpu_host::kStepStatHeroOpenWins);
        idx["hero_riichi_decl"] = nb::int_(hydra3::tpu_host::kStepStatHeroRiichiDecl);
        idx["hero_wins"] = nb::int_(hydra3::tpu_host::kStepStatHeroWins);
        idx["hero_ron"] = nb::int_(hydra3::tpu_host::kStepStatHeroRon);
        idx["hero_tsumo"] = nb::int_(hydra3::tpu_host::kStepStatHeroTsumo);
        idx["hero_call_ch"] = nb::int_(hydra3::tpu_host::kStepStatHeroCallCh);
        idx["hero_dealin_x4"] = nb::int_(hydra3::tpu_host::kStepStatHeroDealinX4);
        idx["hero_term_seats"] = nb::int_(hydra3::tpu_host::kStepStatHeroTermSeats);
        idx["hero_s1"] = nb::int_(hydra3::tpu_host::kStepStatHeroS1);
        idx["hero_s2"] = nb::int_(hydra3::tpu_host::kStepStatHeroS2);
        idx["hero_s3"] = nb::int_(hydra3::tpu_host::kStepStatHeroS3);
        idx["hero_s4"] = nb::int_(hydra3::tpu_host::kStepStatHeroS4);
        m.attr("STEP_STATS_EXT_IDX") = std::move(idx);
    }
}
