#pragma once

namespace hydra3::tpu_ext {
// Lightweight deterministic single-state parity helper for Python parity suites
// (`test_ext_tpu_parity.py`): seeds N MahCu games, advances K deterministic legal steps, and
// encodes every state with Mortal (NLC + NCHW), Epsilon, Hydra 7.1.1, and Hero v7.2 encoders.
class ExtParityHelper {
public:
    explicit ExtParityHelper(const std::string& tables_dir) {
        std::string err;
        if (!mahcu::load_tables(tables_dir, table_set_, err)) {
            throw std::runtime_error(
                "ExtParityHelper: failed to load MahCu tables from " + tables_dir + ": " + err
            );
        }
        tables_ = table_set_.view;
        rules_ = mahcu::RuleConfig::tenhou_houou();
        ecfg_.rules = rules_;
        ecfg_.fused_riichi = true;
        ecfg_.crn_round_wall_key = true;
        ecfg_.per_seat_draw_queues = false;
        meta_ = mahcu::V72EncodeMeta{};
        mortal_cache_.init(12);
    }

    struct SampledStateInfo {
        bool terminated = false;
        int current_player = 0;
        int round = 0;
        int honba = 0;
        int kyotaku = 0;
        int dealer = 0;
        int live_wall = 0;
        std::array<std::int32_t, 4> scores4{};
        int mortal_quick_action = -1;
        int single_legal_action = -1;
        std::vector<int> legal_actions;
    };

    struct SampledBatch {
        int n = 0;
        std::vector<SampledStateInfo> infos;
        std::vector<std::string> state_bytes;
        std::vector<float> mortal_obs_nlc;  // [N, 34, 1012]
        std::vector<float> mortal_obs_nchw;  // [N, 1012, 34] (when include_nchw)
        std::vector<std::uint8_t> mortal_mask46;  // [N, 46]
        std::vector<EpsilonSingleRow> epsilon_rows;  // [N]
        std::vector<float> v71_tok_39x64;  // [N, 39, 64]
        std::vector<float> v71_cands_40x16;  // [N, 40, 16]
        std::vector<std::int32_t> v71_cand_actions;  // [N, 40]
        std::vector<std::int32_t> v71_n_legal;  // [N]
        std::vector<mahcu::u16> v72_tok_pad128;  // [N, 39, 128]
        std::vector<mahcu::u32> v72_events_u32;  // [N, 72]
        std::vector<mahcu::i32> v72_event_lens;  // [N]
        std::vector<mahcu::i8> v72_desc_bk;  // [N, 32, 16]
        std::vector<std::int32_t> v72_cand_actions;  // [N, 32]
        std::vector<mahcu::i32> v72_n_legal;  // [N]
    };

    SampledBatch sample_states(
        std::uint64_t seed,
        int n_games,
        int steps_per_game,
        bool include_nchw = true
    ) {
        if (n_games <= 0) {
            throw std::invalid_argument("ExtParityHelper::sample_states: n_games must be positive");
        }
        const int n_steps = std::max(0, steps_per_game);
        std::vector<mahcu::State> states(static_cast<std::size_t>(n_games));
        const mahcu::u64 base_mix = mahcu::mix_u64(seed ^ 0x51A9F3B7C2D14E89ULL);
        for (int g = 0; g < n_games; ++g) {
            mahcu::u64 rng = hydra3::tpu_host::splitmix64(base_mix ^ static_cast<mahcu::u64>(g));
            mahcu::u64 wall_seed = mahcu::lane_seed(base_mix, g + 1);
            mahcu::u32 deal = 0U;
            mahcu::State& st = states[static_cast<std::size_t>(g)];
            mahcu::reset_with_seed(tables_, st, wall_seed, deal, ecfg_);
            for (int t = 0; t < n_steps; ++t) {
                if (st.terminated) {
                    wall_seed =
                        hydra3::tpu_host::splitmix64(wall_seed ^ static_cast<mahcu::u64>(t));
                    deal = 0U;
                    mahcu::reset_with_seed(tables_, st, wall_seed, deal, ecfg_);
                }
                int legal[mahcu::kMaxActions];
                int n_leg = 0;
                for (int a = 0; a < mahcu::kMaxActions; ++a) {
                    if (st.legal_action_mask[a] != 0U && a != mahcu::kActionRiichi) {
                        legal[n_leg++] = a;
                    }
                }
                if (n_leg == 0) {
                    legal[n_leg++] = ext_pool_detail::first_legal_fallback(st);
                }
                rng = hydra3::tpu_host::splitmix64(rng);
                const int chosen = legal[static_cast<int>(rng % static_cast<mahcu::u64>(n_leg))];
                mahcu::step_with_seed(tables_, st, chosen, wall_seed, deal, ecfg_);
            }
            if (st.terminated) {
                wall_seed = hydra3::tpu_host::splitmix64(wall_seed ^ 0x9999ULL);
                deal = 0U;
                mahcu::reset_with_seed(tables_, st, wall_seed, deal, ecfg_);
            }
        }
        return encode_state_list(states, include_nchw);
    }

    SampledBatch encode_raw_state_bytes(
        const char* raw_ptr,
        std::size_t raw_len,
        bool include_nchw
    ) {
        if (raw_len != sizeof(mahcu::State)) {
            throw std::invalid_argument(
                "ExtParityHelper::encode_state_bytes: byte length mismatch (got " +
                std::to_string(raw_len) + ", expected " + std::to_string(sizeof(mahcu::State)) + ")"
            );
        }
        std::vector<mahcu::State> one(1U);
        std::memcpy(&one[0], raw_ptr, sizeof(mahcu::State));
        return encode_state_list(one, include_nchw);
    }

    MortalDecodeResult decode_mortal_pass1_from_bytes(
        const char* raw_ptr,
        std::size_t raw_len,
        const float* q46,
        const std::uint8_t* mask46,
        bool enable_agari_guard = true
    ) const {
        if (raw_len != sizeof(mahcu::State)) {
            throw std::invalid_argument(
                "ExtParityHelper::mortal_decode_pass1_from_bytes: byte length mismatch"
            );
        }
        mahcu::State st{};
        std::memcpy(&st, raw_ptr, sizeof(mahcu::State));
        return mortal_decode_pass1(st, q46, mask46, enable_agari_guard, &tables_);
    }

private:
    SampledBatch encode_state_list(const std::vector<mahcu::State>& states, bool include_nchw) {
        const int n = static_cast<int>(states.size());
        const auto nu = static_cast<std::size_t>(n);
        SampledBatch out{};
        out.n = n;
        out.infos.resize(nu);
        out.state_bytes.resize(nu);
        out.mortal_obs_nlc.assign(nu * static_cast<std::size_t>(kMortalObsFloats), 0.0F);
        if (include_nchw) {
            out.mortal_obs_nchw.assign(nu * static_cast<std::size_t>(kMortalObsFloats), 0.0F);
        }
        out.mortal_mask46.assign(nu * static_cast<std::size_t>(kMortalActSpace), 0U);
        out.epsilon_rows.resize(nu);
        out.v71_tok_39x64.assign(nu * static_cast<std::size_t>(kV71TokenFloats), 0.0F);
        out.v71_cands_40x16.assign(nu * static_cast<std::size_t>(kV71CandFloats), -1.0F);
        out.v71_cand_actions.assign(nu * static_cast<std::size_t>(kV71MaxLegalCands), -1);
        out.v71_n_legal.assign(nu, 0);
        out.v72_tok_pad128.assign(nu * 39U * 128U, 0U);
        out.v72_events_u32.assign(nu * 72U, 0U);
        out.v72_event_lens.assign(nu, 0);
        out.v72_desc_bk.assign(nu * 32U * 16U, 0);
        out.v72_cand_actions.assign(nu * 32U, -1);
        out.v72_n_legal.assign(nu, 0);

        for (int i = 0; i < n; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            const mahcu::State& st = states[iu];

            SampledStateInfo& info = out.infos[iu];
            info.terminated = st.terminated;
            info.current_player = static_cast<int>(st.current_player) & 3;
            info.round = static_cast<int>(st.round.round);
            info.honba = static_cast<int>(st.round.honba);
            info.kyotaku = static_cast<int>(st.round.kyotaku);
            info.dealer = static_cast<int>(st.round.dealer) & 3;
            info.live_wall = hydra3::tpu_host::vr2_detail::compute_live_wall(st);
            for (int p = 0; p < 4; ++p) {
                info.scores4[static_cast<std::size_t>(p)] = st.round.score[p];
            }
            info.mortal_quick_action = mortal_try_quick_eval(st, true);
            info.single_legal_action = ext_pool_detail::try_single_legal_bypass(st);
            for (int a = 0; a < mahcu::kMaxActions; ++a) {
                if (st.legal_action_mask[a] != 0U) {
                    info.legal_actions.push_back(a);
                }
            }
            out.state_bytes[iu].assign(reinterpret_cast<const char*>(&st), sizeof(mahcu::State));

            encode_mortal_single(
                st,
                tables_,
                mortal_cache_,
                out.mortal_obs_nlc.data() + iu * static_cast<std::size_t>(kMortalObsFloats),
                out.mortal_mask46.data() + iu * static_cast<std::size_t>(kMortalActSpace),
                false,
                true
            );
            if (include_nchw) {
                std::uint8_t dummy_m46[kMortalActSpace];
                encode_mortal_single(
                    st,
                    tables_,
                    mortal_cache_,
                    out.mortal_obs_nchw.data() + iu * static_cast<std::size_t>(kMortalObsFloats),
                    dummy_m46,
                    false,
                    false
                );
            }

            // Encode Epsilon row (preserving true trivial flag/quick_action while still populating
            // full tensors when force_encode_trivial=true so parity tests can run epsilon_net!).
            int eps_qa = -1;
            const bool eps_triv = detail::check_trivial_fast(st, eps_qa);
            (void)encode_epsilon_single(st, tables_, out.epsilon_rows[iu], true);
            out.epsilon_rows[iu].is_trivial = eps_triv;
            out.epsilon_rows[iu].quick_action = eps_triv ? eps_qa : -1;

            encode_v71_single(
                st,
                tables_,
                out.v71_tok_39x64.data() + iu * static_cast<std::size_t>(kV71TokenFloats),
                out.v71_cands_40x16.data() + iu * static_cast<std::size_t>(kV71CandFloats),
                out.v71_cand_actions.data() + iu * static_cast<std::size_t>(kV71MaxLegalCands),
                out.v71_n_legal.data() + iu,
                rules_
            );

            ext_pool_detail::encode_v72_single_slot(
                tables_,
                st,
                rules_,
                meta_,
                out.v72_tok_pad128.data() + iu * 39U * 128U,
                out.v72_events_u32.data() + iu * 72U,
                out.v72_event_lens.data() + iu,
                out.v72_desc_bk.data() + iu * 32U * 16U,
                out.v72_cand_actions.data() + iu * 32U,
                out.v72_n_legal.data() + iu
            );
        }
        return out;
    }

    mahcu::TableSet table_set_;
    mahcu::Tables tables_{};
    mahcu::RuleConfig rules_{};
    mahcu::EngineConfig ecfg_{};
    mahcu::V72EncodeMeta meta_{};
    MortalThreadCache mortal_cache_;
};
}  // namespace hydra3::tpu_ext
