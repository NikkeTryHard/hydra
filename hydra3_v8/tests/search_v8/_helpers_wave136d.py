from __future__ import annotations

from ._common import (
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    KIND_DISCARD,
    TOK_HERO_SEAT_ROW,
    TOK_MATCH_COL_IS_SOUTH4_PLUS,
    TOK_MATCH_ROW,
    Any,
    V8SearchConfig,
    V8SearchEngine,
    _assert_raises,
    build_arg_parser,
    math,
    np,
    patch,
    select_v8_final_action_with_anti_gridlock,
)


def _wave136d_sections5_6(
    lp_km: Any,
    lp_mg: Any,
    q_km: Any,
    q_mg: Any,
    w_unif4: Any,
) -> None:
    # 5) Missing q_opps_worlds fails closed in pure helper; missing leaf_util4 fails closed in engine.
    _assert_raises(
        ValueError,
        "leaf_util4",
        select_v8_final_action_with_anti_gridlock,
        lp_km,
        q_km,
        w_unif4,
        0.025,
        mp_pikl_tau=0.05,
        mp_pikl_leak_weight=0.25,
    )
    _assert_raises(
        ValueError,
        "leaf_util4",
        select_v8_final_action_with_anti_gridlock,
        lp_mg,
        q_mg,
        w_unif4,
        0.025,
        margin_gate_tau_m=0.10,
    )

    class _MockExt4:
        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            del cohort
            n = int(slots.size)
            aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (n, 1))
            return [f"R{i:03d}".encode() for i in range(n)], aids

    class _MockMext4:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *args: Any, K: int, **kw: Any
        ) -> dict[str, Any]:
            del sp, args, kw
            g = len(sb_list)
            return {
                "worlds_4x37": np.zeros((g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _MockPool4:
        def __init__(
            self,
            *,
            expose_u4: bool,
            eager_slot0: bool = False,
            all_challengers_leaky: bool = False,
            equal_tie: bool = False,
            emit_root_seat: bool = False,
            pad_u4_rows: int = 0,
        ) -> None:
            self.expose_u4 = expose_u4
            self.all_challengers_leaky = all_challengers_leaky
            self.equal_tie = equal_tie
            self.emit_root_seat = emit_root_seat
            self.pad_u4_rows = int(pad_u4_rows)
            base0: dict[str, Any] = {}
            if eager_slot0:
                base0 = {"leaf_util": np.zeros((16,), dtype=np.float32)}
                if expose_u4:
                    base0["leaf_util4"] = np.zeros((16, 4), dtype=np.float32)
            self.slots: list[dict[str, Any]] = [base0, {}]
            self.stage_cands_seen: list[list[int]] = []

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            del kw
            k_st = int(w_arr.shape[1])
            n_lanes = int(pair_cand_act_id.size) * k_st
            self.stage_cands_seen.append([int(x) for x in pair_cand_act_id.tolist()])
            act_ids = np.repeat(pair_cand_act_id, k_st)
            u4 = np.zeros((n_lanes, 4), dtype=np.float32)
            if not self.equal_tie:
                # Candidate 0 (incumbent): hero=0.0, opps=[0,0,0]
                # Candidate 1 (kingmaking): hero=+2.0, opps=[+3.0, -2.5, -2.5]
                # Candidate 2 (clean winner unless all_challengers_leaky): hero=+1.8
                # Candidate 3 (moderate leaky): hero=+1.9, opps=[+2.0, -1.95, -1.95]
                u4[act_ids == 1] = np.array([2.0, 3.0, -2.5, -2.5], dtype=np.float32)
                if self.all_challengers_leaky:
                    u4[act_ids == 2] = np.array([1.8, 1.5, -1.65, -1.65], dtype=np.float32)
                else:
                    u4[act_ids == 2] = np.array([1.8, 0.0, -0.9, -0.9], dtype=np.float32)
                u4[act_ids == 3] = np.array([1.9, 2.0, -1.95, -1.95], dtype=np.float32)
            slot_d: dict[str, Any] = {
                "active": np.zeros((n_lanes,), dtype=np.uint8),
                "latched": np.ones((n_lanes,), dtype=np.uint8),
                "leaf_util": u4[:, 0].copy(),
            }
            if self.emit_root_seat:
                r_seats = np.array(
                    [int(sb_w[int(rl)].decode().split("R")[1]) & 3 for rl in pair_root_local],
                    dtype=np.int32,
                )
                slot_d["root_seat"] = np.repeat(r_seats, k_st)
            if self.expose_u4:
                if self.pad_u4_rows > n_lanes:
                    u4_buf = np.full((self.pad_u4_rows, 4), np.nan, dtype=np.float32)
                    u4_buf[:n_lanes, 1:4] = u4[:, 1:4]
                    slot_d["leaf_util4"] = u4_buf
                else:
                    slot_d["leaf_util4"] = u4
            self.slots[sid] = slot_d
            return 0  # Immediately latched -> exercises _finish directly.

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    def _make_engine(
        cfg_in: V8SearchConfig, sp_in: Any, *, equal_logits: bool = False
    ) -> V8SearchEngine:
        row_lg = (
            np.array([[1.0, 1.0, 1.0, 1.0] + [-9.0] * 28], dtype=np.float32)
            if equal_logits
            else np.array([[1.10, 1.05, 1.02, 1.00] + [-9.0] * 28], dtype=np.float32)
        )
        return V8SearchEngine(
            cfg=cfg_in,
            mext=_MockMext4(),
            eval_pool=_MockExt4(),
            sp=sp_in,
            root_actor_fn=lambda t, *_a: {
                "action_logits": np.tile(row_lg, (int(t.shape[0]), 1)),
                "b1_probs": np.full((int(t.shape[0]), 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((int(t.shape[0]), 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=({256: lambda *_a: np.zeros((256,), dtype=np.int32)},),
            pub_splits={256: (256, 512)},
            rollout_buckets=(256,),
            wave_cap=256,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
        )

    def _make_prep(step_v: int, seat_v: int) -> dict[str, Any]:
        tok = np.zeros((1, 39, 128), dtype=np.uint16)
        # Set init_wind one-hot at row 34, col 8 + seat_v to bf16 1.0 (0x3F80).
        tok[0, TOK_HERO_SEAT_ROW, 8 + (seat_v & 3)] = np.uint16(0x3F80)
        desc = np.zeros((1, 32, 16), dtype=np.int8)
        for ci in range(4):
            desc[0, ci, DESC_COL_KIND] = KIND_DISCARD
            desc[0, ci, DESC_COL_PRIMARY_FACE] = ci
        return {
            "n_hero": 1,
            "hero_tok_pad128_u16": tok,
            "hero_events_u32": np.zeros((1, 72), dtype=np.uint32),
            "hero_event_lens": np.array([step_v], dtype=np.int32),
            "hero_desc_bk": desc,
            "hero_legal_counts": np.array([4], dtype=np.int32),
        }

    # 5a) Pre-populated pool missing leaf_util4 fails fast in V8SearchEngine.__post_init__.
    cfg_leak_need = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=32,
        shortlist_m=4,
        seq_halving=True,
        mp_pikl_tau=0.05,
        mp_pikl_leak_weight=0.50,
    )
    cfg_leak_need.validate()
    _assert_raises(
        RuntimeError,
        "leaf_util4",
        _make_engine,
        cfg_leak_need,
        _MockPool4(expose_u4=False, eager_slot0=True),
    )

    # 5b) Lazy pool missing leaf_util4 fails closed at runtime in _finish.
    eng_lazy_miss = _make_engine(cfg_leak_need, _MockPool4(expose_u4=False, eager_slot0=False))
    _assert_raises(
        RuntimeError, "leaf_util4", eng_lazy_miss.select_cohort_actions, 0, _make_prep(7, 1)
    )

    # 5c) Pure stochastic piKL (mp_pikl_leak_weight=0) runs cleanly WITHOUT leaf_util4!
    cfg_pure_pikl = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=32,
        shortlist_m=4,
        mp_pikl_tau=0.05,
        mp_pikl_leak_weight=0.0,
    )
    cfg_pure_pikl.validate()
    eng_pure = _make_engine(cfg_pure_pikl, _MockPool4(expose_u4=False, eager_slot0=True))
    act_pure = eng_pure.select_cohort_actions(0, _make_prep(7, 1))
    assert act_pure.tolist() == [1]  # Without leakage penalty, +2.0 hero wins.
    assert eng_pure.telemetry.to_dict()["mp_pikl_roots"] == 1

    # 5d) Defect #3 regression (MAJOR): seq_halving Stage-1 pruning uses q_opps_acc so clean
    #     winner `2` (+1.8, leak 0.0) survives ahead of leaky `1` (+2.0, leak 3.0) & `3` (+1.9,
    #     leak 2.0) under BOTH mp_pikl_leak_weight=0.25 AND margin_gate_tau_m=0.10!
    sp_sh_mp = _MockPool4(expose_u4=True, eager_slot0=True, pad_u4_rows=6144)
    cfg_sh_mp = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=32,
        shortlist_m=4,
        seq_halving=True,
        mp_pikl_tau=0.05,
        mp_pikl_leak_weight=0.25,
    )
    cfg_sh_mp.validate()
    eng_sh_mp = _make_engine(cfg_sh_mp, sp_sh_mp)
    act_sh_mp = eng_sh_mp.select_cohort_actions(0, _make_prep(9, 2))
    assert sp_sh_mp.stage_cands_seen == [[0, 1, 2, 3], [0, 2]]
    assert act_sh_mp.tolist() == [2]
    assert eng_sh_mp.telemetry.to_dict()["mp_pikl_stoch_flips"] == 0

    sp_sh_mg = _MockPool4(expose_u4=True, eager_slot0=True)
    cfg_mg_pin = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=32,
        shortlist_m=4,
        seq_halving=True,
        margin_gate_tau_m=0.10,
        ggse_eps=0.0,
    )
    cfg_mg_pin.validate()
    eng_sh_mg = _make_engine(cfg_mg_pin, sp_sh_mg)
    act_sh_mg = eng_sh_mg.select_cohort_actions(0, _make_prep(9, 2))
    assert sp_sh_mg.stage_cands_seen == [[0, 1, 2, 3], [0, 2]]
    assert act_sh_mg.tolist() == [2]
    td_sh_mg = eng_sh_mg.telemetry.to_dict()
    assert td_sh_mg["margin_gate_roots"] == 1 and td_sh_mg["margin_gate_blocks"] == 0
    assert td_sh_mg["margin_gate_stoch_flips"] == 0

    # When ALL challengers are leaky, Stage-1 pinning retains [0, 1] and Margin Gate blocks 1 -> 0
    # with margin_gate_blocks == 1 and margin_gate_stoch_flips == 0 (Defect #4).
    sp_pin_blk = _MockPool4(expose_u4=True, eager_slot0=True, all_challengers_leaky=True)
    eng_pin_blk = _make_engine(cfg_mg_pin, sp_pin_blk)
    act_pin_blk = eng_pin_blk.select_cohort_actions(0, _make_prep(9, 2))
    assert sp_pin_blk.stage_cands_seen == [[0, 1, 2, 3], [0, 1]]
    assert act_pin_blk.tolist() == [0]
    td_pin = eng_pin_blk.telemetry.to_dict()
    assert td_pin["margin_gate_roots"] == 1 and td_pin["margin_gate_blocks"] == 1
    assert td_pin["margin_gate_stoch_flips"] == 0
    assert math.isclose(td_pin["margin_gate_block_rate"], 1.0, abs_tol=1.0e-12)

    # Cross-stage S4W + E1 seq_halving (_on_wave_done path) also preserves clean winner `2`!
    tok_mix = np.zeros((2, 39, 128), dtype=np.uint16)
    tok_mix[0, TOK_HERO_SEAT_ROW, 8 + 0] = np.uint16(0x3F80)
    tok_mix[1, TOK_HERO_SEAT_ROW, 8 + 1] = np.uint16(0x3F80)
    tok_mix[1, TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = np.uint16(0x3F80)
    desc_mix = np.zeros((2, 32, 16), dtype=np.int8)
    for ci in range(4):
        desc_mix[:, ci, DESC_COL_KIND] = KIND_DISCARD
        desc_mix[:, ci, DESC_COL_PRIMARY_FACE] = ci
    prep_mix = {
        "n_hero": 2,
        "hero_tok_pad128_u16": tok_mix,
        "hero_events_u32": np.zeros((2, 72), dtype=np.uint32),
        "hero_event_lens": np.array([9, 10], dtype=np.int32),
        "hero_desc_bk": desc_mix,
        "hero_legal_counts": np.array([4, 4], dtype=np.int32),
    }
    sp_mix_sh = _MockPool4(expose_u4=True, eager_slot0=True, emit_root_seat=True)
    eng_mix_sh = _make_engine(cfg_sh_mp, sp_mix_sh)
    act_mix_sh = eng_mix_sh.select_cohort_actions(0, prep_mix)
    assert act_mix_sh.tolist() == [2, 2]
    assert sp_mix_sh.stage_cands_seen == [[0, 1, 2, 3], [0, 1, 2, 3], [0, 2], [0, 2]]

    # 5e) Cohort-merge bit-exact parity + distinct per-seat tie-breaking end-to-end (Defect #5)!
    cfg_flat_leak = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=8,
        shortlist_m=4,
        mp_pikl_tau=0.05,
        mp_pikl_leak_weight=0.50,
    )
    p_c0, p_c1 = _make_prep(11, 0), _make_prep(15, 2)
    eng_sep = _make_engine(cfg_flat_leak, _MockPool4(expose_u4=True, eager_slot0=True))
    a_sep0 = eng_sep.select_cohort_actions(0, p_c0)
    a_sep1 = eng_sep.select_cohort_actions(1, p_c1)
    eng_mrg = _make_engine(cfg_flat_leak, _MockPool4(expose_u4=True, eager_slot0=True))
    a_mrg0, a_mrg1 = eng_mrg.select_merged_cohort_actions([(0, p_c0), (1, p_c1)])
    assert a_sep0.tolist() == [2] and a_sep1.tolist() == [2]
    np.testing.assert_array_equal(a_mrg0, a_sep0)
    np.testing.assert_array_equal(a_mrg1, a_sep1)
    assert eng_mrg.telemetry.to_dict()["mp_pikl_roots"] == 2

    # End-to-end tie-breaking across seats 0, 1, 2 via token init_wind fallback + merge parity.
    cfg_tie_e2e = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=8,
        shortlist_m=4,
        mp_pikl_tau=0.05,
        mp_pikl_leak_weight=0.0,
    )
    e2e_seat_traces: list[tuple[int, ...]] = []
    for seat_i in (0, 1, 2):
        eng_t = _make_engine(
            cfg_tie_e2e, _MockPool4(expose_u4=False, equal_tie=True), equal_logits=True
        )
        e2e_seat_traces.append(
            tuple(
                int(eng_t.select_cohort_actions(0, _make_prep(step_i, seat_i))[0])
                for step_i in range(16)
            )
        )
    assert len(set(e2e_seat_traces)) == 3
    # Verify merged cohort matches single cohort bit-identically on stochastic tie draws too!
    eng_ts = _make_engine(
        cfg_tie_e2e, _MockPool4(expose_u4=False, equal_tie=True), equal_logits=True
    )
    t_s0 = eng_ts.select_cohort_actions(0, _make_prep(5, 0))
    t_s1 = eng_ts.select_cohort_actions(1, _make_prep(5, 2))
    eng_tm = _make_engine(
        cfg_tie_e2e, _MockPool4(expose_u4=False, equal_tie=True), equal_logits=True
    )
    t_m0, t_m1 = eng_tm.select_merged_cohort_actions([(0, _make_prep(5, 0)), (1, _make_prep(5, 2))])
    np.testing.assert_array_equal(t_m0, t_s0)
    np.testing.assert_array_equal(t_m1, t_s1)

    # 5f) adaptive_k with want_q_opps=True also pins incumbent 0 when pruning leaves >=2 challengers.
    sp_ak = _MockPool4(expose_u4=True, eager_slot0=True)
    cfg_ak_mg = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=8,
        shortlist_m=4,
        adaptive_k=True,
        adaptive_k_min=4,
        margin_gate_tau_m=0.10,
        ggse_eps=0.0,
    )
    cfg_ak_mg.validate()
    eng_ak_mg = _make_engine(cfg_ak_mg, sp_ak)
    with patch(
        "hydra3_v8.search_v8_tpu.asympcs_prune_survivors",
        return_value=np.array([1, 3], dtype=np.int32),
    ):
        act_ak_mg = eng_ak_mg.select_cohort_actions(0, _make_prep(13, 1))
    assert sp_ak.stage_cands_seen == [[0, 1, 2, 3], [0, 1, 3]]
    assert act_ak_mg.tolist() == [0]

    # 6) Mutual exclusion, invalid ranges, and CLI flag parsing round-trip.
    ap = build_arg_parser()
    ns_mp = ap.parse_args(
        [
            "--cand-ckpt",
            "a.st",
            "--opp-ckpt",
            "b.st",
            "--mp-pikl-tau",
            "0.05",
            "--mp-pikl-leak-weight",
            "0.25",
            "--ggse-eps",
            "0.02",
        ]
    )
    cfg_mp = V8SearchConfig(**vars(ns_mp))
    cfg_mp.validate()
    assert math.isclose(cfg_mp.mp_pikl_tau, 0.05)
    assert math.isclose(cfg_mp.mp_pikl_leak_weight, 0.25)
    assert math.isclose(cfg_mp.margin_gate_tau_m, -1.0)
    assert math.isclose(cfg_mp.ggse_eps, 0.02)

    ns_mg = ap.parse_args(
        [
            "--cand-ckpt",
            "a.st",
            "--opp-ckpt",
            "b.st",
            "--margin-gate-tau-m",
            "0.05",
            "--ggse-eps",
            "0.01",
        ]
    )
    cfg_mg_cli = V8SearchConfig(**vars(ns_mg))
    cfg_mg_cli.validate()
    assert math.isclose(cfg_mg_cli.margin_gate_tau_m, 0.05)
    assert math.isclose(cfg_mg_cli.ggse_eps, 0.01)

    ns_neg = ap.parse_args(
        ["--cand-ckpt", "a.st", "--opp-ckpt", "b.st", "--margin-gate-tau-m", "-1.0"]
    )
    cfg_neg = V8SearchConfig(**vars(ns_neg))
    cfg_neg.validate()
    assert math.isclose(cfg_neg.margin_gate_tau_m, -1.0)

    _assert_raises(
        ValueError,
        "mutually exclusive",
        V8SearchConfig(
            cand_ckpt="a.st", opp_ckpt="b.st", mp_pikl_tau=0.05, margin_gate_tau_m=0.0
        ).validate,
    )
    _assert_raises(
        ValueError,
        "--mp-pikl-tau > 0",
        V8SearchConfig(
            cand_ckpt="a.st", opp_ckpt="b.st", mp_pikl_tau=0.0, mp_pikl_leak_weight=0.25
        ).validate,
    )
    for bad_tau in (-0.01, float("nan"), float("inf")):
        _assert_raises(
            ValueError,
            "--mp-pikl-tau",
            V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", mp_pikl_tau=bad_tau).validate,
        )
    for bad_lw in (-0.01, float("nan"), float("inf")):
        _assert_raises(
            ValueError,
            "--mp-pikl-leak-weight",
            V8SearchConfig(
                cand_ckpt="a.st", opp_ckpt="b.st", mp_pikl_tau=0.05, mp_pikl_leak_weight=bad_lw
            ).validate,
        )
    for bad_mg in (float("nan"), float("inf"), -float("inf")):
        _assert_raises(
            ValueError,
            "--margin-gate-tau-m",
            V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", margin_gate_tau_m=bad_mg).validate,
        )
    for bad_eps in (-0.01, 1.01, float("nan"), float("inf")):
        _assert_raises(
            ValueError,
            "--ggse-eps",
            V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", ggse_eps=bad_eps).validate,
        )
