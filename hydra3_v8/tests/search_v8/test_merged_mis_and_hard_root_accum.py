from __future__ import annotations

from ._common import (
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    DESC_COL_PRIMARY_RED,
    KIND_DISCARD,
    TOK_MATCH_COL_IS_SOUTH4_PLUS,
    TOK_MATCH_ROW,
    Any,
    V8SearchConfig,
    V8SearchEngine,
    math,
    np,
)


def test_wave143c_merged_mis_1call_and_hard_root_accum_parity() -> None:
    """Verify 1-call merged Cohort 0+1 MIS (0-ULP) and Hard-Root Accumulator pause/flush parity."""
    from hydra3_v8.joint_dfa_proposal import derive_joint_root_seed_u64

    # 1) Verify derive_joint_root_seed_u64 exact 64-bit SplitMix64 mixing & distinctness.
    s_a = derive_joint_root_seed_u64(91000, 0)
    s_b = derive_joint_root_seed_u64(91000, 1)
    assert s_a != s_b and 0 <= s_a < (1 << 64) and 0 <= s_b < (1 << 64)

    bf1 = np.uint16(0x3F80)

    def _make_prep(
        tag: int,
        n_h: int,
        hard_rows: tuple[int, ...],
        s4w_rows: tuple[int, ...],
        lanes: list[int],
        *,
        n_alive: int = 100,
        n_paused: int = 0,
    ) -> dict[str, Any]:
        b_h = 16
        tok = np.zeros((b_h, 39, 128), dtype=np.uint16)
        for i in range(n_h):
            tok[i, 0, 0] = np.uint16(tag * 100 + i + 1)
            tok[i, 0, 1] = np.uint16(1 if i in hard_rows else 0)
            if i in s4w_rows:
                tok[i, TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = bf1
        desc = np.full((b_h, 32, 16), -1, dtype=np.int8)
        for i in range(n_h):
            for c in range(4):
                desc[i, c, DESC_COL_KIND] = KIND_DISCARD
                desc[i, c, DESC_COL_PRIMARY_FACE] = (tag * 5 + i * 3 + c) % 34
                desc[i, c, DESC_COL_PRIMARY_RED] = 0
        lc = np.ones((b_h,), dtype=np.int32)
        lc[:n_h] = 4
        return {
            "n_hero": n_h,
            "b_hero": b_h,
            "n_alive": n_alive,
            "n_paused": n_paused,
            "hero_nn_lanes": np.asarray(lanes, dtype=np.int32),
            "hero_tok_pad128_u16": tok,
            "hero_events_u32": np.zeros((b_h, 72), dtype=np.uint32),
            "hero_event_lens": np.zeros((b_h,), dtype=np.int32),
            "hero_desc_bk": desc,
            "hero_legal_counts": lc,
        }

    class _MisAccumExtPool:
        def __init__(self, uid_map: dict[tuple[int, int], int] | None = None) -> None:
            self.uid_map = uid_map or {}

        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            sb = [f"M{int(cohort)}_{int(s):02d}".encode() for s in slots.tolist()]
            # Non-trivial cand_idx -> mahcu_action_id map to verify exact unpause action mapping!
            aids = np.zeros((len(sb), 32), dtype=np.int32)
            for i, s in enumerate(slots.tolist()):
                aids[i] = 100 + int(cohort) * 50 + int(s) * 4 + np.arange(32, dtype=np.int32)
            return sb, aids

        def get_hero_root_uids(self, cohort: int, slots: np.ndarray) -> np.ndarray:
            return np.asarray(
                [
                    self.uid_map.get((int(cohort), int(s)), (int(cohort) + 1) * 1000 + int(s))
                    for s in slots.tolist()
                ],
                dtype=np.uint64,
            )

    class _MisMext:
        def __init__(self) -> None:
            self.mis_calls = 0

        def sample_defensive_mis_worlds_batch(
            self,
            _sp: Any,
            sb_list: list[bytes],
            _b1: Any,
            _b2: Any,
            _sl: Any,
            *,
            k_ordinary: int,
            k_marked_ron: int,
            k_marked_hv: int,
            seed: int,
            root_seeds_u64: np.ndarray | None = None,
            **_kw: Any,
        ) -> dict[str, Any]:
            self.mis_calls += 1
            g = len(sb_list)
            k_tot = int(k_ordinary) + int(k_marked_ron) + int(k_marked_hv)
            worlds = np.zeros((g, k_tot, 4, 37), dtype=np.uint8)
            lw = np.zeros((g, k_tot), dtype=np.float64)
            for i in range(g):
                r_sd = (
                    int(root_seeds_u64[i])
                    if root_seeds_u64 is not None
                    else derive_joint_root_seed_u64(int(seed), i)
                )
                rng_r = np.random.default_rng(r_sd)
                worlds[i] = rng_r.integers(0, 4, size=(k_tot, 4, 37), dtype=np.uint8)
                lw[i] = rng_r.normal(0.0, 0.3, size=(k_tot,))
            return {
                "worlds_4x37": worlds,
                "world_valid": np.ones((g, k_tot), dtype=np.uint8),
                "log_w_mis_f64": lw,
                "log_w_base_f64": lw,
                "branch_id_u8": np.zeros((g, k_tot), dtype=np.uint8),
                "in_e_u8": np.zeros((g, k_tot), dtype=np.uint8),
                "in_v_u8": np.zeros((g, k_tot), dtype=np.uint8),
                "p_e_f64": np.full((g,), 0.1, dtype=np.float64),
                "p_v_f64": np.full((g,), 0.02, dtype=np.float64),
                "target_seat_i32": np.zeros((g,), dtype=np.int32),
                "dead_end_count": 0,
                "fallback_count": 0,
                "raw_riichi_invalid": 0,
            }

        def compute_world_physics_batch(
            self, _sp: Any, sb_in: list[bytes], worlds: np.ndarray, *_a: Any
        ) -> np.ndarray:
            return np.zeros((len(sb_in), int(worlds.shape[1]), 3, 4), dtype=np.uint32)

    class _MisPool:
        def __init__(self) -> None:
            self.num_slots = 4
            self.slots: list[dict[str, Any]] = [{} for _ in range(4)]

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            k_w = int(w_arr.shape[1])
            n_p = int(pair_cand_act_id.size)
            n_l = n_p * k_w
            lu = np.empty((n_l,), dtype=np.float32)
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            for p_i in range(n_p):
                rl = int(pair_root_local[p_i])
                ca = int(pair_cand_act_id[p_i])
                for k_i in range(k_w):
                    w_sig = int(np.sum(w_arr[rl, k_i, 0, :6]))
                    # Deterministic Q function of (world bytes, cand mahcu action id, src_kw).
                    lu[p_i * k_w + k_i] = np.float32(
                        0.15 * math.sin(float((w_sig * 13 + ca * 7 + int(src_kw[rl, k_i])) % 97))
                        + (0.25 if (ca % 4) == 2 else 0.0)
                    )
            self.slots[sid] = {
                "active": np.zeros((n_l,), dtype=np.uint8),
                "latched": np.ones((n_l,), dtype=np.uint8),
                "leaf_util": lu,
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    def _root_fn(tok: np.ndarray, *_a: Any) -> dict[str, Any]:
        b = int(tok.shape[0])
        lg = np.full((b, 32), -9.0, dtype=np.float32)
        for i in range(b):
            if int(tok[i, 0, 1]) > 0:
                lg[i, :4] = [1.05, 1.00, 0.92, 0.80]
            else:
                # Easy root: huge margin -> stays on blueprint action 0!
                lg[i, :4] = [6.0, 0.0, -1.0, -2.0]
        return {
            "action_logits": lg,
            "b1_probs": np.full((b, 4, 37), 0.25, dtype=np.float32),
            "b2_wait_probs": np.full((b, 3, 34), 0.1, dtype=np.float32),
        }

    # Part A: 1-call merged Cohort 0+1 defensive_mis matches 2 separate calls 0-ULP!
    p0 = _make_prep(1, 4, (0, 2), (2,), [10, 11, 12, 13])
    p1 = _make_prep(2, 4, (1, 3), (3,), [20, 21, 22, 23])

    def _mk_eng(
        *,
        accum_min: int = 0,
        accum_max_t: int = 3,
        uid_map: dict[tuple[int, int], int] | None = None,
    ) -> tuple[V8SearchEngine, _MisMext, _MisAccumExtPool]:
        mx = _MisMext()
        ep = _MisAccumExtPool(uid_map)
        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            seed=91000,
            k_worlds=16,
            k_prop=16,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            proposal_mode="defensive_mis",
            hard_root_accum_min=accum_min,
            hard_root_accum_max_ticks=accum_max_t,
        )
        eng = V8SearchEngine(
            cfg=cfg,
            mext=mx,
            eval_pool=ep,
            sp=_MisPool(),
            root_actor_fn=_root_fn,
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=({64: lambda *_a: np.zeros((64,), dtype=np.int32)},),
            pub_splits={64: (64, 128)},
            rollout_buckets=(64,),
            wave_cap=512,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
            hero_buckets=(16, 32),
            batch_merged_cohort_prep=True,
        )
        return eng, mx, ep

    eng_sep, mx_sep, _ = _mk_eng()
    out_sep = [eng_sep.select_cohort_actions(0, p0), eng_sep.select_cohort_actions(1, p1)]
    eng_mrg, mx_mrg, _ = _mk_eng()
    out_mrg = eng_mrg.select_merged_cohort_actions([(0, p0), (1, p1)])
    assert mx_sep.mis_calls == 2 and mx_mrg.mis_calls == 1
    assert eng_mrg._mis_1call_merges == 1
    for a_s, a_m in zip(out_sep, out_mrg):
        np.testing.assert_array_equal(a_m, a_s)
    assert eng_sep.hard_root_accum_enabled is False

    # Part B: Hard-Root Accumulator pause/flush + flush_pending_hard_actions + anti-deadlock!
    # Tick 1: 2 E1 hard roots (c0 slot 0 lane 10, c1 slot 1 lane 21) + 1 S4W (c0 slot 2 lane 12).
    # Tick 2: 2 E1 hard roots (c0 slot 1 lane 14, c1 slot 0 lane 24) + 1 S4W (c1 slot 2 lane 26).
    uid_map = {
        (0, 0): 70001,
        (1, 1): 70002,
        (0, 2): 70003,
        (0, 1): 70004,
        (1, 0): 70005,
        (1, 2): 70006,
    }
    t1_p0 = _make_prep(1, 4, (0, 2), (2,), [10, 11, 12, 13], n_alive=40, n_paused=0)
    t1_p1 = _make_prep(2, 4, (1,), (), [20, 21, 22, 23], n_alive=40, n_paused=0)
    t2_p0 = _make_prep(3, 4, (1,), (), [15, 14, 16, 17], n_alive=40, n_paused=2)
    t2_p1 = _make_prep(4, 4, (0, 2), (2,), [24, 25, 26, 27], n_alive=40, n_paused=1)

    eng_acc, mx_acc, ep_acc = _mk_eng(accum_min=4, accum_max_t=3, uid_map=uid_map)
    assert eng_acc.hard_root_accum_enabled is True
    # Tick 1: < 4 E1 and < 4 S4W -> all 3 hard roots pause (-1), easy roots resolve!
    acts_t1, unp_t1 = eng_acc.step_or_accumulate_merged([(0, t1_p0), (1, t1_p1)])
    assert unp_t1 == {}
    assert int(acts_t1[0][0]) == -1 and int(acts_t1[0][2]) == -1 and int(acts_t1[1][1]) == -1
    assert int(acts_t1[0][1]) == 0 and int(acts_t1[0][3]) == 0 and int(acts_t1[1][0]) == 0
    assert mx_acc.mis_calls == 0

    # Tick 2: E1 hits 4 -> E1 flushes (1 unified MIS call); S4W at 2 < 4 -> stays paused!
    acts_t2, unp_t2 = eng_acc.step_or_accumulate_merged([(0, t2_p0), (1, t2_p1)])
    assert mx_acc.mis_calls == 1
    assert int(acts_t2[0][1]) >= 0 and int(acts_t2[1][0]) >= 0  # current-tick E1 resolved inline!
    assert int(acts_t2[1][2]) == -1  # current-tick S4W stays paused!
    assert set(unp_t2.keys()) == {0, 1}
    assert unp_t2[0][0].tolist() == [10] and unp_t2[1][0].tolist() == [21]

    # Final flush empties remaining 2 S4W roots (c0 lane 12, c1 lane 26) and clears buffers!
    unp_fin = eng_acc.flush_pending_hard_actions()
    assert mx_acc.mis_calls == 2
    assert set(unp_fin.keys()) == {0, 1}
    assert unp_fin[0][0].tolist() == [12] and unp_fin[1][0].tolist() == [26]
    assert len(eng_acc._accum_buf_e1) == 0 and len(eng_acc._accum_buf_s4w) == 0
    assert eng_acc.flush_pending_hard_actions() == {}

    # Verify 0-ULP bit-exact parity vs immediate `force_flush=True` on every single root!
    eng_imm, _, _ = _mk_eng(accum_min=4, accum_max_t=3, uid_map=uid_map)
    imm_t1, imm_u1 = eng_imm.step_or_accumulate_merged([(0, t1_p0), (1, t1_p1)], force_flush=True)
    imm_t2, imm_u2 = eng_imm.step_or_accumulate_merged([(0, t2_p0), (1, t2_p1)], force_flush=True)
    assert imm_u1 == {} and imm_u2 == {}
    # Inline Tick-2 E1 actions match 0-ULP:
    assert int(acts_t2[0][1]) == int(imm_t2[0][1])
    assert int(acts_t2[1][0]) == int(imm_t2[1][0])
    # Unpaused mahcu action IDs match exact aids[imm_cand] 0-ULP!
    _, aids_c0 = ep_acc.get_hero_state_bytes_and_actions(0, np.array([0, 2], dtype=np.int32))
    _, aids_c1 = ep_acc.get_hero_state_bytes_and_actions(1, np.array([1, 2], dtype=np.int32))
    assert int(unp_t2[0][1][0]) == int(aids_c0[0, int(imm_t1[0][0])])
    assert int(unp_t2[1][1][0]) == int(aids_c1[0, int(imm_t1[1][1])])
    assert int(unp_fin[0][1][0]) == int(aids_c0[1, int(imm_t1[0][2])])
    assert int(unp_fin[1][1][0]) == int(aids_c1[1, int(imm_t2[1][2])])

    # Anti-deadlock check: when `n_unpaused_rem <= 0`, step_or_accumulate_merged flushes immediately!
    eng_dl, _, _ = _mk_eng(accum_min=48, accum_max_t=8, uid_map=uid_map)
    dl_prep = _make_prep(5, 2, (0, 1), (), [30, 31], n_alive=2, n_paused=0)
    dl_acts, dl_unp = eng_dl.step_or_accumulate_merged([(0, dl_prep)])
    assert dl_unp == {} and bool(np.all(dl_acts[0] >= 0))
    assert len(eng_dl._accum_buf_e1) == 0 and len(eng_dl._accum_buf_s4w) == 0

    # Part C (Wave-136A MAJOR #1 regression): `rank_cube` + `seq_halving` accumulator flush
    # MUST use invariant `base_seed_flush = cfg.seed` (NEVER `root_seeds_batch[0]`), so flushing
    # `[0, 1, 2, 3]` together vs `[0, 1]` + `[2, 3]` separately produces 0-ULP identical worlds
    # AND actions across both Stage 0 and Stage 2!
    rc_uids = {(0, 0): 88001, (0, 1): 88002, (1, 0): 88003, (1, 1): 88004}
    rc_p0 = _make_prep(6, 2, (0, 1), (), [40, 41], n_alive=40, n_paused=0)
    rc_p1 = _make_prep(7, 2, (0, 1), (), [50, 51], n_alive=40, n_paused=0)
    rc_recorded_worlds: dict[int, np.ndarray] = {}

    class _RcCapturePool(_MisPool):
        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            copy_idx = np.asarray(kw["copy_idx"], dtype=np.int32)
            min_kw = int(np.min(src_kw)) if src_kw.size > 0 else 0
            for rl in range(len(sb_w)):
                key_rc = (int(copy_idx[rl, 0]) << 8) | min_kw
                rc_recorded_worlds[key_rc] = w_arr[rl].copy()
            return super().load_stage2_wave_ragged(
                sid, sb_w, w_arr, pair_root_local, pair_cand_act_id, **kw
            )

    def _mk_rc_eng(accum_min_v: int) -> V8SearchEngine:
        cfg_rc = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            seed=91000,
            k_worlds=32,
            k_prop=64,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            seq_halving=True,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
            hard_root_accum_min=accum_min_v,
            hard_root_accum_max_ticks=8,
        )
        return V8SearchEngine(
            cfg=cfg_rc,
            mext=_MisMext(),
            eval_pool=_MisAccumExtPool(rc_uids),
            sp=_RcCapturePool(),
            root_actor_fn=_root_fn,
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=({256: lambda *_a: np.zeros((256,), dtype=np.int32)},),
            pub_splits={256: (256, 512)},
            rollout_buckets=(256,),
            wave_cap=512,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
            hero_buckets=(16, 32),
            batch_merged_cohort_prep=True,
        )

    rc_recorded_worlds.clear()
    eng_rc_all = _mk_rc_eng(4)
    rc_all_acts, rc_all_unp = eng_rc_all.step_or_accumulate_merged(
        [(0, rc_p0), (1, rc_p1)], force_flush=True
    )
    assert rc_all_unp == {}
    worlds_all_4 = dict(rc_recorded_worlds)

    rc_recorded_worlds.clear()
    eng_rc_split = _mk_rc_eng(2)
    rc_s0_acts, rc_s0_unp = eng_rc_split.step_or_accumulate_merged([(0, rc_p0)], force_flush=True)
    rc_s1_acts, rc_s1_unp = eng_rc_split.step_or_accumulate_merged([(1, rc_p1)], force_flush=True)
    assert rc_s0_unp == {} and rc_s1_unp == {}
    worlds_split_2x2 = dict(rc_recorded_worlds)

    np.testing.assert_array_equal(rc_all_acts[0], rc_s0_acts[0])
    np.testing.assert_array_equal(rc_all_acts[1], rc_s1_acts[0])
    assert set(worlds_all_4.keys()) == set(worlds_split_2x2.keys())
    assert len(worlds_all_4) == 8  # 4 roots x 2 SeqHalving stages (Stage 0 + Stage 2)!
    for k_rc, w_all_rc in worlds_all_4.items():
        np.testing.assert_array_equal(w_all_rc, worlds_split_2x2[k_rc])
