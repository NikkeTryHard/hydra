from __future__ import annotations

from ._common import (
    Any,
    Path,
    V8SearchConfig,
    V8SearchEngine,
    V8SearchTelemetry,
    build_v8_summary_dict,
    math,
    np,
    patch,
    safebayes_temper_weights_np,
    sample_hard_worlds,
    score_safebayes_riichi_batched,
    sys,
    types,
)


def test_safebayes_riichi_tempering_ess_bisection_multi_riichi_and_pipeline() -> None:
    """Verify SafeBayes ESS bisection, 2-Riichi product, bucket reuse, furiten fix, and no-op."""
    eps = 1.0e-4
    la = math.log(eps + 0.85)
    lb = math.log(eps + 0.002)

    # 1) Mixed 64-world batches:
    #    Row 0: 4 Hand A + 60 Hand B -> bisection clamps eta_eff < 1.0 to keep ESS/64 >= 0.25.
    #    Row 1: 32 Hand A + 32 Hand B -> full eta=1.0 already has ESS/64 >= 0.50 >= 0.25.
    #    Row 2: non-Riichi root -> untouched base_log_w, eta_eff == 0.0.
    #    Row 3: already-collapsed base distribution (ess(0) < 0.25) -> eta_eff == 0.0.
    base_lw = np.zeros((4, 64), dtype=np.float64)
    base_lw[3, 0] = 8.0  # Single dominant world => base ESS/64 << 0.25
    lls = np.zeros((4, 64), dtype=np.float64)
    lls[0, :4] = la
    lls[0, 4:] = lb
    lls[1, :32] = la
    lls[1, 32:] = lb
    lls[2, :] = lb  # Must be ignored since has_riichi_mask[2] == 0
    lls[3, :4] = la
    lls[3, 4:] = lb
    wv = np.ones((4, 64), dtype=np.uint8)
    hrm = np.array([1, 1, 0, 1], dtype=np.uint8)

    lw_out, w_out, eta_eff, ess_r = safebayes_temper_weights_np(
        base_lw, lls, wv, hrm, eta=1.0, ess_floor=0.25
    )
    assert 0.0 < float(eta_eff[0]) < 1.0
    assert 0.25 <= float(ess_r[0]) < 0.26
    assert float(np.mean(w_out[0, :4])) > 2.0 * float(np.mean(w_out[0, 4:]))
    assert math.isclose(float(np.sum(w_out[0])), 1.0, abs_tol=1.0e-12)

    assert math.isclose(float(eta_eff[1]), 1.0, abs_tol=1.0e-12)
    assert float(ess_r[1]) >= 0.25
    assert float(np.mean(w_out[1, :32])) > 2.0 * float(np.mean(w_out[1, 32:]))

    assert float(eta_eff[2]) == 0.0
    np.testing.assert_allclose(lw_out[2], base_lw[2], atol=1.0e-12)
    assert float(eta_eff[3]) == 0.0
    np.testing.assert_allclose(lw_out[3], base_lw[3], atol=1.0e-12)

    # 2) Two simultaneous Riichi opponents multiply exact likelihoods via np.add.at + invalid cidx.
    #    1 root, K=32 worlds:
    #    worlds 0..3: match BOTH Riichi seats (L1=0.80, L2=0.70)
    #    worlds 4..15: match ONLY seat 1 (L1=0.80, L2=0.01)
    #    worlds 16..30: match NEITHER (L1=0.01, L2=0.01)
    #    world 31: seat 1 valid (L1=0.50), seat 2 invalid (target_c_idx=-1 -> log(eps))
    k_m = 32
    p_s1 = np.array([0.80] * 16 + [0.01] * 15 + [0.50], dtype=np.float64)
    p_s2 = np.array([0.70] * 4 + [0.01] * 27 + [0.0], dtype=np.float64)
    n_it = 2 * k_m
    it_g = np.zeros((n_it,), dtype=np.int32)
    it_k = np.concatenate([np.arange(k_m, dtype=np.int32), np.arange(k_m, dtype=np.int32)])
    it_c = np.zeros((n_it,), dtype=np.int32)
    it_c[-1] = -1  # Invalid candidate slot on world 31, seat 2
    it_lc = np.full((n_it,), 2, dtype=np.int32)
    # Encode exact item probability in tok[:, 0, 0] as integer 0..10000 for mock root_actor_fn.
    it_tok = np.zeros((n_it, 39, 128), dtype=np.uint16)
    p_all = np.concatenate([p_s1, p_s2])
    it_tok[:, 0, 0] = np.round(p_all * 10000.0).astype(np.uint16)

    class _MockMextMulti:
        def encode_safebayes_riichi_batch(
            self,
            sp: Any,
            sb_list: list[bytes],
            snaps_bytes: np.ndarray,
            worlds_4x37: np.ndarray,
            world_valid: np.ndarray,
            seed: int,
        ) -> dict[str, Any]:
            del sp, sb_list, snaps_bytes, worlds_4x37, world_valid, seed
            return {
                "n_items": n_it,
                "tok_pad128_u16": it_tok,
                "events_u32": np.zeros((n_it, 72), dtype=np.uint32),
                "event_lens": np.zeros((n_it,), dtype=np.int32),
                "desc_bk": np.zeros((n_it, 32, 16), dtype=np.int8),
                "legal_counts": it_lc,
                "item_g": it_g,
                "item_k": it_k,
                "target_c_idx": it_c,
                "has_riichi_mask": np.array([1], dtype=np.uint8),
                "post_tR_furiten_pen": np.zeros((1, k_m), dtype=np.float32),
            }

    seen_multi_buckets: list[int] = []

    def _prob_actor(
        tok: np.ndarray,
        ev: np.ndarray,
        el: np.ndarray,
        db: np.ndarray,
        lc: np.ndarray,
        te: np.ndarray | None,
        cf: np.ndarray | None,
    ) -> dict[str, Any]:
        del ev, el, db, te, cf
        b = int(tok.shape[0])
        seen_multi_buckets.append(b)
        assert bool(np.all(lc >= 1))
        probs = np.clip(tok[:, 0, 0].astype(np.float64) / 10000.0, 1.0e-6, 1.0 - 1.0e-6)
        lg = np.full((b, 32), -9.0, dtype=np.float32)
        lg[:, 0] = np.log(probs / (1.0 - probs)).astype(np.float32)
        lg[:, 1] = 0.0
        # Include sentinel b1/b2 objects that would crash if accidentally fetched.
        return {"action_logits": lg, "b1_probs": object(), "b2_wait_probs": object()}

    log_l_m, hrm_m, _, n_inv_m = score_safebayes_riichi_batched(
        mext=_MockMextMulti(),
        sp=None,
        sb_list=[b"R0"],
        snaps_bytes=np.zeros((1, 4, 16), dtype=np.uint8),
        worlds_4x37=np.zeros((1, k_m, 4, 37), dtype=np.uint8),
        world_valid=np.ones((1, k_m), dtype=np.uint8),
        seed=7,
        root_actor_fn=_prob_actor,
        hero_buckets=(16, 32),
        sharding=None,
        eps=eps,
    )
    assert n_inv_m == 1
    assert seen_multi_buckets == [32, 32]  # 63 valid items -> 32 + 31 (padded to 32)
    exp_l = np.array(
        [math.log(eps + p_s1[k]) + math.log(eps + p_s2[k]) for k in range(k_m - 1)]
        + [math.log(eps + 0.50) + math.log(eps)],
        dtype=np.float64,
    )
    np.testing.assert_allclose(log_l_m[0], exp_l, atol=1.0e-5)
    _, w_m, eta_m, ess_m = safebayes_temper_weights_np(
        np.zeros((1, k_m), dtype=np.float64),
        log_l_m,
        np.ones((1, k_m), dtype=np.uint8),
        hrm_m,
        eta=1.0,
        ess_floor=0.25,
    )
    assert float(ess_m[0]) >= 0.25 and 0.0 < float(eta_m[0]) < 1.0
    assert float(np.mean(w_m[0, :4])) > float(np.mean(w_m[0, 4:16])) > float(np.mean(w_m[0, 16:31]))

    # 3) End-to-end V8SearchEngine:
    #    - Root 0 (Riichi active): 8 Hand-A worlds (k=0..7) favor cand 1 (+1.0 vs 0.0),
    #      24 Hand-B worlds (k=8..31) favor cand 0 (+0.2 vs 0.0).
    #      SWAR log_lik_delta falsely penalizes Hand A (-8.0, pre-t_R double-count), while
    #      post_tR_furiten_pen is 0.0 for Hand A and -1.0 for world 31 only!
    #      With safebayes_eta=1.0: post_tR_furiten_pen replaces pre-t_R + SafeBayes boosts Hand A
    #      -> overrides blueprint action 0 to action 1!
    #    - Root 1 (no Riichi): stays on SWAR log_lik_delta, unaffected by SafeBayes.
    #    - With safebayes_eta=0.0: 100% no-op (never calls get_hero_riichi_snaps or encode!).
    k_e2e = 32
    hero_b = (16, 32)
    snap_calls: list[int] = []
    encode_calls: list[int] = []
    actor_batch_sizes: list[int] = []
    tail_lc_ok: list[bool] = []

    class _E2EExtPool:
        def __init__(self, mask: np.ndarray) -> None:
            self._mask = mask

        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            del cohort
            n = int(slots.size)
            aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (n, 1))
            return [f"SB{i}".encode() for i in range(n)], aids

        def get_hero_riichi_snaps(self, cohort: int, slots: np.ndarray) -> dict[str, np.ndarray]:
            del cohort
            snap_calls.append(int(slots.size))
            return {
                "snaps_bytes": np.zeros((int(slots.size), 4, 24), dtype=np.uint8),
                "snap_mask": self._mask.copy(),
            }

    class _E2EMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *args: Any, K: int, **kw: Any
        ) -> dict[str, Any]:
            del sp, args, kw
            g = len(sb_list)
            # Pre-t_R furiten falsely crushes Hand A (k<8) on root 0 so baseline picks cand 0.
            ll = np.zeros((g, K), dtype=np.float32)
            ll[0, :8] = -8.0
            worlds = np.zeros((g, K, 4, 37), dtype=np.uint8)
            for k in range(K):
                worlds[:, k, 0, 0] = k
            return {
                "worlds_4x37": worlds,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": ll,
                "raw_riichi_invalid": 0,
            }

        def encode_safebayes_riichi_batch(
            self,
            sp: Any,
            sb_list: list[bytes],
            snaps_bytes: np.ndarray,
            worlds_4x37: np.ndarray,
            world_valid: np.ndarray,
            seed: int,
        ) -> dict[str, Any]:
            del sp, sb_list, snaps_bytes, world_valid, seed
            g, k_in = int(worlds_4x37.shape[0]), int(worlds_4x37.shape[1])
            encode_calls.append(k_in)
            # Emit items ONLY for root 0 (k_in items; world k_in-1 has target_c_idx=-1 to test
            # chunking with non-bucket-aligned valid count k_in - 1 -> zero-padded tail!).
            tok_e = np.zeros((k_in, 39, 128), dtype=np.uint16)
            tok_e[:8, 0, 0] = 8500  # Hand A: P = 0.85
            tok_e[8:, 0, 0] = 20  # Hand B: P = 0.002
            tok_e[:, 0, 1] = 1  # Tag as SafeBayes call for mock actor
            cidx = np.zeros((k_in,), dtype=np.int32)
            cidx[-1] = -1  # 1 invalid item => k_in - 1 valid items (pads tail!)
            post_pen = np.zeros((g, k_in), dtype=np.float32)
            post_pen[0, -1] = -1.0  # Exact post-t_R penalty only on last world
            hrm_e = np.zeros((g,), dtype=np.uint8)
            hrm_e[0] = 1
            return {
                "n_items": k_in,
                "tok_pad128_u16": tok_e,
                "events_u32": np.zeros((k_in, 72), dtype=np.uint32),
                "event_lens": np.zeros((k_in,), dtype=np.int32),
                "desc_bk": np.zeros((k_in, 32, 16), dtype=np.int8),
                "legal_counts": np.full((k_in,), 2, dtype=np.int32),
                "item_g": np.zeros((k_in,), dtype=np.int32),
                "item_k": np.arange(k_in, dtype=np.int32),
                "target_c_idx": cidx,
                "has_riichi_mask": hrm_e,
                "post_tR_furiten_pen": post_pen,
            }

    class _E2ESearchPool:
        def __init__(self) -> None:
            self.num_slots = 2
            self.slots: list[dict[str, Any]] = [{}, {}]

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            del sb_w, kw
            k_w = int(w_arr.shape[1])
            n_pairs = int(pair_cand_act_id.size)
            n_lanes = n_pairs * k_w
            leaf_u = np.zeros((n_lanes,), dtype=np.float32)
            for p_i in range(n_pairs):
                rl = int(pair_root_local[p_i])
                ca = int(pair_cand_act_id[p_i])
                sl = slice(p_i * k_w, (p_i + 1) * k_w)
                w_ids = w_arr[rl, :, 0, 0]
                is_hand_a = w_ids < 8
                # Cand 1 wins big on Hand A (+1.0 vs 0.0), loses slightly on Hand B (0.0 vs 0.15).
                leaf_u[sl] = np.where(
                    ca == 1, np.where(is_hand_a, 1.0, 0.0), np.where(is_hand_a, 0.0, 0.15)
                ).astype(np.float32)
            self.slots[sid] = {
                "active": np.zeros((n_lanes,), dtype=np.uint8),
                "latched": np.ones((n_lanes,), dtype=np.uint8),
                "leaf_util": leaf_u,
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    root_logits = np.full((2, 32), -9.0, dtype=np.float32)
    root_logits[:, :2] = [1.05, 1.00]  # Blueprint prefers action 0

    def _e2e_actor(
        tok: np.ndarray,
        ev: np.ndarray,
        el: np.ndarray,
        db: np.ndarray,
        lc: np.ndarray,
        te: np.ndarray | None,
        cf: np.ndarray | None,
    ) -> dict[str, Any]:
        del ev, el, db, te, cf
        b = int(tok.shape[0])
        if b > 0 and int(tok[0, 0, 1]) == 1:
            actor_batch_sizes.append(b)
            # Last slot is zero-padded tail since 31 valid items -> bucket 32: lc[-1] MUST be 1!
            tail_lc_ok.append(int(lc[-1]) == 1 and int(tok[-1, 0, 1]) == 0)
            probs = np.clip(tok[:, 0, 0].astype(np.float64) / 10000.0, 1.0e-6, 1.0 - 1.0e-6)
            lg = np.full((b, 32), -9.0, dtype=np.float32)
            lg[:, 0] = np.log(probs / (1.0 - probs)).astype(np.float32)
            lg[:, 1] = 0.0
            return {"action_logits": lg}
        return {"action_logits": root_logits[:b]}

    prep_e2e = {
        "n_hero": 2,
        "hero_tok_pad128_u16": np.zeros((2, 39, 128), dtype=np.uint16),
        "hero_events_u32": np.zeros((2, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((2,), dtype=np.int32),
        "hero_desc_bk": np.zeros((2, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.array([2, 2], dtype=np.int32),
    }

    # 3a) SafeBayes OFF (safebayes_eta=0.0): 100% no-op, root 0 stays on action 0!
    cfg_off = V8SearchConfig(
        cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=k_e2e, shortlist_m=2, safebayes_eta=0.0
    )
    eng_off = V8SearchEngine(
        cfg=cfg_off,
        mext=_E2EMext(),
        eval_pool=_E2EExtPool(np.array([1, 0], dtype=np.uint8)),
        sp=_E2ESearchPool(),
        root_actor_fn=_e2e_actor,
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({},),
        pub_splits={},
        rollout_buckets=(128,),
        wave_cap=128,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=-math.log(4.0),
        is_cpu=True,
        hero_buckets=hero_b,
    )
    out_off = eng_off.select_cohort_actions(0, prep_e2e)
    assert out_off.tolist() == [0, 1]
    assert snap_calls == [] and encode_calls == [] and actor_batch_sizes == []
    td_off = eng_off.telemetry.to_dict()
    assert td_off["safebayes_riichi_roots"] == 0
    assert td_off["safebayes_ess_ratio"] == 1.0
    assert td_off["safebayes_eta_eff"] == 0.0
    assert td_off["safebayes_invalid_cidx"] == 0

    # 3b) SafeBayes ON with all-zero snap_mask: skips encode immediately (0.00 ms fast path)!
    cfg_on = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_e2e,
        shortlist_m=2,
        safebayes_eta=1.0,
        safebayes_eps=eps,
        safebayes_ess_floor=0.25,
    )
    eng_nomask = V8SearchEngine(
        cfg=cfg_on,
        mext=_E2EMext(),
        eval_pool=_E2EExtPool(np.array([0, 0], dtype=np.uint8)),
        sp=_E2ESearchPool(),
        root_actor_fn=_e2e_actor,
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({},),
        pub_splits={},
        rollout_buckets=(128,),
        wave_cap=128,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=-math.log(4.0),
        is_cpu=True,
        hero_buckets=hero_b,
    )
    _ = eng_nomask.select_cohort_actions(0, prep_e2e)
    assert snap_calls == [2] and encode_calls == []

    # 3c) SafeBayes ON with active Riichi on root 0: bucket reuse, post-t_R fix, overrides to 1!
    snap_calls.clear()
    eng_on = V8SearchEngine(
        cfg=cfg_on,
        mext=_E2EMext(),
        eval_pool=_E2EExtPool(np.array([1, 0], dtype=np.uint8)),
        sp=_E2ESearchPool(),
        root_actor_fn=_e2e_actor,
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({},),
        pub_splits={},
        rollout_buckets=(128,),
        wave_cap=128,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=-math.log(4.0),
        is_cpu=True,
        hero_buckets=hero_b,
    )
    out_on = eng_on.select_cohort_actions(0, prep_e2e)
    assert out_on.tolist() == [1, 1]  # SafeBayes + post-t_R furiten fix flipped root 0 from 0 -> 1!
    assert snap_calls == [2] and encode_calls == [k_e2e]
    assert set(actor_batch_sizes) <= set(hero_b) and actor_batch_sizes == [32]
    assert tail_lc_ok == [True]
    td_on = eng_on.telemetry.to_dict()
    assert td_on["safebayes_riichi_roots"] == 1
    assert td_on["safebayes_invalid_cidx"] == 1
    assert td_on["safebayes_ess_ratio"] >= 0.25
    assert 0.0 < td_on["safebayes_eta_eff"] <= 1.0

    summ = build_v8_summary_dict(
        {"arena_pl_raw": 0.1},
        td_on,
        cfg_on,
        vgrp_path=Path("vgrp.bin"),
        portfolio_paths=("a.st",),
        infonce_use_physics=False,
        b2_bias=-math.log(4.0),
    )
    assert math.isclose(summ["search_safebayes_eta"], 1.0)
    assert math.isclose(summ["search_safebayes_eps"], eps)
    assert math.isclose(summ["search_safebayes_ess_floor"], 0.25)

    # 3d) SafeBayes stacked with Stage-0 SQMC & Stage-1 InfoNCE scores K_prop worlds & keeps ESS,
    #     and with sharding!=None fetches ONLY action_logits via jax.device_get (never b1/b2)!
    cfg_sqmc = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=16,
        k_prop=48,
        sqmc_stage0=True,
        safebayes_eta=1.0,
        safebayes_eps=eps,
        safebayes_ess_floor=0.25,
    )
    tel_sqmc = V8SearchTelemetry()
    encode_calls.clear()
    actor_batch_sizes.clear()
    w_sq, wv_sq, wt_sq = sample_hard_worlds(
        cfg=cfg_sqmc,
        mext=_E2EMext(),
        sp=None,
        telemetry=tel_sqmc,
        b2_logit_bias=-math.log(4.0),
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=[b"R0", b"R1"],
        tok_h=np.zeros((2, 39, 128), dtype=np.uint16),
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=123,
        snaps_bytes=np.zeros((2, 4, 24), dtype=np.uint8),
        snap_mask=np.array([1, 0], dtype=np.uint8),
        root_actor_fn=_e2e_actor,
        hero_buckets=hero_b,
    )
    assert encode_calls == [48] and actor_batch_sizes == [32, 16]
    assert w_sq.shape == (2, 16, 4, 37) and int(np.sum(wv_sq)) == 32
    np.testing.assert_array_equal(wt_sq, np.ones((2, 16), dtype=np.float64))
    assert tel_sqmc.to_dict()["safebayes_riichi_roots"] == 1
    assert tel_sqmc.to_dict()["safebayes_ess_ratio"] >= (0.25 * 16.0) / 48.0
    assert math.isclose(tel_sqmc.to_dict()["safebayes_eta_eff"], 1.0, abs_tol=1.0e-12)

    # InfoNCE + SafeBayes + sharding!=None (mocked jax.device_get verifies ONLY logits fetched,
    # plus wire-v7 optional tok_ext_u16 / cand_feat_u16 tail-padded to hero_buckets).
    fetched_tags: list[str] = []
    seen_v7_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    class _TaggedLogits:
        def __init__(self, arr: np.ndarray, tag: str) -> None:
            self.arr = arr
            self.tag = tag

    class _E2EMextV7(_E2EMext):
        def encode_safebayes_riichi_batch(
            self,
            sp: Any,
            sb_list: list[bytes],
            snaps_bytes: np.ndarray,
            worlds_4x37: np.ndarray,
            world_valid: np.ndarray,
            seed: int,
        ) -> dict[str, Any]:
            out = super().encode_safebayes_riichi_batch(
                sp, sb_list, snaps_bytes, worlds_4x37, world_valid, seed
            )
            n = int(out["n_items"])
            out["tok_ext_u16"] = np.ones((n, 39, 32), dtype=np.uint16)
            out["cand_feat_u16"] = np.ones((n, 32, 16), dtype=np.uint16)
            return out

    def _v7_sharded_actor(
        tok: np.ndarray,
        ev: np.ndarray,
        el: np.ndarray,
        db: np.ndarray,
        lc: np.ndarray,
        te: np.ndarray | None,
        cf: np.ndarray | None,
    ) -> dict[str, Any]:
        assert te is not None and cf is not None
        seen_v7_shapes.append((te.shape, cf.shape))
        res = _e2e_actor(tok, ev, el, db, lc, None, None)
        return {
            "action_logits": _TaggedLogits(res["action_logits"], "logits"),
            "b1_probs": _TaggedLogits(np.zeros((1,), dtype=np.float32), "FORBIDDEN_B1"),
            "b2_wait_probs": _TaggedLogits(np.zeros((1,), dtype=np.float32), "FORBIDDEN_B2"),
        }

    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.concatenate = np.concatenate  # type: ignore[attr-defined]
    fake_jnp.repeat = np.repeat  # type: ignore[attr-defined]
    fake_jax = types.ModuleType("jax")
    fake_jax.numpy = fake_jnp  # type: ignore[attr-defined]
    fake_jax.device_put = lambda x, sh: x  # type: ignore[attr-defined]

    def _mock_device_get(x: Any) -> Any:
        if isinstance(x, _TaggedLogits):
            fetched_tags.append(x.tag)
            return x.arr
        return x

    fake_jax.device_get = _mock_device_get  # type: ignore[attr-defined]

    cfg_ic = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=16,
        k_prop=48,
        infonce_ckpt="ic.st",
        infonce_temp=2.0,
        safebayes_eta=1.0,
        safebayes_eps=eps,
        safebayes_ess_floor=0.25,
    )
    tel_ic = V8SearchTelemetry()
    encode_calls.clear()
    actor_batch_sizes.clear()
    with patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}):
        w_ic, wv_ic, wt_ic = sample_hard_worlds(
            cfg=cfg_ic,
            mext=_E2EMextV7(),
            sp=None,
            telemetry=tel_ic,
            b2_logit_bias=-math.log(4.0),
            infonce_score_fn=lambda p, e, w: np.zeros(
                (int(w.shape[0]), int(w.shape[1])), np.float32
            ),
            infonce_params={"w": 1},
            infonce_use_physics=False,
            sharding="fake_tpu_sharding",
            sb_list=[b"R0", b"R1"],
            tok_h=np.zeros((2, 39, 128), dtype=np.uint16),
            b1_h=None,
            b2_h=None,
            enc_h=np.zeros((2, 39, 16), dtype=np.float32),
            seed_u64=123,
            snaps_bytes=np.zeros((2, 4, 24), dtype=np.uint8),
            snap_mask=np.array([1, 0], dtype=np.uint8),
            root_actor_fn=_v7_sharded_actor,
            hero_buckets=hero_b,
        )
    assert encode_calls == [48]
    assert set(actor_batch_sizes) <= set(hero_b) and actor_batch_sizes == [32, 16]
    assert seen_v7_shapes == [((32, 39, 32), (32, 32, 16)), ((16, 39, 32), (16, 32, 16))]
    assert fetched_tags == ["logits", "logits"]
    assert w_ic.shape == (2, 16, 4, 37) and int(np.sum(wv_ic)) == 32
    np.testing.assert_array_equal(wt_ic, np.ones((2, 16), dtype=np.float64))
    td_ic = tel_ic.to_dict()
    assert td_ic["safebayes_riichi_roots"] == 1
    assert td_ic["safebayes_ess_ratio"] >= (0.25 * 16.0) / 48.0
    assert math.isclose(td_ic["safebayes_eta_eff"], 1.0, abs_tol=1.0e-12)
