from __future__ import annotations

from ._common import (
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    KIND_DISCARD,
    Any,
    V8SearchConfig,
    V8SearchEngine,
    _assert_raises,
    np,
    patch,
    recompress_rank_cube_stage2_survivors_np,
    types,
)


def _wave66b_sections3_4(
    _FakeMisMext: Any,
    _sample_worlds_semi_oracle_chunk: Any,
    b1_h: Any,
    b2_h: Any,
    g_cnt: Any,
    k_prop: Any,
    k_w: Any,
    phys_pool: Any,
    sb_list: Any,
    sl_faces: Any,
    tok_h: Any,
    w_pool: Any,
) -> None:
    # 3) End-to-end V8SearchEngine with defensive_mis + rank_cube + seq_halving (E1-S3 + S4W)!
    class _ExtPool:
        def get_hero_state_bytes_and_actions(
            self, _cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (n, 1))
            return [f"MIS{int(s)}".encode() for s in slots.tolist()], aids

    stage1_seen_worlds: dict[int, np.ndarray] = {}

    class _SearchPool:
        def __init__(self) -> None:
            self.num_slots = 4
            self.slots: list[dict[str, Any]] = [{} for _ in range(4)]

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            copy_i = np.asarray(kw["copy_idx"], dtype=np.int32)
            k_st = int(w_arr.shape[1])
            n_pairs = int(pair_cand_act_id.size)
            n_lanes = n_pairs * k_st
            if int(src_kw.min()) >= 32:
                for rl in range(int(w_arr.shape[0])):
                    # Extract root lane id from copy_idx bits 18..29.
                    rg_id = (int(copy_i[rl, 0]) >> 18) & 0xFFF
                    stage1_seen_worlds[rg_id] = w_arr[rl, :, 0, 0].astype(np.intp).copy()
            cand_bonus = np.array([0.0, 0.15, 0.35, -0.25], dtype=np.float32)
            lu = np.zeros((n_lanes,), dtype=np.float32)
            for p_i in range(n_pairs):
                rl = int(pair_root_local[p_i])
                ca = int(pair_cand_act_id[p_i])
                sl_l = slice(p_i * k_st, (p_i + 1) * k_st)
                lu[sl_l] = cand_bonus[ca] + 0.01 * (w_arr[rl, :, 0, 0].astype(np.float32) / 192.0)
            self.slots[sid] = {
                "active": np.zeros((n_lanes,), dtype=np.uint8),
                "latched": np.ones((n_lanes,), dtype=np.uint8),
                "leaf_util": lu,
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    desc3 = np.full((g_cnt, 32, 16), -1, dtype=np.int8)
    for r in range(g_cnt):
        for c_i in range(4):
            desc3[r, c_i, DESC_COL_KIND] = KIND_DISCARD
            desc3[r, c_i, DESC_COL_PRIMARY_FACE] = int(sl_faces[r, c_i])
    lg3 = np.full((g_cnt, 32), -20.0, dtype=np.float32)
    lg3[:, 0] = 0.5
    lg3[:, 1] = 0.3
    lg3[:, 2] = 0.2
    lg3[:, 3] = 0.1
    prep3 = {
        "n_hero": g_cnt,
        "hero_tok_pad128_u16": tok_h,
        "hero_events_u32": np.zeros((g_cnt, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((g_cnt,), dtype=np.int32),
        "hero_desc_bk": desc3,
        "hero_legal_counts": np.full((g_cnt,), 4, dtype=np.int32),
    }
    captured_stage2_ess: list[np.ndarray] = []
    orig_recomp = recompress_rank_cube_stage2_survivors_np

    def _spy_recomp(*a: Any, **kw: Any) -> tuple[np.ndarray, np.ndarray]:
        e_s, e_h = orig_recomp(*a, **kw)
        captured_stage2_ess.append(e_s.copy())
        return e_s, e_h

    eng_cfg = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_w,
        k_prop=k_prop,
        shortlist_m=4,
        tau=0.025,
        margin_thr=2.0,
        seq_halving=True,
        proposal_mode="defensive_mis",
        resampler="rank_cube",
    )
    eng = V8SearchEngine(
        cfg=eng_cfg,
        mext=_FakeMisMext(),
        eval_pool=_ExtPool(),
        sp=_SearchPool(),
        root_actor_fn=lambda *_a: {
            "action_logits": lg3,
            "b1_probs": b1_h,
            "b2_wait_probs": b2_h,
        },
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({512: lambda *_a: np.zeros((512,), dtype=np.int32)},),
        pub_splits={512: (512, 1024)},
        rollout_buckets=(512,),
        wave_cap=512,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    with patch("hydra3_v8.search_v8_tpu.recompress_rank_cube_stage2_survivors_np", _spy_recomp):
        chosen_eng = eng.select_cohort_actions(0, prep3)
    assert chosen_eng.tolist() == [2, 2, 2]
    assert len(captured_stage2_ess) == 2  # E1-S3 group (roots 0, 2) + S4/West group (root 1)!
    all_s2_ess = np.concatenate(captured_stage2_ess)
    assert all_s2_ess.size == g_cnt and bool(np.all(all_s2_ess >= 31.0 - 1.0e-9))
    assert set(stage1_seen_worlds.keys()) == {0, 1, 2}
    td_eng = eng.telemetry.to_dict()
    assert td_eng["mis_roots"] == g_cnt and td_eng["cube_ess_roots"] == g_cnt
    assert td_eng["cube_ess_slot"] >= 29.0 - 1.0e-9

    # 4) blind_fork_eval._sample_worlds_semi_oracle_chunk under defensive_mis + rank_cube + guard!
    so_mod = types.SimpleNamespace(
        hero_meta={},
        infonce_jit=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
    )
    _assert_raises(
        ValueError,
        "ADR-V8-KILL-SAFEBAYES",
        _sample_worlds_semi_oracle_chunk,
        cfg=V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=k_w,
            k_prop=k_prop,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
            safebayes_eta=0.2,
        ),
        mext=_FakeMisMext(),
        sp="SP_SO",
        mod=so_mod,
        b2_bias=-1.0,
        sb_c=sb_list,
        tok_c=tok_h,
        b1_c=b1_h,
        b2_c=b2_h,
        enc_c=None,
        seed_c=6604,
        ctm=np.zeros((g_cnt, 34), dtype=np.float32),
        sl_mask=np.zeros((g_cnt, 34), dtype=np.float32),
        sb_sn=None,
        sb_mk=None,
        w_true_c=w_pool[:, 0].copy(),
        phys_true_c=phys_pool[:, 0].copy(),
        wtv_c=np.ones((g_cnt,), dtype=np.uint8),
        mode="tenpai_non_rii",
        shortlist_tile_faces=sl_faces,
    )
    w_so, wv_so, wt_so, so_st = _sample_worlds_semi_oracle_chunk(
        cfg=V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=k_w,
            k_prop=k_prop,
            proposal_mode="defensive_mis",
            resampler="rank_cube",
        ),
        mext=_FakeMisMext(),
        sp="SP_SO",
        mod=so_mod,
        b2_bias=-1.0,
        sb_c=sb_list,
        tok_c=tok_h,
        b1_c=b1_h,
        b2_c=b2_h,
        enc_c=None,
        seed_c=6605,
        ctm=np.zeros((g_cnt, 34), dtype=np.float32),
        sl_mask=np.zeros((g_cnt, 34), dtype=np.float32),
        sb_sn=None,
        sb_mk=None,
        w_true_c=w_pool[:, 0].copy(),
        phys_true_c=phys_pool[:, 0].copy(),
        wtv_c=np.ones((g_cnt,), dtype=np.uint8),
        mode="tenpai_non_rii",
        shortlist_tile_faces=sl_faces,
    )
    assert w_so.shape == (g_cnt, k_w, 4, 37) and wv_so.shape == (g_cnt, k_w)
    assert wt_so.shape == (g_cnt, k_w) and so_st["n_roots"] == float(g_cnt)
    for g in range(g_cnt):
        assert float(np.max(2.0 * wt_so[g, :32])) <= 1.0 / 29.0 + 1.0e-12
