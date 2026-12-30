from __future__ import annotations

from ._common import (
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    DESC_COL_PRIMARY_RED,
    KIND_DISCARD,
    TOK_MATCH_COL_IS_OORASU,
    TOK_MATCH_ROW,
    Any,
    V8SearchConfig,
    V8SearchEngine,
    _make_root_copy_id,
    ensure_tpu_import_path,
    math,
    np,
    patch,
    types,
)


def test_wave31a_merged_cohort_search_bit_exact_parity() -> None:
    """Verify bit-exact dual-cohort tail merging in V8SearchEngine + eval_ext_tpu + (32, 64) buckets."""
    ensure_tpu_import_path()
    from hydra3_tpu.ext import eval_ext_tpu as ext_mod

    # 1) Verify (32, 64) buckets in default_nn_buckets when cohort_batch >= 128.
    assert ext_mod.default_nn_buckets(1024, "mortal0308") == (
        32,
        64,
        128,
        256,
        384,
        512,
        640,
        1024,
    )
    assert ext_mod.default_nn_buckets(1024, "v72") == (32, 64, 128, 256, 384, 512, 576, 1024)
    assert ext_mod.default_nn_buckets(512, "v71") == (32, 64, 128, 256, 384, 512)
    assert ext_mod.default_nn_buckets(256, "mortal0308") == (32, 64, 128, 256)
    assert ext_mod.default_nn_buckets(128, "mortal0308") == (32, 64, 128)
    assert ext_mod.default_nn_buckets(64, "mortal0308") == (64,)
    assert ext_mod.default_nn_buckets(16, "mortal0308") == (16,)

    # 2) Bit-exact parity between 2 separate select_cohort_actions calls and 1
    #    select_merged_cohort_actions([(0, p0), (1, p1)]) call across flat, seq_halving, adaptive_k.
    bf1 = np.uint16(0x3F80)

    def _make_prep(n_h: int, b_h: int, seed_tag: int, s4w_rows: tuple[int, ...]) -> dict[str, Any]:
        tok = np.zeros((b_h, 39, 128), dtype=np.uint16)
        for i in range(n_h):
            tok[i, 0, 0] = np.uint16(seed_tag * 100 + i + 1)
            if i in s4w_rows:
                tok[i, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OORASU] = bf1
        desc = np.full((b_h, 32, 16), -1, dtype=np.int8)
        for i in range(n_h):
            for c in range(5):
                desc[i, c, DESC_COL_KIND] = KIND_DISCARD
                desc[i, c, DESC_COL_PRIMARY_FACE] = (i * 5 + c + seed_tag) % 34
                desc[i, c, DESC_COL_PRIMARY_RED] = 0
        lc = np.ones((b_h,), dtype=np.int32)
        lc[:n_h] = 5
        return {
            "n_hero": n_h,
            "b_hero": b_h,
            "hero_tok_pad128_u16": tok,
            "hero_events_u32": np.zeros((b_h, 72), dtype=np.uint32),
            "hero_event_lens": np.zeros((b_h,), dtype=np.int32),
            "hero_desc_bk": desc,
            "hero_legal_counts": lc,
        }

    def _run_pair(*, seq_halving: bool, adaptive_k: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        p0_t1 = _make_prep(n_h=5, b_h=16, seed_tag=1, s4w_rows=(1, 4))
        p1_t1 = _make_prep(n_h=4, b_h=16, seed_tag=2, s4w_rows=(0, 3))
        p0_t2 = _make_prep(n_h=3, b_h=16, seed_tag=3, s4w_rows=(2,))
        p1_t2 = _make_prep(n_h=6, b_h=16, seed_tag=4, s4w_rows=(1, 5))

        def _exec(merged: bool) -> dict[str, Any]:
            rec_worlds: dict[tuple[bytes, int], np.ndarray] = {}
            rec_crn: dict[tuple[int, int, int], tuple[int, float]] = {}
            root_calls = [0]
            wave_loads = [0]

            class _ParityExtPool:
                def get_hero_state_bytes_and_actions(
                    self, cohort: int, slots: np.ndarray
                ) -> tuple[list[bytes], np.ndarray]:
                    sb = [f"C{int(cohort)}_S{int(s):02d}".encode() for s in slots.tolist()]
                    aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (len(sb), 1))
                    return sb, aids

            class _ParityMext:
                def sample_conserved_worlds_b1_b2_batch(
                    self,
                    sp: Any,
                    sb_list: list[bytes],
                    b1: Any,
                    b2: Any,
                    *,
                    K: int,
                    seed: int,
                    **kw: Any,
                ) -> dict[str, Any]:
                    del sp, b1, b2, kw
                    g = len(sb_list)
                    rng = np.random.default_rng(int(seed) & ((1 << 64) - 1))
                    w = rng.integers(0, 4, size=(g, K, 4, 37), dtype=np.uint8)
                    ll = rng.normal(0.0, 0.35, size=(g, K)).astype(np.float32)
                    for i, s_b in enumerate(sb_list):
                        rec_worlds[(s_b, int(seed))] = w[i].copy()
                    return {
                        "worlds_4x37": w,
                        "world_valid": np.ones((g, K), dtype=np.uint8),
                        "log_lik_delta": ll,
                        "raw_riichi_invalid": 0,
                    }

            class _ParitySearchPool:
                def __init__(self) -> None:
                    self.num_slots = 4
                    self.slots: list[dict[str, Any]] = [{} for _ in range(4)]

                def load_stage2_wave_ragged(
                    self,
                    sid: int,
                    sb_w: list[bytes],
                    w_arr: np.ndarray,
                    pair_root_local: np.ndarray,
                    pair_cand_act_id: np.ndarray,
                    **kw: Any,
                ) -> int:
                    wave_loads[0] += 1
                    k_w = int(w_arr.shape[1])
                    n_p = int(pair_cand_act_id.size)
                    n_l = n_p * k_w
                    src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
                    copy_idx = np.asarray(kw["copy_idx"], dtype=np.int32)
                    w_seed = int(kw["wave_seed"])
                    lane_q = np.empty((n_l,), dtype=np.float32)
                    for p_i in range(n_p):
                        rl = int(pair_root_local[p_i])
                        ca = int(pair_cand_act_id[p_i])
                        sb_sum = sum(sb_w[rl])
                        for k_i in range(k_w):
                            cix = int(copy_idx[rl, k_i])
                            skw = int(src_kw[rl, k_i])
                            w_sig = int(np.sum(w_arr[rl, k_i, 0, :8], dtype=np.int64))
                            # Pure function of (cix, skw, w_seed, ca, w_sig, sb_sum) mirroring C++!
                            h = (
                                w_seed ^ (cix * 0x9E3779B9) ^ (skw * 0x85EBCA6B) ^ (ca * 2654435761)
                            ) & 0xFFFFFFFF
                            q_val = math.sin(
                                float(h % 10007) * 0.013 + float(w_sig) * 0.07
                            ) * 0.30 + (0.04 * float((ca + sb_sum) % 5))
                            rec_crn[(cix, ca, skw)] = (w_seed, q_val)
                            lane_q[p_i * k_w + k_i] = np.float32(q_val)
                    self.slots[sid] = {
                        "active": np.zeros((n_l,), dtype=np.uint8),
                        "latched": np.ones((n_l,), dtype=np.uint8),
                        "leaf_util": lane_q,
                    }
                    return 0

                def get_slot_views(self, sid: int) -> dict[str, Any]:
                    return self.slots[sid]

            def _root_fn(
                tok: np.ndarray,
                ev: np.ndarray,
                el: np.ndarray,
                db: np.ndarray,
                lc: np.ndarray,
                te: Any,
                cf: Any,
            ) -> dict[str, Any]:
                del ev, el, db, lc, te, cf
                root_calls[0] += 1
                b = int(tok.shape[0])
                lg = np.full((b, 32), -9.0, dtype=np.float32)
                for i in range(b):
                    tag = int(tok[i, 0, 0])
                    if tag > 0:
                        # Close top-4 logits so every real slot triggers search!
                        lg[i, :5] = [1.0 + 0.03 * (tag % 3), 0.95, 0.85, 0.72, 0.45]
                return {
                    "action_logits": lg,
                    "b1_probs": np.full((b, 4, 37), 0.25, dtype=np.float32),
                    "b2_wait_probs": np.full((b, 3, 34), 0.1, dtype=np.float32),
                }

            buckets = (32, 64, 128, 256, 512, 1024)
            jits = tuple(
                {b: (lambda *_a, _b=b: np.zeros((_b,), dtype=np.int32)) for b in buckets}
                for _ in range(3)
            )
            cfg = V8SearchConfig(
                cand_ckpt="a.st",
                opp_ckpt="b.st",
                rollout_ckpts="m0.st,m1.st,m2.st",
                seed=91000,
                k_worlds=32,
                shortlist_m=4,
                tau=0.025,
                margin_thr=2.0,
                seq_halving=seq_halving,
                adaptive_k=adaptive_k,
                adaptive_k_min=16,
            )
            eng = V8SearchEngine(
                cfg=cfg,
                mext=_ParityMext(),
                eval_pool=_ParityExtPool(),
                sp=_ParitySearchPool(),
                root_actor_fn=_root_fn,
                portfolio_infer_params=("p0", "p1", "p2"),
                portfolio_rollout_jits=jits,
                pub_splits={b: (b, 2 * b) for b in buckets},
                rollout_buckets=buckets,
                wave_cap=1024,
                u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
                sharding=None,
                b2_logit_bias=-math.log(4.0),
                is_cpu=True,
                hero_buckets=(16, 32, 64),
            )
            if merged:
                out_t1 = eng.select_merged_cohort_actions([(0, p0_t1), (1, p1_t1)])
                out_t2 = eng.select_merged_cohort_actions([(0, p0_t2), (1, p1_t2)])
            else:
                out_t1 = [eng.select_cohort_actions(0, p0_t1), eng.select_cohort_actions(1, p1_t1)]
                out_t2 = [eng.select_cohort_actions(0, p0_t2), eng.select_cohort_actions(1, p1_t2)]
            return {
                "actions": [a.tolist() for a in (*out_t1, *out_t2)],
                "worlds": rec_worlds,
                "crn": rec_crn,
                "root_calls": root_calls[0],
                "wave_loads": wave_loads[0],
                "tel": eng.telemetry.to_dict(),
            }

        return _exec(False), _exec(True)

    for sh_f, ak_f in ((False, False), (True, False), (False, True)):
        sep, mrg = _run_pair(seq_halving=sh_f, adaptive_k=ak_f)
        assert sep["actions"] == mrg["actions"], (
            f"Action mismatch for sh={sh_f}, ak={ak_f}: {sep['actions']} != {mrg['actions']}"
        )
        assert set(sep["worlds"].keys()) == set(mrg["worlds"].keys())
        for k_w, w_arr in sep["worlds"].items():
            np.testing.assert_array_equal(w_arr, mrg["worlds"][k_w])
        assert sep["crn"] == mrg["crn"], f"CRN seed/Q mismatch for sh={sh_f}, ak={ak_f}"
        # Verify strictly half root actor calls and strictly half rollout wave loads!
        assert sep["root_calls"] == 4 and mrg["root_calls"] == 2
        assert mrg["wave_loads"] == sep["wave_loads"] // 2
        for k_t in ("decision_turns", "hard_turns", "search_overrides", "ess_ratio", "jensen_gap"):
            assert math.isclose(
                float(sep["tel"][k_t]), float(mrg["tel"][k_t]), rel_tol=1.0e-12, abs_tol=1.0e-12
            )

    # Verify collision-free 31-bit CRN copy_idx encoding across cohorts, lanes, and ticks.
    seen_cix: set[int] = set()
    for c_i in (0, 1):
        for lane_i in (0, 1, 511, 1023):
            for seq_i in (1, 2, 1000):
                cid = _make_root_copy_id(c_i, lane_i, seq_i)
                assert 0 <= cid < (1 << 31)
                assert cid not in seen_cix
                seen_cix.add(cid)

    # 3) End-to-end eval_ext_tpu Dual-Cohort Lockstep Tail Merge parity (mortal0308 + Pass-2,
    #    v71 with axis-1 cand_words_u32, and v72 — both search selector and 0-ply).
    from hydra3_tpu.config import V72ModelConfig

    tiny_cfg = V72ModelConfig.from_preset("5m", is_priv_qcritic=False, wire_version=6)

    def _run_ext_tail(
        opp_t: str, use_selector: bool, enable_merge: bool
    ) -> tuple[list[tuple[int, Any, Any, Any]], int, int]:
        opp_calls = [0]
        p2_calls = [0]
        hero_calls = [0]
        step_log: list[tuple[int, Any, Any, Any]] = []

        class _TailMockPool:
            def __init__(self) -> None:
                self.batch_per_cohort = 32
                self.num_cohorts = 2
                self.packed_mortal = True
                self.ticks = [0, 0]
                self.last_n_p2 = [0, 0]

            def reset_ext_eval(self, **_kw: Any) -> None:
                self.ticks = [0, 0]
                self.last_n_p2 = [0, 0]

            def _prep(self, cohort: int) -> dict[str, Any]:
                t = self.ticks[cohort]
                # Cohort 0 runs 5 ticks, cohort 1 runs 4 ticks so cohort 1 finishes first and
                # cohort 0 must cleanly exit merged loop back to single-cohort drain!
                max_t = 5 if cohort == 0 else 4
                if t >= max_t:
                    return {"cohort_done": True, "n_hero": 0, "n_opp": 0, "n_alive": 0}
                # Tick 0: high n_alive (33 per cohort -> 66 > 2*32=64 search cap);
                # Ticks 1..max_t-1: n_alive drops to 6 per cohort (12 <= 64 -> enters tail merge!).
                n_alive = 33 if (t == 0 or not enable_merge) else 6
                n_h = 3 if t < 3 else (2 if cohort == 0 else 1)
                n_o = 3 if (cohort == 0 or t != 2) else 0
                b_s = 32
                tok = np.zeros((b_s, 39, 128), dtype=np.uint16)
                for i in range(n_h):
                    tok[i, 0, 0] = np.uint16((cohort + 1) * 100 + t * 10 + i + 1)
                d: dict[str, Any] = {
                    "cohort_done": False,
                    "n_alive": n_alive,
                    "n_hero": n_h,
                    "n_opp": n_o,
                    "b_hero": b_s,
                    "b_opp": b_s,
                    "hero_tok_pad128_u16": tok,
                    "hero_events_u32": np.zeros((b_s, 72), dtype=np.uint32),
                    "hero_event_lens": np.zeros((b_s,), dtype=np.int32),
                    "hero_desc_bk": np.full((b_s, 32, 16), -1, dtype=np.int8),
                    "hero_legal_counts": np.full((b_s,), 4, dtype=np.int32),
                }
                if n_o > 0:
                    if opp_t == "mortal0308":
                        ob = np.zeros((b_s, 34, 15), dtype=np.uint32)
                        oc = np.zeros((b_s, 34, 14), dtype=np.float32)
                        m46 = np.ones((b_s, 46), dtype=np.uint8)
                        for i in range(n_o):
                            ob[i, 0, 0] = np.uint32((cohort + 1) * 31 + t * 7 + i)
                        d["opp_obs_bin"] = ob
                        d["opp_obs_cont"] = oc
                        d["opp_mask46"] = m46
                    elif opp_t == "v71":
                        otok = np.zeros((b_s, 39, 64), dtype=np.uint16)
                        ocnd = np.zeros((b_s, 40, 16), dtype=np.int8)
                        ocw = np.zeros((4, b_s, 40), dtype=np.uint32)
                        for i in range(n_o):
                            otok[i, 0, 0] = np.uint16((cohort + 1) * 29 + t * 5 + i)
                            ocw[:, i, 0] = np.uint32((cohort + 1) * 100 + t * 10 + i)
                        d["opp_tokens"] = otok
                        d["opp_cands"] = ocnd
                        d["v71_cand_words_u32"] = ocw
                        d["opp_n_legal"] = np.full((b_s,), 4, dtype=np.int32)
                    else:
                        otok = np.zeros((b_s, 39, 128), dtype=np.uint16)
                        for i in range(n_o):
                            otok[i, 0, 0] = np.uint16((cohort + 1) * 23 + t * 3 + i)
                        d["opp_tok_pad128_u16"] = otok
                        d["opp_events_u32"] = np.zeros((b_s, 72), dtype=np.uint32)
                        d["opp_event_lens"] = np.zeros((b_s,), dtype=np.int32)
                        d["opp_desc_bk"] = np.full((b_s, 32, 16), -1, dtype=np.int8)
                        d["opp_legal_counts"] = np.full((b_s,), 4, dtype=np.int32)
                return d

            def prepare_cohort_initial(self, cohort: int, _hb: Any, _ob: Any) -> dict[str, Any]:
                return self._prep(cohort)

            def check_mortal_pass2(
                self, cohort: int, opp_act: np.ndarray, _p2b: Any
            ) -> dict[str, Any]:
                t = self.ticks[cohort]
                if t in (1, 2, 3) and opp_act.size > 0:
                    n_p2 = min(2, int(opp_act.size))
                    self.last_n_p2[cohort] = n_p2
                    ob = np.zeros((8, 34, 15), dtype=np.uint32)
                    oc = np.zeros((8, 34, 14), dtype=np.float32)
                    m46 = np.ones((8, 46), dtype=np.uint8)
                    for i in range(n_p2):
                        ob[i, 0, 0] = np.uint32(int(opp_act[i]) + 10 * (cohort + 1))
                    return {
                        "n_pass2": n_p2,
                        "b_pass2": 8,
                        "obs_bin": ob,
                        "obs_cont": oc,
                        "mask46": m46,
                    }
                self.last_n_p2[cohort] = 0
                return {"n_pass2": 0, "b_pass2": 0}

            def _step(
                self,
                cohort: int,
                h: np.ndarray | None,
                o: np.ndarray | None,
                p2: np.ndarray | None,
            ) -> dict[str, Any]:
                p_cur = self._prep(cohort)
                nh, no = int(p_cur["n_hero"]), int(p_cur["n_opp"])
                np2 = int(self.last_n_p2[cohort])
                self.last_n_p2[cohort] = 0
                h_rec = None if nh == 0 else np.asarray(h, dtype=np.int32)[:nh].tolist()
                o_rec = None if no == 0 else np.asarray(o, dtype=np.int32)[:no].tolist()
                p2_rec = (
                    None
                    if (p2 is None or np2 == 0)
                    else np.asarray(p2, dtype=np.int32).reshape(-1)[:np2].tolist()
                )
                step_log.append((cohort, h_rec, o_rec, p2_rec))
                self.ticks[cohort] += 1
                return self._prep(cohort)

            def step_and_prepare_mortal(
                self, c: int, h: Any, o: Any, p2: Any, _hb: Any, _ob: Any
            ) -> dict[str, Any]:
                return self._step(c, h, o, p2)

            def step_and_prepare_v71(
                self, c: int, h: Any, o: Any, _hb: Any, _ob: Any
            ) -> dict[str, Any]:
                return self._step(c, h, o, None)

            def step_and_prepare_v72(
                self, c: int, h: Any, o: Any, _hb: Any, _ob: Any
            ) -> dict[str, Any]:
                return self._step(c, h, o, None)

            def get_finished_quad_aivat_and_combat(self) -> dict[str, Any]:
                return {
                    "quads_1v3_p": np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
                    "quads_1v3_score": np.array([35000.0], dtype=np.float64),
                    "quads_1v3_cv": np.zeros((1, 20), dtype=np.float64),
                    "quads_3v1_p": np.empty((0, 4), dtype=np.float64),
                    "quads_3v1_score": np.empty((0,), dtype=np.float64),
                    "quads_3v1_cv": np.zeros((0, 20), dtype=np.float64),
                    "combat_1v3": np.zeros((15,), dtype=np.int64),
                    "combat_3v1": np.zeros((15,), dtype=np.int64),
                    "games_finished": 4,
                    "games_timed_out": 0,
                }

        class _TailOppAdapter:
            def __init__(self) -> None:
                self.opp_type = opp_t
                self.use_pallas = False
                self.use_packed_mortal = True
                self.opp_wire_version = 6
                self.opp_v72_cfg = None

            def warmup_buckets(self, _b: Any, _p2b: Any) -> None:
                return None

            def stage_to_device(self, prep: dict[str, Any], _is_cpu: bool) -> np.ndarray:
                if opp_t == "mortal0308":
                    return (np.asarray(prep["opp_obs_bin"])[:, 0, 0] % 46).astype(np.int32)
                if opp_t == "v71":
                    cw = np.asarray(prep["v71_cand_words_u32"])
                    assert cw.shape[0] == 4 and cw.shape[1] == int(prep["opp_tokens"].shape[0])
                    return ((np.asarray(prep["opp_tokens"])[:, 0, 0] + cw[0, :, 0]) % 32).astype(
                        np.int32
                    )
                return (np.asarray(prep["opp_tok_pad128_u16"])[:, 0, 0] % 32).astype(np.int32)

            def launch_staged(self, staged: np.ndarray) -> np.ndarray:
                opp_calls[0] += 1
                return staged

            def put_and_launch(self, prep: dict[str, Any], is_cpu: bool) -> np.ndarray:
                return self.launch_staged(self.stage_to_device(prep, is_cpu))

            def launch_mortal_p2(self, p2: dict[str, Any], _is_cpu: bool) -> np.ndarray:
                p2_calls[0] += 1
                return (np.asarray(p2["obs_bin"])[:, 0, 0] % 46).astype(np.int32)

        class _TailSelector:
            def __call__(self, _c: int, prep: dict[str, Any]) -> np.ndarray:
                hero_calls[0] += 1
                nh = int(prep["n_hero"])
                return (np.asarray(prep["hero_tok_pad128_u16"])[:nh, 0, 0] % 4).astype(np.int32)

            def select_merged_cohort_actions(
                self, cohort_preps: list[tuple[int, dict[str, Any]]]
            ) -> list[np.ndarray]:
                hero_calls[0] += 1
                return [
                    (np.asarray(p["hero_tok_pad128_u16"])[: int(p["n_hero"]), 0, 0] % 4).astype(
                        np.int32
                    )
                    for _, p in cohort_preps
                ]

        def _fake_hero_jit(_cfg: Any, _ops: Any, **_kw: Any) -> Any:
            def _run(_inf: Any, tok_flat: np.ndarray, *_rest: Any) -> np.ndarray:
                hero_calls[0] += 1
                tok3 = np.asarray(tok_flat).reshape(-1, 39, 128)
                return (tok3[:, 0, 0] % 4).astype(np.int32)

            return _run

        cfg_e = ext_mod.ExtEvalConfig(
            cand_ckpt="c.st",
            cand_arch="5m",
            opp_type=opp_t,
            opp_ckpt="",
            games=4,
            cohort_batch=32,
            nn_buckets=(8, 16, 32),
            p2_buckets=(8, 16),
            bidirectional=False,
            use_aivat=False,
            warmup_on_cpu=False,
        )
        mock_dev = types.SimpleNamespace(platform="cpu", device_kind="cpu")
        with (
            patch.object(ext_mod, "_resolve_v72_cfg_from_ckpt", return_value=tiny_cfg),
            patch.object(ext_mod, "_load_v72_infer_params", return_value=(tiny_cfg, {"tag": 0})),
            patch.object(ext_mod, "_make_v72_greedy_jit", side_effect=_fake_hero_jit),
            patch.object(ext_mod, "make_kernel_ops", return_value=({}, {})),
            patch.object(ext_mod.jax, "jit", side_effect=lambda fn, **_kw: fn),
            patch.object(ext_mod.jax, "device_put", side_effect=lambda x, *_a, **_kw: x),
            patch.object(ext_mod.jax, "device_get", side_effect=lambda x: x),
            patch.object(ext_mod.jax, "block_until_ready", side_effect=lambda x: x),
            patch.object(ext_mod.jax.sharding, "SingleDeviceSharding", side_effect=lambda d: d),
        ):
            ext_mod.evaluate_ext_tpu(
                cfg_e,
                pool=_TailMockPool(),
                opp_adapter_override=_TailOppAdapter(),
                device=mock_dev,
                hero_action_selector=_TailSelector() if use_selector else None,
            )
        # Group per cohort (order across cohorts differs in ping-pong vs lockstep, per-cohort must match 100%).
        per_c = {
            0: [row[1:] for row in step_log if row[0] == 0],
            1: [row[1:] for row in step_log if row[0] == 1],
        }
        return (
            [(0, per_c[0], p2_calls[0], 0), (1, per_c[1], 0, 0)],
            opp_calls[0],
            hero_calls[0],
        )

    for opp_t, use_selector in (
        ("mortal0308", True),
        ("mortal0308", False),
        ("v71", False),
        ("v72", True),
    ):
        unm_log, unm_opp, unm_hero = _run_ext_tail(opp_t, use_selector, False)
        mrg_log, mrg_opp, mrg_hero = _run_ext_tail(opp_t, use_selector, True)
        assert unm_log[0][1] == mrg_log[0][1], f"Cohort 0 actions diverged for {opp_t}"
        assert unm_log[1][1] == mrg_log[1][1], f"Cohort 1 actions diverged for {opp_t}"
        assert mrg_opp < unm_opp, f"Expected merged opp calls < unmerged ({mrg_opp} vs {unm_opp})"
        assert mrg_hero < unm_hero, (
            f"Expected merged hero calls < unmerged ({mrg_hero} vs {unm_hero})"
        )
        if opp_t == "mortal0308":
            # Merged lockstep ticks fire Pass-2 on BOTH cohorts in ONE merged TPU Pass-2 launch!
            assert mrg_log[0][2] < unm_log[0][2], (
                f"Expected merged Pass-2 calls < unmerged ({mrg_log[0][2]} vs {unm_log[0][2]})"
            )
