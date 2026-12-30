from __future__ import annotations

from ._common import (
    INFONCE_G_BUCKETS,
    TOK_OPP_SEAT_SLICE,
    TOK_SEAT_COL_MELD_COUNT,
    TOK_SEAT_COL_MELD_COUNT_V71,
    TOK_SEAT_COL_OPEN_MELD_COUNT,
    TOK_SEAT_COL_RIICHI,
    TOK_SEAT_COL_RIICHI_V71,
    Any,
    ThreadPoolExecutor,
    V8SearchConfig,
    V8SearchTelemetry,
    _pack_phys_word_v8,
    _van_der_corput_phi2_np,
    build_ext_eval_config,
    compute_world_threat_keys_np,
    ensure_tpu_import_path,
    extract_dep_phys_6d_np,
    infonce_systematic_resample_np,
    np,
    patch,
    sample_hard_worlds,
    sys,
    types,
)


def test_wave24_rank4_infonce_buckets_vectorized_threat_resample_and_concurrent_physics() -> None:
    """Verify INFONCE_G_BUCKETS, vectorized threat keys & resample parity, and SB || physics overlap."""
    import threading

    from hydra3_v8._runtime import _POP8, _TILE_ADJ_34, _bf16_u16_to_f32

    assert INFONCE_G_BUCKETS == (16, 32, 64, 128, 192, 256)

    # 1) Vectorized compute_world_threat_keys_np vs unvectorized reference formula.
    rng = np.random.default_rng(202604)
    g_sz, k_prop = 37, 48
    w = rng.integers(0, 3, size=(g_sz, k_prop, 4, 37), dtype=np.uint8)
    tok = np.zeros((g_sz, 39, 128), dtype=np.uint16)
    tok[:, :34, 0] = rng.choice([0, 0x3F80], size=(g_sz, 34)).astype(np.uint16)
    tok[:, :34, 7] = rng.choice([0, 0x3E80, 0x3F00], size=(g_sz, 34)).astype(np.uint16)
    tok[:, 35:38, TOK_SEAT_COL_RIICHI] = rng.choice([0, 0x3F80], size=(g_sz, 3)).astype(np.uint16)
    phys = rng.integers(0, 1 << 31, size=(g_sz, k_prop, 3, 4), dtype=np.uint32)
    cand_m = rng.choice([0.0, 1.0], size=(g_sz, 34)).astype(np.float32)

    def _ref_threat(
        w_in: np.ndarray, tok_in: np.ndarray, p_in: np.ndarray | None, cm_in: np.ndarray | None
    ) -> np.ndarray:
        hh = _bf16_u16_to_f32(tok_in[:, 0:34, 0])
        dm = _bf16_u16_to_f32(tok_in[:, 0:34, 7]) * np.float32(4.0)
        rii = (_bf16_u16_to_f32(tok_in[:, TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_RIICHI]) > 0.5).astype(
            np.float32
        )
        sw = np.float32(1.0) + np.float32(2.0) * rii
        opp = w_in[:, :, :3, :]
        c34 = opp[:, :, :, :34].astype(np.float32)
        r5 = opp[:, :, :, 34:37].astype(np.float32)
        c34[:, :, :, 4] += r5[:, :, :, 0]
        c34[:, :, :, 13] += r5[:, :, :, 1]
        c34[:, :, :, 22] += r5[:, :, :, 2]
        od = np.einsum("gkos,gs->gko", c34, dm) + np.sum(r5, axis=-1)
        oc = np.sum(c34, axis=-1)
        hm = (hh > 0.5).astype(np.float32) + (0.0 if cm_in is None else np.float32(2.0) * cm_in)
        ov = np.einsum("gkos,gs->gko", c34, hm @ _TILE_ADJ_34)
        base = np.einsum("gko,go->gk", 1.5 * od + 0.25 * ov + 0.05 * oc, sw)
        if p_in is None:
            return base.astype(np.float32)
        w1, w2 = p_in[:, :, :, 1], p_in[:, :, :, 2]
        b32 = (np.uint32(1) << np.arange(32, dtype=np.uint32))[None, :]
        b2 = np.array([1, 2], dtype=np.uint32)[None, :]
        hb = (hh > 0.5).astype(np.uint32)
        hlo = np.bitwise_or.reduce(hb[:, :32] * b32, axis=-1)
        hhi = np.bitwise_or.reduce(hb[:, 32:34] * b2, axis=-1)
        rhi = (w2 >> np.uint32(2)) & np.uint32(3)

        def _pc(u: np.ndarray) -> np.ndarray:
            return (
                _POP8[u & np.uint32(0xFF)].astype(np.float32)
                + _POP8[(u >> np.uint32(8)) & np.uint32(0xFF)]
                + _POP8[(u >> np.uint32(16)) & np.uint32(0xFF)]
                + _POP8[(u >> np.uint32(24)) & np.uint32(0xFF)]
            )

        hhits = _pc(w1 & hlo[:, None, None]) + _POP8[rhi & hhi[:, None, None]]
        chits = np.zeros_like(hhits)
        if cm_in is not None:
            cb = (cm_in > 0.5).astype(np.uint32)
            clo = np.bitwise_or.reduce(cb[:, :32] * b32, axis=-1)
            chi = np.bitwise_or.reduce(cb[:, 32:34] * b2, axis=-1)
            chits = _pc(w1 & clo[:, None, None]) + _POP8[rhi & chi[:, None, None]]
        tenp = ((w2 >> np.uint32(4)) & np.uint32(1)).astype(np.float32)
        sh = ((w2 >> np.uint32(8)) & np.uint32(0xFF)).astype(np.float32)
        dr = ((w2 >> np.uint32(24)) & np.uint32(0xFF)).astype(np.float32)
        ps = 8.0 * chits + 3.0 * hhits + 2.0 * tenp - 0.5 * sh + 0.35 * dr + 1.5 * chits * dr
        return (np.einsum("gko,go->gk", ps, sw) + 0.05 * base).astype(np.float32)

    for p_arg, cm_arg in ((None, None), (None, cand_m), (phys, None), (phys, cand_m)):
        got = compute_world_threat_keys_np(w, tok, phys=p_arg, cand_tile_mask=cm_arg)
        ref = _ref_threat(w, tok, p_arg, cm_arg)
        np.testing.assert_allclose(got, ref, rtol=1.0e-5, atol=1.0e-3)

    # 2) Vectorized infonce_systematic_resample_np bit-exact match vs per-root loop reference,
    #    including arbitrary trailing shape (3, 4), uint32 dtype, NaNs, ties, empty rows, k_out > k_prop.
    def _ref_resample(
        w_in: np.ndarray,
        wv_in: np.ndarray,
        sc_in: np.ndarray,
        k_out: int,
        temp: float,
        seed: int,
        sort_keys: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        g_n, kp = int(w_in.shape[0]), int(w_in.shape[1])
        ko = max(1, int(k_out))
        wo = np.zeros((g_n, ko, *w_in.shape[2:]), dtype=w_in.dtype)
        wvo = np.zeros((g_n, ko), dtype=np.uint8)
        sc = np.asarray(sc_in, dtype=np.float64)
        valid = (wv_in > 0) & np.isfinite(sc)
        nv = np.sum(valid, axis=-1)
        scaled = np.where(valid, sc / max(float(temp), 1.0e-6), -1.0e30)
        mx = np.max(scaled, axis=-1, keepdims=True)
        ex = np.where(valid, np.exp(np.maximum(scaled - mx, -80.0)), 0.0)
        se = np.sum(ex, axis=-1, keepdims=True)
        pv = np.where(valid & (se > 1.0e-30), ex / np.maximum(se, 1.0e-30), 0.0)
        ess = np.where(
            nv > 0, (1.0 / np.maximum(np.sum(pv * pv, axis=-1), 1.0e-30)) / np.maximum(nv, 1), 0.0
        ).astype(np.float32)
        with np.errstate(over="ignore"):
            gi = np.arange(1, g_n + 1, dtype=np.uint64)
            z = np.uint64(int(seed) & ((1 << 64) - 1)) + gi * np.uint64(0x9E3779B97F4A7C15)
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            z = z ^ (z >> np.uint64(31))
            uf = (z >> np.uint64(11)).astype(np.float64) / float(1 << 53)
        phi2 = _van_der_corput_phi2_np(ko)
        ki = (
            None
            if sort_keys is None
            else np.nan_to_num(
                np.asarray(sort_keys, dtype=np.float64), nan=0.0, posinf=1.0e9, neginf=-1.0e9
            )
        )
        for g in range(g_n):
            vi = np.flatnonzero(valid[g])
            if vi.size == 0:
                wo[g, : min(ko, kp)] = w_in[g, : min(ko, kp)]
                continue
            if ki is not None:
                vi = vi[np.argsort(ki[g, vi], kind="stable")]
            pg = pv[g, vi]
            if float(np.sum(pg)) <= 1.0e-30:
                pg = np.full((vi.size,), 1.0 / float(vi.size), dtype=np.float64)
            cdf = np.cumsum(pg)
            cdf[-1] = 1.0
            ug = np.mod(uf[g] + phi2, 1.0)
            sel = np.clip(np.searchsorted(cdf, ug, side="right"), 0, vi.size - 1)
            wo[g] = w_in[g, vi[sel]]
            wvo[g] = 1
        return wo, wvo, ess

    wv = np.ones((g_sz, k_prop), dtype=np.uint8)
    wv[2, ::3] = 0
    wv[5, :] = 0  # all invalid row
    sc = rng.normal(0.0, 1.2, size=(g_sz, k_prop)).astype(np.float32)
    sc[4, 7] = np.nan
    sc[6, :] = -1.0e30  # forces uniform fallback check
    sk = rng.choice([0.0, 1.0, 2.0, np.nan, np.inf, -np.inf], size=(g_sz, k_prop))

    for payload, k_out_t, sk_arg in (
        (w, 16, None),
        (w, 16, sk),
        (phys, 20, sk),  # uint32 + trailing (3, 4)
        (phys[:, :6, 0, 0], 12, sk[:, :6]),  # 2D uint32 + k_out > k_prop
    ):
        kp_t = int(payload.shape[1])
        got_w, got_wv, got_e = infonce_systematic_resample_np(
            payload, wv[:, :kp_t], sc[:, :kp_t], k_out_t, 0.85, 91000, sort_keys=sk_arg
        )
        ref_w, ref_wv, ref_e = _ref_resample(
            payload, wv[:, :kp_t], sc[:, :kp_t], k_out_t, 0.85, 91000, sort_keys=sk_arg
        )
        assert got_w.dtype == payload.dtype and got_w.shape == ref_w.shape
        np.testing.assert_array_equal(got_w, ref_w)
        np.testing.assert_array_equal(got_wv, ref_wv)
        np.testing.assert_allclose(got_e, ref_e, atol=1.0e-7)

    # 3) Concurrent CPU physics || TPU SafeBayes overlap: zero WorkPool reentrancy + true overlap!
    sb_encode_done = threading.Event()
    phys_started = threading.Event()
    sb_infer_started = threading.Event()
    reentrancy_ok = [True]

    class _OverlapMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *a: Any, K: int, **kw: Any
        ) -> dict[str, Any]:
            del sp, a, kw
            g = len(sb_list)
            return {
                "worlds_4x37": np.ones((g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

        def encode_safebayes_riichi_batch(
            self, sp: Any, sb_list: list[bytes], *a: Any
        ) -> dict[str, Any]:
            del sp, a
            g = len(sb_list)
            sb_encode_done.set()
            return {
                "n_items": 2,
                "has_riichi_mask": np.ones((g,), dtype=np.uint8),
                "post_tR_furiten_pen": np.zeros((g, 8), dtype=np.float32),
                "item_g": np.array([0, 0], dtype=np.int32),
                "item_k": np.array([0, 1], dtype=np.int32),
                "target_c_idx": np.array([0, 1], dtype=np.int32),
                "legal_counts": np.array([4, 4], dtype=np.int32),
                "tok_pad128_u16": np.zeros((2, 39, 128), dtype=np.uint16),
                "events_u32": np.zeros((2, 72), dtype=np.uint32),
                "event_lens": np.zeros((2,), dtype=np.int32),
                "desc_bk": np.zeros((2, 32, 16), dtype=np.int8),
            }

        def compute_world_physics_batch(
            self,
            sp: Any,
            sb_list: list[bytes],
            w_arr: np.ndarray,
            wv_arr: np.ndarray,
            use_red: bool,
        ) -> np.ndarray:
            del sp, sb_list, wv_arr, use_red
            if not sb_encode_done.is_set():
                reentrancy_ok[0] = False
            phys_started.set()
            sb_infer_started.wait(timeout=2.0)
            return np.full((w_arr.shape[0], w_arr.shape[1], 3, 4), 7, dtype=np.uint32)

    def _sb_actor(tok_c: np.ndarray, *a: Any) -> dict[str, Any]:
        del a
        sb_infer_started.set()
        assert phys_started.wait(timeout=2.0), (
            "CPU physics did not overlap with SafeBayes TPU forward!"
        )
        return {"action_logits": np.zeros((tok_c.shape[0], 32), dtype=np.float32)}

    ic_seen_phys: list[np.ndarray] = []

    def _ic_score(params: Any, enc: Any, w_p: np.ndarray, p_p: np.ndarray) -> np.ndarray:
        del params, enc
        ic_seen_phys.append(np.asarray(p_p, dtype=np.uint32))
        return np.zeros((w_p.shape[0], w_p.shape[1]), dtype=np.float32)

    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.concatenate = lambda arrs, axis=0: np.concatenate(arrs, axis=axis)  # type: ignore[attr-defined]
    fake_jnp.repeat = lambda a, n, axis=0: np.repeat(a, n, axis=axis)  # type: ignore[attr-defined]
    fake_jax = types.ModuleType("jax")
    fake_jax.numpy = fake_jnp  # type: ignore[attr-defined]
    fake_jax.device_put = lambda x, sh: x  # type: ignore[attr-defined]
    fake_jax.device_get = lambda x: x  # type: ignore[attr-defined]

    cfg_ov = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=4,
        k_prop=8,
        safebayes_eta=0.5,
        infonce_ckpt="ic.st",
    )
    tel_ov = V8SearchTelemetry()
    with (
        patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}),
        ThreadPoolExecutor(max_workers=1) as p_ex,
    ):
        w_out_ov, wv_out_ov, _ = sample_hard_worlds(
            cfg=cfg_ov,
            mext=_OverlapMext(),
            sp=None,
            telemetry=tel_ov,
            b2_logit_bias=0.0,
            infonce_score_fn=_ic_score,
            infonce_params={"p": 1},
            infonce_use_physics=True,
            sharding=None,
            sb_list=[b"R" * 16],
            tok_h=np.zeros((1, 39, 128), dtype=np.uint16),
            b1_h=None,
            b2_h=None,
            enc_h=np.zeros((1, 39, 128), dtype=np.float32),
            seed_u64=1234,
            snaps_bytes=np.zeros((1, 4, 8), dtype=np.uint8),
            snap_mask=np.ones((1,), dtype=np.uint8),
            root_actor_fn=_sb_actor,
            hero_buckets=(2,),
            phys_exec=p_ex,
        )
    assert reentrancy_ok[0] is True
    assert phys_started.is_set() and sb_infer_started.is_set()
    assert w_out_ov.shape == (1, 4, 4, 37) and bool(np.all(wv_out_ov == 1))
    assert ic_seen_phys and bool(np.all(ic_seen_phys[0][:1] == 7))


def test_wave24_rank5_ext_eval_pool_thread_cap() -> None:
    """Verify build_ext_eval_config caps ExtEvalPool num_threads at min(24, max(1, cfg.num_threads))."""
    ensure_tpu_import_path()
    for req_t, exp_t in (
        (32, 24),
        (24, 24),
        (18, 18),
        (16, 16),
        (8, 8),
        (6, 6),
        (4, 4),
        (2, 2),
        (1, 1),
    ):
        cfg = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", num_threads=req_t)
        ext_cfg = build_ext_eval_config(cfg, "5m_clean", None, is_cpu=True)
        assert ext_cfg.num_threads == exp_t, f"req={req_t} -> got {ext_cfg.num_threads} != {exp_t}"


def test_wave27a_extract_dep_phys_6d_exact_bits_bounds_and_edges() -> None:
    """Verify extract_dep_phys_6d_np exact bit decoding (incl. faces 32/33), [0, 1] bounds & edges."""
    bf_quarter = np.uint16(0x3E80)  # bf16 0.25 (> 0.125 -> open meld)
    bf_one = np.uint16(0x3F80)  # bf16 1.0

    # G=2 roots, K=3 worlds.
    tok = np.zeros((2, 39, 128), dtype=np.uint16)
    # Root 0: opp 0 = Riichi (via phys bit 7), opp 1 = open meld (col 33 = 0.25), opp 2 = closed dama.
    tok[0, TOK_OPP_SEAT_SLICE.start + 1, TOK_SEAT_COL_OPEN_MELD_COUNT] = bf_quarter
    # Root 1: opp 0 = open (col 93 = 0.25), opp 1 = open (col 32 = 0.25), opp 2 = Riichi (tok col 26 = 1.0).
    tok[1, TOK_OPP_SEAT_SLICE.start + 0, TOK_SEAT_COL_MELD_COUNT] = bf_quarter
    tok[1, TOK_OPP_SEAT_SLICE.start + 1, TOK_SEAT_COL_MELD_COUNT_V71] = bf_quarter
    tok[1, TOK_OPP_SEAT_SLICE.start + 2, TOK_SEAT_COL_RIICHI_V71] = bf_one

    phys = np.zeros((2, 3, 3, 4), dtype=np.uint32)
    # Root 0, k=0:
    #   opp 0 (Riichi): 1-wait {33}, legal_ron {33}, dora_red=4 (Mangan+)
    #   opp 1 (Open): 3-wait {1, 2, 32}, legal_ron {32}, dora_red=3 (Mangan+)
    #   opp 2 (Closed non-Riichi dama): 2-wait {4, 5}, legal_ron {4}, dora_red=1
    phys[0, 0, 0] = _pack_phys_word_v8([33], [33], opp_riichi=True, dora_red=4)
    phys[0, 0, 1] = _pack_phys_word_v8([1, 2, 32], [32], opp_riichi=False, dora_red=3)
    phys[0, 0, 2] = _pack_phys_word_v8([4, 5], [4], opp_riichi=False, dora_red=1)
    # Root 0, k=1: zero tenpai, zero legal_ron -> all 6 features must be 0.0!
    # Root 0, k=2: opp 0 Riichi 4-wait {0, 1, 2, 3}, legal_ron {}, opp 2 dama 1-wait {10}, lr {10}, dora=2.
    phys[0, 2, 0] = _pack_phys_word_v8([0, 1, 2, 3], [], opp_riichi=True, dora_red=5)
    phys[0, 2, 2] = _pack_phys_word_v8([10], [10], opp_riichi=False, dora_red=2)

    # Root 1, k=0: 0 closed non-Riichi seats (2 open + 1 tok-Riichi -> f3 must be 0.0!).
    phys[1, 0, 0] = _pack_phys_word_v8([7], [7], opp_riichi=False, dora_red=3)
    phys[1, 0, 1] = _pack_phys_word_v8([8, 9], [], opp_riichi=False, dora_red=0)
    phys[1, 0, 2] = _pack_phys_word_v8([32], [32], opp_riichi=False, dora_red=3)

    cand_mask = np.zeros((2, 34), dtype=np.float32)
    cand_mask[0, 32] = 1.0  # Face 32 sits in w2 bit 2!
    cand_mask[1, 7] = 1.0

    f_with = extract_dep_phys_6d_np(phys, tok, cand_tile_mask=cand_mask)
    assert f_with.shape == (2, 3, 6) and f_with.dtype == np.float32
    assert float(np.min(f_with)) >= 0.0 and float(np.max(f_with)) <= 1.0

    # Root 0, k=0: 3 tenpai (1w, 3w, 2w) -> f0=1/3, f1=1/3; 1 open (lr=1) -> f2=1.0;
    #   1 dama (lr=1) -> f3=1.0; 2/3 seats have lr & dora>=3 -> f4=2/3; face 32 in lr -> f5=1.0.
    np.testing.assert_allclose(
        f_with[0, 0], [1.0 / 3.0, 1.0 / 3.0, 1.0, 1.0, 2.0 / 3.0, 1.0], atol=1.0e-6
    )
    # Root 0, k=1: zero tenpai edge case.
    np.testing.assert_allclose(f_with[0, 1], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], atol=1.0e-6)
    # Root 0, k=2: 2 tenpai (4w, 1w) -> f0=0.5, f1=0.5; 1 open (lr=0) -> f2=0.0;
    #   1 dama (lr=1) -> f3=1.0; 0/3 Mangan+ lr (opp0 has lr={}) -> f4=0.0; cand 32 not lr -> f5=0.0.
    np.testing.assert_allclose(f_with[0, 2], [0.5, 0.5, 0.0, 1.0, 0.0, 0.0], atol=1.0e-6)
    # Root 1, k=0: 3 tenpai (1w, 2w, 1w) -> f0=2/3, f1=0.0; 2 open (1 lr, 1 no lr) -> f2=0.5;
    #   0 closed non-Riichi seats (opp2 Riichi via tok col 26) -> f3=0.0; 2/3 Mangan+ lr -> f4=2/3;
    #   cand 7 is lr -> f5=1.0.
    np.testing.assert_allclose(
        f_with[1, 0], [2.0 / 3.0, 0.0, 0.5, 0.0, 2.0 / 3.0, 1.0], atol=1.0e-6
    )

    # cand_tile_mask=None sets f5=0.0 while keeping f0..f4 identical.
    f_none = extract_dep_phys_6d_np(phys, tok, cand_tile_mask=None)
    np.testing.assert_array_equal(f_none[:, :, :5], f_with[:, :, :5])
    assert float(np.max(np.abs(f_none[:, :, 5]))) == 0.0

    # Empty G=0 and K=0 edge cases.
    assert extract_dep_phys_6d_np(
        np.zeros((0, 4, 3, 4), dtype=np.uint32), np.zeros((0, 39, 128), dtype=np.uint16)
    ).shape == (0, 4, 6)
    assert extract_dep_phys_6d_np(
        np.zeros((2, 0, 3, 4), dtype=np.uint32), np.zeros((2, 39, 128), dtype=np.uint16)
    ).shape == (2, 0, 6)
