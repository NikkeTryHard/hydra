from __future__ import annotations

from ._common import (
    Any,
    Path,
    V8SearchConfig,
    V8SearchTelemetry,
    _mock_soa_flat_part_slices,
    build_v8_summary_dict,
    create_belief_search_pool,
    ensure_tpu_import_path,
    np,
)
from ._helpers_wave145e_engine import _wave145e_sections8_9
from ._helpers_wave145e_rollout import _wave145e_sections4_7


def test_wave145e_packed_tok_pub_rollout_and_p3_fused_0ulp_parity() -> None:
    """Verify Wave-145E packed_tok_pub wiring: P=1, bound const_args, P=3 fused, & 0-ULP parity."""
    import os

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    ensure_tpu_import_path()
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.config import TOK_EXT_COLS_V73, V72ModelConfig
    from hydra3_tpu.eval_tpu import pack_eval_infer_params
    from hydra3_tpu.kernels.stem_pack_3g_packed_vmem import unpack_tok_pub_packed_jax
    from hydra3_tpu.model import forward_model
    from hydra3_tpu.safetensors_io import init_model_params

    # 1) create_belief_search_pool feature detection & 9 -> 6 slot fallback.
    seen_calls: list[dict[str, Any]] = []

    class _LegacyPoolMext:
        class BeliefSearchPool:
            def __init__(
                self,
                tables_dir: str,
                *,
                batch_size: int = 512,
                num_threads: int = 0,
                wire_version: int = 6,
                num_slots: int = 2,
            ) -> None:
                seen_calls.append(
                    {
                        "tables_dir": tables_dir,
                        "batch_size": batch_size,
                        "num_threads": num_threads,
                        "wire_version": wire_version,
                        "num_slots": num_slots,
                    }
                )

    create_belief_search_pool(
        _LegacyPoolMext(),
        "tbl",
        batch_size=256,
        num_threads=4,
        wire_version=6,
        num_slots=6,
        packed_tok_pub=False,
    )
    assert len(seen_calls) == 1 and "packed_tok_pub" not in seen_calls[0]

    packed_calls: list[tuple[int, bool]] = []

    class _PackedPoolMext:
        class BeliefSearchPool:
            def __init__(
                self,
                tables_dir: str,
                *,
                batch_size: int = 512,
                num_threads: int = 0,
                wire_version: int = 6,
                num_slots: int = 2,
                packed_tok_pub: bool = False,
            ) -> None:
                del tables_dir, batch_size, num_threads, wire_version
                packed_calls.append((num_slots, packed_tok_pub))
                if num_slots > 6:
                    raise ValueError("num_slots > 6")

    create_belief_search_pool(
        _PackedPoolMext(),
        "tbl",
        batch_size=256,
        num_threads=4,
        wire_version=8,
        num_slots=9,
        packed_tok_pub=True,
    )
    assert packed_calls == [(9, True), (6, True)]

    # Summary JSON carries search_packed_tok_pub cleanly.
    cfg_sum = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", wire_version=8, packed_tok_pub=True)
    summ = build_v8_summary_dict(
        {"arena_pl_raw": 0.0},
        V8SearchTelemetry().to_dict(),
        cfg_sum,
        vgrp_path=Path("vgrp.bin"),
        portfolio_paths=("a.st",),
        infonce_use_physics=False,
        b2_bias=0.0,
    )
    assert summ["search_packed_tok_pub"] is True

    # 2) Packed slice schemas: Wave-145D BeliefSearchPool.flat_pub_slices (start, len)
    #    AND extended mext.flat_part_slices(..., packed_tok_pub=True) (start, end).
    def _align128(n: int) -> int:
        return ((n + 127) // 128) * 128

    def _mock_flat_pub_slices_packed(b: int, wv: int) -> dict[str, Any]:
        off = 0
        out: dict[str, Any] = {"packed_tok_pub": True}

        def _take(name: str, raw_w: int) -> None:
            nonlocal off
            out[name] = (off, raw_w)
            off += _align128(raw_w)

        _take("tok_tile_u32", 384 * b)
        _take("tok_meta_u16", 320 * b)
        if wv == 8:
            _take("tok_ext", b * 39 * (TOK_EXT_COLS_V73 // 2))
        _take("events_u32", 72 * b)
        _take("desc_bk", 128 * b)
        _take("event_lens", b)
        _take("legal_counts", b)
        out["total_words"] = off
        return out

    def _mock_flat_part_slices_packed_end(b: int, wv: int) -> dict[str, Any]:
        """Exact `mahcu_tpu_pool.hpp` `compute_flat_part_layout(..., packed_tok_pub=true)` order."""
        off = 0
        out: dict[str, Any] = {"packed_tok_pub": True, "maj_tok_u16": (0, 0)}

        def _take(name: str, raw_w: int) -> None:
            nonlocal off
            al = _align128(raw_w)
            out[name] = (off, off + al)
            off += al

        _take("maj_tok_meta_u16", 320 * b)
        if wv == 8:
            _take("maj_tok_ext_u16", b * 39 * (TOK_EXT_COLS_V73 // 2))
        _take("maj_tok_tile_u32", 384 * b)
        _take("maj_ev_u32", 72 * b)
        _take("maj_desc_bk_i8", 128 * b)
        _take("meta_i32", 2 * b)
        out["total_words"] = (0, off)
        return out

    class _PackedPoolSlices:
        def __init__(self, wv: int) -> None:
            self._wv = wv

        def flat_pub_slices(self, bucket: int) -> dict[str, Any]:
            return _mock_flat_pub_slices_packed(bucket, self._wv)

    class _DualMext:
        @staticmethod
        def flat_part_slices(
            b: int, b_min: int = 0, wire_version: int = 6, packed_tok_pub: bool = False
        ) -> dict[str, Any]:
            if packed_tok_pub:
                return _mock_flat_part_slices_packed_end(b, wire_version)
            sl_u_d: dict[str, Any] = dict(_mock_soa_flat_part_slices(b, b_min, wire_version))
            # Verify zero-span packed sentinel fields on unpacked dicts never trip is_packed!
            sl_u_d["packed_tok_pub"] = False
            sl_u_d["maj_tok_meta_u16"] = (0, 0)
            sl_u_d["maj_tok_tile_u32"] = (sl_u_d["maj_ev_u32"][0], sl_u_d["maj_ev_u32"][0])
            return sl_u_d

    # Verify ~3x (2.98x for v6, 2.46x for v8) smaller packed total_words across realistic buckets.
    for b_chk in (128, 512, 2048):
        unp_v6 = _mock_soa_flat_part_slices(b_chk, 0, 6)["total_words"][1]
        pk_v6 = _mock_flat_pub_slices_packed(b_chk, 6)["total_words"]
        assert unp_v6 / pk_v6 > 2.90, f"v6 B={b_chk}: ratio={unp_v6 / pk_v6:.3f}x < 2.90x"
        unp_v8 = _mock_soa_flat_part_slices(b_chk, 0, 8)["total_words"][1]
        pk_v8 = _mock_flat_pub_slices_packed(b_chk, 8)["total_words"]
        assert unp_v8 / pk_v8 > 2.40, f"v8 B={b_chk}: ratio={unp_v8 / pk_v8:.3f}x < 2.40x"

    # 3) Synthetic valid TokPubPacked + exact unpacked twin via unpack_tok_pub_packed_jax.
    def _make_synthetic_packed_and_unpacked_twins(
        rng_l: np.random.Generator, b_sz: int, wv: int, *, use_part_end: bool = False
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        bf16_dt = np.dtype(jnp.bfloat16)
        tile_u32 = np.zeros((b_sz, 384), dtype=np.uint32)
        for bi in range(b_sz):
            # Populate w0..w7 bitfields for rows 0..33 with legal non-NaN bit ranges.
            inv_du_u32 = np.float32(1.0 / float(rng_l.integers(24, 71))).view(np.uint32)
            tile_u32[bi, 256 + 100] = inv_du_u32
            for r in range(34):
                w0 = (
                    1
                    | (int(rng_l.integers(0, 5)) << 1)
                    | (int(rng_l.integers(0, 32)) << 4)
                    | (int(rng_l.integers(0, 8)) << 12)
                    | (int(rng_l.integers(0, 2)) << 15)
                    | (int(rng_l.integers(0, 2)) << 16)
                    | (int(rng_l.integers(0, 8)) << 17)
                    | (int(rng_l.integers(0, 5)) << 20)
                    | (int(rng_l.integers(0, 5)) << 23)
                    | (int(rng_l.integers(0, 6)) << 26)
                    | (int(rng_l.integers(0, 5)) << 29)
                )
                w1 = int(rng_l.integers(0, 1 << 30))
                w2 = int(rng_l.integers(0, 1 << 24))
                w3 = (
                    int(rng_l.integers(0, 3))
                    | (int(rng_l.integers(0, 3)) << 2)
                    | (int(rng_l.integers(0, 3)) << 4)
                    | (int(rng_l.integers(0, 5)) << 6)
                    | (int(rng_l.integers(0, 5)) << 9)
                    | (int(rng_l.integers(0, 5)) << 12)
                    | (int(rng_l.integers(0, 5)) << 15)
                    | (int(rng_l.integers(0, 5)) << 18)
                    | (int(rng_l.integers(0, 5)) << 21)
                    | (int(rng_l.integers(0, 5)) << 24)
                    | (int(rng_l.integers(0, 4)) << 27)
                    | (int(rng_l.integers(0, 3)) << 29)
                )
                w4 = int(rng_l.integers(0, 1 << 27))
                w5 = (
                    int(rng_l.integers(0, 19))
                    | (int(rng_l.integers(0, 19)) << 5)
                    | (int(rng_l.integers(0, 19)) << 10)
                    | (int(rng_l.integers(0, 19)) << 15)
                    | (int(rng_l.integers(0, 19)) << 20)
                    | (int(rng_l.integers(0, 19)) << 25)
                    | (int(rng_l.integers(0, 4)) << 30)
                )
                w6 = (
                    int(rng_l.integers(0, 33))
                    | (int(rng_l.integers(0, 33)) << 6)
                    | (int(rng_l.integers(0, 33)) << 12)
                    | (int(rng_l.integers(0, 33)) << 18)
                    | (int(rng_l.integers(0, 33)) << 24)
                )
                w7 = (
                    int(rng_l.integers(0, 33))
                    | (int(rng_l.integers(0, 33)) << 6)
                    | (int(rng_l.integers(0, 128)) << 12)
                    | (int(rng_l.integers(0, 5)) << 21)
                    | (int(rng_l.integers(0, 65)) << 24)
                )
                words = (w0, w1, w2, w3, w4, w5, w6, w7)
                if r < 32:
                    for wi in range(4):
                        tile_u32[bi, wi * 32 + r] = np.uint32(words[wi])
                        tile_u32[bi, 128 + wi * 32 + r] = np.uint32(words[4 + wi])
                else:
                    for wi in range(8):
                        tile_u32[bi, 256 + wi * 2 + (r - 32)] = np.uint32(words[wi])
            # Valid finite BF16s in sparse Dama slots (first 4 rows) + dense col112.
            row_ids = [0, 7, 26, 33] + [0xFF] * 12
            for j in range(4):
                tile_u32[bi, 256 + 96 + j] = np.uint32(
                    row_ids[4 * j]
                    | (row_ids[4 * j + 1] << 8)
                    | (row_ids[4 * j + 2] << 16)
                    | (row_ids[4 * j + 3] << 24)
                )
            dama_bf = rng_l.uniform(-0.5, 1.0, size=(5, 4, 2)).astype(bf16_dt)
            dama_u32 = dama_bf.view(np.uint32).reshape(5, 4)
            for p_i in range(5):
                tile_u32[bi, 256 + 16 + p_i * 16 : 256 + 16 + p_i * 16 + 4] = dama_u32[p_i]
            c112_bf = rng_l.uniform(0.0, 1.0, size=(17, 2)).astype(bf16_dt)
            tile_u32[bi, 256 + 104 : 256 + 121] = c112_bf.view(np.uint32).reshape(17)

        meta_bf16 = rng_l.normal(0.0, 0.5, size=(b_sz, 5, 128)).astype(bf16_dt)
        unpacked_tok = np.asarray(
            unpack_tok_pub_packed_jax(jnp.asarray(tile_u32), jnp.asarray(meta_bf16)),
            dtype=bf16_dt,
        )
        tok_ext_bf16 = (
            rng_l.normal(0.0, 0.4, size=(b_sz, 39, TOK_EXT_COLS_V73)).astype(bf16_dt)
            if wv == 8
            else None
        )
        ev_u32 = rng_l.integers(0, 64, size=(b_sz, 72), dtype=np.uint32)
        db_i8 = rng_l.integers(0, 34, size=(b_sz, 32, 16), dtype=np.int8)
        el_i32 = rng_l.integers(1, 8, size=(b_sz,), dtype=np.int32)
        lc_i32 = rng_l.integers(2, 12, size=(b_sz,), dtype=np.int32)

        # Build unpacked flat_u32 matching _mock_soa_flat_part_slices(b_sz, 0, wv).
        sl_u = _mock_soa_flat_part_slices(b_sz, 0, wv)
        buf_u = np.zeros((sl_u["total_words"][1],), dtype=np.uint32)
        s_mt = sl_u["maj_tok_u16"][0]
        buf_u[s_mt : s_mt + (b_sz * 39 * 128) // 2] = unpacked_tok.reshape(-1).view(np.uint32)
        if tok_ext_bf16 is not None:
            s_ex = sl_u["maj_tok_ext_u16"][0]
            buf_u[s_ex : s_ex + (b_sz * 39 * TOK_EXT_COLS_V73) // 2] = tok_ext_bf16.reshape(
                -1
            ).view(np.uint32)
        s_ev = sl_u["maj_ev_u32"][0]
        buf_u[s_ev : s_ev + b_sz * 72] = ev_u32.reshape(-1)
        s_db = sl_u["maj_desc_bk_i8"][0]
        buf_u[s_db : s_db + b_sz * 128] = db_i8.reshape(-1).view(np.uint32)
        s_m = sl_u["meta_i32"][0]
        buf_u[s_m : s_m + b_sz] = el_i32.view(np.uint32)
        buf_u[s_m + b_sz : s_m + 2 * b_sz] = lc_i32.view(np.uint32)

        # Build packed flat_u32 matching either flat_pub_slices (start, len) or flat_part_slices (start, end).
        sl_p = (
            _mock_flat_part_slices_packed_end(b_sz, wv)
            if use_part_end
            else _mock_flat_pub_slices_packed(b_sz, wv)
        )
        tot_p = (
            sl_p["total_words"][1]
            if isinstance(sl_p["total_words"], tuple)
            else sl_p["total_words"]
        )
        buf_p = np.zeros((int(tot_p),), dtype=np.uint32)
        tt_k = "maj_tok_tile_u32" if use_part_end else "tok_tile_u32"
        tm_k = "maj_tok_meta_u16" if use_part_end else "tok_meta_u16"
        s_tt = sl_p[tt_k][0]
        buf_p[s_tt : s_tt + 384 * b_sz] = tile_u32.reshape(-1)
        s_tm = sl_p[tm_k][0]
        buf_p[s_tm : s_tm + 320 * b_sz] = meta_bf16.reshape(-1).view(np.uint32)
        if tok_ext_bf16 is not None:
            ek = "maj_tok_ext_u16" if use_part_end else "tok_ext"
            s_exp = sl_p[ek][0]
            buf_p[s_exp : s_exp + (b_sz * 39 * TOK_EXT_COLS_V73) // 2] = tok_ext_bf16.reshape(
                -1
            ).view(np.uint32)
        evk = "maj_ev_u32" if use_part_end else "events_u32"
        dbk = "maj_desc_bk_i8" if use_part_end else "desc_bk"
        buf_p[sl_p[evk][0] : sl_p[evk][0] + b_sz * 72] = ev_u32.reshape(-1)
        buf_p[sl_p[dbk][0] : sl_p[dbk][0] + b_sz * 128] = db_i8.reshape(-1).view(np.uint32)
        if use_part_end:
            sm_p = sl_p["meta_i32"][0]
            buf_p[sm_p : sm_p + b_sz] = el_i32.view(np.uint32)
            buf_p[sm_p + b_sz : sm_p + 2 * b_sz] = lc_i32.view(np.uint32)
        else:
            sel_p = sl_p["event_lens"][0]
            slc_p = sl_p["legal_counts"][0]
            buf_p[sel_p : sel_p + b_sz] = el_i32.view(np.uint32)
            buf_p[slc_p : slc_p + b_sz] = lc_i32.view(np.uint32)

        return buf_p, buf_u, tile_u32, meta_bf16, tok_ext_bf16, ev_u32, db_i8, el_i32, lc_i32

    cfg_v6, cfg_v8, rng, sh = _wave145e_sections4_7(
        V72ModelConfig,
        _DualMext,
        _PackedPoolSlices,
        _make_synthetic_packed_and_unpacked_twins,
        _mock_flat_pub_slices_packed,
        forward_model,
        init_model_params,
        jax,
        jnp,
        pack_eval_infer_params,
        unpack_tok_pub_packed_jax,
    )
    _wave145e_sections8_9(
        _DualMext,
        _make_synthetic_packed_and_unpacked_twins,
        _mock_flat_part_slices_packed_end,
        _mock_flat_pub_slices_packed,
        cfg_v6,
        cfg_v8,
        init_model_params,
        jax,
        pack_eval_infer_params,
        rng,
        sh,
    )
