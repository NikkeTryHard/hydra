"""CPU regression & offline TPU v6e MLIR/HLO tests for R12 Rank #2 non-backbone wins."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.buffers import tv_ring_gather as tvg
from hydra3_tpu.config import (
    CAND_FEAT_COLS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    TOK_EXT_COLS_V73,
    V72RlConfig,
    default_max_events_for_wire,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import (
    _pack_desc_4words_from_u32,
    _pack_desc_4words_u32,
)
from hydra3_tpu.kernels.stem_pack_3g_packed_vmem import TOK_META_ROWS, TOK_TILE_U32_COLS
from hydra3_tpu.model.scorer_post import _extract_kind_from_desc_u32
from hydra3_tpu.trainer import raw_unpack_k_views as ruk
from hydra3_tpu.trainer.jit_pack_groups_getters import _JitPackGroupsGettersMixin
from hydra3_tpu.trainer.packets import PackedRolloutGroup
from hydra3_tpu.trainer.warmup.specs import _build_warmup_specs
from jax import export, lax
from jax._src import mesh as jax_mesh
from jax.sharding import AbstractMesh

from hydra3_tpu import tpu_buffers as tb


class _TpuShardingProxy(jax.sharding.SingleDeviceSharding):
    @property
    def platform(self) -> str:
        return "tpu"


class _PendingArrayProxy:
    def __init__(self, arr: jax.Array, *, ready: bool = False) -> None:
        self.arr = arr
        self._ready = ready

    def is_ready(self) -> bool:
        return self._ready


def _u16(x: jax.Array) -> np.ndarray:
    return np.asarray(lax.bitcast_convert_type(x, jnp.uint16))


def _assert_ring_bit_exact(tv: tb.TerminalVerifiedRing, dev_ring: tuple[jax.Array, ...]) -> None:
    fields = tv._host_v_fields()
    assert len(dev_ring) == len(fields)
    for idx, ((host_arr, is_bf16), dev_arr) in enumerate(zip(fields, dev_ring, strict=True)):
        got = _u16(dev_arr) if is_bf16 else np.asarray(dev_arr)
        assert np.array_equal(got, host_arr), f"TV ring field {idx} mismatch (bf16={is_bf16})"


def _fill_tv_blocks(
    tv: tb.TerminalVerifiedRing, block_ids: list[int], rng: np.random.Generator
) -> None:
    n_blks = tv._n_v_blocks
    for host_arr, is_bf16 in tv._host_v_fields():
        blk_view = host_arr.reshape((n_blks, 64) + host_arr.shape[1:])
        sl_sh = (64,) + host_arr.shape[1:]
        for b_id in block_ids:
            if host_arr.dtype == np.uint16:
                vals = rng.integers(0, 65536, size=sl_sh, dtype=np.uint16)
                if is_bf16:
                    vals = (vals & np.uint16(0x7FFF)).astype(np.uint16)
                    is_nan = (vals & np.uint16(0x7F80)) == np.uint16(0x7F80)
                    vals = np.where(is_nan, np.uint16(0x3F80), vals)
                blk_view[b_id] = vals
            elif host_arr.dtype == np.uint32:
                blk_view[b_id] = rng.integers(0, 2**31 - 1, size=sl_sh, dtype=np.uint32)
            elif host_arr.dtype == np.int32:
                blk_view[b_id] = rng.integers(0, 96, size=sl_sh, dtype=np.int32)
            elif host_arr.dtype == np.int8:
                blk_view[b_id] = rng.integers(-128, 128, size=sl_sh, dtype=np.int8)
            else:
                blk_view[b_id] = rng.standard_normal(size=sl_sh).astype(np.float32)


def _sync_and_check_delta(
    tv: tb.TerminalVerifiedRing,
    dev: jax.Device,
    dirty_ids: list[int],
    rng: np.random.Generator,
    *,
    exp_full: int,
    exp_calls: int,
) -> tuple[jax.Array, ...]:
    _fill_tv_blocks(tv, dirty_ids, rng)
    tv._v_dirty_blocks.update(dirty_ids)
    tv.v_committed_total += len(dirty_ids) * 64
    tv.v_fill = min(tv.cap, tv.v_fill + len(dirty_ids) * 64)
    c0, ch0 = tv._sync_delta_calls, tv._sync_delta_chunks
    dev_ring = tv.sync_verified_to_device(dev)
    assert tv._sync_full_count == exp_full
    assert (tv._sync_delta_calls - c0) == exp_calls <= 2
    assert (tv._sync_delta_chunks - ch0) == len(dirty_ids)
    _assert_ring_bit_exact(tv, dev_ring)
    return dev_ring


def test_win1_tv_ring_batched_block_scatter_and_pin_mlir() -> None:
    """Win 1: batched block-scatter bit-exactness, call counts, lazy multi-u4, and TPU v6e MLIR."""
    dev = jax.devices()[0]
    u4 = np.array([1.0, 0.3, -0.3, -1.0], dtype=np.float32)
    cap = 384 * 64

    for wire_v, packed in ((7, False), (8, True)):
        rng = np.random.default_rng(1200 + wire_v)
        tv = tb.TerminalVerifiedRing(
            1,
            64,
            u4,
            capacity=cap,
            unif_eval_cap=256,
            seed=777 + wire_v,
            wire_version=wire_v,
            use_cpp_bridge=False,
            packed_tok_pub=packed,
        )
        try:
            assert tv._block_size == 64 and tv._n_v_blocks == 384
            _fill_tv_blocks(tv, list(range(8)), rng)
            tv.v_fill = tv.v_ptr = tv.v_committed_total = 8 * 64
            dev_ring = tv.sync_verified_to_device(dev)
            assert tv._sync_full_count == 1
            assert tv._sync_delta_calls == 0 and tv._sync_delta_chunks == 0
            _assert_ring_bit_exact(tv, dev_ring)

            # Pre-wrap contiguous dirty blocks (1, 16, 17, 64)
            cursor = 8
            for n_d in (1, 16, 17, 64):
                dev_ring = _sync_and_check_delta(
                    tv, dev, list(range(cursor, cursor + n_d)), rng, exp_full=1, exp_calls=1
                )
                cursor += n_d

            # Post-wrap Fisher-Yates scattered dirty blocks across full bucket ladder (incl. 260, 324)
            tv.v_fill = cap
            for n_d in (1, 16, 17, 64, 239, 256, 260, 320, 324):
                dirty_ids = rng.permutation(tv._n_v_blocks)[:n_d].astype(int).tolist()
                dev_ring = _sync_and_check_delta(
                    tv, dev, dirty_ids, rng, exp_full=1, exp_calls=(1 if n_d <= 320 else 2)
                )

            # Lazy _enable_multi_utility() triggers clean full sync + stage-buffer reallocation
            prev_fields = len(dev_ring)
            tv._enable_multi_utility()
            dev_ring = tv.sync_verified_to_device(dev)
            assert tv._sync_full_count == 2 and len(dev_ring) == prev_fields + 1
            _assert_ring_bit_exact(tv, dev_ring)
            dirty_mu = rng.permutation(tv._n_v_blocks)[:19].astype(int).tolist()
            _sync_and_check_delta(tv, dev, dirty_mu, rng, exp_full=2, exp_calls=1)
        finally:
            tv.close()

    # CPU safety check + offline TPU v6e MLIR check for {2,1,0:T(8,128)(2,1)} pin & aliasing
    x_cpu = jnp.zeros((64, 39, 128), dtype=jnp.bfloat16)
    assert jnp.array_equal(tb.get_pin_tok_3d_jit(dev)(x_cpu), x_cpu)

    dev_tpu = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev_tpu
    )
    sh_proxy = _TpuShardingProxy(dev)
    fmt3d = tb.tpu_tok_bf16_3d_format(sh_proxy)
    assert fmt3d.layout.major_to_minor == (0, 1, 2) and fmt3d.layout.tiling == ((8, 128), (2, 1))
    sds = jax.ShapeDtypeStruct
    with jax.sharding.use_abstract_mesh(mesh):
        pin_mlir = export.export(tb.get_pin_tok_3d_jit(sh_proxy), platforms=("tpu",))(
            sds((256, 39, 128), jnp.bfloat16)
        ).mlir_module()
        pin_hdr = next(ln for ln in pin_mlir.splitlines() if "func.func public @main" in ln)
        assert 'mhlo.layout_mode = "{2,1,0:T(8,128)(2,1)}"' in pin_hdr

        upd_fn = tb.get_tv_ring_update_blocks_jit(sh_proxy, 3, pin_tok0_3d=True)
        ring_s = (
            sds((256, 39, 128), jnp.bfloat16, sharding=fmt3d),
            sds((256, 39, 16), jnp.bfloat16),
            sds((256,), jnp.float32),
        )
        ch_s = (
            sds((16, 64, 39, 128), jnp.bfloat16),
            sds((16, 64, 39, 16), jnp.bfloat16),
            sds((16, 64), jnp.float32),
        )
        upd_mlir = export.export(upd_fn, platforms=("tpu",))(
            ring_s, ch_s, sds((16,), jnp.int32), sds((), jnp.int32)
        ).mlir_module()
        upd_hdr = next(ln for ln in upd_mlir.splitlines() if "func.func public @main" in ln)
        assert 'mhlo.layout_mode = "{2,1,0:T(8,128)(2,1)}"' in upd_hdr
        assert "tf.aliasing_output = 0 : i32" in upd_hdr
    print("[PASS] test_win1_tv_ring_batched_block_scatter_and_pin_mlir")


def test_win2_desc_u32_xlu_deinterleave_and_hlo() -> None:
    """Win 2: bit-exact desc_u32 XLU deinterleave across edge bytes + zero [512,32,4]/[512,32,1] HLO."""
    edge_bytes = np.array([0x00, 0x7F, 0x80, 0xFF], dtype=np.uint8)
    rng = np.random.default_rng(2026)

    for b_sz in (1, 7, 16, 512):
        raw_u8 = rng.integers(0, 256, size=(b_sz, 32, 16), dtype=np.uint8)
        for k in range(32):
            raw_u8[0, k, :] = np.roll(edge_bytes, k % 4).repeat(4)
        d_i8 = jnp.asarray(raw_u8.view(np.int8))
        d_u32 = jnp.asarray(np.ascontiguousarray(raw_u8).view(np.uint32).reshape(b_sz, 32, 4))
        v_j = jnp.asarray(rng.integers(0, 2, size=(b_sz, 32), dtype=np.bool_))

        got_w = _pack_desc_4words_from_u32(d_u32, v_j)
        ref_w = _pack_desc_4words_u32(d_i8, v_j)
        for wi in range(4):
            assert jnp.array_equal(got_w[wi], ref_w[wi]), f"B={b_sz} word {wi} mismatch"
        assert jnp.array_equal(_extract_kind_from_desc_u32(d_u32), d_i8[:, :, 1].astype(jnp.int32))

    # Non-3D fallback shape [2, 3, 32, 4]
    raw_4d = rng.integers(0, 256, size=(2, 3, 32, 16), dtype=np.uint8)
    d4_u32 = jnp.asarray(np.ascontiguousarray(raw_4d).view(np.uint32).reshape(2, 3, 32, 4))
    d4_i8 = jnp.asarray(raw_4d.view(np.int8))
    v4 = jnp.asarray(rng.integers(0, 2, size=(2, 3, 32), dtype=np.bool_))
    for gw, rw in zip(
        _pack_desc_4words_from_u32(d4_u32, v4), _pack_desc_4words_u32(d4_i8, v4), strict=True
    ):
        assert jnp.array_equal(gw, rw)
    assert jnp.array_equal(_extract_kind_from_desc_u32(d4_u32), d4_i8[..., 1].astype(jnp.int32))

    @jax.jit
    def _fused_desc(raw_tail: jax.Array, valid_bk: jax.Array) -> tuple[jax.Array, ...]:
        d = raw_tail.reshape(512, 32, 4)
        w0, w1, w2, w3 = _pack_desc_4words_from_u32(d, valid_bk)
        return w0, w1, w2, w3, _extract_kind_from_desc_u32(d)

    hlo_txt = (
        _fused_desc.lower(
            jax.ShapeDtypeStruct((512 * 128,), jnp.uint32),
            jax.ShapeDtypeStruct((512, 32), jnp.bool_),
        )
        .compile()
        .as_text()
    )
    assert "u32[512,32,4]" not in hlo_txt, "Found bloated u32[512,32,4] op in compiled HLO!"
    assert "u32[512,32,1]" not in hlo_txt, "Found bloated u32[512,32,1] op in compiled HLO!"
    print("[PASS] test_win2_desc_u32_xlu_deinterleave_and_hlo")


def _make_raw_slices(M: int, *, wire_version: int, packed_tok_pub: bool) -> dict[str, Any]:
    max_ev = default_max_events_for_wire(wire_version)
    cur = 0
    sl: dict[str, Any] = {"packed_tok_pub": True} if packed_tok_pub else {}
    entries: list[tuple[str, int]] = [
        ("tok_meta_u16", (M * TOK_META_ROWS * 128) // 2)
        if packed_tok_pub
        else ("tok_pub_pad128_u16", (M * 39 * 128) // 2),
        ("priv_extra_u16", (M * 39 * PRIV_EXTRA_COLS) // 2),
    ]
    if wire_version in (7, 8):
        entries.append(("tok_ext_u16", (M * 39 * TOK_EXT_COLS_V73) // 2))
    if wire_version == 7:
        entries.append(("cand_feat_u16", (M * 32 * CAND_FEAT_COLS_V73) // 2))
    if packed_tok_pub:
        entries.append(("tok_tile_u32", M * TOK_TILE_U32_COLS))
    for k, n in (
        *entries,
        ("events_u32", M * max_ev),
        ("event_lens", M),
        ("desc_bk", (M * 32 * 16) // 4),
        ("legal_counts", M),
        ("b1_cd1_u8", M * 37),
        ("b2_wait_u32", M * 6),
        ("b2_danger_u32", M * 6),
        ("actor_seat", M),
    ):
        n_al = ((n + 127) // 128) * 128
        sl[k] = (cur, cur + n_al)
        cur += n_al
    sl["total_words"] = cur
    return sl


def _ref_u16_bf(
    raw_all: np.ndarray, sl: dict[str, Any], key: str, M: int, og: int, om: int, dm: int, dl: int
) -> np.ndarray:
    s0 = int(sl[key][0])
    return raw_all[:, s0 : s0 + (M * dm * dl) // 2].view(np.uint16).reshape(og, om, dm, dl)


def test_win3a_zero_bloat_layouts_and_unpack_parity() -> None:
    """Win 3A: `{1,3,2,0}` layout contracts + bit-exact unpack parity across Wire-6, Wire-7, Wire-8."""
    dev = jax.devices()[0]
    tok16_f, desc_f = tb.tpu_tok16_bf16_format(dev), tb.tpu_desc_bk_i8_format(dev)
    assert tok16_f.layout.major_to_minor == (0, 2, 3, 1) and tok16_f.layout.tiling == (
        (8, 128),
        (2, 1),
    )
    assert desc_f.layout.major_to_minor == (0, 2, 3, 1) and desc_f.layout.tiling == (
        (8, 128),
        (4, 1),
    )

    rng = np.random.default_rng(3031)
    edge_u8 = np.array([0x00, 0x7F, 0x80, 0xFF], dtype=np.uint8)
    for in_s, step_b, og, om in ((8, 16, 1, 128), (8, 32, 4, 64), (4, 64, 2, 128)):
        raw_d = rng.integers(0, 256, size=(in_s, step_b, 32, 16), dtype=np.uint8)
        raw_d[0, 0, 0, :] = np.tile(edge_u8, 4)
        d_u32 = jnp.asarray(np.ascontiguousarray(raw_d).view(np.uint32).reshape(in_s, step_b * 128))
        assert jnp.array_equal(
            ruk._unpack_desc_bk_from_u32_flat(d_u32, og, om),
            lax.bitcast_convert_type(d_u32, jnp.int8).reshape(og, om, 32, 16),
        )
        for dm, dl in ((39, 16), (32, 16)):
            pre, span = 128, step_b * dm * dl
            steps = tuple(
                lax.bitcast_convert_type(
                    jnp.asarray(rng.integers(0, 65536, size=(pre + span + 64,), dtype=np.uint16)),
                    jnp.bfloat16,
                )
                for _ in range(in_s)
            )
            got = ruk._unpack_bf16_col16_steps(steps, pre, span, og, om, dm, dl)
            ref = jnp.stack(
                [g[pre : pre + span].reshape(step_b, dm, dl) for g in steps], axis=0
            ).reshape(og, om, dm, dl)
            assert jnp.array_equal(
                lax.bitcast_convert_type(got, jnp.uint16), lax.bitcast_convert_type(ref, jnp.uint16)
            )

    bf16_np = np.dtype(jnp.bfloat16)
    G, M, og, om = 4, 32, 2, 64
    for wire_v, packed in ((6, False), (7, False), (8, False), (8, True)):
        sl = _make_raw_slices(M, wire_version=wire_v, packed_tok_pub=packed)
        can_sp, _, _, _, _, s_tail = ruk._flat_raw_k_split_bounds(sl, M)
        assert can_sp
        raw_grps = [
            rng.integers(0, 2**32, size=(int(sl["total_words"]),), dtype=np.uint32)
            for _ in range(G)
        ]
        pk = ruk._unpack_flat_raw_k_split_bf16(
            tuple(jnp.asarray(g[:s_tail].view(bf16_np)) for g in raw_grps),
            tuple(jnp.asarray(g[s_tail:]) for g in raw_grps),
            G,
            M,
            sl,
            wire_version=wire_v,
            out_groups=og,
            out_b_micro=om,
        )
        raw_all = np.stack(raw_grps, axis=0)
        assert pk.priv_extra_bf16 is not None
        assert np.array_equal(
            _u16(pk.priv_extra_bf16),
            _ref_u16_bf(raw_all, sl, "priv_extra_u16", M, og, om, 39, PRIV_EXTRA_COLS),
        )
        s_dbk = int(sl["desc_bk"][0])
        assert np.array_equal(
            np.asarray(pk.desc_bk),
            raw_all[:, s_dbk : s_dbk + (M * 32 * 16) // 4].view(np.int8).reshape(og, om, 32, 16),
        )
        if wire_v in (7, 8):
            assert pk.tok_ext_bf16 is not None
            assert np.array_equal(
                _u16(pk.tok_ext_bf16),
                _ref_u16_bf(raw_all, sl, "tok_ext_u16", M, og, om, 39, TOK_EXT_COLS_V73),
            )
        else:
            assert pk.tok_ext_bf16 is None
        if wire_v == 7:
            assert pk.cand_feat_bf16 is not None
            assert np.array_equal(
                _u16(pk.cand_feat_bf16),
                _ref_u16_bf(raw_all, sl, "cand_feat_u16", M, og, om, 32, CAND_FEAT_COLS_V73),
            )
        else:
            assert pk.cand_feat_bf16 is None
        if not packed:
            assert pk.tok_pub_bf16 is not None
            assert pk.tok_pub_bf16.shape == (og, om, 39, PUBLIC_WIRE_WIDTH)
    print("[PASS] test_win3a_zero_bloat_layouts_and_unpack_parity")


def test_auditor_p0_dma_race_and_p1_regressions() -> None:
    """Regressions for P0-1 DMA race, P1-1 tombstoned _dev_cache, P1-2 non-64 cap, and P1-3."""
    dev = jax.devices()[0]
    sh_proxy, sh_cpu = _TpuShardingProxy(dev), jax.sharding.SingleDeviceSharding(dev)
    u4 = np.array([1.0, 0.3, -0.3, -1.0], dtype=np.float32)
    rng = np.random.default_rng(4041)
    orig_put, orig_pin = tvg.fast_put_tuple, tvg.get_pin_tok_3d_jit
    orig_upd, orig_block = tvg.get_tv_ring_update_blocks_jit, jax.block_until_ready

    def _mk_tv(cap: int, seed: int) -> tb.TerminalVerifiedRing:
        kw: dict[str, Any] = {"capacity": cap, "unif_eval_cap": 256, "seed": seed}
        return tb.TerminalVerifiedRing(1, 64, u4, wire_version=7, use_cpp_bridge=False, **kw)

    def _dirty(tv: tb.TerminalVerifiedRing, ids: list[int], *, full_fill: bool = False) -> None:
        _fill_tv_blocks(tv, ids, rng)
        tv._v_dirty_blocks.update(ids)
        tv.v_committed_total += len(ids) * 64
        tv.v_fill = tv.cap if full_fill else min(tv.cap, tv.v_fill + len(ids) * 64)

    # P0-1: TPU multi-bucket (324-block) + back-to-back delta sync waits before stage_bufs reuse
    block_starts: list[int | None] = []
    with _mk_tv(384 * 64, 801) as tv_p0:
        try:
            tvg.fast_put_tuple = lambda vals, _d, is_cpu=None: orig_put(vals, dev, is_cpu=True)
            tvg.get_pin_tok_3d_jit = lambda _d: lambda x: x

            def _pending_upd(_d: Any, nf: int, *, pin_tok0_3d: bool) -> Any:
                real_fn = orig_upd(dev, nf, pin_tok0_3d=False)

                def _wrap(ring: tuple[Any, ...], ch: Any, st: Any, nv: Any) -> tuple[Any, ...]:
                    raw = tuple(x.arr if isinstance(x, _PendingArrayProxy) else x for x in ring)
                    return tuple(_PendingArrayProxy(x) for x in real_fn(raw, ch, st, nv))

                return _wrap

            def _spy_block(tree: Any) -> Any:
                st = tv_p0._sync_stage_starts
                block_starts.append(int(st[0]) if st is not None else None)
                for x in tree if isinstance(tree, tuple) else ():
                    if isinstance(x, _PendingArrayProxy):
                        x._ready = True
                return tree

            tvg.get_tv_ring_update_blocks_jit = _pending_upd
            jax.block_until_ready = _spy_block  # type: ignore[assignment]
            _fill_tv_blocks(tv_p0, list(range(4)), rng)
            tv_p0.v_fill = tv_p0.v_ptr = tv_p0.v_committed_total = 4 * 64
            tv_p0.sync_verified_to_device(sh_proxy)
            assert not block_starts

            dirty_324 = sorted(rng.permutation(384)[:324].astype(int).tolist())
            _dirty(tv_p0, dirty_324, full_fill=True)
            res1 = tv_p0.sync_verified_to_device(sh_proxy)
            assert block_starts == [dirty_324[0] * 64] and tv_p0._sync_stage_starts is not None
            assert int(tv_p0._sync_stage_starts[0]) == dirty_324[320] * 64
            _assert_ring_bit_exact(tv_p0, tuple(x.arr for x in res1))

            _dirty(tv_p0, [dirty_324[1], dirty_324[2]])
            res2 = tv_p0.sync_verified_to_device(sh_proxy)
            assert block_starts == [dirty_324[0] * 64, dirty_324[320] * 64]
            _assert_ring_bit_exact(tv_p0, tuple(x.arr for x in res2))
        finally:
            tvg.fast_put_tuple, tvg.get_pin_tok_3d_jit = orig_put, orig_pin
            tvg.get_tv_ring_update_blocks_jit, jax.block_until_ready = orig_upd, orig_block

    # P1-1: Iter-2 exception after donated Iter-1 clears _dev_cache so retry recovers via need_full
    with _mk_tv(384 * 64, 802) as tv_p1:
        _fill_tv_blocks(tv_p1, list(range(4)), rng)
        tv_p1.v_fill = tv_p1.v_ptr = tv_p1.v_committed_total = 4 * 64
        tv_p1.sync_verified_to_device(dev)
        _dirty(tv_p1, sorted(rng.permutation(384)[:324].astype(int).tolist()))
        call_n = 0

        def _boom_upd(d_arg: Any, nf: int, *, pin_tok0_3d: bool) -> Any:
            real_fn = orig_upd(d_arg, nf, pin_tok0_3d=pin_tok0_3d)

            def _boom(ring: Any, ch: Any, st: Any, nv: Any) -> Any:
                nonlocal call_n
                call_n += 1
                if call_n == 2:
                    raise RuntimeError("injected_iter2_boom")
                return real_fn(ring, ch, st, nv)

            return _boom

        tvg.get_tv_ring_update_blocks_jit = _boom_upd
        raised = False
        try:
            tv_p1.sync_verified_to_device(dev)
        except RuntimeError as exc:
            raised = "injected_iter2_boom" in str(exc)
        finally:
            tvg.get_tv_ring_update_blocks_jit = orig_upd
        assert raised and call_n == 2 and tv_p1._dev_cache is None
        recovered = tv_p1.sync_verified_to_device(dev)
        assert tv_p1._sync_full_count == 2 and not tv_p1._v_dirty_blocks
        _assert_ring_bit_exact(tv_p1, recovered)

    # P1-2: non-64-multiple cap skips get_pin_tok_3d_jit + warmup specs tok_3d_fmt
    pin_calls = [0]
    try:
        tvg.fast_put_tuple = lambda vals, _d, is_cpu=None: orig_put(vals, dev, is_cpu=True)
        tvg.get_pin_tok_3d_jit = lambda _d: (
            lambda x: pin_calls.__setitem__(0, pin_calls[0] + 1) or x
        )
        with _mk_tv(300, 803) as tv_odd:
            assert tv_odd.cap == 300 and tv_odd._block_size == 0
            tv_odd.v_ret[:100] = rng.standard_normal((100,)).astype(np.float32)
            tv_odd.v_fill = tv_odd.v_ptr = tv_odd.v_committed_total = 100
            _assert_ring_bit_exact(tv_odd, tv_odd.sync_verified_to_device(sh_proxy))
            assert pin_calls[0] == 0
            tv_odd.v_ret[100:150] = rng.standard_normal((50,)).astype(np.float32)
            tv_odd._v_dirty_start, tv_odd._v_dirty_count = 100, 50
            tv_odd.v_fill = tv_odd.v_ptr = tv_odd.v_committed_total = 150
            _assert_ring_bit_exact(tv_odd, tv_odd.sync_verified_to_device(sh_proxy))
            assert tv_odd._sync_full_count == 1 and pin_calls[0] == 0
        with _mk_tv(256, 804) as tv_even:
            assert tv_even._block_size == 64
            tv_even.sync_verified_to_device(sh_proxy)
            assert pin_calls[0] == 1
    finally:
        tvg.fast_put_tuple, tvg.get_pin_tok_3d_jit = orig_put, orig_pin

    fk = "_packed_tok_pub _use_decoupled_gae_inter _use_qboost_4seat _use_multi_utility _use_draw_cv37"
    sk = "_b_hero _b_opp _has_tv_feature _flat_league_total_rows"
    stub_self = SimpleNamespace(
        **dict(zip(sk.split(), (8, 8, True, 16), strict=True)),
        **dict.fromkeys(fk.split(), False),
        _tv_ring=SimpleNamespace(cap=100),
    )
    ek = "B_micro Bc C max_ev n_crit_grp_total n_grp_total n_steps has_cand_feat has_tok_ext"
    bk = "b1_all_sh b1_grp_sh b1_step_sh b2_all_sh b2_grp_sh b2_step_sh"
    b_sh = [(2, 16, 4, 37), (16, 4, 37), (8, 4, 37), (2, 16, 3, 2), (16, 3, 2), (8, 3, 2)]

    def _sds_stub(sh: Any, dt: Any, fmt: Any = None) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(sh, jnp.dtype(dt), sharding=fmt or sh_proxy)

    stub_env: Any = SimpleNamespace(
        **dict(zip(ek.split(), (16, 8, 1, 64, 2, 2, 4, False, False), strict=True)),
        **dict(zip(bk.split(), b_sh, strict=True)),
        rl_cfg=V72RlConfig(
            crn_group=1, use_vgrp=False, unify_trunc_head=False, critic_replay_gens=0
        ),
        sh=sh_proxy,
        s_f32=_sds_stub((), jnp.float32),
        desc_i8_fmt=tb.tpu_desc_bk_i8_format(sh_proxy),
        tok_row4_fmt=tb.tpu_tok_bf16_format(sh_proxy),
        u32_3d_fmt=tb.tpu_u32_3d_format(sh_proxy),
        _sds=_sds_stub,
    )
    for test_cap, expect_fmt in ((100, False), (300, False), (256, True)):
        stub_self._tv_ring.cap = test_cap
        _build_warmup_specs(stub_self, stub_env)
        fmt0 = stub_env.tv_ring_sds[0].format
        if expect_fmt:
            assert fmt0 == tb.tpu_tok_bf16_3d_format(sh_proxy), f"cap={test_cap} format mismatch"
        else:
            assert fmt0.layout is None, f"cap={test_cap} unexpectedly pinned layout {fmt0}"

    # P1-3: jit_pack_groups_getters strips tok_ext_bf16 / cand_feat_bf16 when omitted from slices
    sh_fields = "tok_pub_bf16 priv_extra_bf16 events_u32 desc_bk tok_ext_bf16 cand_feat_bf16"
    pkts_sh = PackedRolloutGroup(*(None,) * 14)._replace(**dict.fromkeys(sh_fields.split(), sh_cpu))  # type: ignore[arg-type]
    dummy_pg: Any = _JitPackGroupsGettersMixin()
    dummy_pg.rl_cfg = SimpleNamespace(batch_per_cohort=8, num_cohorts=1, horizon=4)
    dummy_pg.pack_steps, dummy_pg._skip_belief_targets, dummy_pg._wire_version = 2, False, 7
    dummy_pg._flat_pack_jit_cache = {}
    dummy_pg._pack_out_s = dummy_pg._pack_out_s_packed = (pkts_sh, None, None, None)
    nopriv_s = (pkts_sh._replace(priv_extra_bf16=None), None, None, None)
    dummy_pg._pack_out_s_nopriv = dummy_pg._pack_out_s_packed_nopriv = nopriv_s

    bf16_np = np.dtype(jnp.bfloat16)
    ch_l = tuple(jnp.zeros((16,), dtype=jnp.int32) for _ in range(2))
    old_l = tuple(jnp.zeros((16, 32), dtype=jnp.float32) for _ in range(2))
    hero_l = tuple(jnp.ones((16,), dtype=jnp.bool_) for _ in range(2))
    get_fn = dummy_pg._get_stack_and_pack_raw_groups_flat_fn
    for wv, exp_ext in ((6, False), (8, True)):
        sl = _make_raw_slices(16, wire_version=wv, packed_tok_pub=False)
        s_tail = ruk._flat_raw_k_split_bounds(sl, 16)[5]
        raw_g = [np.zeros((int(sl["total_words"]),), dtype=np.uint32) for _ in range(2)]
        bf_g = tuple(jnp.asarray(g[:s_tail].view(bf16_np)) for g in raw_g)
        tl_g = tuple(jnp.asarray(g[s_tail:]) for g in raw_g)
        pk_sp = get_fn(sl, use_both_lp=False, split_bf16=True)(bf_g, tl_g, ch_l, old_l, hero_l)[0]
        pk_u32 = get_fn(sl, use_both_lp=False, split_bf16=False)(
            tuple(jnp.asarray(g) for g in raw_g), ch_l, old_l, hero_l
        )[0]
        for pk in (pk_sp, pk_u32):
            assert (pk.tok_ext_bf16 is not None) == exp_ext and pk.cand_feat_bf16 is None
    print("[PASS] test_auditor_p0_dma_race_and_p1_regressions")


def main() -> None:
    t0 = time.perf_counter()
    test_win1_tv_ring_batched_block_scatter_and_pin_mlir()
    test_win2_desc_u32_xlu_deinterleave_and_hlo()
    test_win3a_zero_bloat_layouts_and_unpack_parity()
    test_auditor_p0_dma_race_and_p1_regressions()
    print(f"[ALL PASS] test_r12_t3_nonbackbone_wins in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
