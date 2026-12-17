"""Batched TPU v6e-1 JAX TF32/FP32/BF16 inference engine for Epsilon-Prism v760.

Clean-room port of `hydra3_cpp/cuda/ext/epsilon_prism_net{,_kernels}.cu` with exact DJL
`weights.bin` parsing (66 inference tensors, 1,766,610 parameters), vectorized 2-layer
7-nibble Relational Transformer, factorized Candidate Cross-Attention, B/Delta Value Graph Head,
and Greedy + RulePrior tiebreak selection.
"""

from __future__ import annotations

import struct
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .epsilon_vmem import (
    eps_cand_cross_attn_pallas,
    eps_cand_dv_fused_pallas,
    eps_encoder0_fused_pallas,
    eps_encoder1_fused_pallas,
    eps_pack_2d_spec,
    eps_rel_self_attn_pallas,
    eps_state_embed_pallas,
    eps_value_graph_head_pallas,
    pack_eps_dict_to_2d,
    rel_attr_to_rel_codes,
)

EPS_FIXED = 39
EPS_MAX_EVENTS = 112
EPS_MAX_SEQ = EPS_FIXED + EPS_MAX_EVENTS  # 151
EPS_MAX_TRANS = 96
EPS_MAX_ACTIONS = 48
EPS_HIDDEN = 256
EPS_FFN = 512
EPS_HEADS = 8
EPS_HEAD_DIM = 16
EPS_ATTN_DIM = 128
EPS_CAND_CODES = 109
EPS_GATE_KINDS = 6
EPS_EXPECTED_TENSORS = 66
EPS_EXPECTED_PARAMS = 1_766_610

# Exact FieldPack tables matching epsilon_prism_net_kernels.cu
_EMB_G = np.array([0, 1, 2, 3, 4, 5, 6, 14, 15, 16, 19], dtype=np.int32)
_OFF_G = np.array([0, 5, 10, 23, 40, 57, 76, 95, 99, 104, 143], dtype=np.int32)
_FLG_G = np.array([7, 8, 9, 10, 11, 12, 13, 17, 18, 20], dtype=np.int32)
_FLG_G_SLICES: tuple[tuple[int, int], ...] = ((7, 14), (17, 19), (20, 21))

_EMB_P = np.array([0, 1, 2, 3, 7, 8, 9, 10, 11, 14, 16, 17, 18, 19, 20], dtype=np.int32)
_OFF_P = np.array(
    [0, 5, 10, 15, 25, 30, 35, 122, 128, 137, 163, 178, 193, 208, 223], dtype=np.int32
)
_FLG_P = np.array([4, 5, 6, 12, 13, 15], dtype=np.int32)
_FLG_P_SLICES: tuple[tuple[int, int], ...] = ((4, 7), (12, 14), (15, 16))

_EMB_T = np.array([0, 1, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15], dtype=np.int32)
_OFF_T = np.array([0, 35, 44, 49, 54, 63, 67, 71, 75, 78, 81, 84], dtype=np.int32)
_FLG_T = np.array([2, 3, 7, 8, 16, 17], dtype=np.int32)
_FLG_T_SLICES: tuple[tuple[int, int], ...] = ((2, 4), (7, 9), (16, 18))

_EMB_E = np.array([0, 1, 2, 6, 7, 8, 9, 10], dtype=np.int32)
_OFF_E = np.array([0, 8, 13, 54, 59, 94, 99, 104], dtype=np.int32)
_FLG_E = np.array([3, 4, 5, 11], dtype=np.int32)
_FLG_E_SLICES: tuple[tuple[int, int], ...] = ((3, 6), (11, 12))

_EMB_C = np.array([0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17], dtype=np.int32)
_OFF_C = np.array(
    [0, 12, 47, 53, 92, 100, 110, 118, 133, 168, 182, 186, 210, 224, 236, 249], dtype=np.int32
)
_FLG_C = np.array([4, 5], dtype=np.int32)
_FLG_C_SLICES: tuple[tuple[int, int], ...] = ((4, 6),)

_REL_NIBBLES = 7
_REL_VOCAB = _REL_NIBBLES * 16  # 112
_REL_NIBBLE_SHIFTS = np.array([0, 4, 8, 12, 16, 20, 24], dtype=np.uint32)
_REL_NIBBLE_TARGETS = np.arange(16, dtype=np.uint32)
_REL_CHUNK_MAX_ELEMS = 2_200_000
_CAND_CHUNK_MAX_NT = 24_576


def _build_emb_meta(
    emb_cols: np.ndarray, offs: np.ndarray, tab_rows: int
) -> tuple[tuple[tuple[int, int], ...], np.ndarray]:
    """Return `((col, width), ...)` and static `[tab_rows, n_emb]` field-ownership matrix."""
    widths = np.diff(np.append(offs, tab_rows))
    spec = tuple((int(c), int(w)) for c, w in zip(emb_cols, widths, strict=True))
    field_oh = np.zeros((tab_rows, len(spec)), dtype=np.float32)
    for f, (off, width) in enumerate(zip(offs, widths, strict=True)):
        field_oh[int(off) : int(off) + int(width), f] = 1.0
    return spec, field_oh


_EMB_SPEC_G, _EMB_FIELD_OH_G = _build_emb_meta(_EMB_G, _OFF_G, 149)
_EMB_SPEC_P, _EMB_FIELD_OH_P = _build_emb_meta(_EMB_P, _OFF_P, 238)
_EMB_SPEC_T, _EMB_FIELD_OH_T = _build_emb_meta(_EMB_T, _OFF_T, 91)
_EMB_SPEC_E, _EMB_FIELD_OH_E = _build_emb_meta(_EMB_E, _OFF_E, 193)
_EMB_SPEC_C, _EMB_FIELD_OH_C = _build_emb_meta(_EMB_C, _OFF_C, 255)

_JIT_CACHE: dict[
    tuple[str, bool | None],
    Callable[[EpsilonPrismParams, Mapping[str, jax.Array]], tuple[jax.Array, jax.Array]],
] = {}


class EpsilonPrismParams(NamedTuple):
    """All 66 inference tensors of Epsilon-Prism v760 (`epsilon-prism-v2`, 1,766,610 params).

    Linear weight matrices are pre-transposed to `(in_dim, out_dim)` and `g_exact_proj_t` is
    stored as `(6, 10, 256)` for zero-transpose TPU MXU matmuls.
    """

    # 1. stateEmbedding (12)
    tab_g: jax.Array  # (149, 16)
    proj_g_w: jax.Array  # (187, 256)
    proj_g_b: jax.Array  # (256,)
    tab_p: jax.Array  # (238, 16)
    proj_p_w: jax.Array  # (248, 256)
    proj_p_b: jax.Array  # (256,)
    tab_t: jax.Array  # (91, 8)
    proj_t_w: jax.Array  # (102, 256)
    proj_t_b: jax.Array  # (256,)
    tab_e: jax.Array  # (193, 8)
    proj_e_w: jax.Array  # (69, 256)
    proj_e_b: jax.Array  # (256,)

    # 2. encoder0 (11)
    enc0_attn_norm: jax.Array  # (256,)
    enc0_qkv_w: jax.Array  # (256, 384)
    enc0_qkv_b: jax.Array  # (384,)
    enc0_rel: jax.Array  # (112, 8)
    enc0_out_w: jax.Array  # (128, 256)
    enc0_out_b: jax.Array  # (256,)
    enc0_ffn_norm: jax.Array  # (256,)
    enc0_up_w: jax.Array  # (256, 512)
    enc0_up_b: jax.Array  # (512,)
    enc0_down_w: jax.Array  # (512, 256)
    enc0_down_b: jax.Array  # (256,)

    # 3. encoder1 (11)
    enc1_attn_norm: jax.Array  # (256,)
    enc1_qkv_w: jax.Array  # (256, 384)
    enc1_qkv_b: jax.Array  # (384,)
    enc1_rel: jax.Array  # (112, 8)
    enc1_out_w: jax.Array  # (128, 256)
    enc1_out_b: jax.Array  # (256,)
    enc1_ffn_norm: jax.Array  # (256,)
    enc1_up_w: jax.Array  # (256, 512)
    enc1_up_b: jax.Array  # (512,)
    enc1_down_w: jax.Array  # (512, 256)
    enc1_down_b: jax.Array  # (256,)

    # 4. finalNorm (1)
    final_gain: jax.Array  # (256,)

    # 5. candidate (18)
    cand_tab: jax.Array  # (255, 8)
    cand_proj_w: jax.Array  # (144, 256)
    cand_proj_b: jax.Array  # (256,)
    cand_tile_entry_w: jax.Array  # (256, 256)
    cand_qnorm: jax.Array  # (256,)
    cand_q_w: jax.Array  # (256, 128)
    cand_q_b: jax.Array  # (128,)
    cand_kv_w: jax.Array  # (256, 256)
    cand_kv_b: jax.Array  # (256,)
    cand_code_k: jax.Array  # (109, 128)
    cand_code_v: jax.Array  # (109, 128)
    cand_out_w: jax.Array  # (128, 256)
    cand_out_b: jax.Array  # (256,)
    cand_ffn_norm: jax.Array  # (256,)
    cand_up_w: jax.Array  # (256, 512)
    cand_up_b: jax.Array  # (512,)
    cand_down_w: jax.Array  # (512, 256)
    cand_down_b: jax.Array  # (256,)

    # 6. discardValue (5)
    dv_norm: jax.Array  # (256,)
    dv_hid_w: jax.Array  # (256, 256)
    dv_hid_b: jax.Array  # (256,)
    dv_out: jax.Array  # (256,)
    dv_exact: jax.Array  # (8,)

    # 7. gates / ValueGraphHead (8)
    g_norm: jax.Array  # (256,)
    g_hid_w: jax.Array  # (768, 256)
    g_hid_b: jax.Array  # (256,)
    g_kind_off: jax.Array  # (6, 256)
    g_exact_proj_t: jax.Array  # (6, 10, 256)
    g_out: jax.Array  # (6, 256)
    g_out_bias: jax.Array  # (6,)
    g_exact_out: jax.Array  # (6, 10)


class _DjlReader:
    """Minimal big-endian DJL weights.bin reader matching epsilon_prism_net.cu byte-for-byte."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0
        self._len = len(data)
        self.tensor_count = 0
        self.param_count = 0

    def _need(self, n: int) -> None:
        if self._pos + n > self._len:
            raise ValueError(
                f"epsilon_prism: unexpected EOF in weights.bin at {self._pos} (need {n})"
            )

    def read_u8(self) -> int:
        self._need(1)
        v = self._data[self._pos]
        self._pos += 1
        return v

    def read_u16_be(self) -> int:
        self._need(2)
        v = struct.unpack_from(">H", self._data, self._pos)[0]
        self._pos += 2
        return int(v)

    def read_i32_be(self) -> int:
        self._need(4)
        v = struct.unpack_from(">i", self._data, self._pos)[0]
        self._pos += 4
        return int(v)

    def read_i64_be(self) -> int:
        self._need(8)
        v = struct.unpack_from(">q", self._data, self._pos)[0]
        self._pos += 8
        return int(v)

    def read_utf(self) -> str:
        n = self.read_u16_be()
        self._need(n)
        s = self._data[self._pos : self._pos + n].decode("utf-8")
        self._pos += n
        return s

    def read_block_header(self) -> None:
        ver = self.read_u8()
        n_shapes = self.read_i32_be()
        if ver != 1 or n_shapes != 0:
            raise ValueError(
                f"epsilon_prism: unexpected DJL block header ver={ver} n_shapes={n_shapes}"
            )

    def read_param(self, expected_name: str, expected_shape: tuple[int, ...]) -> np.ndarray:
        tag = self.read_u16_be()
        if tag != 0x0050:
            raise ValueError(
                f"epsilon_prism: expected present param tag 0x0050 for {expected_name}, "
                f"got 0x{tag:04x}"
            )
        _ = self.read_u8()  # paramVersion
        pname = self.read_utf()
        if pname != expected_name:
            raise ValueError(
                f"epsilon_prism: param name mismatch: got {pname!r}, expected {expected_name!r}"
            )
        magic = self.read_utf()
        if magic != "NDAR":
            raise ValueError(f"epsilon_prism: bad NDAR magic {magic!r} for {expected_name}")
        _ = self.read_i32_be()  # ndVersion
        has_name = self.read_u8()
        if has_name != 0:
            _ = self.read_utf()
        coding = self.read_utf()
        dtype = self.read_utf()
        if coding != "DENSE" or dtype != "FLOAT32":
            raise ValueError(
                f"epsilon_prism: unsupported coding/dtype {coding}/{dtype} for {expected_name}"
            )
        ndim = self.read_i32_be()
        raw_shape = tuple(self.read_i64_be() for _ in range(ndim))
        lay_len = self.read_i32_be()
        for _ in range(lay_len):
            _ = self.read_u16_be()
        endian = self.read_u8()
        nbytes = self.read_i32_be()

        expected_numel = 1
        for d in expected_shape:
            expected_numel *= d
        raw_numel = 1
        for d in raw_shape:
            raw_numel *= d

        if endian != 0x3C or raw_numel != expected_numel or nbytes != expected_numel * 4:
            raise ValueError(
                f"epsilon_prism: shape/endian mismatch for {expected_name}: "
                f"raw_shape={raw_shape} expected={expected_shape} endian=0x{endian:02x} "
                f"nbytes={nbytes}"
            )
        self._need(nbytes)
        arr = np.frombuffer(
            self._data, dtype=np.dtype("<f4"), count=expected_numel, offset=self._pos
        ).copy()
        self._pos += nbytes
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"epsilon_prism: non-finite values in parameter {expected_name}")
        self.tensor_count += 1
        self.param_count += expected_numel
        return arr.reshape(expected_shape)


def count_epsilon_params(params: EpsilonPrismParams) -> int:
    """Return total scalar parameter count across all 66 inference leaves."""
    return int(sum(int(np.prod(leaf.shape)) for leaf in params))


def load_epsilon_v760_params(weights_bin: str | Path) -> EpsilonPrismParams:
    """Parse DJL `epsilon_v760.weights.bin` into a validated JAX PyTree (`EpsilonPrismParams`)."""
    path = Path(weights_bin)
    raw = path.read_bytes()
    if not raw:
        raise ValueError(f"epsilon_prism: empty weights.bin: {path}")

    r = _DjlReader(raw)

    def vec(name: str, shape: tuple[int, ...]) -> jax.Array:
        return jnp.asarray(r.read_param(name, shape), dtype=jnp.float32)

    def mat_t(name: str, out_dim: int, in_dim: int) -> jax.Array:
        w = r.read_param(name, (out_dim, in_dim))
        return jnp.asarray(np.ascontiguousarray(w.T), dtype=jnp.float32)

    # Root PrismNetwork
    r.read_block_header()

    # 1. stateEmbedding
    r.read_block_header()
    tab_g = vec("tableG", (149, 16))
    proj_g_w = mat_t("projectG", 256, 187)
    proj_g_b = vec("projectGBias", (256,))
    tab_p = vec("tableP", (238, 16))
    proj_p_w = mat_t("projectP", 256, 248)
    proj_p_b = vec("projectPBias", (256,))
    tab_t = vec("tableT", (91, 8))
    proj_t_w = mat_t("projectT", 256, 102)
    proj_t_b = vec("projectTBias", (256,))
    tab_e = vec("tableE", (193, 8))
    proj_e_w = mat_t("projectE", 256, 69)
    proj_e_b = vec("projectEBias", (256,))

    # 2 & 3. encoder0, encoder1
    encs: list[tuple[jax.Array, ...]] = []
    for _ in range(2):
        r.read_block_header()
        encs.append(
            (
                vec("attentionNorm", (256,)),
                mat_t("qkv", 384, 256),
                vec("qkvBias", (384,)),
                vec("relation", (112, 8)),
                mat_t("output", 256, 128),
                vec("outputBias", (256,)),
                vec("ffnNorm", (256,)),
                mat_t("up", 512, 256),
                vec("upBias", (512,)),
                mat_t("down", 256, 512),
                vec("downBias", (256,)),
            )
        )

    # 4. finalNorm
    r.read_block_header()
    final_gain = vec("gain", (256,))

    # 5. candidate
    r.read_block_header()
    cand_tab = vec("table", (255, 8))
    cand_proj_w = mat_t("project", 256, 144)
    cand_proj_b = vec("projectBias", (256,))
    cand_tile_entry_w = mat_t("tileEntry", 256, 256)
    cand_qnorm = vec("queryNorm", (256,))
    cand_q_w = mat_t("query", 128, 256)
    cand_q_b = vec("queryBias", (128,))
    cand_kv_w = mat_t("keyValue", 256, 256)
    cand_kv_b = vec("keyValueBias", (256,))
    cand_code_k = vec("codeKey", (EPS_CAND_CODES, 128))
    cand_code_v = vec("codeValue", (EPS_CAND_CODES, 128))
    cand_out_w = mat_t("output", 256, 128)
    cand_out_b = vec("outputBias", (256,))
    cand_ffn_norm = vec("ffnNorm", (256,))
    cand_up_w = mat_t("up", 512, 256)
    cand_up_b = vec("upBias", (512,))
    cand_down_w = mat_t("down", 256, 512)
    cand_down_b = vec("downBias", (256,))

    # 6. discardValue
    r.read_block_header()
    dv_norm = vec("norm", (256,))
    dv_hid_w = mat_t("hidden", 256, 256)
    dv_hid_b = vec("hiddenBias", (256,))
    dv_out = vec("output", (256,))
    dv_exact = vec("exact", (8,))

    # 7. gates
    r.read_block_header()
    g_norm = vec("norm", (256,))
    g_hid_w = mat_t("hidden", 256, 768)
    g_hid_b = vec("hiddenBias", (256,))
    g_kind_off = vec("kindOffset", (EPS_GATE_KINDS, 256))
    g_exact_proj_raw = r.read_param("exactProjection", (EPS_GATE_KINDS, 256, 10))
    g_exact_proj_t = jnp.asarray(
        np.ascontiguousarray(np.transpose(g_exact_proj_raw, (0, 2, 1))),
        dtype=jnp.float32,
    )
    g_out = vec("output", (EPS_GATE_KINDS, 256))
    g_out_bias = vec("outputBias", (EPS_GATE_KINDS,))
    g_exact_out = vec("exactOutput", (EPS_GATE_KINDS, 10))

    if r.tensor_count != EPS_EXPECTED_TENSORS or r.param_count != EPS_EXPECTED_PARAMS:
        raise ValueError(
            "epsilon_prism: unexpected tensor/param count: "
            f"tensors={r.tensor_count} (expected {EPS_EXPECTED_TENSORS}), "
            f"params={r.param_count} (expected {EPS_EXPECTED_PARAMS})"
        )

    return EpsilonPrismParams(
        tab_g=tab_g,
        proj_g_w=proj_g_w,
        proj_g_b=proj_g_b,
        tab_p=tab_p,
        proj_p_w=proj_p_w,
        proj_p_b=proj_p_b,
        tab_t=tab_t,
        proj_t_w=proj_t_w,
        proj_t_b=proj_t_b,
        tab_e=tab_e,
        proj_e_w=proj_e_w,
        proj_e_b=proj_e_b,
        enc0_attn_norm=encs[0][0],
        enc0_qkv_w=encs[0][1],
        enc0_qkv_b=encs[0][2],
        enc0_rel=encs[0][3],
        enc0_out_w=encs[0][4],
        enc0_out_b=encs[0][5],
        enc0_ffn_norm=encs[0][6],
        enc0_up_w=encs[0][7],
        enc0_up_b=encs[0][8],
        enc0_down_w=encs[0][9],
        enc0_down_b=encs[0][10],
        enc1_attn_norm=encs[1][0],
        enc1_qkv_w=encs[1][1],
        enc1_qkv_b=encs[1][2],
        enc1_rel=encs[1][3],
        enc1_out_w=encs[1][4],
        enc1_out_b=encs[1][5],
        enc1_ffn_norm=encs[1][6],
        enc1_up_w=encs[1][7],
        enc1_up_b=encs[1][8],
        enc1_down_w=encs[1][9],
        enc1_down_b=encs[1][10],
        final_gain=final_gain,
        cand_tab=cand_tab,
        cand_proj_w=cand_proj_w,
        cand_proj_b=cand_proj_b,
        cand_tile_entry_w=cand_tile_entry_w,
        cand_qnorm=cand_qnorm,
        cand_q_w=cand_q_w,
        cand_q_b=cand_q_b,
        cand_kv_w=cand_kv_w,
        cand_kv_b=cand_kv_b,
        cand_code_k=cand_code_k,
        cand_code_v=cand_code_v,
        cand_out_w=cand_out_w,
        cand_out_b=cand_out_b,
        cand_ffn_norm=cand_ffn_norm,
        cand_up_w=cand_up_w,
        cand_up_b=cand_up_b,
        cand_down_w=cand_down_w,
        cand_down_b=cand_down_b,
        dv_norm=dv_norm,
        dv_hid_w=dv_hid_w,
        dv_hid_b=dv_hid_b,
        dv_out=dv_out,
        dv_exact=dv_exact,
        g_norm=g_norm,
        g_hid_w=g_hid_w,
        g_hid_b=g_hid_b,
        g_kind_off=g_kind_off,
        g_exact_proj_t=g_exact_proj_t,
        g_out=g_out,
        g_out_bias=g_out_bias,
        g_exact_out=g_exact_out,
    )


def _rmsnorm(x: jax.Array, gain: jax.Array) -> jax.Array:
    ms = jnp.mean(x * x, axis=-1, keepdims=True)
    return x * lax.rsqrt(ms + jnp.float32(1.0e-5)) * gain


def _linear(
    x: jax.Array,
    w: jax.Array,
    b: jax.Array | None,
    *,
    use_bf16: bool,
    gemm_prec: lax.Precision,
) -> jax.Array:
    if use_bf16:
        y = jnp.matmul(
            x.astype(jnp.bfloat16),
            w.astype(jnp.bfloat16),
            preferred_element_type=jnp.float32,
        )
    else:
        y = jnp.matmul(x, w, precision=gemm_prec)
    return y if b is None else (y + b)


def _choose_batch_chunk(bsz: int, row_elems: int, max_elems: int) -> int:
    """Pick largest power-of-two batch chunk keeping temporary buffer <= max_elems."""
    if bsz <= 1 or bsz * row_elems <= max_elems:
        return bsz
    target = max(1, max_elems // max(row_elems, 1))
    chunk = 1
    while chunk * 2 <= target and chunk * 2 <= bsz:
        chunk *= 2
    return chunk


def _bf16_split_axis(x: jax.Array, n_splits: int, axis: int) -> jax.Array:
    """Decompose FP32 tensor into `n_splits` residual BF16 slices concatenated along `axis`.

    Multiplying exact 0/1 `bfloat16` one-hot indicators by residual BF16 slices runs in a single
    BF16 MXU pass while preserving 16-bit (`n_splits=2`, >TF32) or full 24-bit IEEE FP32
    (`n_splits=3`) mantissa precision after FP32 summation across slices.
    """
    rem = x
    slices: list[jax.Array] = []
    for _ in range(n_splits):
        s = rem.astype(jnp.bfloat16)
        slices.append(s)
        rem = rem - s.astype(jnp.float32)
    return slices[0] if n_splits == 1 else jnp.concatenate(slices, axis=axis)


def _sum_split_rows(x: jax.Array, rows: int, n_splits: int) -> jax.Array:
    """Sum `n_splits` row-stacked FP32 blocks `[n_splits * rows, N]` small-to-large."""
    acc = x[(n_splits - 1) * rows : n_splits * rows, :]
    for i in range(n_splits - 2, -1, -1):
        acc = x[i * rows : (i + 1) * rows, :] + acc
    return acc


def _sum_split_mid(x: jax.Array, mid: int, n_splits: int) -> jax.Array:
    """Sum `n_splits` axis-1-stacked FP32 blocks `[N, n_splits * mid, M]` small-to-large."""
    acc = x[:, (n_splits - 1) * mid : n_splits * mid, :]
    for i in range(n_splits - 2, -1, -1):
        acc = x[:, i * mid : (i + 1) * mid, :] + acc
    return acc


def _sum_split_last(x: jax.Array, width: int, n_splits: int) -> jax.Array:
    """Sum `n_splits` last-axis-stacked FP32 blocks `[..., n_splits * width]` small-to-large."""
    acc = x[..., (n_splits - 1) * width : n_splits * width]
    for i in range(n_splits - 2, -1, -1):
        acc = x[..., i * width : (i + 1) * width] + acc
    return acc


def _embed_and_project(
    cat: jax.Array,
    emb_spec: tuple[tuple[int, int], ...],
    field_oh: np.ndarray,
    flg_slices: tuple[tuple[int, int], ...],
    extras: tuple[jax.Array, ...],
    tab: jax.Array,
    proj_w: jax.Array,
    proj_b: jax.Array,
    *,
    use_bf16: bool,
    gemm_prec: lax.Precision,
    code_splits: int = 2,
) -> jax.Array:
    """Fuse categorical embedding lookup + linear projection into gather-free MXU matmuls.

    Pre-contracts the full embedding table `tab (R, D_emb)` with its per-field slices of
    `proj_w (n_emb * D_emb, 256)` via one single `[R, n_emb * D_emb] @ [n_emb * D_emb, 256]` dot
    (using static field ownership `field_oh`). Categorical one-hot indicators are exact `0/1`
    `bfloat16` contracted against residual BF16 splits of `w_emb` (`code_splits=2` > TF32, `3`
    exact FP32), cutting HBM traffic ~3x and eliminating `271 -> 384` f32 lane padding.
    """
    n_rows, emb_dim = int(tab.shape[0]), int(tab.shape[1])
    n_emb = len(emb_spec)
    out_dim = int(proj_w.shape[1])
    tab_exp = (jnp.asarray(field_oh)[:, :, None] * tab[:, None, :]).reshape(n_rows, n_emb * emb_dim)
    w_emb = jnp.matmul(tab_exp, proj_w[: n_emb * emb_dim], precision=lax.Precision.HIGHEST)
    oh_parts = [
        jax.nn.one_hot(jnp.clip(cat[..., col], 0, width - 1), width, dtype=jnp.bfloat16)
        for col, width in emb_spec
    ]
    if use_bf16:
        w_fused = jnp.concatenate([w_emb, proj_w[n_emb * emb_dim :]], axis=0)
        flg_parts = [cat[..., s:e].astype(jnp.bfloat16) for s, e in flg_slices]
        ext_parts = [e.astype(jnp.bfloat16) for e in extras]
        pack = jnp.concatenate([*oh_parts, *flg_parts, *ext_parts], axis=-1)
        y = jnp.matmul(
            pack,
            w_fused.astype(jnp.bfloat16),
            preferred_element_type=jnp.float32,
        )
        return y + proj_b

    oh_bf16 = jnp.concatenate(oh_parts, axis=-1)
    w_emb_sp = _bf16_split_axis(w_emb, code_splits, axis=1)
    y_emb_sp = jnp.matmul(oh_bf16, w_emb_sp, preferred_element_type=jnp.float32)
    y_emb = _sum_split_last(y_emb_sp, out_dim, code_splits) if code_splits > 1 else y_emb_sp

    cont_parts = [cat[..., s:e].astype(jnp.float32) for s, e in flg_slices] + list(extras)
    if not cont_parts:
        return y_emb + proj_b
    cont = cont_parts[0] if len(cont_parts) == 1 else jnp.concatenate(cont_parts, axis=-1)
    return y_emb + _linear(
        cont, proj_w[n_emb * emb_dim :], proj_b, use_bf16=False, gemm_prec=gemm_prec
    )


def _gather_1d_vpu(src: jax.Array, idx: jax.Array) -> jax.Array:
    """Gather `src[b, idx[b, i]]` via gather-free fused VPU reduction (exact for small N <= 96)."""
    n_src = src.shape[1]
    mask = idx[:, :, None] == jnp.arange(n_src, dtype=jnp.int32)[None, None, :]
    return jnp.sum(jnp.where(mask, src[:, None, :], jnp.zeros((), dtype=src.dtype)), axis=-1)


def _rel_bias_7nibble_chunk(
    rel_codes_q: jax.Array,
    rt_bf16_t: jax.Array,
    *,
    n_heads: int,
    n_splits: int,
) -> jax.Array:
    """Decode int16[B_c, Q, S, 2] 7-nibble codes into `[B_c, H, Q, S]` via single-pass MXU dot.

    Bitcasts/packs both int16 words into `uint32[N_c]`, extracts the 7 nibbles once (`[7, N_c]`,
    16x fewer shifts/masks than flat 112-wide shifting), expands to tile-full `bf16[112, N_c]`
    (14x8 sublanes, full 128 lanes, zero transpose), contracts against `rt_bf16_t [n_splits*H, 112]`,
    and sums residual BF16 splits in 2D before reshaping to `[B_c, H, Q, S]`.
    """
    bsz_c, q_len, s_len, _ = rel_codes_q.shape
    n_c = bsz_c * q_len * s_len
    # Avoid int16[..., 2] -> uint32 bitcast_convert_type (triggers TPU v6e SparseCore UserFatal).
    w0 = rel_codes_q[..., 0].reshape(n_c).astype(jnp.uint16).astype(jnp.uint32)
    w1 = rel_codes_q[..., 1].reshape(n_c).astype(jnp.uint16).astype(jnp.uint32)
    packed = jnp.bitwise_or(w0, w1 << jnp.uint32(16))
    nibbles = jnp.bitwise_and(packed[None, :] >> _REL_NIBBLE_SHIFTS[:, None], jnp.uint32(0xF))
    rel_oh = (nibbles[:, None, :] == _REL_NIBBLE_TARGETS[None, :, None]).astype(jnp.bfloat16)
    rel_oh_2d = rel_oh.reshape(_REL_VOCAB, n_c)
    out = lax.dot_general(
        rt_bf16_t,
        rel_oh_2d,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    out_h = _sum_split_rows(out, n_heads, n_splits) if n_splits > 1 else out
    return out_h.reshape(n_heads, bsz_c, q_len, s_len).swapaxes(0, 1)


def _rel_bias_7nibble(
    rel_codes_q: jax.Array, rel_table: jax.Array, *, n_splits: int = 3
) -> jax.Array:
    """Decode packed int16[B, Q, S, 2] 7-nibble codes into head bias `[B, H, Q, S]`."""
    bsz, q_len, s_len, _ = rel_codes_q.shape
    n_heads = int(rel_table.shape[1])
    rt_bf16_t = _bf16_split_axis(rel_table.T, n_splits, axis=0)
    chunk = _choose_batch_chunk(bsz, q_len * s_len, _REL_CHUNK_MAX_ELEMS)
    if chunk >= bsz:
        return _rel_bias_7nibble_chunk(rel_codes_q, rt_bf16_t, n_heads=n_heads, n_splits=n_splits)

    n_full = bsz // chunk
    n_main = n_full * chunk
    rc_chunks = rel_codes_q[:n_main].reshape(n_full, chunk, q_len, s_len, 2)

    def _scan_body(_carry: None, rc_c: jax.Array) -> tuple[None, jax.Array]:
        return None, _rel_bias_7nibble_chunk(rc_c, rt_bf16_t, n_heads=n_heads, n_splits=n_splits)

    _, rb_chunks = lax.scan(_scan_body, None, rc_chunks)
    rb_main = rb_chunks.reshape(n_main, n_heads, q_len, s_len)
    if n_main == bsz:
        return rb_main
    rb_rem = _rel_bias_7nibble_chunk(
        rel_codes_q[n_main:], rt_bf16_t, n_heads=n_heads, n_splits=n_splits
    )
    return jnp.concatenate([rb_main, rb_rem], axis=0)


def _rel_self_attn(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    rb: jax.Array,
    k_valid: jax.Array,
    *,
    attn_prec: lax.Precision,
) -> jax.Array:
    """8-head x 16-dim 7-nibble relational self-attention matching eps_rel_attn_kernel."""
    bsz, q_len, _ = q.shape
    s_len = k.shape[1]
    qh = (q * jnp.float32(0.25)).reshape(bsz, q_len, EPS_HEADS, EPS_HEAD_DIM)
    kh = k.reshape(bsz, s_len, EPS_HEADS, EPS_HEAD_DIM)
    vh = v.reshape(bsz, s_len, EPS_HEADS, EPS_HEAD_DIM)

    dot = lax.dot_general(
        qh,
        kh,
        dimension_numbers=(((3,), (3,)), ((0, 2), (0, 2))),
        precision=attn_prec,
    )
    logits = dot + rb
    logits = jnp.where(k_valid[:, None, None, :], logits, jnp.float32(-1.0e30))
    weights = jax.nn.softmax(logits, axis=-1)
    out = lax.dot_general(
        weights,
        vh,
        dimension_numbers=(((3,), (1,)), ((0, 1), (0, 2))),
        precision=attn_prec,
    )
    return out.swapaxes(1, 2).reshape(bsz, q_len, EPS_ATTN_DIM)


def _cand_cross_attn_chunk(
    q_flat_c: jax.Array,
    k_fixed_c: jax.Array,
    v_fixed_c: jax.Array,
    safe_tc_c: jax.Array,
    code_k_3d: jax.Array,
    code_v_3d: jax.Array,
    *,
    code_splits: int,
    attn_prec: lax.Precision,
) -> jax.Array:
    """Gather-free factorized candidate cross-attention for one batch chunk `[B_c, T, 128]`.

    Exploits exact linearity to eliminate `[B_c, T, 39, 128]` HBM materialization and 5D split
    reductions completely:
      1. `q_ck = q @ code_k^T` (`[N_c, 8, 109]`) contracts `D=16` before `tc` indexing.
      2. `qk_code = q_ck @ tc_oh^T` (`[B_c, T, 8, 39]`) via single-pass split-BF16 MXU dot.
      3. `w_tc = cand_w @ tc_oh` (`[N_c, 8, 109]`) contracts `K=39` before `code_v` projection.
      4. `v_code_out = w_tc @ code_v` (`[B_c, 8, T, 16]`) runs as 8 dense MXU GEMMs.
    """
    bsz_c, t_max, _ = q_flat_c.shape
    n_c = bsz_c * t_max
    q_c = (q_flat_c * jnp.float32(0.25)).reshape(bsz_c, t_max, EPS_HEADS, EPS_HEAD_DIM)

    qk_fixed = lax.dot_general(
        q_c,
        k_fixed_c,
        dimension_numbers=(((3,), (3,)), ((0, 2), (0, 2))),
        precision=attn_prec,
    ).swapaxes(1, 2)

    q_ck = lax.dot_general(
        q_c.reshape(n_c, EPS_HEADS, EPS_HEAD_DIM),
        code_k_3d,
        dimension_numbers=(((2,), (2,)), ((1,), (1,))),
        precision=attn_prec,
    ).swapaxes(0, 1)

    tc_oh = jax.nn.one_hot(
        safe_tc_c.reshape(n_c, EPS_FIXED),
        EPS_CAND_CODES,
        dtype=jnp.bfloat16,
    )

    q_ck_sp = _bf16_split_axis(q_ck, code_splits, axis=1)
    qk_code_sp = lax.dot_general(
        q_ck_sp,
        tc_oh,
        dimension_numbers=(((2,), (2,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    qk_code = (
        _sum_split_mid(qk_code_sp, EPS_HEADS, code_splits) if code_splits > 1 else qk_code_sp
    ).reshape(bsz_c, t_max, EPS_HEADS, EPS_FIXED)

    cand_w = jax.nn.softmax(qk_fixed + qk_code, axis=-1)

    v_fixed_out = lax.dot_general(
        cand_w.swapaxes(1, 2),
        v_fixed_c,
        dimension_numbers=(((3,), (1,)), ((0, 1), (0, 2))),
        precision=attn_prec,
    )

    w_sp = _bf16_split_axis(cand_w.reshape(n_c, EPS_HEADS, EPS_FIXED), code_splits, axis=1)
    w_tc_sp = lax.dot_general(
        w_sp,
        tc_oh,
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    w_tc = _sum_split_mid(w_tc_sp, EPS_HEADS, code_splits) if code_splits > 1 else w_tc_sp

    v_code_out = (
        lax.dot_general(
            w_tc,
            code_v_3d,
            dimension_numbers=(((2,), (0,)), ((1,), (1,))),
            precision=attn_prec,
        )
        .reshape(EPS_HEADS, bsz_c, t_max, EPS_HEAD_DIM)
        .swapaxes(0, 1)
    )

    return (v_fixed_out + v_code_out).swapaxes(1, 2).reshape(bsz_c, t_max, EPS_ATTN_DIM)


def _cand_cross_attn(
    q_flat: jax.Array,
    k_fixed: jax.Array,
    v_fixed: jax.Array,
    safe_tc: jax.Array,
    cand_code_k: jax.Array,
    cand_code_v: jax.Array,
    *,
    code_splits: int,
    attn_prec: lax.Precision,
) -> jax.Array:
    """Memory-bounded gather-free factorized candidate cross-attention over `[B, T, 128]`."""
    bsz, t_max, _ = q_flat.shape
    code_k_3d = cand_code_k.reshape(EPS_CAND_CODES, EPS_HEADS, EPS_HEAD_DIM)
    code_v_3d = cand_code_v.reshape(EPS_CAND_CODES, EPS_HEADS, EPS_HEAD_DIM)
    chunk = _choose_batch_chunk(bsz, t_max, _CAND_CHUNK_MAX_NT)
    if chunk >= bsz:
        return _cand_cross_attn_chunk(
            q_flat,
            k_fixed,
            v_fixed,
            safe_tc,
            code_k_3d,
            code_v_3d,
            code_splits=code_splits,
            attn_prec=attn_prec,
        )

    n_full = bsz // chunk
    n_main = n_full * chunk
    q_chunks = q_flat[:n_main].reshape(n_full, chunk, t_max, EPS_ATTN_DIM)
    k_chunks = k_fixed[:n_main].reshape(n_full, chunk, EPS_FIXED, EPS_HEADS, EPS_HEAD_DIM)
    v_chunks = v_fixed[:n_main].reshape(n_full, chunk, EPS_FIXED, EPS_HEADS, EPS_HEAD_DIM)
    tc_chunks = safe_tc[:n_main].reshape(n_full, chunk, t_max, EPS_FIXED)

    def _scan_body(
        _carry: None,
        xs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[None, jax.Array]:
        qc, kc, vc, tcc = xs
        return None, _cand_cross_attn_chunk(
            qc,
            kc,
            vc,
            tcc,
            code_k_3d,
            code_v_3d,
            code_splits=code_splits,
            attn_prec=attn_prec,
        )

    _, out_chunks = lax.scan(_scan_body, None, (q_chunks, k_chunks, v_chunks, tc_chunks))
    out_main = out_chunks.reshape(n_main, t_max, EPS_ATTN_DIM)
    if n_main == bsz:
        return out_main
    out_rem = _cand_cross_attn_chunk(
        q_flat[n_main:],
        k_fixed[n_main:],
        v_fixed[n_main:],
        safe_tc[n_main:],
        code_k_3d,
        code_v_3d,
        code_splits=code_splits,
        attn_prec=attn_prec,
    )
    return jnp.concatenate([out_main, out_rem], axis=0)


def _resolve_precision(precision: str) -> tuple[bool, lax.Precision, lax.Precision, int]:
    key = precision.lower().strip()
    if key == "tf32":
        return False, lax.Precision.HIGH, lax.Precision.HIGH, 2
    if key == "fp32":
        return False, lax.Precision.HIGHEST, lax.Precision.HIGHEST, 3
    if key == "bf16":
        # Matches epsilon_prism_net.cu: BF16 GEMM for encoder/candidate, TF32/FP32 for value heads.
        return True, lax.Precision.HIGH, lax.Precision.HIGH, 2
    raise ValueError(f"epsilon_net: unsupported precision {precision!r} (use tf32, fp32, or bf16)")


def _is_tpu_target(arr: jax.Array) -> bool:
    """Return True if `arr` resides on (or is tracing for) a TPU backend."""
    if not isinstance(arr, jax.core.Tracer):
        try:
            devs = arr.devices()
            if devs:
                return next(iter(devs)).platform == "tpu"
        except (AttributeError, RuntimeError):
            pass
    return jax.default_backend() == "tpu"


def epsilon_forward_batch(
    params: EpsilonPrismParams,
    batch: Mapping[str, Any],
    *,
    precision: str = "tf32",
    use_pallas: bool | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Batched zero-recompile Epsilon-Prism v760 forward pass over `[B, ...]`.

    Accepts:
      - Zero-copy 2D-packed `T(8,128)`-native contract (`eps_i32_2d`, `eps_f32_2d`, `eps_i16_2d`
        built via `eps_pack_2d_spec` / `pack_eps_dict_to_2d` — 0 `T(1024)->T(8,128)` reshapes), OR
      - Compact 18-key dict with `rel_attr [B, S, 9]` int16 (or legacy `rel_codes [B, S, S, 2]`).
    Auto-dispatches VMEM Pallas kernels on TPU when `use_pallas=None` (or explicitly via
    `use_pallas=True/False`).

    Returns `(scores, best_idx)` where:
      - `scores`: `[B, max_act]` float32 with `-1e30` on illegal/padded slots (`ai >= n_actions`)
      - `best_idx`: `[B]` int32 greedy argmax with exact `prior` tiebreak.
    """
    use_bf16, gemm_prec, head_prec, code_splits = _resolve_precision(precision)

    # Zero-copy 2D-packed T(8,128)-native fast path (0 reshapes, 0 transposes, 0 pads, 0 evicts!).
    if "eps_i32_2d" in batch:
        eps_i32_2d = jnp.asarray(batch["eps_i32_2d"], dtype=jnp.int32)
        if use_pallas is False or (
            use_pallas is None and (not interpret) and (not _is_tpu_target(eps_i32_2d))
        ):
            raise ValueError(
                "epsilon_forward_batch: 2D-packed `eps_i32_2d` input requires Pallas "
                "(use_pallas=True); pass an unpacked dict or flat batch when use_pallas=False"
            )
        eps_f32_2d = jnp.asarray(batch["eps_f32_2d"], dtype=jnp.float32)
        eps_i16_2d = jnp.asarray(batch["eps_i16_2d"], dtype=jnp.int16)
        bsz = int(batch["bsz"])
        e_max = int(batch["max_ev"])
        t_max = int(batch["max_tr"])
        a_max = int(batch["max_act"])
        sp = eps_pack_2d_spec(bsz, e_max, t_max, a_max)
        s_len = int(sp["s_len"])
        b_pad = int(sp["b_pad"])
        n_b256 = int(sp["n_b256"])

        def _sl(arr: jax.Array, spec_entry: tuple[int, int, tuple[int, ...]]) -> jax.Array:
            r0, r1, shp = spec_entry
            if r1 == r0:
                return jnp.zeros(shp, dtype=arr.dtype)
            return arr[r0:r1, :].reshape(shp)

        gp_cat_256 = _sl(eps_i32_2d, sp["i32_slices"]["gp_cat"])
        t_cat_256 = _sl(eps_i32_2d, sp["i32_slices"]["t_cat"])
        e_cat_256 = _sl(eps_i32_2d, sp["i32_slices"]["e_cat"])
        tc_st = _sl(eps_i32_2d, sp["i32_slices"]["tc_st"])
        cand_cat_st = _sl(eps_i32_2d, sp["i32_slices"]["cand_cat_st"])
        ac_4g = _sl(eps_i32_2d, sp["i32_slices"]["ac_4g"])
        meta_i32 = _sl(eps_i32_2d, sp["i32_slices"]["meta"])
        n_events_pad = meta_i32[0:n_b256, :].reshape(-1)[:b_pad]
        n_actions_pad = meta_i32[n_b256 : 2 * n_b256, :].reshape(-1)[:b_pad]

        scl_256 = _sl(eps_f32_2d, sp["f32_slices"]["scl_st"])
        cand_cont_st = _sl(eps_f32_2d, sp["f32_slices"]["cand_cont_st"])
        ae_4g = _sl(eps_f32_2d, sp["f32_slices"]["ae_4g"])
        ra_i16_256 = _sl(eps_i16_2d, sp["i16_slices"]["ra_i16"])

        h0_t, attr_16 = eps_state_embed_pallas(
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            n_events_pad,
            None,
            tab_g=params.tab_g,
            proj_g_w=params.proj_g_w,
            proj_g_b=params.proj_g_b,
            tab_p=params.tab_p,
            proj_p_w=params.proj_p_w,
            proj_p_b=params.proj_p_b,
            tab_t=params.tab_t,
            proj_t_w=params.proj_t_w,
            proj_t_b=params.proj_t_b,
            tab_e=params.tab_e,
            proj_e_w=params.proj_e_w,
            proj_e_b=params.proj_e_b,
            use_bf16=use_bf16,
            gemm_prec=gemm_prec,
            interpret=interpret,
            packed_inputs=(gp_cat_256, t_cat_256, e_cat_256, scl_256, ra_i16_256),
            bsz_override=bsz,
            e_max_override=e_max,
        )
        h1_t = eps_encoder0_fused_pallas(
            h0_t,
            attr_16,
            s_len,
            attn_norm=params.enc0_attn_norm,
            qkv_w=params.enc0_qkv_w,
            qkv_b=params.enc0_qkv_b,
            rel_table=params.enc0_rel,
            out_w=params.enc0_out_w,
            out_b=params.enc0_out_b,
            ffn_norm=params.enc0_ffn_norm,
            up_w=params.enc0_up_w,
            up_b=params.enc0_up_b,
            down_w=params.enc0_down_w,
            down_b=params.enc0_down_b,
            use_bf16=use_bf16,
            gemm_prec=gemm_prec,
            interpret=interpret,
        )
        kv_4g, tile_proj_4g, st0_pad = eps_encoder1_fused_pallas(
            h1_t,
            attr_16,
            s_len,
            attn_norm=params.enc1_attn_norm,
            qkv_w=params.enc1_qkv_w,
            qkv_b=params.enc1_qkv_b,
            rel_table=params.enc1_rel,
            out_w=params.enc1_out_w,
            out_b=params.enc1_out_b,
            ffn_norm=params.enc1_ffn_norm,
            up_w=params.enc1_up_w,
            up_b=params.enc1_up_b,
            down_w=params.enc1_down_w,
            down_b=params.enc1_down_b,
            final_gain=params.final_gain,
            cand_kv_w=params.cand_kv_w,
            cand_kv_b=params.cand_kv_b,
            cand_tile_entry_w=params.cand_tile_entry_w,
            use_bf16=use_bf16,
            gemm_prec=gemm_prec,
            interpret=interpret,
        )
        cand_z_st, b_val_st = eps_cand_dv_fused_pallas(
            kv_4g,
            tile_proj_4g,
            None,
            None,
            None,
            None,
            cand_tab=params.cand_tab,
            cand_proj_w=params.cand_proj_w,
            cand_proj_b=params.cand_proj_b,
            cand_qnorm=params.cand_qnorm,
            cand_q_w=params.cand_q_w,
            cand_q_b=params.cand_q_b,
            cand_code_k=params.cand_code_k,
            cand_code_v=params.cand_code_v,
            cand_out_w=params.cand_out_w,
            cand_out_b=params.cand_out_b,
            cand_ffn_norm=params.cand_ffn_norm,
            cand_up_w=params.cand_up_w,
            cand_up_b=params.cand_up_b,
            cand_down_w=params.cand_down_w,
            cand_down_b=params.cand_down_b,
            dv_norm=params.dv_norm,
            dv_hid_w=params.dv_hid_w,
            dv_hid_b=params.dv_hid_b,
            dv_out=params.dv_out,
            dv_exact=params.dv_exact,
            use_bf16=use_bf16,
            gemm_prec=gemm_prec,
            head_prec=head_prec,
            interpret=interpret,
            packed_inputs=(tc_st, cand_cat_st, cand_cont_st),
            bsz_override=bsz,
            t_max_override=t_max,
        )
        delta_val, rep_b, base_b, _base_rep_valid = eps_value_graph_head_pallas(
            cand_z_st,
            b_val_st,
            st0_pad,
            None,
            None,
            n_actions_pad,
            t_max=t_max,
            g_norm=params.g_norm,
            g_hid_w=params.g_hid_w,
            g_hid_b=params.g_hid_b,
            g_kind_off=params.g_kind_off,
            g_exact_proj_t=params.g_exact_proj_t,
            g_out=params.g_out,
            g_out_bias=params.g_out_bias,
            g_exact_out=params.g_exact_out,
            head_prec=head_prec,
            interpret=interpret,
            packed_inputs=(ac_4g, ae_4g),
            bsz_override=bsz,
            a_max_override=a_max,
        )
        n_actions_b = n_actions_pad[:bsz]
        role = ac_4g[:, :, 3, :].reshape(b_pad, 64)[:bsz, :a_max]
        prior = ae_4g[:, :, 10, :].reshape(b_pad, 64)[:bsz, :a_max]
        act_idx = jnp.arange(a_max, dtype=jnp.int32)[None, :]
        act_valid = act_idx < n_actions_b[:, None]
        sc_pass1 = jnp.where(
            role == 0,
            rep_b,
            jnp.where(
                role == 1,
                base_b + delta_val,
                jnp.where((role == 2) | (role == 5), delta_val, jnp.float32(0.0)),
            ),
        )
        is_peak_cand = act_valid & ((role == 0) | (role == 1))
        has_peak = jnp.any(is_peak_cand, axis=1, keepdims=True)
        peak_raw = jnp.max(
            jnp.where(is_peak_cand, sc_pass1, jnp.float32(-1.0e30)), axis=1, keepdims=True
        )
        peak_val = jnp.where(has_peak, peak_raw, jnp.float32(0.0))
        is_turn_gate = (role == 3) | (role == 4) | (role == 6)
        scores_raw = jnp.where(is_turn_gate, peak_val + delta_val, sc_pass1)
        scores = jnp.where(act_valid, scores_raw, jnp.float32(-1.0e30))

        max_sc = jnp.max(scores, axis=-1, keepdims=True)
        is_tied = act_valid & (scores == max_sc)
        tie_prior = jnp.where(is_tied, prior, jnp.float32(-jnp.inf))
        best_idx = jnp.argmax(tie_prior, axis=-1).astype(jnp.int32)
        return scores, best_idx

    round_cat = jnp.asarray(batch["round_cat"], dtype=jnp.int32)
    round_scalar = jnp.asarray(batch["round_scalar"], dtype=jnp.float32)
    seat_cat = jnp.asarray(batch["seat_cat"], dtype=jnp.int32)
    seat_scalar = jnp.asarray(batch["seat_scalar"], dtype=jnp.float32)
    tile_cat = jnp.asarray(batch["tile_cat"], dtype=jnp.int32)
    event_cat = jnp.asarray(batch["event_cat"], dtype=jnp.int32)
    event_scalar = jnp.asarray(batch["event_scalar"], dtype=jnp.float32)
    rel_attr = jnp.asarray(batch["rel_attr"]) if "rel_attr" in batch else None
    rel_codes = None if rel_attr is not None else jnp.asarray(batch["rel_codes"])
    n_events = jnp.asarray(batch["n_events"], dtype=jnp.int32)
    trans_cat = jnp.asarray(batch["trans_cat"], dtype=jnp.int32)
    trans_scalar = jnp.asarray(batch["trans_scalar"], dtype=jnp.float32)
    trans_code = jnp.asarray(batch["trans_code"], dtype=jnp.int32)
    discard_exact = jnp.asarray(batch["discard_exact"], dtype=jnp.float32)
    action_col = jnp.asarray(batch["action_col"], dtype=jnp.int32)
    action_exact = jnp.asarray(batch["action_exact"], dtype=jnp.float32)
    prior = jnp.asarray(batch["prior"], dtype=jnp.float32)
    n_actions = jnp.asarray(batch["n_actions"], dtype=jnp.int32)

    run_pallas = _is_tpu_target(round_cat) if use_pallas is None else bool(use_pallas)

    bsz = round_cat.shape[0]
    e_max = event_cat.shape[1]
    s_len = EPS_FIXED + e_max
    t_max = trans_cat.shape[1]
    a_max = action_col.shape[1]

    # SOL-Pass-10 full 5-kernel zero-copy VMEM Pallas pipeline (covers 100% of live TPU buckets:
    # rel_attr present, 0 <= E <= 128, T <= 128, A <= 63). Eliminates s32[B,S,9] VMEM evicts,
    # 16 MB XLA flag-concat bloat, and in-HBM trans_code clip.
    if run_pallas and rel_attr is not None and e_max <= 128 and t_max <= 128 and a_max <= 63:
        h0_t, attr_16 = eps_state_embed_pallas(
            round_cat,
            round_scalar,
            seat_cat,
            seat_scalar,
            tile_cat,
            event_cat,
            event_scalar,
            n_events,
            rel_attr,
            tab_g=params.tab_g,
            proj_g_w=params.proj_g_w,
            proj_g_b=params.proj_g_b,
            tab_p=params.tab_p,
            proj_p_w=params.proj_p_w,
            proj_p_b=params.proj_p_b,
            tab_t=params.tab_t,
            proj_t_w=params.proj_t_w,
            proj_t_b=params.proj_t_b,
            tab_e=params.tab_e,
            proj_e_w=params.proj_e_w,
            proj_e_b=params.proj_e_b,
            use_bf16=use_bf16,
            gemm_prec=gemm_prec,
            interpret=interpret,
        )
        h1_t = eps_encoder0_fused_pallas(
            h0_t,
            attr_16,
            s_len,
            attn_norm=params.enc0_attn_norm,
            qkv_w=params.enc0_qkv_w,
            qkv_b=params.enc0_qkv_b,
            rel_table=params.enc0_rel,
            out_w=params.enc0_out_w,
            out_b=params.enc0_out_b,
            ffn_norm=params.enc0_ffn_norm,
            up_w=params.enc0_up_w,
            up_b=params.enc0_up_b,
            down_w=params.enc0_down_w,
            down_b=params.enc0_down_b,
            use_bf16=use_bf16,
            gemm_prec=gemm_prec,
            interpret=interpret,
        )
        kv_4g, tile_proj_4g, st0_pad = eps_encoder1_fused_pallas(
            h1_t,
            attr_16,
            s_len,
            attn_norm=params.enc1_attn_norm,
            qkv_w=params.enc1_qkv_w,
            qkv_b=params.enc1_qkv_b,
            rel_table=params.enc1_rel,
            out_w=params.enc1_out_w,
            out_b=params.enc1_out_b,
            ffn_norm=params.enc1_ffn_norm,
            up_w=params.enc1_up_w,
            up_b=params.enc1_up_b,
            down_w=params.enc1_down_w,
            down_b=params.enc1_down_b,
            final_gain=params.final_gain,
            cand_kv_w=params.cand_kv_w,
            cand_kv_b=params.cand_kv_b,
            cand_tile_entry_w=params.cand_tile_entry_w,
            use_bf16=use_bf16,
            gemm_prec=gemm_prec,
            interpret=interpret,
        )
        cand_z_st, b_val_st = eps_cand_dv_fused_pallas(
            kv_4g,
            tile_proj_4g,
            trans_cat,
            trans_scalar,
            discard_exact,
            trans_code,
            cand_tab=params.cand_tab,
            cand_proj_w=params.cand_proj_w,
            cand_proj_b=params.cand_proj_b,
            cand_qnorm=params.cand_qnorm,
            cand_q_w=params.cand_q_w,
            cand_q_b=params.cand_q_b,
            cand_code_k=params.cand_code_k,
            cand_code_v=params.cand_code_v,
            cand_out_w=params.cand_out_w,
            cand_out_b=params.cand_out_b,
            cand_ffn_norm=params.cand_ffn_norm,
            cand_up_w=params.cand_up_w,
            cand_up_b=params.cand_up_b,
            cand_down_w=params.cand_down_w,
            cand_down_b=params.cand_down_b,
            dv_norm=params.dv_norm,
            dv_hid_w=params.dv_hid_w,
            dv_hid_b=params.dv_hid_b,
            dv_out=params.dv_out,
            dv_exact=params.dv_exact,
            use_bf16=use_bf16,
            gemm_prec=gemm_prec,
            head_prec=head_prec,
            interpret=interpret,
        )
        delta_val, rep_b, base_b, _base_rep_valid = eps_value_graph_head_pallas(
            cand_z_st,
            b_val_st,
            st0_pad,
            action_col,
            action_exact,
            n_actions,
            t_max=t_max,
            g_norm=params.g_norm,
            g_hid_w=params.g_hid_w,
            g_hid_b=params.g_hid_b,
            g_kind_off=params.g_kind_off,
            g_exact_proj_t=params.g_exact_proj_t,
            g_out=params.g_out,
            g_out_bias=params.g_out_bias,
            g_exact_out=params.g_exact_out,
            head_prec=head_prec,
            interpret=interpret,
        )
        act_idx = jnp.arange(a_max, dtype=jnp.int32)[None, :]
        act_valid = act_idx < n_actions[:, None]
        role = action_col[:, :, 3]
        sc_pass1 = jnp.where(
            role == 0,
            rep_b,
            jnp.where(
                role == 1,
                base_b + delta_val,
                jnp.where((role == 2) | (role == 5), delta_val, jnp.float32(0.0)),
            ),
        )
        is_peak_cand = act_valid & ((role == 0) | (role == 1))
        has_peak = jnp.any(is_peak_cand, axis=1, keepdims=True)
        peak_raw = jnp.max(
            jnp.where(is_peak_cand, sc_pass1, jnp.float32(-1.0e30)), axis=1, keepdims=True
        )
        peak_val = jnp.where(has_peak, peak_raw, jnp.float32(0.0))
        is_turn_gate = (role == 3) | (role == 4) | (role == 6)
        scores_raw = jnp.where(is_turn_gate, peak_val + delta_val, sc_pass1)
        scores = jnp.where(act_valid, scores_raw, jnp.float32(-1.0e30))

        max_sc = jnp.max(scores, axis=-1, keepdims=True)
        is_tied = act_valid & (scores == max_sc)
        tie_prior = jnp.where(is_tied, prior, jnp.float32(-jnp.inf))
        best_idx = jnp.argmax(tie_prior, axis=-1).astype(jnp.int32)
        return scores, best_idx

    # 1. State Token Packing & Embeddings -> h0 [B, S, 256] (gather-free fused MXU)
    g_tok = _embed_and_project(
        round_cat,
        _EMB_SPEC_G,
        _EMB_FIELD_OH_G,
        _FLG_G_SLICES,
        (round_scalar.reshape(bsz, 1),),
        params.tab_g,
        params.proj_g_w,
        params.proj_g_b,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
        code_splits=code_splits,
    )[:, None, :]
    p_tok = _embed_and_project(
        seat_cat,
        _EMB_SPEC_P,
        _EMB_FIELD_OH_P,
        _FLG_P_SLICES,
        (seat_scalar.reshape(bsz, 4, 2),),
        params.tab_p,
        params.proj_p_w,
        params.proj_p_b,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
        code_splits=code_splits,
    )
    t_tok = _embed_and_project(
        tile_cat,
        _EMB_SPEC_T,
        _EMB_FIELD_OH_T,
        _FLG_T_SLICES,
        (),
        params.tab_t,
        params.proj_t_w,
        params.proj_t_b,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
        code_splits=code_splits,
    )

    if e_max > 0:
        ev_valid = jnp.arange(e_max, dtype=jnp.int32)[None, :] < n_events[:, None]
        e_tok = _embed_and_project(
            event_cat,
            _EMB_SPEC_E,
            _EMB_FIELD_OH_E,
            _FLG_E_SLICES,
            (event_scalar.reshape(bsz, e_max, 1),),
            params.tab_e,
            params.proj_e_w,
            params.proj_e_b,
            use_bf16=use_bf16,
            gemm_prec=gemm_prec,
            code_splits=code_splits,
        )
        e_tok = jnp.where(ev_valid[:, :, None], e_tok, jnp.float32(0.0))
        h = jnp.concatenate([g_tok, p_tok, t_tok, e_tok], axis=1)
    else:
        h = jnp.concatenate([g_tok, p_tok, t_tok], axis=1)

    valid_seq = EPS_FIXED + n_events
    k_valid = jnp.arange(s_len, dtype=jnp.int32)[None, :] < valid_seq[:, None]

    rb0: jax.Array | None = None
    rb1: jax.Array | None = None
    if not run_pallas:
        rel_codes_xla = (
            rel_attr_to_rel_codes(rel_attr, valid_seq=valid_seq)
            if rel_attr is not None
            else rel_codes
        )
        assert rel_codes_xla is not None
        # Compute encoder0[:39] and encoder1[:39] 7-nibble biases in one fused pass.
        rel_both_table = jnp.concatenate([params.enc0_rel, params.enc1_rel], axis=1)  # [112, 16]
        rb_fixed = _rel_bias_7nibble(
            rel_codes_xla[:, :EPS_FIXED, :, :], rel_both_table, n_splits=code_splits
        )  # [B, 16, 39, S]
        rb0_head = rb_fixed[:, :EPS_HEADS, :, :]
        rb1 = rb_fixed[:, EPS_HEADS:, :, :]
        if e_max > 0:
            rb0_tail = _rel_bias_7nibble(
                rel_codes_xla[:, EPS_FIXED:, :, :], params.enc0_rel, n_splits=code_splits
            )
            rb0 = jnp.concatenate([rb0_head, rb0_tail], axis=2)
        else:
            rb0 = rb0_head

    # 2. encoder0 (all S queries attend to all S keys)
    x0 = _rmsnorm(h, params.enc0_attn_norm)
    qkv0 = _linear(x0, params.enc0_qkv_w, params.enc0_qkv_b, use_bf16=use_bf16, gemm_prec=gemm_prec)
    if run_pallas:
        attn0 = eps_rel_self_attn_pallas(
            qkv0[:, :, :128],
            qkv0[:, :, 128:256],
            qkv0[:, :, 256:384],
            k_valid,
            params.enc0_rel,
            rel_attr=rel_attr,
            rel_codes=rel_codes,
            attn_prec=gemm_prec,
            interpret=interpret,
        )
    else:
        assert rb0 is not None
        attn0 = _rel_self_attn(
            qkv0[:, :, :128],
            qkv0[:, :, 128:256],
            qkv0[:, :, 256:384],
            rb0,
            k_valid,
            attn_prec=gemm_prec,
        )
    h = h + _linear(
        attn0, params.enc0_out_w, params.enc0_out_b, use_bf16=use_bf16, gemm_prec=gemm_prec
    )
    f0 = _rmsnorm(h, params.enc0_ffn_norm)
    f0_mid = jax.nn.silu(
        _linear(f0, params.enc0_up_w, params.enc0_up_b, use_bf16=use_bf16, gemm_prec=gemm_prec)
    )
    h = h + _linear(
        f0_mid, params.enc0_down_w, params.enc0_down_b, use_bf16=use_bf16, gemm_prec=gemm_prec
    )

    # 3. encoder1 (fixed 39 queries attend to all S keys; Q computed only on fixed 39 tokens)
    h_fixed = h[:, :EPS_FIXED, :]
    x1 = _rmsnorm(h, params.enc1_attn_norm)
    q1 = _linear(
        x1[:, :EPS_FIXED, :],
        params.enc1_qkv_w[:, :128],
        params.enc1_qkv_b[:128],
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
    )
    kv1 = _linear(
        x1,
        params.enc1_qkv_w[:, 128:],
        params.enc1_qkv_b[128:],
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
    )
    if run_pallas:
        attn1 = eps_rel_self_attn_pallas(
            q1,
            kv1[:, :, :128],
            kv1[:, :, 128:256],
            k_valid,
            params.enc1_rel,
            rel_attr=rel_attr,
            rel_codes=None if rel_codes is None else rel_codes[:, :EPS_FIXED, :, :],
            attn_prec=gemm_prec,
            interpret=interpret,
        )
    else:
        assert rb1 is not None
        attn1 = _rel_self_attn(
            q1,
            kv1[:, :, :128],
            kv1[:, :, 128:256],
            rb1,
            k_valid,
            attn_prec=gemm_prec,
        )
    h_fixed = h_fixed + _linear(
        attn1, params.enc1_out_w, params.enc1_out_b, use_bf16=use_bf16, gemm_prec=gemm_prec
    )
    f1 = _rmsnorm(h_fixed, params.enc1_ffn_norm)
    f1_mid = jax.nn.silu(
        _linear(f1, params.enc1_up_w, params.enc1_up_b, use_bf16=use_bf16, gemm_prec=gemm_prec)
    )
    h_fixed = h_fixed + _linear(
        f1_mid, params.enc1_down_w, params.enc1_down_b, use_bf16=use_bf16, gemm_prec=gemm_prec
    )

    # 4. finalNorm -> states [B, 39, 256]
    states = _rmsnorm(h_fixed, params.final_gain)

    # 5. CandidateLayer ([B, T, 256] cross-attending to 39 fixed states)
    cand_start = _embed_and_project(
        trans_cat,
        _EMB_SPEC_C,
        _EMB_FIELD_OH_C,
        _FLG_C_SLICES,
        (trans_scalar, discard_exact),
        params.cand_tab,
        params.cand_proj_w,
        params.cand_proj_b,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
        code_splits=code_splits,
    )

    # Project the 34 tile states once before one-hot selection (zero gather, zero mask, fewer FLOPs).
    tid = jnp.where(trans_cat[:, :, 3] > 0, trans_cat[:, :, 3], trans_cat[:, :, 1])
    tile_states_proj = _linear(
        states[:, 5:EPS_FIXED, :],
        params.cand_tile_entry_w,
        None,
        use_bf16=use_bf16,
        gemm_prec=gemm_prec,
    )
    tid_oh = jax.nn.one_hot(tid - 1, 34, dtype=jnp.bfloat16)  # zero outside 1..34
    if use_bf16:
        tile_sel = lax.dot_general(
            tid_oh,
            tile_states_proj.astype(jnp.bfloat16),
            dimension_numbers=(((2,), (1,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        )
    else:
        tsp_sp = _bf16_split_axis(tile_states_proj, code_splits, axis=-1)
        tile_sel_sp = lax.dot_general(
            tid_oh,
            tsp_sp,
            dimension_numbers=(((2,), (1,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        )
        tile_sel = (
            _sum_split_last(tile_sel_sp, EPS_HIDDEN, code_splits)
            if code_splits > 1
            else tile_sel_sp
        )
    cand_start = cand_start + tile_sel

    cq_norm = _rmsnorm(cand_start, params.cand_qnorm)
    q_cand_flat = _linear(
        cq_norm, params.cand_q_w, params.cand_q_b, use_bf16=use_bf16, gemm_prec=gemm_prec
    )
    kv_fixed = _linear(
        states, params.cand_kv_w, params.cand_kv_b, use_bf16=use_bf16, gemm_prec=gemm_prec
    )
    k_fixed = kv_fixed[:, :, :128].reshape(bsz, EPS_FIXED, EPS_HEADS, EPS_HEAD_DIM)
    v_fixed = kv_fixed[:, :, 128:256].reshape(bsz, EPS_FIXED, EPS_HEADS, EPS_HEAD_DIM)

    safe_tc = jnp.clip(trans_code, 0, EPS_CAND_CODES - 1)
    if run_pallas:
        cand_attn = eps_cand_cross_attn_pallas(
            q_cand_flat,
            k_fixed,
            v_fixed,
            safe_tc,
            params.cand_code_k,
            params.cand_code_v,
            code_splits=code_splits,
            attn_prec=gemm_prec,
            interpret=interpret,
        )
    else:
        cand_attn = _cand_cross_attn(
            q_cand_flat,
            k_fixed,
            v_fixed,
            safe_tc,
            params.cand_code_k,
            params.cand_code_v,
            code_splits=code_splits,
            attn_prec=gemm_prec,
        )

    cand_start = cand_start + _linear(
        cand_attn, params.cand_out_w, params.cand_out_b, use_bf16=use_bf16, gemm_prec=gemm_prec
    )
    cf = _rmsnorm(cand_start, params.cand_ffn_norm)
    cf_mid = jax.nn.silu(
        _linear(cf, params.cand_up_w, params.cand_up_b, use_bf16=use_bf16, gemm_prec=gemm_prec)
    )
    cand_z = cand_start + _linear(
        cf_mid, params.cand_down_w, params.cand_down_b, use_bf16=use_bf16, gemm_prec=gemm_prec
    )

    # 6. DiscardValue -> B_val [B, T] (always FP32/TF32 head matching CUDA)
    dv_in = _rmsnorm(cand_z, params.dv_norm)
    dv_u = jax.nn.silu(
        _linear(dv_in, params.dv_hid_w, params.dv_hid_b, use_bf16=False, gemm_prec=head_prec)
    )
    b_val = jnp.sum(dv_u * params.dv_out, axis=-1) + jnp.sum(
        discard_exact * params.dv_exact, axis=-1
    )

    # 7. ValueGraphHead (prep_gates + g_hid + gate_delta, gather-free, always FP32/TF32 head)
    act_idx = jnp.arange(a_max, dtype=jnp.int32)[None, :]
    act_valid = act_idx < n_actions[:, None]
    role = action_col[:, :, 3]
    rep = action_col[:, :, 5]
    safe_rep = jnp.clip(rep, 0, a_max - 1)

    # bar: temp-0.01 softmax(B) over unique representative DISCARD (role == 0 & rep == ai)
    is_disc_rep = act_valid & (role == 0) & (rep == act_idx)
    disc_t = jnp.clip(action_col[:, :, 1], 0, t_max - 1)
    disc_b = _gather_1d_vpu(b_val, disc_t)
    disc_max = jnp.max(jnp.where(is_disc_rep, disc_b, jnp.float32(-1.0e30)), axis=1, keepdims=True)
    disc_w_un = jnp.where(
        is_disc_rep, jnp.exp((disc_b - disc_max) * jnp.float32(100.0)), jnp.float32(0.0)
    )
    disc_w_sum = jnp.sum(disc_w_un, axis=1, keepdims=True)
    disc_w = jnp.where(
        disc_w_sum > jnp.float32(0.0),
        disc_w_un / jnp.maximum(disc_w_sum, jnp.float32(1.0e-30)),
        jnp.float32(0.0),
    )
    disc_mask = disc_t[:, :, None] == jnp.arange(t_max, dtype=jnp.int32)[None, None, :]
    disc_w_t = jnp.sum(jnp.where(disc_mask, disc_w[:, :, None], jnp.float32(0.0)), axis=1)

    # chosen_v[b, ai]: temp-0.01 softmax(B) over [rep_first_t, rep_first_t + rep_cnt_t)
    rep_first_t = _gather_1d_vpu(action_col[:, :, 1], safe_rep)
    rep_cnt_t = _gather_1d_vpu(action_col[:, :, 2], safe_rep)
    t_idx = jnp.arange(t_max, dtype=jnp.int32)[None, None, :]
    in_span = (t_idx >= rep_first_t[:, :, None]) & (t_idx < (rep_first_t + rep_cnt_t)[:, :, None])
    span_b = b_val[:, None, :]
    span_max = jnp.max(jnp.where(in_span, span_b, jnp.float32(-1.0e30)), axis=-1, keepdims=True)
    span_w_un = jnp.where(
        in_span, jnp.exp((span_b - span_max) * jnp.float32(100.0)), jnp.float32(0.0)
    )
    span_w_sum = jnp.sum(span_w_un, axis=-1, keepdims=True)
    span_w = jnp.where(
        span_w_sum > jnp.float32(0.0),
        span_w_un / jnp.maximum(span_w_sum, jnp.float32(1.0e-30)),
        jnp.float32(0.0),
    )

    # base_norm[b, ai]: RMSNorm(z[base_t]) for RIICHI/CALL/RON (role in {1, 2, 5}), else bar_norm
    base_ai = action_col[:, :, 4]
    base_valid = (base_ai >= 0) & (base_ai < n_actions[:, None])
    safe_base_ai = jnp.clip(base_ai, 0, a_max - 1)
    base_rep = _gather_1d_vpu(rep, safe_base_ai)
    base_rep_valid = base_valid & (base_rep >= 0) & (base_rep < n_actions[:, None])
    safe_base_rep = jnp.clip(base_rep, 0, a_max - 1)
    base_t = jnp.clip(_gather_1d_vpu(action_col[:, :, 1], safe_base_rep), 0, t_max - 1)
    base_t_oh = jnp.where(
        base_rep_valid[:, :, None],
        jax.nn.one_hot(base_t, t_max, dtype=jnp.float32),
        jnp.float32(0.0),
    )

    # Fuse chosen_v, base_z, and bar contractions against shared cand_z [B, T, 256] into 1 GEMM.
    all_cand_w = jnp.concatenate([span_w, base_t_oh, disc_w_t[:, None, :]], axis=1)
    all_cand_z = lax.dot_general(
        all_cand_w,
        cand_z,
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        precision=head_prec,
    )
    chosen_v = all_cand_z[:, :a_max, :]
    base_z = all_cand_z[:, a_max : 2 * a_max, :]
    bar = all_cand_z[:, 2 * a_max, :]
    bar_norm = _rmsnorm(bar, params.g_norm)
    ch_norm = _rmsnorm(chosen_v, params.g_norm)
    base_z_norm = _rmsnorm(base_z, params.g_norm)
    use_base_z = (role == 1) | (role == 2) | (role == 5)
    b_norm = jnp.where(use_base_z[:, :, None], base_z_norm, bar_norm[:, None, :])

    st0 = jnp.broadcast_to(states[:, 0:1, :], (bsz, a_max, EPS_HIDDEN))
    is_gate_role = act_valid & (role >= 1) & (role <= 6)
    g_in = jnp.concatenate([ch_norm, b_norm, st0], axis=-1)
    g_in = jnp.where(is_gate_role[:, :, None], g_in, jnp.float32(0.0))
    g_hid = _linear(g_in, params.g_hid_w, params.g_hid_b, use_bf16=False, gemm_prec=head_prec)

    kind = jnp.clip(role - 1, 0, EPS_GATE_KINDS - 1)
    kind_oh = jax.nn.one_hot(kind, EPS_GATE_KINDS, dtype=jnp.float32)  # [B, A, 6]
    # Fuse per-kind exactProjection[kind] @ action_exact (60) + kindOffset[kind] (6) into 1 GEMM.
    ae_k = (action_exact[:, :, None, :] * kind_oh[:, :, :, None]).reshape(
        bsz, a_max, EPS_GATE_KINDS * 10
    )
    aux_in = jnp.concatenate([ae_k, kind_oh], axis=-1)
    aux_w = jnp.concatenate(
        [params.g_exact_proj_t.reshape(EPS_GATE_KINDS * 10, EPS_HIDDEN), params.g_kind_off],
        axis=0,
    )
    g_u = jax.nn.silu(g_hid + jnp.matmul(aux_in, aux_w, precision=head_prec))
    g_out_all = jnp.einsum("bac,kc->bak", g_u, params.g_out, precision=lax.Precision.HIGHEST)
    g_out_sel = jnp.sum(g_out_all * kind_oh, axis=-1)
    g_ex_all = jnp.einsum(
        "bai,ki->bak", action_exact, params.g_exact_out, precision=lax.Precision.HIGHEST
    )
    g_ex_sel = jnp.sum(g_ex_all * kind_oh, axis=-1)
    g_bias_sel = jnp.sum(kind_oh * params.g_out_bias, axis=-1)
    delta_val = jnp.where(
        is_gate_role,
        g_bias_sel + g_out_sel + g_ex_sel,
        jnp.float32(0.0),
    )

    # 8. Compose B/Delta scores + Greedy argmax with exact prior tiebreak
    rep_t0 = jnp.clip(rep_first_t, 0, t_max - 1)
    rep_b = _gather_1d_vpu(b_val, rep_t0)
    base_b = jnp.where(base_rep_valid, _gather_1d_vpu(b_val, base_t), jnp.float32(0.0))

    sc_pass1 = jnp.where(
        role == 0,
        rep_b,
        jnp.where(
            role == 1,
            base_b + delta_val,
            jnp.where((role == 2) | (role == 5), delta_val, jnp.float32(0.0)),
        ),
    )
    is_peak_cand = act_valid & ((role == 0) | (role == 1))
    has_peak = jnp.any(is_peak_cand, axis=1, keepdims=True)
    peak_raw = jnp.max(
        jnp.where(is_peak_cand, sc_pass1, jnp.float32(-1.0e30)), axis=1, keepdims=True
    )
    peak_val = jnp.where(has_peak, peak_raw, jnp.float32(0.0))

    is_turn_gate = (role == 3) | (role == 4) | (role == 6)
    scores_raw = jnp.where(is_turn_gate, peak_val + delta_val, sc_pass1)
    scores = jnp.where(act_valid, scores_raw, jnp.float32(-1.0e30))

    # Lexicographic argmax over (score, prior, -index) matching eps_compose_greedy_kernel
    max_sc = jnp.max(scores, axis=-1, keepdims=True)
    is_tied = act_valid & (scores == max_sc)
    tie_prior = jnp.where(is_tied, prior, jnp.float32(-jnp.inf))
    best_idx = jnp.argmax(tie_prior, axis=-1).astype(jnp.int32)
    return scores, best_idx


def get_epsilon_forward_jit(
    *,
    precision: str = "tf32",
    use_pallas: bool | None = None,
) -> Callable[[EpsilonPrismParams, Mapping[str, jax.Array]], tuple[jax.Array, jax.Array]]:
    """Return a cached `jax.jit`-compiled batched forward callable for a fixed precision."""
    key = precision.lower().strip()
    _ = _resolve_precision(key)
    cache_key = (key, use_pallas)
    fn = _JIT_CACHE.get(cache_key)
    if fn is None:
        fn = jax.jit(lambda p, b: epsilon_forward_batch(p, b, precision=key, use_pallas=use_pallas))
        _JIT_CACHE[cache_key] = fn
    return fn


def epsilon_forward_single(
    params: EpsilonPrismParams,
    row_dict: Mapping[str, Any],
    *,
    precision: str = "fp32",
    use_pallas: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Single-row forward pass matching `EpsilonPrismGpuEngine::forward_tokenized_row_sync`.

    Accepts unbatched `EpsilonTokenizedRowView`-shaped arrays (`round_cat [21]`, etc.) and returns
    `(scores [n_actions] float32, best_idx scalar int32)`.
    """
    rc = jnp.asarray(row_dict["round_cat"], dtype=jnp.int32)
    rs = jnp.asarray(row_dict["round_scalar"], dtype=jnp.float32).reshape(1, 1)
    sc = jnp.asarray(row_dict["seat_cat"], dtype=jnp.int32).reshape(1, 4, 21)
    ss = jnp.asarray(row_dict["seat_scalar"], dtype=jnp.float32).reshape(1, 4, 2)
    tc = jnp.asarray(row_dict["tile_cat"], dtype=jnp.int32).reshape(1, 34, 18)

    ec_raw = jnp.asarray(row_dict["event_cat"], dtype=jnp.int32)
    ne = int(row_dict["n_events"]) if "n_events" in row_dict else int(ec_raw.shape[0])
    ec = ec_raw.reshape(1, ne, 12) if ne > 0 else jnp.zeros((1, 0, 12), dtype=jnp.int32)
    es = (
        jnp.asarray(row_dict["event_scalar"], dtype=jnp.float32).reshape(1, ne, 1)
        if ne > 0
        else jnp.zeros((1, 0, 1), dtype=jnp.float32)
    )
    seq = EPS_FIXED + ne

    tcat_raw = jnp.asarray(row_dict["trans_cat"], dtype=jnp.int32)
    nt = int(row_dict["n_trans"]) if "n_trans" in row_dict else int(tcat_raw.shape[0])
    tcat = tcat_raw.reshape(1, nt, 18)
    tscl = jnp.asarray(row_dict["trans_scalar"], dtype=jnp.float32).reshape(1, nt, 6)
    tcode = jnp.asarray(row_dict["trans_code"], dtype=jnp.int32).reshape(1, nt, EPS_FIXED)
    dexact = jnp.asarray(row_dict["discard_exact"], dtype=jnp.float32).reshape(1, nt, 8)

    acol_raw = jnp.asarray(row_dict["action_col"], dtype=jnp.int32)
    na = int(row_dict["n_actions"]) if "n_actions" in row_dict else int(acol_raw.shape[0])
    acol = acol_raw.reshape(1, na, 6)
    aexact = jnp.asarray(row_dict["action_exact"], dtype=jnp.float32).reshape(1, na, 10)
    pr = jnp.asarray(row_dict["prior"], dtype=jnp.float32).reshape(1, na)

    batch: dict[str, jax.Array] = {
        "round_cat": rc.reshape(1, 21),
        "round_scalar": rs,
        "seat_cat": sc,
        "seat_scalar": ss,
        "tile_cat": tc,
        "event_cat": ec,
        "event_scalar": es,
        "n_events": jnp.array([ne], dtype=jnp.int32),
        "trans_cat": tcat,
        "trans_scalar": tscl,
        "trans_code": tcode,
        "discard_exact": dexact,
        "n_trans": jnp.array([nt], dtype=jnp.int32),
        "action_col": acol,
        "action_exact": aexact,
        "prior": pr,
        "n_actions": jnp.array([na], dtype=jnp.int32),
    }
    if "rel_attr" in row_dict:
        batch["rel_attr"] = jnp.asarray(row_dict["rel_attr"]).reshape(1, seq, 9)
    else:
        batch["rel_codes"] = jnp.asarray(row_dict["rel_codes"]).reshape(1, seq, seq, 2)
    scores, best_idx = epsilon_forward_batch(
        params, batch, precision=precision, use_pallas=use_pallas
    )
    return scores[0], best_idx[0]


# Compatibility aliases for Ext-Slice 4 (`eval_ext_tpu.py`) dispatcher lookup
load_epsilon_params = load_epsilon_v760_params
load_epsilon_weights = load_epsilon_v760_params
epsilon_prism_forward = epsilon_forward_batch

__all__ = [
    "EPS_ATTN_DIM",
    "EPS_CAND_CODES",
    "EPS_EXPECTED_PARAMS",
    "EPS_EXPECTED_TENSORS",
    "EPS_FFN",
    "EPS_FIXED",
    "EPS_GATE_KINDS",
    "EPS_HEADS",
    "EPS_HEAD_DIM",
    "EPS_HIDDEN",
    "EPS_MAX_ACTIONS",
    "EPS_MAX_EVENTS",
    "EPS_MAX_SEQ",
    "EPS_MAX_TRANS",
    "EpsilonPrismParams",
    "count_epsilon_params",
    "eps_pack_2d_spec",
    "epsilon_forward_batch",
    "epsilon_forward_single",
    "epsilon_prism_forward",
    "get_epsilon_forward_jit",
    "load_epsilon_params",
    "load_epsilon_v760_params",
    "load_epsilon_weights",
    "pack_eps_dict_to_2d",
]
