"""Weights, constants, and embedding metadata for Epsilon-Prism v760."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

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


# Compatibility aliases for Ext-Slice 4 (`eval_ext_tpu.py`) dispatcher lookup
load_epsilon_params = load_epsilon_v760_params
load_epsilon_weights = load_epsilon_v760_params
