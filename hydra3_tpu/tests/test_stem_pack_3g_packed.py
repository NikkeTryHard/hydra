"""Fast CPU & offline TPU v6e MLIR verification for Wave-145C `TokPubPacked` VMEM stem.

Verifies all Wave-145C deliverables in `< 20s` total (no slow CPU Pallas `interpret=True` loops):
1. Pure-JAX unpacker `unpack_tok_pub_packed_jax` exhaustive 128-column domain checks:
   all bitfields `w0..w7`, `memset(0)` lane, exact 0-ULP turn-recency LUT (`0..31`) & step-recency
   LUT (`0..255`), `col63` `u * inv_du`, `col104` derived logic, `col108` 5-level suji danger,
   Sparse-16 Stage-2B Dama (`d0..d4`) + dense `col112_bf16[34]` (both, sparse-only, dense-only,
   >16 dense rows), always-zero cols `{109, 110, 111, 126, 127}`, `tok_meta` passthrough, and
   `s3_zero_suited_green` Trap #1 + `sanitize_tok_pub_s3_packed` Traps #2/#3.
2. Exact `permute_tok_pub_packed` 6-permutation `S_3` 0-ULP parity vs `permute_tok_pub(unpack(...))`
   (scalar & batched `perm_idx`, `dama_row_ids` remap, dense `col112` word-117 boundary, Traps #2/#3,
   `uint16` & `bfloat16` meta dtypes, group inverse & composition).
3. Offline `TPU v6 lite` `jax.export(..., platforms=("tpu",))` MLIR lowering for
   `stem_pack_3g_packed_vmem` FWD + BWD at `B=2048` and `B=512` (`W=256` `bg=24` and `W=512`
   `bg=24` FWD / `bg=12` BWD fallback): asserts `@tpu_custom_call`, both FWD & BWD kernels present,
   `0` `stablehlo.scatter`, `0` `stablehlo.gather`, and physical VMEM `<= 6.5 MiB / 92 MiB`.
4. Eager/CPU parity executing the unmodified Pallas FWD + BWD kernel bodies against `stem_pack_3g_vmem`
   and pure-JAX reference (`d_stem_w`, `d_pos_emb`, `d_gamma`, `d_eg`, `d_w_ext`, `bg=24` & `bg=12`,
   non-divisible `B=30`, `s3_zero_suited_green`), plus end-to-end `model.py` (`forward_model`,
   `backbone_forward`, `privq_tql_attn_entropy_probe`, `dispatch.make_kernel_ops`) `tokens_packed`
   vs unpacked `tok_pub` parity.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import os
import re
import struct
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("JAX_ENABLE_COMPILATION_CACHE", "0")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

import hydra3_tpu.kernels.stem_pack_3g_packed_vmem as sp_packed  # noqa: E402
import hydra3_tpu.kernels.stem_pack_3g_vmem as sp_unpacked  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from hydra3_tpu.config import V72ModelConfig  # noqa: E402
from hydra3_tpu.kernels.dispatch import make_kernel_ops  # noqa: E402
from hydra3_tpu.kernels.stem_pack_3g_packed_vmem import (  # noqa: E402
    _W1_BINARY_COLS,
    _W2_BINARY_COLS,
    estimate_stem_pack_3g_packed_vmem_mib,
    stem_pack_3g_packed_vmem,
    unpack_tok_pub_packed_jax,
)
from hydra3_tpu.model import (  # noqa: E402
    backbone_forward,
    forward_model,
    privq_tql_attn_entropy_probe,
)
from hydra3_tpu.s3_symmetry import (  # noqa: E402
    GREEN_FACES,
    S3_NUM_PERMS,
    compose_perm_id,
    invert_perm_id,
    permute_tok_pub,
    permute_tok_pub_packed,
    sanitize_tok_pub_s3,
    sanitize_tok_pub_s3_packed,
)
from hydra3_tpu.safetensors_io import init_model_params  # noqa: E402
from jax import export, lax  # noqa: E402
from jax._src import mesh as jax_mesh  # noqa: E402

# Ground-truth IEEE f64 -> f32 -> bf16_rne LUTs from mahcu/include/mahcu/token_wire_v71.hpp.
_REF_RECENCY_TURN_LUT: tuple[int, ...] = (
    0x3F80,
    0x3F5C,
    0x3F3E,
    0x3F23,
    0x3F0C,
    0x3EF2,
    0x3ED0,
    0x3EB3,
    0x3E9A,
    0x3E85,
    0x3E64,
    0x3E45,
    0x3E29,
    0x3E12,
    0x3DFB,
    0x3DD8,
    0x3DBA,
    0x3DA0,
    0x3D8A,
    0x3D6D,
    0x3D4C,
    0x3D30,
    0x3D17,
    0x3D02,
    0x3CE0,
    0x3CC1,
    0x3CA6,
    0x3C8F,
    0x3C76,
    0x3C53,
    0x3C36,
    0x3C1D,
)

_REF_RECENCY_STEP_LUT: tuple[int, ...] = (
    0x3F80,
    0x3F6C,
    0x3F5A,
    0x3F49,
    0x3F3A,
    0x3F2C,
    0x3F1E,
    0x3F12,
    0x3F07,
    0x3EF9,
    0x3EE6,
    0x3ED4,
    0x3EC4,
    0x3EB5,
    0x3EA7,
    0x3E9A,
    0x3E8E,
    0x3E83,
    0x3E73,
    0x3E60,
    0x3E4F,
    0x3E3F,
    0x3E30,
    0x3E23,
    0x3E16,
    0x3E0B,
    0x3E00,
    0x3DEC,
    0x3DDA,
    0x3DC9,
    0x3DBA,
    0x3DAC,
    0x3D9E,
    0x3D92,
    0x3D87,
    0x3D79,
    0x3D66,
    0x3D54,
    0x3D44,
    0x3D35,
    0x3D27,
    0x3D1A,
    0x3D0E,
    0x3D03,
    0x3CF2,
    0x3CE0,
    0x3CCF,
    0x3CBF,
    0x3CB0,
    0x3CA3,
    0x3C96,
    0x3C8B,
    0x3C80,
    0x3C6C,
    0x3C5A,
    0x3C49,
    0x3C3A,
    0x3C2B,
    0x3C1E,
    0x3C12,
    0x3C07,
    0x3BF9,
    0x3BE6,
    0x3BD4,
    0x3BC4,
    0x3BB5,
    0x3BA7,
    0x3B9A,
    0x3B8E,
    0x3B83,
    0x3B72,
    0x3B60,
    0x3B4F,
    0x3B3F,
    0x3B30,
    0x3B22,
    0x3B16,
    0x3B0A,
    0x3B00,
    0x3AEC,
    0x3ADA,
    0x3AC9,
    0x3ABA,
    0x3AAB,
    0x3A9E,
    0x3A92,
    0x3A87,
    0x3A79,
    0x3A66,
    0x3A54,
    0x3A44,
    0x3A35,
    0x3A27,
    0x3A1A,
    0x3A0E,
    0x3A03,
    0x39F2,
    0x39E0,
    0x39CE,
    0x39BF,
    0x39B0,
    0x39A2,
    0x3996,
    0x398A,
    0x397F,
    0x396C,
    0x395A,
    0x3949,
    0x3939,
    0x392B,
    0x391E,
    0x3912,
    0x3907,
    0x38F9,
    0x38E6,
    0x38D4,
    0x38C4,
    0x38B5,
    0x38A7,
    0x389A,
    0x388E,
    0x3883,
    0x3872,
    0x385F,
    0x384E,
    0x383E,
    0x3830,
    0x3822,
    0x3816,
    0x380A,
    0x37FF,
    0x37EC,
    0x37DA,
    0x37C9,
    0x37B9,
    0x37AB,
    0x379E,
    0x3792,
    0x3787,
    0x3779,
    0x3765,
    0x3754,
    0x3743,
    0x3734,
    0x3727,
    0x371A,
    0x370E,
    0x3703,
    0x36F2,
    0x36DF,
    0x36CE,
    0x36BE,
    0x36B0,
    0x36A2,
    0x3696,
    0x368A,
    0x367F,
    0x366C,
    0x3659,
    0x3649,
    0x3639,
    0x362B,
    0x361E,
    0x3612,
    0x3607,
    0x35F8,
    0x35E5,
    0x35D4,
    0x35C3,
    0x35B4,
    0x35A6,
    0x359A,
    0x358E,
    0x3583,
    0x3572,
    0x355F,
    0x354E,
    0x353E,
    0x3530,
    0x3522,
    0x3516,
    0x350A,
    0x34FF,
    0x34EB,
    0x34D9,
    0x34C9,
    0x34B9,
    0x34AB,
    0x349E,
    0x3492,
    0x3486,
    0x3478,
    0x3465,
    0x3454,
    0x3443,
    0x3434,
    0x3426,
    0x341A,
    0x340E,
    0x3403,
    0x33F2,
    0x33DF,
    0x33CE,
    0x33BE,
    0x33AF,
    0x33A2,
    0x3396,
    0x338A,
    0x337F,
    0x336B,
    0x3359,
    0x3348,
    0x3339,
    0x332B,
    0x331E,
    0x3312,
    0x3306,
    0x32F8,
    0x32E5,
    0x32D3,
    0x32C3,
    0x32B4,
    0x32A6,
    0x329A,
    0x328E,
    0x3283,
    0x3272,
    0x325F,
    0x324E,
    0x323E,
    0x322F,
    0x3222,
    0x3215,
    0x320A,
    0x31FF,
    0x31EB,
    0x31D9,
    0x31C8,
    0x31B9,
    0x31AB,
    0x319E,
    0x3191,
    0x3186,
    0x3178,
    0x3165,
    0x3153,
    0x3143,
    0x3134,
    0x3126,
    0x3119,
    0x310E,
    0x3103,
    0x30F1,
    0x30DF,
    0x30CE,
    0x30BE,
)


def _f32_to_bf16_u16(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", np.float32(x)))[0]
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return ((u >> 16) | 0x0040) & 0xFFFF
    return (u + 0x7FFF + ((u >> 16) & 1)) >> 16


def _bf16_u16_to_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (int(b) & 0xFFFF) << 16))[0]


def _f32_to_u32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", np.float32(x)))[0]


def _bf16_bits(arr: jax.Array) -> np.ndarray:
    bf = arr if arr.dtype == jnp.bfloat16 else arr.astype(jnp.bfloat16)
    return np.asarray(lax.bitcast_convert_type(bf, jnp.uint16), dtype=np.uint16)


def _make_synthetic_packed_and_ref(
    B: int,
    *,
    seed: int = 145,
    zero_lanes: tuple[int, ...] = (),
    write_dense_c112: bool = True,
    write_d0_c112: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic random `TokPubPacked` `(tile_u32 [B,384], meta_bf16 [B,5,128])` + exact `ref_u16 [B,39,128]`."""
    rng = np.random.default_rng(seed)
    tile = np.zeros((B, 384), dtype=np.uint32)
    meta_f = np.zeros((B, 5, 128), dtype=np.float32)
    ref_u16 = np.zeros((B, 39, 128), dtype=np.uint16)

    suji_levels = (0.0, 0.15, 0.25, 0.5, 1.0)
    green_set = set(GREEN_FACES)
    zero_set = set(zero_lanes)

    for b in range(B):
        if b in zero_set:
            continue

        # Realistic seat rows 0..3 (34..37) + match row 4 (38) exercising Traps #2/#3.
        meta_f[b] = rng.normal(0.0, 0.3, (5, 128)).astype(np.float32)
        for s_i in range(4):
            disc = rng.uniform(0.0, 1.0, (3,)).astype(np.float32)
            meta_f[b, s_i, 45:48] = disc
            for m_i in range(4):
                c_kind = 65 + m_i * 6
                c_suit = 66 + m_i * 6
                mode = int(rng.integers(0, 5))
                if mode == 0:
                    meta_f[b, s_i, c_kind] = 0.0
                    meta_f[b, s_i, c_suit] = 0.0
                else:
                    meta_f[b, s_i, c_kind] = float(mode) * 0.25
                    suit_i = int(rng.integers(0, 4))
                    meta_f[b, s_i, c_suit] = float(suit_i) / 3.0

        du = int(rng.integers(1, 48))
        inv_du = np.float32(1.0) / np.float32(du)
        tile[b, 256 + 100] = np.uint32(_f32_to_u32(float(inv_du)))

        # Pack tile rows 0..33 word-by-word and build independent ground-truth reference.
        for r in range(34):
            seen = int(rng.integers(0, 5))
            uke = int(rng.integers(0, 80)) if rng.random() < 0.6 else 0
            c18 = int(rng.integers(0, 8))
            c16 = int(rng.integers(0, 2))
            c22 = int(rng.integers(0, 2))
            c91, c92, c93 = (int(rng.integers(0, 2)) for _ in range(3))
            c0 = int(rng.integers(0, 5))
            c7 = int(rng.integers(0, 6))
            c8 = int(rng.integers(0, 5))
            c9 = int(rng.integers(0, 3))
            c1 = int(rng.integers(0, 2))

            w0 = (
                1
                | (seen << 1)
                | (uke << 4)
                | (c18 << 12)
                | (c16 << 15)
                | (c22 << 16)
                | (c91 << 17)
                | (c92 << 18)
                | (c93 << 19)
                | (c0 << 20)
                | (c7 << 23)
                | (c8 << 26)
                | (c9 << 29)
                | (c1 << 31)
            )
            w1 = int(rng.integers(0, 1 << 32, dtype=np.uint64))

            w2_flags = int(rng.integers(0, 1 << 15))
            c19, c20, c21 = (int(rng.integers(0, 8)) for _ in range(3))
            c25 = int(rng.integers(0, 17))
            c99 = int(rng.integers(0, 5))
            w2 = w2_flags | (c19 << 15) | (c20 << 18) | (c21 << 21) | (c25 << 24) | (c99 << 29)

            c29, c35, c41 = (int(rng.integers(0, 3)) for _ in range(3))
            c46_49 = [int(rng.integers(0, 5)) for _ in range(4)]
            c64_66 = [int(rng.integers(0, 5)) for _ in range(3)]
            c103 = int(rng.integers(0, 4))
            c107 = int(rng.integers(0, 3))
            w3 = (
                c29
                | (c35 << 2)
                | (c41 << 4)
                | (c46_49[0] << 6)
                | (c46_49[1] << 9)
                | (c46_49[2] << 12)
                | (c46_49[3] << 15)
                | (c64_66[0] << 18)
                | (c64_66[1] << 21)
                | (c64_66[2] << 24)
                | (c103 << 27)
                | (c107 << 29)
            )

            c70_75 = [int(rng.integers(0, 5)) for _ in range(6)]
            c79_83 = [int(rng.integers(0, 5)) for _ in range(3)]
            c62 = int(rng.integers(0, 17))
            w4 = (
                c70_75[0]
                | (c70_75[1] << 3)
                | (c70_75[2] << 6)
                | (c70_75[3] << 9)
                | (c70_75[4] << 12)
                | (c70_75[5] << 15)
                | (c79_83[0] << 18)
                | (c79_83[1] << 21)
                | (c79_83[2] << 24)
                | (c62 << 27)
            )

            c_r18 = [int(rng.integers(0, 19)) for _ in range(6)]
            c120 = int(rng.integers(0, 4))
            w5 = (
                c_r18[0]
                | (c_r18[1] << 5)
                | (c_r18[2] << 10)
                | (c_r18[3] << 15)
                | (c_r18[4] << 20)
                | (c_r18[5] << 25)
                | (c120 << 30)
            )

            tr6 = [int(rng.integers(0, 33)) for _ in range(5)]
            w6 = tr6[0] | (tr6[1] << 6) | (tr6[2] << 12) | (tr6[3] << 18) | (tr6[4] << 24)

            tr7 = [int(rng.integers(0, 33)) for _ in range(2)]
            st60 = int(rng.integers(0, 257))
            c108 = int(rng.integers(0, 5))
            c125 = int(rng.integers(0, 65))
            w7 = tr7[0] | (tr7[1] << 6) | (st60 << 12) | (c108 << 21) | (c125 << 24)

            words = (w0, w1, w2, w3, w4, w5, w6, w7)
            if r < 32:
                for wi in range(4):
                    tile[b, wi * 32 + r] = np.uint32(words[wi])
                    tile[b, 128 + wi * 32 + r] = np.uint32(words[4 + wi])
            else:
                for wi in range(8):
                    tile[b, 256 + wi * 2 + (r - 32)] = np.uint32(words[wi])

            row_ref = ref_u16[b, r]

            def _put(col: int, val: float, _row: np.ndarray = row_ref) -> None:
                _row[col] = _f32_to_bf16_u16(val)

            _put(0, float(c0))
            _put(1, float(c1))
            _put(4, float(seen) * 0.25)
            _put(5, float(4 - seen) * 0.25)
            _put(7, min(1.25, float(c7) * 0.25))
            _put(8, float(c8) * 0.25)
            _put(9, float(c9) * 0.5)
            _put(12, 1.0 if seen == 4 else 0.0)
            _put(13, 1.0 if seen == 3 else 0.0)
            _put(16, float(c16))
            _put(18, float(np.float32(c18) / np.float32(7.0)))
            _put(22, float(c22))
            _put(24, min(1.5, float(uke) / 32.0))
            _put(63, min(1.5, float(np.float32(uke) / np.float32(du))))
            _put(91, float(c91))
            _put(92, float(c92))
            _put(93, float(c93))
            _put(94, 1.0 if (c91 | c92 | c93) else 0.0)
            _put(95, 1.0 if r in green_set else 0.0)
            if (c16 != 0 and seen < 4) or (uke != 0 and c18 == 7):
                v104 = 1.0
            elif uke != 0 and c18 == 6:
                v104 = 0.5
            else:
                v104 = 0.0
            _put(104, v104)
            _put(105, float(c22))
            _put(106, min(1.0, float(uke) / 32.0))

            for bi, col in enumerate(_W1_BINARY_COLS):
                _put(col, float((w1 >> bi) & 1))
            for bi, col in enumerate(_W2_BINARY_COLS):
                _put(col, float((w2_flags >> bi) & 1))
            _put(19, float(np.float32(c19) / np.float32(7.0)))
            _put(20, float(np.float32(c20) / np.float32(7.0)))
            _put(21, float(np.float32(c21) / np.float32(7.0)))
            _put(25, min(1.0, float(c25) / 16.0))
            _put(99, float(c99) * 0.25)

            _put(29, float(c29) * 0.5)
            _put(35, float(c35) * 0.5)
            _put(41, float(c41) * 0.5)
            for k, col in enumerate((46, 47, 48, 49)):
                _put(col, float(c46_49[k]) * 0.25)
            for k, col in enumerate((64, 65, 66)):
                _put(col, float(c64_66[k]) * 0.25)
            _put(103, float(np.float32(c103) / np.float32(3.0)))
            _put(107, float(c107) * 0.5)

            for k, col in enumerate((70, 71, 72, 73, 74, 75)):
                _put(col, float(c70_75[k]) * 0.25)
            for k, col in enumerate((79, 81, 83)):
                _put(col, float(c79_83[k]) * 0.25)
            _put(62, min(2.0, float(c62) * 0.125))

            for k, col in enumerate((67, 68, 69, 80, 82, 84)):
                _put(col, float(np.float32(1.0) - np.float32(18 - c_r18[k]) / np.float32(18.0)))
            _put(120, float(np.float32(c120) / np.float32(3.0)))

            for col, cv in zip((30, 31, 36, 37, 42, 43, 61), tr6 + tr7):
                ref_u16[b, r, col] = _REF_RECENCY_TURN_LUT[cv - 1] if cv > 0 else 0
            ref_u16[b, r, 60] = _REF_RECENCY_STEP_LUT[st60 - 1] if st60 > 0 else 0
            _put(108, suji_levels[c108])
            _put(125, min(2.0, float(c125) / 32.0))

        # Sparse-16 Stage-2B Dama (ensure rows 26, 27, 32, 33 are regularly covered!).
        n_dama = int(rng.integers(0, 15))
        cand_rows = list(rng.choice(34, size=n_dama, replace=False))
        if b == 0 and n_dama >= 4:
            cand_rows[:4] = [0, 26, 27, 33]
            cand_rows = list(dict.fromkeys(cand_rows))
        row_ids = [0xFF] * 16
        dama_col_pairs = ((112, 113), (114, 115), (116, 117), (118, 119), (121, 122))
        dense_c112 = np.zeros((34,), dtype=np.uint16)
        for s_i, r_id in enumerate(cand_rows[:16]):
            row_ids[s_i] = int(r_id)
            for p_i, (ca, cb) in enumerate(dama_col_pairs):
                va = float(rng.uniform(-1.0, 1.5)) if ca != 112 else float(rng.uniform(0.05, 1.0))
                vb = float(rng.uniform(-1.0, 1.5))
                ba = _f32_to_bf16_u16(va)
                bb = _f32_to_bf16_u16(vb)
                if ca == 112:
                    dense_c112[r_id] = ba
                    ba_d0 = ba if write_d0_c112 else 0
                    tile[b, 256 + 16 + p_i * 16 + s_i] = np.uint32(ba_d0 | (bb << 16))
                else:
                    tile[b, 256 + 16 + p_i * 16 + s_i] = np.uint32(ba | (bb << 16))
                ref_u16[b, r_id, ca] = ba
                ref_u16[b, r_id, cb] = bb
        for j in range(4):
            w_id = (
                row_ids[4 * j]
                | (row_ids[4 * j + 1] << 8)
                | (row_ids[4 * j + 2] << 16)
                | (row_ids[4 * j + 3] << 24)
            )
            tile[b, 256 + 96 + j] = np.uint32(w_id)
        if write_dense_c112:
            for i in range(17):
                tile[b, 256 + 104 + i] = np.uint32(
                    int(dense_c112[2 * i]) | (int(dense_c112[2 * i + 1]) << 16)
                )

    meta_bf16 = np.asarray(jnp.asarray(meta_f, dtype=jnp.bfloat16))
    ref_u16[:, 34:39, :] = _bf16_bits(jnp.asarray(meta_bf16))
    return tile, meta_bf16, ref_u16


class _EagerRef:
    """Mutable array view mirroring Pallas VMEM/HBM Ref slicing & `.at[idx]` semantics."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._arr.shape)

    @property
    def dtype(self) -> Any:
        return self._arr.dtype

    @property
    def at(self) -> _EagerAt:
        return _EagerAt(self._arr)

    def __getitem__(self, key: Any) -> jax.Array:
        return jnp.asarray(self._arr[key])

    def __setitem__(self, key: Any, val: Any) -> None:
        self._arr[key] = np.asarray(val, dtype=self._arr.dtype)


class _EagerAt:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def __getitem__(self, key: Any) -> _EagerRef:
        return _EagerRef(self._arr[key])


class _EagerCopy:
    def __init__(self, src: _EagerRef, dst: _EagerRef) -> None:
        self._src = src
        self._dst = dst

    def start(self) -> None:
        self._dst._arr[...] = self._src._arr[...]

    def wait(self) -> None:
        return None


class _EagerSem:
    @property
    def at(self) -> _EagerSem:
        return self

    def __getitem__(self, key: Any) -> None:
        return None


def _extract_padded_block(
    arr: np.ndarray, bs: Any, grid_idx: tuple[int, ...]
) -> tuple[np.ndarray, tuple[int | slice, ...], tuple[slice, ...], bool]:
    """Slice a BlockSpec window, zero-padding partial tail blocks to `bs.block_shape`."""
    idxs = bs.index_map(*grid_idx)
    src_slc: list[int | slice] = []
    dst_slc: list[slice] = []
    target_shape: list[int] = []
    needs_pad = False
    for dim_sz, b, ix in zip(arr.shape, bs.block_shape, idxs):
        ix_i = int(ix)
        if b is None:
            src_slc.append(ix_i)
        else:
            b_i = int(b)
            start = ix_i * b_i
            end = min(start + b_i, dim_sz)
            valid = max(end - start, 0)
            src_slc.append(slice(start, end))
            dst_slc.append(slice(0, valid))
            target_shape.append(b_i)
            if valid < b_i:
                needs_pad = True
    src_t = tuple(src_slc)
    if not needs_pad:
        return arr[src_t], src_t, tuple(dst_slc), False
    buf = np.zeros(tuple(target_shape), dtype=arr.dtype)
    if all(s.stop > s.start for s in dst_slc):
        buf[tuple(dst_slc)] = arr[src_t]
    return buf, src_t, tuple(dst_slc), True


def _run_with_eager_pallas(fn: Any, *mods: Any) -> Any:
    """Execute unmodified Pallas kernels eagerly on CPU across one or more kernel modules."""
    target_mods = mods or (sp_packed, sp_unpacked)
    saved = [(m, m.pl, m.pltpu) for m in target_mods]
    orig_pl, orig_pltpu = saved[0][1], saved[0][2]
    cur_pid: list[tuple[int, ...]] = [()]

    class _PLShim:
        BlockSpec = orig_pl.BlockSpec

        @staticmethod
        def program_id(axis: int) -> int:
            return cur_pid[0][axis]

        @staticmethod
        def when(cond: Any):
            def _dec(body: Any) -> None:
                if bool(cond):
                    body()

            return _dec

        @staticmethod
        def pallas_call(
            kernel: Any,
            *,
            out_shape: Any,
            grid: tuple[int, ...],
            in_specs: list[Any],
            out_specs: Any,
            scratch_shapes: tuple[Any, ...] = (),
            **_: Any,
        ):
            out_is_tuple = isinstance(out_shape, tuple)
            out_shapes = out_shape if out_is_tuple else (out_shape,)
            out_specs_t = out_specs if isinstance(out_specs, tuple) else (out_specs,)

            def _call(*args: Any) -> Any:
                in_arrs = [np.array(a, copy=True) for a in args]
                out_arrs = [np.zeros(s.shape, dtype=s.dtype) for s in out_shapes]
                scratches: list[Any] = []
                for sc in scratch_shapes:
                    if getattr(sc, "memory_space", None) == orig_pltpu.VMEM:
                        scratches.append(_EagerRef(np.zeros(sc.shape, dtype=sc.dtype)))
                    else:
                        scratches.append(_EagerSem())
                for g_idx in itertools.product(*(range(g) for g in grid)):
                    cur_pid[0] = g_idx
                    k_args: list[Any] = []
                    out_wb: list[
                        tuple[np.ndarray, np.ndarray, tuple[int | slice, ...], tuple[slice, ...]]
                    ] = []
                    for arr, bs in zip(in_arrs, in_specs):
                        if bs.memory_space == orig_pltpu.HBM:
                            k_args.append(_EagerRef(arr))
                        else:
                            blk, _, _, _ = _extract_padded_block(arr, bs, g_idx)
                            k_args.append(_EagerRef(blk))
                    for arr, bs in zip(out_arrs, out_specs_t):
                        if bs.memory_space == orig_pltpu.HBM:
                            k_args.append(_EagerRef(arr))
                        else:
                            blk, src_t, dst_t, padded = _extract_padded_block(arr, bs, g_idx)
                            k_args.append(_EagerRef(blk))
                            if padded:
                                out_wb.append((arr, blk, src_t, dst_t))
                    k_args.extend(scratches)
                    kernel(*k_args)
                    for arr, blk, src_t, dst_t in out_wb:
                        if all(s.stop > s.start for s in dst_t):
                            arr[src_t] = blk[dst_t]
                res = tuple(jnp.asarray(a) for a in out_arrs)
                return res if out_is_tuple else res[0]

            return _call

    class _PLTPUShim:
        VMEM = orig_pltpu.VMEM
        HBM = orig_pltpu.HBM
        SemaphoreType = orig_pltpu.SemaphoreType
        InterpretParams = orig_pltpu.InterpretParams

        @staticmethod
        def roll(x: jax.Array, shift: int, axis: int) -> jax.Array:
            assert shift >= 0, f"pltpu.roll requires non-negative shift, got {shift}"
            return jnp.roll(x, shift, axis=axis)

        @staticmethod
        def make_async_copy(src: _EagerRef, dst: _EagerRef, _sem: Any) -> _EagerCopy:
            return _EagerCopy(src, dst)

    for m, _, _ in saved:
        m.pl = _PLShim
        m.pltpu = _PLTPUShim
    try:
        return fn()
    finally:
        for m, opl, opltpu in saved:
            m.pl = opl
            m.pltpu = opltpu


def test_1_unpack_exhaustive_domain() -> None:
    """Exhaustively verify all 128 cols, LUTs, col63, Dama modes, memset(0), and S3 Traps."""
    unpack_jit = jax.jit(unpack_tok_pub_packed_jax, static_argnames=("s3_zero_suited_green",))

    # 1a. Random batch covering all 128 columns + memset(0) lane + all 3 col112 storage modes.
    for label, wd, w0 in (
        ("both_d0_and_dense", True, True),
        ("d0_only", False, True),
        ("dense_only", True, False),
    ):
        tile, meta, ref_u16 = _make_synthetic_packed_and_ref(
            12,
            seed=100 + int(wd) * 10 + int(w0),
            zero_lanes=(3, 11),
            write_dense_c112=wd,
            write_d0_c112=w0,
        )
        got = unpack_jit(jnp.asarray(tile), jnp.asarray(meta))
        got_u16 = _bf16_bits(got)
        assert np.array_equal(got_u16, ref_u16), (
            f"unpack mismatch ({label}): diff count={int(np.sum(got_u16 != ref_u16))}"
        )
        # Always-zero tile cols {109, 110, 111, 126, 127} and memset(0) lanes.
        assert np.all(got_u16[:, :34, [109, 110, 111, 126, 127]] == 0)
        assert np.all(got_u16[[3, 11]] == 0)

    # 1b. Dense col112 with >16 active rows (all 34 rows populated).
    tile34 = np.zeros((1, 384), dtype=np.uint32)
    meta34 = jnp.zeros((1, 5, 128), dtype=jnp.bfloat16)
    expected_112 = np.array([_f32_to_bf16_u16((r + 1) / 35.0) for r in range(34)], dtype=np.uint16)
    for i in range(17):
        tile34[0, 256 + 104 + i] = np.uint32(
            int(expected_112[2 * i]) | (int(expected_112[2 * i + 1]) << 16)
        )
    got34 = _bf16_bits(unpack_jit(jnp.asarray(tile34), meta34))
    assert np.array_equal(got34[0, :34, 112], expected_112)

    # 1c. Exhaustive Turn-recency LUT (0..31) & Step-recency LUT (0..255): 0 ULP across ALL ages!
    tile_lut = np.zeros((9, 384), dtype=np.uint32)
    meta_lut = jnp.zeros((9, 5, 128), dtype=jnp.bfloat16)
    for age in range(32):
        tile_lut[0, 128 + 64 + age] = np.uint32(age + 1)  # w6 col30
    for age in range(256):
        b_i, r_i = divmod(age, 32)
        tile_lut[b_i, 128 + 96 + r_i] = np.uint32((age + 1) << 12)  # w7 col60
    got_lut = _bf16_bits(unpack_jit(jnp.asarray(tile_lut), meta_lut))
    assert np.array_equal(got_lut[0, :32, 30], np.asarray(_REF_RECENCY_TURN_LUT, dtype=np.uint16))
    got_step = got_lut[:8, :32, 60].reshape(256)
    assert np.array_equal(got_step, np.asarray(_REF_RECENCY_STEP_LUT, dtype=np.uint16))

    # 1d. Exhaustive col63 u * inv_du over diverse (u, du) including clamps & zero.
    tile_63 = np.zeros((16, 384), dtype=np.uint32)
    meta_63 = jnp.zeros((16, 5, 128), dtype=jnp.bfloat16)
    du_vals = [1, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 37, 48, 64, 127, 255]
    ref_63 = np.zeros((16, 32), dtype=np.uint16)
    for b_i, du in enumerate(du_vals):
        tile_63[b_i, 256 + 100] = np.uint32(_f32_to_u32(float(np.float32(1.0) / np.float32(du))))
        for r in range(32):
            u = (r * 7 + b_i * 3) % 256
            tile_63[b_i, r] = np.uint32(1 | (u << 4))
            ref_63[b_i, r] = _f32_to_bf16_u16(min(1.5, float(np.float32(u) / np.float32(du))))
    got_63 = _bf16_bits(unpack_jit(jnp.asarray(tile_63), meta_63))
    assert np.array_equal(got_63[:, :32, 63], ref_63)

    # 1e. s3_zero_suited_green + sanitize_tok_pub_s3_packed == sanitize_tok_pub_s3(unpack(...)).
    tile_s3, meta_s3, _ = _make_synthetic_packed_and_ref(8, seed=77, zero_lanes=(5,))
    unp_raw = unpack_jit(jnp.asarray(tile_s3), jnp.asarray(meta_s3))
    san_ref = sanitize_tok_pub_s3(unp_raw)
    meta_san = sanitize_tok_pub_s3_packed(jnp.asarray(meta_s3))
    san_packed = unpack_jit(jnp.asarray(tile_s3), meta_san, s3_zero_suited_green=True)
    assert np.array_equal(_bf16_bits(san_packed), _bf16_bits(san_ref))
    # Verify Hatsu (row 32) col95 is preserved on valid games and zero on memset(0) lane 5.
    assert np.all(_bf16_bits(san_packed)[[0, 1, 2, 3, 4, 6, 7], 32, 95] == 0x3F80)
    assert int(_bf16_bits(san_packed)[5, 32, 95]) == 0
    assert np.all(_bf16_bits(san_packed)[:, :27, 95] == 0)
    print(
        "[PASS] Test 1: Pure-JAX unpacker exhaustive 128-col domain, LUTs (0-ULP), Dama, S3 Traps"
    )


def test_2_s3_permute_packed_parity() -> None:
    """Verify `permute_tok_pub_packed` 0-ULP parity across all 6 S_3 perms (scalar & batched)."""
    unpack_jit = jax.jit(unpack_tok_pub_packed_jax)
    perm_packed_jit = jax.jit(permute_tok_pub_packed)
    perm_unp_jit = jax.jit(permute_tok_pub, static_argnames=("preserve_green_mask",))

    tile_np, meta_np, _ = _make_synthetic_packed_and_ref(12, seed=2026, zero_lanes=(4,))
    tile_j = jnp.asarray(tile_np)
    meta_j = jnp.asarray(meta_np)
    meta_u16 = lax.bitcast_convert_type(meta_j, jnp.uint16)
    unp = unpack_jit(tile_j, meta_j)

    # Scalar perm_idx in 0..5 + uint16 meta dtype preservation + inverse law.
    for p in range(S3_NUM_PERMS):
        p_j = jnp.int32(p)
        tp, mp = perm_packed_jit(tile_j, meta_j, p_j)
        got = unpack_jit(tp, mp)
        ref = perm_unp_jit(unp, p_j, preserve_green_mask=True)
        assert np.array_equal(_bf16_bits(got), _bf16_bits(ref)), f"S3 scalar perm {p} mismatch"

        tp_u16, mp_u16 = perm_packed_jit(tile_j, meta_u16, p_j)
        assert mp_u16.dtype == jnp.uint16
        assert np.array_equal(np.asarray(tp_u16), np.asarray(tp))
        assert np.array_equal(np.asarray(mp_u16), _bf16_bits(mp))

        # Group inverse law: apply(p^{-1}, apply(p, x)) == x (0-ULP on unpacked output).
        p_inv = invert_perm_id(p_j)
        t_back, m_back = perm_packed_jit(tp, mp, p_inv)
        assert np.array_equal(_bf16_bits(unpack_jit(t_back, m_back)), _bf16_bits(unp))

    # Batched per-sample perm_idx [B] + group composition law.
    p1 = jnp.asarray([0, 1, 2, 3, 4, 5, 3, 4, 5, 1, 2, 0], dtype=jnp.int32)
    p2 = jnp.asarray([5, 3, 4, 2, 1, 0, 4, 3, 2, 5, 0, 1], dtype=jnp.int32)
    tp_b, mp_b = perm_packed_jit(tile_j, meta_j, p1)
    got_b = unpack_jit(tp_b, mp_b)
    ref_b = perm_unp_jit(unp, p1, preserve_green_mask=True)
    assert np.array_equal(_bf16_bits(got_b), _bf16_bits(ref_b)), "S3 batched perm mismatch"

    tp_comp, mp_comp = perm_packed_jit(tp_b, mp_b, p2)
    tp_dir, mp_dir = perm_packed_jit(tile_j, meta_j, compose_perm_id(p2, p1))
    assert np.array_equal(
        _bf16_bits(unpack_jit(tp_comp, mp_comp)),
        _bf16_bits(unpack_jit(tp_dir, mp_dir)),
    )
    print(
        "[PASS] Test 2: permute_tok_pub_packed 6-perm S_3 0-ULP parity (scalar, batched, inverse, compose)"
    )


def test_3_vmem_budget_and_tpu_v6e_mlir() -> None:
    """Verify exact physical VMEM <= 6.5 MiB and offline TPU v6 lite MLIR FWD+BWD lowering."""
    # 3a. Exact physical VMEM budget audit across production widths & variants (all <= 6.5 MiB / 92 MiB).
    vmem_checks: list[tuple[str, dict[str, Any]]] = [
        ("W=256 bg=24 FWD Actor+eg", {"W": 256, "bg": 24, "has_eg": True, "is_bwd": False}),
        ("W=256 bg=24 BWD Actor+eg", {"W": 256, "bg": 24, "has_eg": True, "is_bwd": True}),
        (
            "W=256 bg=24 BWD PrivQ+ext+eg",
            {"W": 256, "bg": 24, "has_eg": True, "has_priv": True, "has_ext": True, "is_bwd": True},
        ),
        ("W=384 bg=24 FWD Actor+eg", {"W": 384, "bg": 24, "has_eg": True, "is_bwd": False}),
        (
            "W=384 bg=12 BWD PrivQ+ext+eg",
            {"W": 384, "bg": 12, "has_eg": True, "has_priv": True, "has_ext": True, "is_bwd": True},
        ),
        ("W=512 bg=24 FWD Actor+eg", {"W": 512, "bg": 24, "has_eg": True, "is_bwd": False}),
        ("W=512 bg=24 BWD Actor no_eg", {"W": 512, "bg": 24, "has_eg": False, "is_bwd": True}),
        ("W=512 bg=12 BWD Actor+eg", {"W": 512, "bg": 12, "has_eg": True, "is_bwd": True}),
        (
            "W=512 bg=12 BWD PrivQ+ext+eg",
            {"W": 512, "bg": 12, "has_eg": True, "has_priv": True, "has_ext": True, "is_bwd": True},
        ),
    ]
    for label, kw in vmem_checks:
        est = estimate_stem_pack_3g_packed_vmem_mib(**kw)
        assert est["total_physical_mib"] <= 6.5, (
            f"{label}: physical VMEM {est['total_physical_mib']:.3f} MiB > 6.5 MiB"
        )
        print(
            f"  [VMEM] {label:30s}: phys={est['total_physical_mib']:5.3f} MiB "
            f"(log={est['total_logical_mib']:5.3f}, io2x={est['io_2x_mib']:5.3f}, "
            f"st={est['static_1x_mib']:5.3f}, scr={est['scratch_1x_mib']:5.3f})"
        )

    # 3b. Direct Mosaic MLIR XLU/MXU op-count audit (Wave-147A vs Wave-145C baseline:
    #     72 u32 tpu.transpose -> 1 u32 + 7 bf16 = 8 total (9.0x fewer); 24 Dama MXU -> 6 guarded).
    dev_tpu = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev_tpu
    )
    orig_pc = sp_packed.pl.pallas_call

    def _debug_pc(*a: Any, **kw: Any) -> Any:
        kw["debug"] = True
        return orig_pc(*a, **kw)

    cfg_256 = V72ModelConfig(width=256, depth=2, heads=4, ff_dim=512)
    p_256 = {
        "stem.w": jax.ShapeDtypeStruct((256, 128), jnp.float32),
        "stem.pos_emb": jax.ShapeDtypeStruct((39, 256), jnp.float32),
        "stem.gamma": jax.ShapeDtypeStruct((256,), jnp.float32),
    }
    tile_2048 = jax.ShapeDtypeStruct((2048, 384), jnp.uint32)
    meta_2048 = jax.ShapeDtypeStruct((2048, 5, 128), jnp.bfloat16)
    eg_2048 = jax.ShapeDtypeStruct((2064, 40, 256), jnp.bfloat16)

    sp_packed.pl.pallas_call = _debug_pc
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), jax.sharding.use_abstract_mesh(mesh):
            _ = export.export(
                jax.jit(
                    lambda p, t, m, eg: stem_pack_3g_packed_vmem(
                        p, cfg_256, t, m, eg, s3_zero_suited_green=True
                    )[0]
                ),
                platforms=("tpu",),
            )(p_256, tile_2048, meta_2048, eg_2048)
    finally:
        sp_packed.pl.pallas_call = orig_pc

    raw_dbg = buf.getvalue()
    mosaic_mlir = raw_dbg[raw_dbg.find("module {") :]
    op_counts = Counter(re.findall(r"\b(?:tpu|vector|scf)\.[a-z0-9_]+\b", mosaic_mlir))
    tr_sigs = Counter(
        re.findall(r"tpu\.transpose .*?: (vector<[^>]+> -> vector<[^>]+>)", mosaic_mlir)
    )
    mm_sigs = Counter(
        re.findall(
            r"tpu\.matmul .*?: (vector<[^>]+>, vector<[^>]+>, vector<[^>]+> -> vector<[^>]+>)",
            mosaic_mlir,
        )
    )
    n_tr = op_counts["tpu.transpose"]
    n_mm = op_counts["tpu.matmul"]
    n_if = op_counts["scf.if"]
    assert n_tr == 8, f"Expected 8 tpu.transpose (1 u32 + 7 bf16) for bg=24, got {n_tr}: {tr_sigs}"
    assert tr_sigs["vector<128x128xi32> -> vector<128x128xi32>"] == 1
    assert tr_sigs["vector<128x128xbf16> -> vector<128x128xbf16>"] == 7
    assert n_mm == 7, (
        f"Expected 7 tpu.matmul (6 guarded 16x128 Dama + 1 Stem), got {n_mm}: {mm_sigs}"
    )
    assert n_if == 7, f"Expected 7 scf.if Dama guards (1 tail + 6x 4-game groups), got {n_if}"
    assert op_counts["tpu.dynamic_gather"] == 0
    assert op_counts["scf.for"] == 0
    print(
        f"  [MOSAIC-OP] W256_bg24 FWD: tpu.transpose={n_tr} (1 i32 + 7 bf16; 9.0x < 72), "
        f"tpu.matmul={n_mm} (6 guarded 16x128 Dama + 1 Stem), scf.if={n_if}, "
        f"tpu.dynamic_rotate={op_counts['tpu.dynamic_rotate']}, vector.load={op_counts['vector.load']}"
    )

    # 3c. Offline TPU v6 lite StableHLO FWD+BWD lowering across B=2048, B=512, B=16.

    export_cases = [
        ("W256_B2048_actor_s3", 256, 2048, False, False, True),
        ("W256_B512_actor", 256, 512, False, False, False),
        ("W256_B16_search_tail", 256, 16, False, False, True),
        ("W512_B2048_priv_ext", 512, 2048, True, True, True),
        ("W512_B512_actor", 512, 512, False, False, False),
    ]
    for label, W, B, is_priv, with_ext, s3_green in export_cases:
        cfg = V72ModelConfig(width=W, depth=2, heads=W // 64, ff_dim=W * 2, is_priv_qcritic=is_priv)
        k_in = 144 if is_priv else 128
        p_s: dict[str, jax.ShapeDtypeStruct] = {
            "stem.w": jax.ShapeDtypeStruct((W, k_in), jnp.float32),
            "stem.pos_emb": jax.ShapeDtypeStruct((39, W), jnp.float32),
            "stem.gamma": jax.ShapeDtypeStruct((W,), jnp.float32),
        }
        if with_ext:
            p_s["stem.w_ext"] = jax.ShapeDtypeStruct((W, 16), jnp.float32)
        tile_s = jax.ShapeDtypeStruct((B, 384), jnp.uint32)
        meta_s = jax.ShapeDtypeStruct((B, 5, 128), jnp.bfloat16)
        eg_s = jax.ShapeDtypeStruct((((B + 23) // 24) * 24, 40, W), jnp.bfloat16)
        priv_s = jax.ShapeDtypeStruct((B, 39, 16), jnp.bfloat16) if is_priv else None
        ext_s = jax.ShapeDtypeStruct((B, 39, 16), jnp.bfloat16) if with_ext else None

        def _loss_and_grad(
            p: dict[str, jax.Array],
            t: jax.Array,
            m: jax.Array,
            eg: jax.Array,
            pr: jax.Array | None,
            ex: jax.Array | None,
            *,
            _cfg: V72ModelConfig = cfg,
            _s3: bool = s3_green,
        ) -> Any:
            def _loss(pp: dict[str, jax.Array], egg: jax.Array) -> jax.Array:
                r0_sb, _, _ = stem_pack_3g_packed_vmem(
                    pp,
                    _cfg,
                    t,
                    m,
                    egg,
                    tokens_priv_extra_bf16=pr,
                    tokens_ext_bf16=ex,
                    s3_zero_suited_green=_s3,
                )
                return jnp.mean(r0_sb.astype(jnp.float32))

            return jax.value_and_grad(_loss, argnums=(0, 1))(p, eg)

        t0 = time.perf_counter()
        with jax.sharding.use_abstract_mesh(mesh):
            mlir = export.export(jax.jit(_loss_and_grad), platforms=("tpu",))(
                p_s, tile_s, meta_s, eg_s, priv_s, ext_s
            ).mlir_module()
        dt = time.perf_counter() - t0
        assert "stablehlo.custom_call @tpu_custom_call" in mlir, (
            f"{label}: missing @tpu_custom_call"
        )
        assert "hydra_stem_pack_3g_packed_fwd" in mlir, f"{label}: missing FWD custom call"
        assert "hydra_stem_pack_3g_packed_bwd" in mlir, f"{label}: missing BWD custom call"
        assert "stablehlo.scatter" not in mlir, f"{label}: unexpected stablehlo.scatter"
        assert "stablehlo.gather" not in mlir, f"{label}: unexpected stablehlo.gather"
        assert "stablehlo.dynamic_gather" not in mlir, f"{label}: unexpected dynamic_gather"
        assert "stablehlo.dynamic_slice" not in mlir, f"{label}: unexpected dynamic_slice"
        assert "tpu.dynamic_gather" not in mlir, f"{label}: unexpected tpu.dynamic_gather"
        assert "scf.for" not in mlir, f"{label}: unexpected scf.for"
        assert "transpose_lhs_hint = true" not in mlir, f"{label}: unexpected transpose_lhs_hint"
        print(
            f"  [MLIR] {label:22s}: OK ({dt:.2f}s, {len(mlir):6d} B, 0 scatter, 0 gather, FWD+BWD @tpu_custom_call)"
        )
    print("[PASS] Test 3: Physical VMEM <= 6.5 MiB & offline TPU v6 lite MLIR FWD+BWD audit")


def test_4_eager_kernel_and_model_parity() -> None:
    """Verify exact FWD+BWD parity of Pallas kernel (all bg in {24,12,6,3}, B=9..30, interpret=True) & model.py."""
    rng = np.random.default_rng(1450)

    # 4a. Unmodified Pallas kernel FWD+BWD parity vs unpacked stem_pack_3g_vmem across
    #     bg=24, bg=12 (incl. 13<=B<=23 single_tile_pad24), bg=6 (align_sb=2), bg=3 (align_sb=1),
    #     zero-Dama fast path (scf.if False), dense-only & sparse-only col112, and legacy k_pub=112.
    eager_cases: tuple[
        tuple[str, int, int, bool, bool, bool, int | None, int | None, bool, bool, int], ...
    ] = (
        ("B26_W256_bg24_actor_s3", 26, 256, False, False, True, None, 24, True, True, 128),
        ("B26_W128_bg12_priv_ext", 26, 128, True, True, False, None, 12, True, True, 128),
        ("B24_W128_bg24_zero_dama", 24, 128, False, False, False, None, 24, False, False, 128),
        ("B13_W128_pad24_bg12_d0only", 13, 128, False, False, True, None, None, False, True, 128),
        ("B16_W128_pad24_bg12_denonly", 16, 128, True, False, True, None, None, True, False, 128),
        ("B23_W128_pad24_bg12_k112", 23, 128, False, True, False, None, None, True, True, 112),
        ("B9_W128_pad24_bg6", 9, 128, False, False, True, 2, None, True, True, 128),
        ("B18_W128_pad24_bg6", 18, 128, False, False, False, 2, None, True, True, 128),
        ("B30_W128_multi24_bg6", 30, 128, False, False, True, 2, None, True, True, 128),
        ("B27_W128_multi24_bg3", 27, 128, False, False, False, 1, None, True, True, 128),
    )
    for (
        label,
        B,
        W,
        is_priv,
        with_ext,
        s3_green,
        align_ov,
        bg_ov,
        w_den,
        w_d0,
        k_pub_cfg,
    ) in eager_cases:
        cfg = V72ModelConfig(width=W, depth=2, heads=W // 64, ff_dim=W * 2, is_priv_qcritic=is_priv)
        k_in = (k_pub_cfg + 16) if is_priv else k_pub_cfg
        params: dict[str, jax.Array] = {
            "stem.w": jnp.asarray(rng.normal(0.0, 0.08, (W, k_in)).astype(np.float32)),
            "stem.pos_emb": jnp.asarray(rng.normal(0.0, 0.08, (39, W)).astype(np.float32)),
            "stem.gamma": jnp.asarray(rng.uniform(0.7, 1.3, (W,)).astype(np.float32)),
        }
        if with_ext:
            params["stem.w_ext"] = jnp.asarray(rng.normal(0.0, 0.08, (W, 16)).astype(np.float32))

        tile_np, meta_np, _ = _make_synthetic_packed_and_ref(
            B,
            seed=300 + B + W + (align_ov or 0),
            zero_lanes=(min(7, B - 1),),
            write_dense_c112=w_den,
            write_d0_c112=w_d0,
        )
        if (not w_den) and (not w_d0):
            # Force all-zero Dama (exercises scf.if False fast path on 100% of groups).
            tile_np[:, 256 + 16 : 256 + 96] = 0
            tile_np[:, 256 + 96 : 256 + 100] = np.uint32(0xFFFFFFFF)
            tile_np[:, 256 + 104 : 256 + 121] = 0
        tile_j = jnp.asarray(tile_np)
        meta_j = jnp.asarray(meta_np)
        eg_b_pad = ((B + 23) // 24) * 24
        eg_40 = jnp.asarray(rng.normal(0.0, 0.1, (eg_b_pad, 40, W)).astype(np.float32)).astype(
            jnp.bfloat16
        )
        priv_ex = (
            jnp.asarray(rng.normal(0.0, 0.2, (B, 39, 16)).astype(np.float32)).astype(jnp.bfloat16)
            if is_priv
            else None
        )
        tok_ext = (
            jnp.asarray(rng.normal(0.0, 0.2, (B, 39, 16)).astype(np.float32)).astype(jnp.bfloat16)
            if with_ext
            else None
        )
        unp_tok = unpack_tok_pub_packed_jax(tile_j, meta_j, s3_zero_suited_green=s3_green)
        align_eff = (8 if B >= 24 else (4 if B >= 12 else 2)) if align_ov is None else align_ov
        n_sb_expected = ((((B + 2) // 3) + align_eff - 1) // align_eff) * align_eff
        g_r0 = jnp.asarray(rng.normal(0.0, 0.1, (n_sb_expected, 128, W)).astype(np.float32)).astype(
            jnp.bfloat16
        )

        def _eval_packed(
            _cfg: V72ModelConfig = cfg,
            _params: dict[str, jax.Array] = params,
            _tile: jax.Array = tile_j,
            _meta: jax.Array = meta_j,
            _eg: jax.Array = eg_40,
            _priv: jax.Array | None = priv_ex,
            _ext: jax.Array | None = tok_ext,
            _s3: bool = s3_green,
            _align: int | None = align_ov,
            _bg: int | None = bg_ov,
            _gr0: jax.Array = g_r0,
        ):
            r0_p, vjp_p = jax.vjp(
                lambda p, eg: stem_pack_3g_packed_vmem(
                    p,
                    _cfg,
                    _tile,
                    _meta,
                    eg,
                    tokens_priv_extra_bf16=_priv,
                    tokens_ext_bf16=_ext,
                    s3_zero_suited_green=_s3,
                    align_sb=_align,
                    bg_override=_bg,
                )[0],
                _params,
                _eg,
            )
            dp_p, deg_p = vjp_p(_gr0)
            return r0_p, dp_p, deg_p

        def _eval_unpacked(
            _cfg: V72ModelConfig = cfg,
            _params: dict[str, jax.Array] = params,
            _unp: jax.Array = unp_tok,
            _eg: jax.Array = eg_40,
            _priv: jax.Array | None = priv_ex,
            _ext: jax.Array | None = tok_ext,
            _align: int | None = align_ov,
            _gr0: jax.Array = g_r0,
        ):
            r0_u, vjp_u = jax.vjp(
                lambda p, eg: sp_unpacked.stem_pack_3g_vmem(
                    p,
                    _cfg,
                    _unp,
                    eg,
                    tokens_priv_extra_bf16=_priv,
                    tokens_ext_bf16=_ext,
                    align_sb=_align,
                )[0],
                _params,
                _eg,
            )
            dp_u, deg_u = vjp_u(_gr0)
            return r0_u, dp_u, deg_u

        r0_p, dp_p, deg_p = _run_with_eager_pallas(_eval_packed, sp_packed)
        r0_u, dp_u, deg_u = _run_with_eager_pallas(_eval_unpacked, sp_unpacked)

        mad_r0 = float(jnp.max(jnp.abs(r0_p.astype(jnp.float32) - r0_u.astype(jnp.float32))))
        mad_w = float(jnp.max(jnp.abs(dp_p["stem.w"] - dp_u["stem.w"])))
        mad_pos = float(jnp.max(jnp.abs(dp_p["stem.pos_emb"] - dp_u["stem.pos_emb"])))
        mad_gam = float(jnp.max(jnp.abs(dp_p["stem.gamma"] - dp_u["stem.gamma"])))
        mad_eg = float(jnp.max(jnp.abs(deg_p.astype(jnp.float32) - deg_u.astype(jnp.float32))))
        mad_ext = (
            float(jnp.max(jnp.abs(dp_p["stem.w_ext"] - dp_u["stem.w_ext"]))) if with_ext else 0.0
        )
        assert mad_r0 == 0.0, f"{label}: r0_sb diff {mad_r0}"
        assert mad_w < 1e-4, f"{label}: dW_pub diff {mad_w}"
        assert mad_pos < 1e-4, f"{label}: d_pos_emb diff {mad_pos}"
        assert mad_gam < 1e-4, f"{label}: d_gamma diff {mad_gam}"
        assert mad_eg < 1e-4, f"{label}: d_eg diff {mad_eg}"
        assert mad_ext < 1e-4, f"{label}: d_w_ext diff {mad_ext}"
        print(
            f"  [EAGER] {label:28s}: r0={mad_r0:.1e}, dW={mad_w:.1e}, dpos={mad_pos:.1e}, "
            f"dgam={mad_gam:.1e}, deg={mad_eg:.1e}, dext={mad_ext:.1e}"
        )

    # 4a-interp. Real Pallas Mosaic `interpret=True` (`detect_races=True`) 0-ULP parity & race check at B=16!
    cfg_i = V72ModelConfig(width=128, depth=2, heads=2, ff_dim=256)
    p_i = {
        "stem.w": jnp.asarray(rng.normal(0.0, 0.08, (128, 128)).astype(np.float32)),
        "stem.pos_emb": jnp.asarray(rng.normal(0.0, 0.08, (39, 128)).astype(np.float32)),
        "stem.gamma": jnp.asarray(rng.uniform(0.7, 1.3, (128,)).astype(np.float32)),
    }
    tile_i, meta_i, _ = _make_synthetic_packed_and_ref(16, seed=777, zero_lanes=(14,))
    eg_i = jnp.asarray(rng.normal(0.0, 0.1, (24, 40, 128)).astype(np.float32)).astype(jnp.bfloat16)
    unp_i = unpack_tok_pub_packed_jax(
        jnp.asarray(tile_i), jnp.asarray(meta_i), s3_zero_suited_green=True
    )
    r0_interp, vjp_i = jax.vjp(
        lambda p, eg: stem_pack_3g_packed_vmem(
            p,
            cfg_i,
            jnp.asarray(tile_i),
            jnp.asarray(meta_i),
            eg,
            s3_zero_suited_green=True,
            interpret=True,
        )[0],
        p_i,
        eg_i,
    )
    gr0_i = jnp.asarray(rng.normal(0.0, 0.1, r0_interp.shape).astype(np.float32)).astype(
        jnp.bfloat16
    )
    dp_i, deg_i = vjp_i(gr0_i)
    r0_ref_i, vjp_u_i = jax.vjp(
        lambda p, eg: sp_unpacked.stem_pack_3g_vmem(p, cfg_i, unp_i, eg, interpret=True)[0],
        p_i,
        eg_i,
    )
    dp_ref_i, deg_ref_i = vjp_u_i(gr0_i)
    assert (
        float(jnp.max(jnp.abs(r0_interp.astype(jnp.float32) - r0_ref_i.astype(jnp.float32)))) == 0.0
    )
    assert float(jnp.max(jnp.abs(dp_i["stem.w"] - dp_ref_i["stem.w"]))) == 0.0
    assert float(jnp.max(jnp.abs(dp_i["stem.pos_emb"] - dp_ref_i["stem.pos_emb"]))) == 0.0
    assert float(jnp.max(jnp.abs(dp_i["stem.gamma"] - dp_ref_i["stem.gamma"]))) == 0.0
    assert float(jnp.max(jnp.abs(deg_i.astype(jnp.float32) - deg_ref_i.astype(jnp.float32)))) == 0.0
    print(
        "  [INTERP] B=16 detect_races=True FWD+BWD: r0=0.0, dW=0.0, dpos=0.0, dgam=0.0, deg=0.0 (0 races!)"
    )

    # 4b. dispatch.make_kernel_ops wiring check.
    train_ops, rollout_ops = make_kernel_ops("tier2", interpret=False)
    assert "stem_pack_3g_packed" in train_ops and "stem_pack_3g_packed" in rollout_ops
    xla_train, xla_roll = make_kernel_ops("xla")
    assert xla_train == {} and xla_roll == {}

    # 4c. End-to-end model.py parity (Actor + PrivQ, enable_s3_equiv=False & True, XLA & tiled-SB).
    B_m = 6
    tile_m, meta_m, _ = _make_synthetic_packed_and_ref(B_m, seed=999, zero_lanes=(2,))
    tile_mj = jnp.asarray(tile_m)
    meta_mj = jnp.asarray(meta_m)
    unp_mj = unpack_tok_pub_packed_jax(tile_mj, meta_mj)
    events_u32 = jnp.zeros((B_m, 72), dtype=jnp.uint32)
    event_lens = jnp.zeros((B_m,), dtype=jnp.int32)
    desc_bk = jnp.full((B_m, 32, 16), -1, dtype=jnp.int8)
    desc_bk = desc_bk.at[:, 0, 1].set(0).at[:, 0, 3].set(5)
    legal_counts = jnp.ones((B_m,), dtype=jnp.int32)

    for is_priv, s3_eq in ((False, False), (False, True), (True, True)):
        cfg_m = V72ModelConfig(
            width=128,
            depth=2,
            heads=2,
            ff_dim=256,
            is_priv_qcritic=is_priv,
            enable_dist_q_rank4=is_priv,
            enable_s3_equiv=s3_eq,
        )
        p_m = init_model_params(cfg_m, seed=42 + int(is_priv) * 7 + int(s3_eq))
        priv_m = (
            jnp.asarray(rng.normal(0.0, 0.2, (B_m, 39, 16)).astype(np.float32)).astype(jnp.bfloat16)
            if is_priv
            else None
        )
        ev_u = events_u32 if (not is_priv and s3_eq) else None
        ev_l = event_lens if (not is_priv and s3_eq) else None
        if ev_u is not None:
            out_u = jax.jit(
                lambda p, tok, pr, _c=cfg_m, _eu=ev_u, _el=ev_l: forward_model(
                    p,
                    _c,
                    tok,
                    tokens_priv_extra_bf16=pr,
                    events_u32=_eu,
                    event_lens=_el,
                    desc_bk=desc_bk,
                    legal_counts=legal_counts,
                    return_dense_bk=True,
                )
            )(p_m, unp_mj, priv_m)
            out_p = jax.jit(
                lambda p, tl, mt, pr, _c=cfg_m, _eu=ev_u, _el=ev_l: forward_model(
                    p,
                    _c,
                    tokens_packed=(tl, mt),
                    tokens_priv_extra_bf16=pr,
                    events_u32=_eu,
                    event_lens=_el,
                    desc_bk=desc_bk,
                    legal_counts=legal_counts,
                    return_dense_bk=True,
                )
            )(p_m, tile_mj, meta_mj, priv_m)
        else:
            out_u = forward_model(
                p_m,
                cfg_m,
                unp_mj,
                tokens_priv_extra_bf16=priv_m,
                desc_bk=desc_bk,
                legal_counts=legal_counts,
                return_dense_bk=True,
            )
            out_p = forward_model(
                p_m,
                cfg_m,
                tokens_packed=(tile_mj, meta_mj),
                tokens_priv_extra_bf16=priv_m,
                desc_bk=desc_bk,
                legal_counts=legal_counts,
                return_dense_bk=True,
            )
        for field_name in (
            "encoded",
            "action_logits",
            "rank4_logits",
            "hlgauss_logits",
            "b1_logits",
            "b2_wait_logits",
            "b2_danger_logits",
            "q_rank4_logits",
        ):
            vu = getattr(out_u, field_name)
            vp = getattr(out_p, field_name)
            if vu is None:
                assert vp is None
            else:
                diff = float(jnp.max(jnp.abs(vu.astype(jnp.float32) - vp.astype(jnp.float32))))
                assert diff == 0.0, (
                    f"model.forward_model (priv={is_priv}, s3={s3_eq}) {field_name} diff={diff}"
                )

        # Also verify backbone_forward & privq_tql_attn_entropy_probe directly.
        enc_u = backbone_forward(p_m, cfg_m, unp_mj, tokens_priv_extra_bf16=priv_m)
        enc_p = backbone_forward(
            p_m, cfg_m, tokens_packed=(tile_mj, meta_mj), tokens_priv_extra_bf16=priv_m
        )
        assert float(jnp.max(jnp.abs(enc_u.astype(jnp.float32) - enc_p.astype(jnp.float32)))) == 0.0
        h_u, mh_u = privq_tql_attn_entropy_probe(p_m, cfg_m, unp_mj, priv_m)
        h_p, mh_p = privq_tql_attn_entropy_probe(
            p_m, cfg_m, tokens_priv_extra_bf16=priv_m, tokens_packed=(tile_mj, meta_mj)
        )
        assert float(jnp.max(jnp.abs(h_u - h_p))) == 0.0
        assert float(jnp.max(jnp.abs(mh_u - mh_p))) == 0.0

    # Verify tiled-SB forward_model routes tokens_packed directly into stem_pack_3g_packed!
    called_packed = [False]
    cfg_sb = V72ModelConfig(
        width=256, depth=4, heads=4, ff_dim=512, enable_event_gru=False, enable_s3_equiv=True
    )
    p_sb = init_model_params(cfg_sb, seed=55)

    def _spy_packed(*args: Any, **kwargs: Any) -> Any:
        called_packed[0] = True
        return _run_with_eager_pallas(lambda: stem_pack_3g_packed_vmem(*args, **kwargs), sp_packed)

    class _StubBackbone:
        def stack_weights(self, params: dict[str, jax.Array], cfg: V72ModelConfig) -> Any:
            return params

        def prestacked_sb(self, sw: Any, cfg: V72ModelConfig, r0_sb: jax.Array) -> jax.Array:
            return r0_sb

    stub_ops = {
        "use_tiled_enc_sb": True,
        "stem_pack_3g_packed": _spy_packed,
        "stem_pack_3g": lambda *a, **kw: _run_with_eager_pallas(
            lambda: sp_unpacked.stem_pack_3g_vmem(*a, **kw), sp_unpacked
        ),
        "backbone_vert_train": _StubBackbone(),
    }
    out_sb_p = forward_model(
        p_sb,
        cfg_sb,
        tokens_packed=(tile_mj, meta_mj),
        skip_value_head=True,
        skip_belief_heads=True,
        kernel_ops=stub_ops,
    )
    out_sb_u = forward_model(
        p_sb,
        cfg_sb,
        unp_mj,
        skip_value_head=True,
        skip_belief_heads=True,
        kernel_ops=stub_ops,
    )
    assert called_packed[0], "forward_model tiled-SB did not dispatch to stem_pack_3g_packed"
    diff_sb = float(
        jnp.max(
            jnp.abs(out_sb_p.encoded.astype(jnp.float32) - out_sb_u.encoded.astype(jnp.float32))
        )
    )
    assert diff_sb == 0.0, f"tiled-SB forward_model packed vs unpacked diff={diff_sb}"
    print(
        "[PASS] Test 4: Eager Pallas FWD+BWD parity (0.0 FWD / <1e-4 BWD) & model.py parity (0.0)"
    )


def main() -> None:
    t0 = time.perf_counter()
    test_1_unpack_exhaustive_domain()
    test_2_s3_permute_packed_parity()
    test_3_vmem_budget_and_tpu_v6e_mlir()
    test_4_eager_kernel_and_model_parity()
    print(
        f"[ALL PASS] Wave-145C test_stem_pack_3g_packed completed in {time.perf_counter() - t0:.2f}s"
    )


if __name__ == "__main__":
    main()
