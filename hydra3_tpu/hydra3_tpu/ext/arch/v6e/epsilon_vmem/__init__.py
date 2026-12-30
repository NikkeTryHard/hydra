"""VMEM-resident Pallas Mosaic TPU v6e-1 SOL kernels for Epsilon-Prism v760.

Implements both the standalone SOL-P7 attention kernels (`eps_rel_self_attn_pallas`,
`eps_cand_cross_attn_pallas`) and the end-to-end zero-copy SOL-P8 fused VMEM pipeline:

1. `eps_state_embed_pallas`: Pre-contracted exact FP32 VMEM `vperm` embeddings for G/P/T/E
   + continuous MXU dot + valid-sequence masking + `attr_16` packing directly into `[B_pad, 256, S128]`
   (eliminating 46x `pred` `one_hot`, `concatenate`, `bf16_split`, and `%copy-start.2/3` VMEM evict).
2. `eps_encoder0_fused_pallas`: Full fused `encoder0` (`RMSNorm + QKV + RelSelfAttn + Out + Res +
   FFN_Norm + Up + SiLU + Down + Res`) in transposed `[256, 256]` Dual-MXU ping-pong layout with
   zero HBM pads, zero head transposes, and zero `[B, S, 512]` FFN writes.
3. `eps_encoder1_fused_pallas`: Full fused `encoder1` (`Q=39`) + `finalNorm` + `cand_kv` +
   `tile_states_proj` + `st0`, eliminating `states f32[B, 39, 256]` (`%copy-start.1` VMEM evict)
   and `_pack_kv_fixed` completely.
4. `eps_cand_dv_fused_pallas`: Full fused `CandidateLayer + DiscardValue` (`CandEmbed + TileSel +
   QNorm + Q + CandCrossAttn + Out + Res + FFN + Res + DiscardValue`) in 256-cand super-tiles.
5. `eps_value_graph_head_pallas`: Fused VMEM `ValueGraphHead` (`span_w` / `disc_w_t` zero-XLU
   `axis=0` softmax, `base_z` `vperm`, 3x `RMSNorm`, split `g_hid` + once-per-game `st0` proj,
   exact FP32 `g_out` / `g_exact_out` / `g_out_bias`, `rep_b`, `base_b`).

Every VMEM BlockSpec, scratch buffer, and register tile obeys strict `(8k, 128m)` alignment,
zero `bool` (`i1`) broadcasts, zero `int16 -> uint32` bitcasts, and `<= 48 MiB` total DB VMEM.
"""

from __future__ import annotations

from hydra3_tpu.ext.arch.v6e.epsilon_vmem import (
    attn_blocks,
    attn_cand,
    attn_rel_2g,
    attn_rel_long_1g,
    attn_rel_long_2g,
    common,
    encoder0_long,
    encoder1_long,
    encoder1_short,
    encoder1_short_helpers,
    heads,
    heads_helpers,
    mega_op,
    mega_op_helpers,
    pack_2d,
    pack_weights,
    resnet_blocks,
    resnet_common,
    state_embed,
)

for _mod in (
    common,
    pack_weights,
    attn_rel_2g,
    attn_rel_long_2g,
    attn_rel_long_1g,
    attn_blocks,
    attn_cand,
    resnet_common,
    state_embed,
    encoder0_long,
    encoder1_short,
    encoder1_long,
    encoder1_short_helpers,
    resnet_blocks,
    mega_op_helpers,
    mega_op,
    heads,
    heads_helpers,
    pack_2d,
):
    for _name in dir(_mod):
        if not _name.startswith("__"):
            globals()[_name] = getattr(_mod, _name)

__all__ = [
    "EPS_ATTN_DIM",
    "EPS_CAND_CODES",
    "EPS_FFN",
    "EPS_FIXED",
    "EPS_GATE_KINDS",
    "EPS_HEADS",
    "EPS_HEAD_DIM",
    "EPS_HIDDEN",
    "EPS_REL_ATTR_W",
    "EPS_REL_VOCAB",
    "eps_cand_cross_attn_pallas",
    "eps_cand_dv_fused_pallas",
    "eps_encoder0_fused_pallas",
    "eps_encoder1_fused_pallas",
    "eps_pack_2d_spec",
    "eps_rel_self_attn_pallas",
    "eps_state_embed_pallas",
    "eps_value_graph_head_pallas",
    "estimate_epsilon_vmem_bytes",
    "pack_eps_dict_to_2d",
    "rel_attr_to_rel_codes",
]
