"""Gate G4 CPU verification suite for Stage S4 Zero-Init v7.3 (wire_version=7)."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(Path(".pixi/jax-cache-tpu-v1").resolve()))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from hydra3_tpu.config import (  # noqa: E402
    CAND_FEAT_COLS_V73,
    MAX_EVENTS_V72,
    MAX_EVENTS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    V72ModelConfig,
    V72RlConfig,
    payoff_vector,
)
from hydra3_tpu.eval_tpu import eval_infer_params_to_dict, pack_eval_infer_params  # noqa: E402
from hydra3_tpu.model import (  # noqa: E402
    forward_model,
    privq_tql_attn_entropy_probe,
)
from hydra3_tpu.opd_buffer import OpdShardBuffer  # noqa: E402
from hydra3_tpu.optim import generation_schedule, init_opt_state, optimizer_step  # noqa: E402
from hydra3_tpu.rl_loss import (  # noqa: E402
    actor_minibatch_loss,
    opd_buffer_minibatch_loss,
    privq_minibatch_loss,
)
from hydra3_tpu.safetensors_io import (  # noqa: E402
    V73_WIRE_KEYS,
    compute_canary_logit_hash,
    count_params,
    ensure_v73_wire_params,
    expected_param_specs,
    init_model_params,
    load_opt_state_safetensors,
    load_safetensors_metadata,
    load_safetensors_params,
    save_opt_state_safetensors,
    save_safetensors_params,
)
from hydra3_tpu.tpu_buffers import (  # noqa: E402
    ContiguousCriticReplayRing,
    CriticReplayGroup,
    TerminalVerifiedRing,
)
from hydra3_tpu.trainer import (  # noqa: E402
    Hydra3TpuTrainer,
    boot_val_infer_params_to_dict,
    make_initial_train_state,
    pack_boot_val_infer_params,
)


def _load_script_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _tiny_cfg(*, is_priv_qcritic: bool = False, wire_version: int = 6) -> V72ModelConfig:
    return V72ModelConfig(
        width=128,
        ff_dim=256,
        heads=2,
        depth=2,
        rec_loops=1,
        is_priv_qcritic=is_priv_qcritic,
        wire_version=wire_version,
    )


def _pack_ev(kind: int, tile: int, actor: int, flags: int = 0) -> int:
    return (
        ((kind & 0xF) << 0) | ((tile & 0x3F) << 4) | ((actor & 0x3) << 10) | ((flags & 0xF) << 12)
    )


def _make_synthetic_batch(
    rng: np.random.Generator,
    B: int,
    max_events: int,
    *,
    ev_len_hi: int,
    ext_std: float = 1.0,
) -> dict[str, np.ndarray]:
    tok_pub = rng.normal(0.0, 0.5, size=(B, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    tok_priv_ex = rng.normal(0.0, 0.5, size=(B, SEQ_LEN, PRIV_EXTRA_COLS)).astype(np.float32)
    tok_ext = rng.normal(0.0, ext_std, size=(B, SEQ_LEN, TOK_EXT_COLS_V73)).astype(np.float32)
    cand_feat = rng.normal(0.0, ext_std, size=(B, 32, CAND_FEAT_COLS_V73)).astype(np.float32)

    events = np.zeros((B, max_events), dtype=np.uint32)
    event_lens = rng.integers(8, ev_len_hi + 1, size=(B,), dtype=np.int32)
    for b in range(B):
        n_ev = int(event_lens[b])
        for t in range(n_ev):
            kind = int(rng.integers(1, 8))
            tile = int(rng.integers(0, 34))
            actor = int(rng.integers(0, 4))
            flags = int(rng.integers(0, 4))
            events[b, t] = np.uint32(_pack_ev(kind, tile, actor, flags))

    desc_bk = np.zeros((B, 32, 16), dtype=np.int8)
    desc_bk[:, :, 2] = -1
    desc_bk[:, :, 3] = -1
    desc_bk[:, :, 7:11] = -1
    legal_counts = np.full((B,), 6, dtype=np.int32)
    for b in range(B):
        # Slot 0: discard tile 5
        desc_bk[b, 0, 0] = 1
        desc_bk[b, 0, 1] = 1
        desc_bk[b, 0, 2] = 0
        desc_bk[b, 0, 3] = 5
        # Slot 1: Chi-L (pri=10, rf0=11, rf1=12)
        desc_bk[b, 1, 0] = 1
        desc_bk[b, 1, 1] = 4
        desc_bk[b, 1, 2] = 3
        desc_bk[b, 1, 3] = 10
        desc_bk[b, 1, 7] = 11
        desc_bk[b, 1, 8] = 12
        # Slot 2: Chi-M (pri=10, rf0=9, rf1=11)
        desc_bk[b, 2, 0] = 1
        desc_bk[b, 2, 1] = 4
        desc_bk[b, 2, 2] = 3
        desc_bk[b, 2, 3] = 10
        desc_bk[b, 2, 7] = 9
        desc_bk[b, 2, 8] = 11
        # Slot 3: Chi-R (pri=10, rf0=8, rf1=9)
        desc_bk[b, 3, 0] = 1
        desc_bk[b, 3, 1] = 4
        desc_bk[b, 3, 2] = 3
        desc_bk[b, 3, 3] = 10
        desc_bk[b, 3, 7] = 8
        desc_bk[b, 3, 8] = 9
        # Slot 4: Pon tile 20
        desc_bk[b, 4, 0] = 1
        desc_bk[b, 4, 1] = 5
        desc_bk[b, 4, 2] = 1
        desc_bk[b, 4, 3] = 20
        desc_bk[b, 4, 7] = 20
        desc_bk[b, 4, 8] = 20
        # Slot 5: Riichi discard tile 14
        desc_bk[b, 5, 0] = 1
        desc_bk[b, 5, 1] = 3
        desc_bk[b, 5, 2] = 0
        desc_bk[b, 5, 3] = 14
        desc_bk[b, 5, 6] = 1

    return {
        "tok_pub": tok_pub,
        "tok_priv_ex": tok_priv_ex,
        "tok_ext": tok_ext,
        "cand_feat": cand_feat,
        "events": events,
        "event_lens": event_lens,
        "desc_bk": desc_bk,
        "legal_counts": legal_counts,
    }


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rb = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return np.ascontiguousarray(((u32 + rb) >> np.uint32(16)).astype(np.uint16))


def test_config_param_delta_and_hyperball_guard() -> None:
    cfg_v6 = V72ModelConfig.from_preset("21m")
    cfg_v7 = V72ModelConfig.from_preset("21m", wire_version=WIRE_VERSION_V73)
    assert cfg_v6.wire_version == WIRE_VERSION_V72
    assert cfg_v6.max_events == MAX_EVENTS_V72 == 72
    assert cfg_v6.tok_ext_cols == 0 and cfg_v6.cand_feat_cols == 0
    assert not cfg_v6.is_v73_wire

    assert cfg_v7.wire_version == WIRE_VERSION_V73
    assert cfg_v7.max_events == MAX_EVENTS_V73 == 96
    assert cfg_v7.tok_ext_cols == TOK_EXT_COLS_V73 == 16
    assert cfg_v7.cand_feat_cols == CAND_FEAT_COLS_V73 == 16
    assert cfg_v7.is_v73_wire

    specs_a6 = expected_param_specs(cfg_v6)
    specs_a7 = expected_param_specs(cfg_v7)
    assert len(specs_a6) == 115, f"Expected 115 v6 Actor keys, got {len(specs_a6)}"
    assert len(specs_a7) == 119, f"Expected 119 v7 Actor keys, got {len(specs_a7)}"
    assert set(specs_a7) - set(specs_a6) == set(V73_WIRE_KEYS)

    n_a6 = sum(int(np.prod(s)) for s in specs_a6.values())
    n_a7 = sum(int(np.prod(s)) for s in specs_a7.values())
    assert n_a7 - n_a6 == 280_064, f"Expected +280,064 params for 21m, got +{n_a7 - n_a6}"

    specs_q6 = expected_param_specs(V72ModelConfig.from_preset("21m", is_priv_qcritic=True))
    specs_q7 = expected_param_specs(
        V72ModelConfig.from_preset("21m", is_priv_qcritic=True, wire_version=WIRE_VERSION_V73)
    )
    n_q6 = sum(int(np.prod(s)) for s in specs_q6.values())
    n_q7 = sum(int(np.prod(s)) for s in specs_q7.values())
    assert n_q7 - n_q6 == 280_064

    try:
        V72RlConfig(wire_version=WIRE_VERSION_V73, enable_hyperball=True)
    except ValueError:
        pass
    else:
        raise AssertionError("V72RlConfig must reject enable_hyperball=True with wire_version=7")

    tiny_v7 = _tiny_cfg(wire_version=WIRE_VERSION_V73)
    p_tiny = init_model_params(tiny_v7, seed=1)
    opt_tiny = init_opt_state(p_tiny, tiny_v7, use_muon=True, opt_mode="pion")
    grads_zero = jax.tree.map(jnp.zeros_like, p_tiny)
    rl_hb_v6 = V72RlConfig(wire_version=WIRE_VERSION_V72, enable_hyperball=True)
    try:
        optimizer_step(
            p_tiny, grads_zero, opt_tiny, tiny_v7, lr=1e-4, region_b_wd=0.0, rl_cfg=rl_hb_v6
        )
    except ValueError:
        pass
    else:
        raise AssertionError("optimizer_step must reject enable_hyperball=True with wire_version=7")

    try:
        Hydra3TpuTrainer(
            tiny_v7,
            _tiny_cfg(is_priv_qcritic=True, wire_version=WIRE_VERSION_V73),
            rl_hb_v6,
            pack_steps=1,
            auto_warmup_compile=False,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Hydra3TpuTrainer must reject enable_hyperball=True with wire_v7")


def test_wire_v6_to_v7_zero_init_exact_parity() -> None:
    rng = np.random.default_rng(12345)
    a_cfg6 = _tiny_cfg(is_priv_qcritic=False, wire_version=WIRE_VERSION_V72)
    q_cfg6 = _tiny_cfg(is_priv_qcritic=True, wire_version=WIRE_VERSION_V72)
    a_cfg7 = _tiny_cfg(is_priv_qcritic=False, wire_version=WIRE_VERSION_V73)
    q_cfg7 = _tiny_cfg(is_priv_qcritic=True, wire_version=WIRE_VERSION_V73)

    a_p6 = init_model_params(a_cfg6, seed=101)
    q_p6 = dict(init_model_params(q_cfg6, seed=202))
    q_p6["scorer.w_q_rank4"] = jnp.asarray(
        rng.normal(0.0, 0.2, size=q_p6["scorer.w_q_rank4"].shape), dtype=jnp.float32
    )
    a_opt6 = init_opt_state(a_p6, a_cfg6, use_muon=True, opt_mode="pion")
    q_opt6 = init_opt_state(q_p6, q_cfg6, use_muon=True, opt_mode="pion")
    # Populate non-zero moments in v6 opt_state to prove 100% moment preservation on upgrade.
    a_opt6 = a_opt6._replace(
        step=jnp.int32(42),
        muon_m={k: jnp.full_like(v, 0.125) for k, v in a_opt6.muon_m.items()},
        adam_m={k: jnp.full_like(v, -0.25) for k, v in a_opt6.adam_m.items()},
        adam_v={k: jnp.full_like(v, 0.5) for k, v in a_opt6.adam_v.items()},
    )
    q_opt6 = q_opt6._replace(
        step=jnp.int32(84),
        muon_m={k: jnp.full_like(v, 0.0625) for k, v in q_opt6.muon_m.items()},
        adam_m={k: jnp.full_like(v, 0.1875) for k, v in q_opt6.adam_m.items()},
        adam_v={k: jnp.full_like(v, 0.375) for k, v in q_opt6.adam_v.items()},
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        save_safetensors_params(tmp_p / "actor_v6.safetensors", a_p6, cfg=a_cfg6)
        save_safetensors_params(tmp_p / "privq_v6.safetensors", q_p6, cfg=q_cfg6)
        save_opt_state_safetensors(tmp_p / "actor_opt_v6.safetensors", a_opt6)
        save_opt_state_safetensors(tmp_p / "privq_opt_v6.safetensors", q_opt6)

        meta6 = load_safetensors_metadata(tmp_p / "actor_v6.safetensors")
        assert meta6["wire_version"] == "6" and meta6["max_events"] == "72"

        a_p7 = load_safetensors_params(tmp_p / "actor_v6.safetensors", a_cfg7, strict=True)
        q_p7 = load_safetensors_params(tmp_p / "privq_v6.safetensors", q_cfg7, strict=True)
        a_opt7 = load_opt_state_safetensors(
            tmp_p / "actor_opt_v6.safetensors", a_p7, a_cfg7, use_muon=True, opt_mode="pion"
        )
        q_opt7 = load_opt_state_safetensors(
            tmp_p / "privq_opt_v6.safetensors", q_p7, q_cfg7, use_muon=True, opt_mode="pion"
        )

        # Save upgraded v7 checkpoint and verify metadata stamps.
        save_safetensors_params(tmp_p / "actor_v7.safetensors", a_p7, cfg=a_cfg7)
        meta7 = load_safetensors_metadata(tmp_p / "actor_v7.safetensors")
        assert meta7["wire_version"] == "7" and meta7["max_events"] == "96"

    for k in V73_WIRE_KEYS:
        assert k in a_p7 and k in q_p7
        assert a_p7[k].dtype == jnp.float32 and q_p7[k].dtype == jnp.float32
        assert float(jnp.max(jnp.abs(a_p7[k]))) == 0.0
        assert float(jnp.max(jnp.abs(q_p7[k]))) == 0.0
    for k, v6 in a_p6.items():
        assert np.array_equal(np.asarray(a_p7[k]), np.asarray(v6))
    for k, v6 in q_p6.items():
        assert np.array_equal(np.asarray(q_p7[k]), np.asarray(v6))

    assert int(a_opt7.step) == 42 and int(q_opt7.step) == 84
    assert "scorer.w_hero_seat" in a_opt7.muon_m and "scorer.w_hero_seat" in q_opt7.muon_m
    assert float(jnp.max(jnp.abs(a_opt7.muon_m["scorer.w_hero_seat"]))) == 0.0
    for k_rb in ("stem.w_ext", "scorer.chi_geom_emb", "scorer.w_cand_feat"):
        assert k_rb in a_opt7.adam_m and k_rb in a_opt7.adam_v
        assert float(jnp.max(jnp.abs(a_opt7.adam_m[k_rb]))) == 0.0
        assert float(jnp.max(jnp.abs(a_opt7.adam_v[k_rb]))) == 0.0
    for k, v6 in a_opt6.muon_m.items():
        assert np.array_equal(np.asarray(a_opt7.muon_m[k]), np.asarray(v6))
    for k, v6 in a_opt6.adam_m.items():
        assert np.array_equal(np.asarray(a_opt7.adam_m[k]), np.asarray(v6))

    # Build batch with ev_len <= 72, wild tok_ext/cand_feat (std=20.0), and padded 96-len events
    # with garbage values in slots 72..95 (must be masked out by event_lens!).
    batch = _make_synthetic_batch(rng, B=4, max_events=72, ev_len_hi=72, ext_std=20.0)
    ev72 = jnp.asarray(batch["events"], dtype=jnp.uint32)
    ev96_np = np.zeros((4, 96), dtype=np.uint32)
    ev96_np[:, :72] = batch["events"]
    ev96_np[:, 72:] = rng.integers(1, 0xFFFF, size=(4, 24), dtype=np.uint32)
    ev96 = jnp.asarray(ev96_np, dtype=jnp.uint32)
    el = jnp.asarray(batch["event_lens"], dtype=jnp.int32)
    tok = jnp.asarray(batch["tok_pub"], dtype=jnp.bfloat16)
    priv_ex = jnp.asarray(batch["tok_priv_ex"], dtype=jnp.bfloat16)
    tok_ext = jnp.asarray(batch["tok_ext"], dtype=jnp.bfloat16)
    cand_feat = jnp.asarray(batch["cand_feat"], dtype=jnp.bfloat16)
    desc_bk = jnp.asarray(batch["desc_bk"], dtype=jnp.int8)
    lcs = jnp.asarray(batch["legal_counts"], dtype=jnp.int32)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)

    out_a6 = forward_model(
        a_p6,
        a_cfg6,
        tok,
        events_u32=ev72,
        event_lens=el,
        desc_bk=desc_bk,
        legal_counts=lcs,
        return_dense_bk=True,
    )
    out_a7 = forward_model(
        a_p7,
        a_cfg7,
        tok,
        tokens_ext_bf16=tok_ext,
        events_u32=ev96,
        event_lens=el,
        desc_bk=desc_bk,
        cand_feat_bf16=cand_feat,
        legal_counts=lcs,
        return_dense_bk=True,
    )
    assert out_a6.action_logits is not None and out_a7.action_logits is not None
    assert out_a6.rank4_logits is not None and out_a7.rank4_logits is not None
    max_d_act = float(jnp.max(jnp.abs(out_a7.action_logits - out_a6.action_logits)))
    max_d_rk4 = float(jnp.max(jnp.abs(out_a7.rank4_logits - out_a6.rank4_logits)))
    assert max_d_act == 0.0, f"Expected exact 0.0 Actor logit delta, got {max_d_act}"
    assert max_d_rk4 == 0.0, f"Expected exact 0.0 Actor rank4 delta, got {max_d_rk4}"

    out_q6_allk = forward_model(
        q_p6,
        q_cfg6,
        tok,
        tokens_priv_extra_bf16=priv_ex,
        events_u32=ev72,
        event_lens=el,
        desc_bk=desc_bk,
        legal_counts=lcs,
        return_dense_bk=True,
        u4=u4,
    )
    out_q7_allk = forward_model(
        q_p7,
        q_cfg7,
        tok,
        tokens_priv_extra_bf16=priv_ex,
        tokens_ext_bf16=tok_ext,
        events_u32=ev96,
        event_lens=el,
        desc_bk=desc_bk,
        cand_feat_bf16=cand_feat,
        legal_counts=lcs,
        return_dense_bk=True,
        u4=u4,
    )
    assert out_q6_allk.action_logits is not None and out_q7_allk.action_logits is not None
    max_d_q_allk = float(jnp.max(jnp.abs(out_q7_allk.action_logits - out_q6_allk.action_logits)))
    assert max_d_q_allk == 0.0, f"Expected exact 0.0 PrivQ All-K delta, got {max_d_q_allk}"

    ch_desc = desc_bk[:, 2, :]
    ch_cf = cand_feat[:, 2, :]
    out_q6_ch = forward_model(
        q_p6,
        q_cfg6,
        tok,
        tokens_priv_extra_bf16=priv_ex,
        events_u32=ev72,
        event_lens=el,
        chosen_desc_i8=ch_desc,
        u4=u4,
    )
    out_q7_ch = forward_model(
        q_p7,
        q_cfg7,
        tok,
        tokens_priv_extra_bf16=priv_ex,
        tokens_ext_bf16=tok_ext,
        events_u32=ev96,
        event_lens=el,
        chosen_desc_i8=ch_desc,
        chosen_cand_feat_bf16=ch_cf,
        u4=u4,
    )
    assert out_q6_ch.action_logits is not None and out_q7_ch.action_logits is not None
    assert out_q6_ch.q_rank4_logits is not None and out_q7_ch.q_rank4_logits is not None
    max_d_q_ch = float(jnp.max(jnp.abs(out_q7_ch.action_logits - out_q6_ch.action_logits)))
    max_d_qrk4_ch = float(jnp.max(jnp.abs(out_q7_ch.q_rank4_logits - out_q6_ch.q_rank4_logits)))
    assert max_d_q_ch == 0.0, f"Expected exact 0.0 PrivQ Chosen delta, got {max_d_q_ch}"
    assert max_d_qrk4_ch == 0.0, f"Expected exact 0.0 PrivQ Chosen rk4 delta, got {max_d_qrk4_ch}"

    tql6 = privq_tql_attn_entropy_probe(q_p6, q_cfg6, tok, priv_ex, ev72, el)
    tql7 = privq_tql_attn_entropy_probe(
        q_p7, q_cfg7, tok, priv_ex, ev96, el, tokens_ext_bf16=tok_ext
    )
    assert len(tql6) == len(tql7)
    for e6, e7 in zip(tql6, tql7):
        assert float(jnp.max(jnp.abs(e7 - e6))) == 0.0

    # Canary logit hash must match identically between v6 and Gen-0 upgraded v7.
    h6 = compute_canary_logit_hash(a_p6, a_cfg6)
    h7 = compute_canary_logit_hash(a_p7, a_cfg7)
    assert h6 == h7, f"Canary logit hash mismatch on Gen-0 zero-init: v6={h6} vs v7={h7}"


def test_one_step_symmetry_breaking_and_lr_mult() -> None:
    rng = np.random.default_rng(54321)
    a_cfg = _tiny_cfg(is_priv_qcritic=False, wire_version=WIRE_VERSION_V73)
    q_cfg = _tiny_cfg(is_priv_qcritic=True, wire_version=WIRE_VERSION_V73)
    rl_m1 = V72RlConfig(
        wire_version=WIRE_VERSION_V73,
        opt_mode="pion",
        v73_new_layer_lr_mult=1.0,
        v73_new_layer_warmup_gens=320,
    )
    rl_m3 = V72RlConfig(
        wire_version=WIRE_VERSION_V73,
        opt_mode="pion",
        v73_new_layer_lr_mult=3.0,
        v73_new_layer_warmup_gens=320,
    )

    # Check linear warmup schedule decay: 3.0 -> 1.0 over stage_gen in [1..320].
    s_g1 = generation_schedule(1, rl_m3)
    s_mid = generation_schedule(161, rl_m3)
    s_end = generation_schedule(321, rl_m3)
    assert abs(float(s_g1["v73_new_layer_lr_mult"]) - 3.0) < 1e-6
    assert abs(float(s_mid["v73_new_layer_lr_mult"]) - 2.0) < 1e-6
    assert abs(float(s_end["v73_new_layer_lr_mult"]) - 1.0) < 1e-6

    B = 4
    batch = _make_synthetic_batch(rng, B=B, max_events=96, ev_len_hi=90, ext_std=1.5)
    tok = jnp.asarray(batch["tok_pub"], dtype=jnp.bfloat16)
    priv_ex = jnp.asarray(batch["tok_priv_ex"], dtype=jnp.bfloat16)
    tok_ext = jnp.asarray(batch["tok_ext"], dtype=jnp.bfloat16)
    cand_feat = jnp.asarray(batch["cand_feat"], dtype=jnp.bfloat16)
    ev = jnp.asarray(batch["events"], dtype=jnp.uint32)
    el = jnp.asarray(batch["event_lens"], dtype=jnp.int32)
    desc_bk = jnp.asarray(batch["desc_bk"], dtype=jnp.int8)
    lcs = jnp.asarray(batch["legal_counts"], dtype=jnp.int32)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)

    a_p0 = init_model_params(a_cfg, seed=7)
    a_opt0 = init_opt_state(a_p0, a_cfg, use_muon=True, opt_mode="pion")
    old_lp = jnp.where(
        jnp.arange(32)[None, :] < lcs[:, None],
        jnp.float32(-np.log(6.0)),
        jnp.float32(-1.0e30),
    )
    q_priv = jnp.asarray(rng.normal(0.0, 0.5, size=(B, 32)), dtype=jnp.float32)
    adv_td = jnp.asarray([0.6, -0.4, 0.8, -0.5], dtype=jnp.float32)
    ch_loc = jnp.asarray([1, 2, 3, 0], dtype=jnp.int32)
    hero_m = jnp.ones((B,), dtype=jnp.bool_)
    rk4_t = jnp.full((B, 4, 4), 0.25, dtype=jnp.float32)
    hlg_t = jnp.zeros((B,), dtype=jnp.float32)
    hlg_m = jnp.ones((B,), dtype=jnp.float32)
    b1_t = jnp.zeros((B, 4, 37), dtype=jnp.uint8)
    b2_w = jnp.zeros((B, 3, 2), dtype=jnp.uint32)
    b2_d = jnp.zeros((B, 3, 2), dtype=jnp.uint32)

    def _actor_loss_fn(p):
        return actor_minibatch_loss(
            p,
            a_cfg,
            rl_m1,
            tokens_bf16=tok,
            tokens_ext_bf16=tok_ext,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk,
            cand_feat_bf16=cand_feat,
            legal_counts=lcs,
            chosen_local=ch_loc,
            old_logp=old_lp,
            ema_logp=old_lp,
            q_priv=q_priv,
            adv_td=adv_td,
            hero_mask=hero_m,
            rank4_soft_tgt=rk4_t,
            hlgauss_tgt=hlg_t,
            hlgauss_mask=hlg_m,
            b1_target_u8=b1_t,
            b2_wait_u64=b2_w,
            b2_danger_u64=b2_d,
            alpha_q=0.5,
            ent_scale=1.0,
            kl_unif_beta=0.0,
        )

    (_, _), g_a = jax.value_and_grad(_actor_loss_fn, has_aux=True)(a_p0)
    a_p1_m1, _, om1 = optimizer_step(
        a_p0,
        g_a,
        a_opt0,
        a_cfg,
        lr=1.0e-3,
        region_b_wd=0.0,
        rl_cfg=rl_m1,
        v73_new_layer_lr_mult=1.0,
    )
    a_p1_m3, _, om3 = optimizer_step(
        a_p0,
        g_a,
        a_opt0,
        a_cfg,
        lr=1.0e-3,
        region_b_wd=0.0,
        rl_cfg=rl_m3,
        v73_new_layer_lr_mult=3.0,
    )
    assert not bool(om1.nonfinite) and not bool(om3.nonfinite)
    for k in V73_WIRE_KEYS:
        gn = float(jnp.linalg.norm(g_a[k]))
        w1_n = float(jnp.linalg.norm(a_p1_m1[k]))
        w3_n = float(jnp.linalg.norm(a_p1_m3[k]))
        assert gn > 0.0, f"Actor {k} zero gradient!"
        assert w1_n > 0.0 and w3_n > 0.0, f"Actor {k} stayed zero after 1 step!"
        assert bool(jnp.all(jnp.isfinite(a_p1_m1[k]))) and bool(jnp.all(jnp.isfinite(a_p1_m3[k])))
        ratio = w3_n / w1_n
        assert abs(ratio - 3.0) < 1.0e-3, f"Actor {k} mult=3/mult=1 ratio={ratio:.6f} != 3.0"
    for k_old in ("stem.w", "scorer.w_glob", "layers.0.w_qgkv"):
        d1 = float(jnp.linalg.norm(a_p1_m1[k_old] - a_p0[k_old]))
        d3 = float(jnp.linalg.norm(a_p1_m3[k_old] - a_p0[k_old]))
        assert d1 > 0.0 and abs((d3 / d1) - 1.0) < 1.0e-5, f"Existing key {k_old} affected by mult!"

    # PrivQ 1-step symmetry breaking from a trained S3 PrivQ checkpoint upgraded to v7 (non-zero
    # existing scorer.w_q_rank4, exact zero-init on all 4 V73_WIRE_KEYS, Chi-L/M/R in rows 0..2).
    q_p0 = dict(init_model_params(q_cfg, seed=11))
    q_p0["scorer.w_q_rank4"] = jnp.asarray(
        rng.normal(0.0, 0.1, size=q_p0["scorer.w_q_rank4"].shape), dtype=jnp.float32
    )
    for k in V73_WIRE_KEYS:
        assert float(jnp.max(jnp.abs(q_p0[k]))) == 0.0
    q_opt0 = init_opt_state(q_p0, q_cfg, use_muon=True, opt_mode="pion")
    ch_desc_q = jnp.stack([desc_bk[0, 1], desc_bk[1, 2], desc_bk[2, 3], desc_bk[3, 0]], axis=0)
    ch_cf_q = jnp.stack(
        [cand_feat[0, 1], cand_feat[1, 2], cand_feat[2, 3], cand_feat[3, 0]], axis=0
    )
    rets_q = jnp.asarray([0.8, -0.6, 0.3, -0.2], dtype=jnp.float32)
    rk4_q_t = jnp.broadcast_to(jnp.asarray([0.70, 0.15, 0.10, 0.05], dtype=jnp.float32), (B, 4, 4))

    def _privq_loss_fn(p):
        return privq_minibatch_loss(
            p,
            q_cfg,
            rl_m1,
            tokens_priv_bf16=tok,
            tokens_priv_extra_bf16=priv_ex,
            tokens_ext_bf16=tok_ext,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=ch_desc_q,
            chosen_cand_feat_bf16=ch_cf_q,
            returns=rets_q,
            rank4_soft_tgt=rk4_q_t,
            hlgauss_tgt=hlg_t,
            hlgauss_mask=hlg_m,
            u4=u4,
        )

    (_, _), g_q = jax.value_and_grad(_privq_loss_fn, has_aux=True)(q_p0)
    q_p1_m1, _, qom1 = optimizer_step(
        q_p0,
        g_q,
        q_opt0,
        q_cfg,
        lr=1.0e-3,
        region_b_wd=0.0,
        rl_cfg=rl_m1,
        v73_new_layer_lr_mult=1.0,
    )
    q_p1_m3, _, qom3 = optimizer_step(
        q_p0,
        g_q,
        q_opt0,
        q_cfg,
        lr=1.0e-3,
        region_b_wd=0.0,
        rl_cfg=rl_m3,
        v73_new_layer_lr_mult=3.0,
    )
    assert not bool(qom1.nonfinite) and not bool(qom3.nonfinite)
    for k in V73_WIRE_KEYS:
        gn = float(jnp.linalg.norm(g_q[k]))
        w1_n = float(jnp.linalg.norm(q_p1_m1[k]))
        w3_n = float(jnp.linalg.norm(q_p1_m3[k]))
        assert gn > 0.0, f"PrivQ {k} zero gradient!"
        assert w1_n > 0.0 and w3_n > 0.0, f"PrivQ {k} stayed zero after 1 step!"
        ratio = w3_n / w1_n
        assert abs(ratio - 3.0) < 1.0e-3, f"PrivQ {k} mult=3/mult=1 ratio={ratio:.6f} != 3.0"


def test_privq_allk_chosen_parity_and_chi_geom() -> None:
    rng = np.random.default_rng(77777)
    q_cfg = _tiny_cfg(is_priv_qcritic=True, wire_version=WIRE_VERSION_V73)
    q_p = dict(init_model_params(q_cfg, seed=31))
    q_p["scorer.w_q_rank4"] = jnp.asarray(
        rng.normal(0.0, 0.2, size=q_p["scorer.w_q_rank4"].shape), dtype=jnp.float32
    )
    # Give ALL 4 new v7.3 weights strong non-zero random values.
    for k in V73_WIRE_KEYS:
        q_p[k] = jnp.asarray(rng.normal(0.0, 0.35, size=q_p[k].shape), dtype=jnp.float32)

    B = 4
    batch = _make_synthetic_batch(rng, B=B, max_events=96, ev_len_hi=96, ext_std=1.5)
    # Force ev_len = 88 (> 72) to verify events in slots 72..87 are processed.
    batch["event_lens"][:] = 88
    tok = jnp.asarray(batch["tok_pub"], dtype=jnp.bfloat16)
    priv_ex = jnp.asarray(batch["tok_priv_ex"], dtype=jnp.bfloat16)
    tok_ext = jnp.asarray(batch["tok_ext"], dtype=jnp.bfloat16)
    cand_feat = jnp.asarray(batch["cand_feat"], dtype=jnp.bfloat16)
    ev = jnp.asarray(batch["events"], dtype=jnp.uint32)
    el = jnp.asarray(batch["event_lens"], dtype=jnp.int32)
    desc_bk = jnp.asarray(batch["desc_bk"], dtype=jnp.int8)
    lcs = jnp.asarray(batch["legal_counts"], dtype=jnp.int32)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)

    out_allk = forward_model(
        q_p,
        q_cfg,
        tok,
        tokens_priv_extra_bf16=priv_ex,
        tokens_ext_bf16=tok_ext,
        events_u32=ev,
        event_lens=el,
        desc_bk=desc_bk,
        cand_feat_bf16=cand_feat,
        legal_counts=lcs,
        return_dense_bk=True,
        u4=u4,
    )
    assert out_allk.action_logits is not None
    for slot in range(6):
        out_ch = forward_model(
            q_p,
            q_cfg,
            tok,
            tokens_priv_extra_bf16=priv_ex,
            tokens_ext_bf16=tok_ext,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=desc_bk[:, slot, :],
            chosen_cand_feat_bf16=cand_feat[:, slot, :],
            u4=u4,
        )
        assert out_ch.action_logits is not None
        diff = float(jnp.max(jnp.abs(out_allk.action_logits[:, slot] - out_ch.action_logits)))
        assert diff < 1.0e-5, f"All-K vs Chosen mismatch at slot {slot}: max_diff={diff}"

    # Verify Chi-L/M/R pure-descriptor geometry produces distinct logits when cand_feat is identical.
    cf_same = jnp.broadcast_to(cand_feat[:, 1:2, :], cand_feat.shape)
    a_cfg = _tiny_cfg(is_priv_qcritic=False, wire_version=WIRE_VERSION_V73)
    a_p = dict(init_model_params(a_cfg, seed=55))
    a_p["scorer.chi_geom_emb"] = jnp.asarray(
        np.vstack(
            [
                np.full((a_cfg.width,), 1.0, dtype=np.float32),
                np.full((a_cfg.width,), -1.0, dtype=np.float32),
                np.full((a_cfg.width,), 2.5, dtype=np.float32),
            ]
        )
    )
    # Zero rf0/rf1 tile contributions by using identical encoded or checking delta vs zero chi_geom_emb.
    a_p_zero_chi = dict(a_p)
    a_p_zero_chi["scorer.chi_geom_emb"] = jnp.zeros_like(a_p["scorer.chi_geom_emb"])
    lg_chi = forward_model(
        a_p,
        a_cfg,
        tok,
        tokens_ext_bf16=tok_ext,
        events_u32=ev,
        event_lens=el,
        desc_bk=desc_bk,
        cand_feat_bf16=cf_same,
        legal_counts=lcs,
        return_dense_bk=True,
    ).action_logits
    lg_no_chi = forward_model(
        a_p_zero_chi,
        a_cfg,
        tok,
        tokens_ext_bf16=tok_ext,
        events_u32=ev,
        event_lens=el,
        desc_bk=desc_bk,
        cand_feat_bf16=cf_same,
        legal_counts=lcs,
        return_dense_bk=True,
    ).action_logits
    assert lg_chi is not None and lg_no_chi is not None
    chi_delta = np.asarray(lg_chi - lg_no_chi)
    # Non-Chi slots (0=discard, 4=pon, 5=riichi) must have exact 0.0 chi_geom delta!
    assert float(np.max(np.abs(chi_delta[:, [0, 4, 5]]))) == 0.0
    # Chi-L (1), Chi-M (2), Chi-R (3) must all have non-zero and mutually distinct deltas!
    assert float(np.max(np.abs(chi_delta[:, 1] - chi_delta[:, 2]))) > 1.0e-3
    assert float(np.max(np.abs(chi_delta[:, 2] - chi_delta[:, 3]))) > 1.0e-3
    assert float(np.max(np.abs(chi_delta[:, 1] - chi_delta[:, 3]))) > 1.0e-3

    # Verify events in slots 72..87 genuinely influence logits when event_lens == 88.
    ev_mod = np.array(batch["events"], copy=True)
    ev_mod[:, 72:88] = np.uint32(_pack_ev(2, 15, 1, 3))
    lg_ev_mod = forward_model(
        a_p,
        a_cfg,
        tok,
        tokens_ext_bf16=tok_ext,
        events_u32=jnp.asarray(ev_mod, dtype=jnp.uint32),
        event_lens=el,
        desc_bk=desc_bk,
        cand_feat_bf16=cf_same,
        legal_counts=lcs,
        return_dense_bk=True,
    ).action_logits
    assert lg_ev_mod is not None
    assert float(jnp.max(jnp.abs(lg_ev_mod - lg_chi))) > 1.0e-5


def test_buffers_opd_shards_and_trainer_v7_upgrade() -> None:
    rng = np.random.default_rng(98765)
    dev = jax.devices()[0]
    u4_np = np.asarray(payoff_vector("arena"), dtype=np.float32)

    # 1. ContiguousCriticReplayRing v7 roundtrip
    B_m = 4
    G_n = 2
    ring = ContiguousCriticReplayRing(max_gens=2, groups_per_gen=G_n)
    slab = CriticReplayGroup(
        tok_pub_bf16=jnp.zeros((G_n, B_m, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=jnp.bfloat16),
        priv_extra_bf16=jnp.zeros((G_n, B_m, SEQ_LEN, PRIV_EXTRA_COLS), dtype=jnp.bfloat16),
        events_u32=jnp.ones((G_n, B_m, MAX_EVENTS_V73), dtype=jnp.uint32),
        event_lens=jnp.full((G_n, B_m), 80, dtype=jnp.int32),
        chosen_desc_i8=jnp.zeros((G_n, B_m, 16), dtype=jnp.int8),
        returns=jnp.zeros((G_n, B_m), dtype=jnp.float32),
        rank4_soft_tgt=jnp.full((G_n, B_m, 4, 4), 0.25, dtype=jnp.float32),
        hlgauss_tgt=jnp.zeros((G_n, B_m), dtype=jnp.float32),
        hlgauss_mask=jnp.ones((G_n, B_m), dtype=jnp.float32),
        tok_ext_bf16=jnp.ones((G_n, B_m, SEQ_LEN, TOK_EXT_COLS_V73), dtype=jnp.bfloat16),
        chosen_cand_feat_bf16=jnp.full((G_n, B_m, CAND_FEAT_COLS_V73), 2.0, dtype=jnp.bfloat16),
    )
    slot0 = ring.push_generation_slab(slab, dev)
    assert slot0 == 0 and ring.slab is not None
    assert ring.slab.events_u32.shape == (4, B_m, 96)
    assert ring.slab.tok_ext_bf16 is not None
    assert ring.slab.chosen_cand_feat_bf16 is not None
    assert float(jnp.mean(ring.slab.chosen_cand_feat_bf16[:G_n])) == 2.0

    # 2. TerminalVerifiedRing v7 capture, commit, device sync, uniform split, & npz save/load
    tv7 = TerminalVerifiedRing(
        num_cohorts=1,
        batch_per_cohort=8,
        u4=u4_np,
        slots_per_lane=2,
        capacity=32,
        seed=99,
        wire_version=WIRE_VERSION_V73,
    )
    idx_lanes = np.arange(8, dtype=np.int32)
    tok_s = _f32_to_bf16_u16(rng.normal(0.0, 0.5, size=(8, SEQ_LEN, PUBLIC_WIRE_WIDTH)))
    priv_s = _f32_to_bf16_u16(rng.normal(0.0, 0.5, size=(8, SEQ_LEN, PRIV_EXTRA_COLS)))
    ext_s = _f32_to_bf16_u16(rng.normal(0.0, 1.0, size=(8, SEQ_LEN, TOK_EXT_COLS_V73)))
    cf_s = _f32_to_bf16_u16(rng.normal(0.0, 1.0, size=(8, CAND_FEAT_COLS_V73)))
    ev_s = rng.integers(1, 1000, size=(8, 96), dtype=np.uint32)
    el_s = np.full((8,), 85, dtype=np.int32)
    cd_s = np.zeros((8, 16), dtype=np.int8)
    seat_s = np.zeros((8,), dtype=np.int8)
    tv7.store_captured_rows(0, idx_lanes, tok_s, priv_s, ev_s, el_s, cd_s, seat_s, ext_s, cf_s)
    rk4 = np.tile(np.array([[0, 1, 2, 3]], dtype=np.int32), (8, 1))
    n_ver = tv7.commit_terminals(0, np.ones((8,), dtype=np.bool_), rk4)
    assert n_ver == 8 and tv7.v_fill == 7 and tv7.u_fill == 1
    dev_ring = tv7.sync_verified_to_device(dev)
    assert len(dev_ring) == 9
    assert dev_ring[2].shape == (tv7.cap, 96)
    assert dev_ring[7].shape == (tv7.cap, SEQ_LEN, TOK_EXT_COLS_V73)
    assert dev_ring[8].shape == (tv7.cap, CAND_FEAT_COLS_V73)
    ub = tv7.sample_uniform_eval_batch_split(4, dev)
    assert len(ub) == 9 and ub[2].shape == (4, 96) and ub[7].shape == (4, SEQ_LEN, 16)

    with tempfile.TemporaryDirectory() as tmp:
        npz7 = Path(tmp) / "tv_v7.npz"
        tv7.save_state_npz(npz7)
        tv7_reloaded = TerminalVerifiedRing(
            1, 8, u4_np, slots_per_lane=2, capacity=32, seed=99, wire_version=WIRE_VERSION_V73
        )
        tv7_reloaded.load_state_npz(npz7)
        assert tv7_reloaded.v_fill == 7 and tv7_reloaded.u_fill == 1
        assert tv7_reloaded.v_tok_ext is not None and tv7.v_tok_ext is not None
        assert np.array_equal(tv7_reloaded.v_tok_ext[:7], tv7.v_tok_ext[:7])
        assert tv7_reloaded.v_ch_cf is not None and tv7.v_ch_cf is not None
        assert np.array_equal(tv7_reloaded.v_ch_cf[:7], tv7.v_ch_cf[:7])

        # Loading a v6 ring snapshot into a v7 ring must reset cleanly without raising.
        tv6 = TerminalVerifiedRing(1, 8, u4_np, slots_per_lane=2, capacity=32, wire_version=6)
        npz6 = Path(tmp) / "tv_v6.npz"
        tv6.save_state_npz(npz6)
        tv7_reloaded.load_state_npz(npz6)
        assert tv7_reloaded.v_fill == 0 and tv7_reloaded.u_fill == 0

        # 3. OpdShardWriter(wire_version=7) -> OpdShardBuffer(wire_version=7) -> opd_buffer_minibatch_loss
        eval_search_mod = _load_script_module(
            "eval_search_tpu", _TPU_PKG_ROOT / "scripts" / "eval_search_tpu.py"
        )
        shard_dir = Path(tmp) / "opd_shards_v7"
        writer = eval_search_mod.OpdShardWriter(
            shard_dir, shard_size=8, wire_version=WIRE_VERSION_V73
        )
        b_opd = _make_synthetic_batch(rng, B=8, max_events=96, ev_len_hi=90, ext_std=1.5)
        tok128 = np.zeros((8, SEQ_LEN, 128), dtype=np.float32)
        tok128[:, :, :PUBLIC_WIRE_WIDTH] = b_opd["tok_pub"]
        sigma_star = np.zeros((8, 32), dtype=np.float32)
        sigma_star[:, :6] = 1.0 / 6.0
        q_comp = rng.normal(0.0, 0.3, size=(8, 32)).astype(np.float32)
        old_lg = rng.normal(0.0, 0.5, size=(8, 32)).astype(np.float32)
        ov_m = np.array([True, False, True, False, True, False, True, False], dtype=np.bool_)
        writer.append(
            tok_pub_128=tok128,
            events_u32=b_opd["events"],
            event_lens=b_opd["event_lens"],
            desc_bk=b_opd["desc_bk"],
            legal_counts=b_opd["legal_counts"],
            sigma_star=sigma_star,
            q_completed=q_comp,
            old_logits=old_lg,
            override_mask=ov_m,
            dq_gain=np.full((8,), 0.04, dtype=np.float32),
            gamma_purif=np.ones((8,), dtype=np.float32),
            delta_jensen=np.full((8,), 0.01, dtype=np.float32),
            tok_ext_u16=_f32_to_bf16_u16(b_opd["tok_ext"]),
            cand_feat_u16=_f32_to_bf16_u16(b_opd["cand_feat"]),
        )
        writer.flush()
        assert writer.shards_written == 1 and writer.total_written == 8

        buf = OpdShardBuffer(shard_dir, wire_version=WIRE_VERSION_V73, seed=13)
        samp = buf.sample_batch(4)
        assert samp is not None
        assert samp["events_u32"].shape == (4, 96)
        assert samp["tok_ext_u16"].shape == (4, SEQ_LEN, TOK_EXT_COLS_V73)
        assert samp["cand_feat_u16"].shape == (4, 32, CAND_FEAT_COLS_V73)

        a_cfg7 = _tiny_cfg(is_priv_qcritic=False, wire_version=WIRE_VERSION_V73)
        rl7 = V72RlConfig(wire_version=WIRE_VERSION_V73)
        a_p7 = init_model_params(a_cfg7, seed=44)

        def _opd_loss(p):
            return opd_buffer_minibatch_loss(
                p,
                a_cfg7,
                rl7,
                tok_pub_u16=jnp.asarray(samp["tok_pub_u16"]),
                events_u32=jnp.asarray(samp["events_u32"]),
                event_lens=jnp.asarray(samp["event_lens"]),
                desc_bk=jnp.asarray(samp["desc_bk"]),
                legal_counts=jnp.asarray(samp["legal_counts"]),
                sigma_star=jnp.asarray(samp["sigma_star"]),
                q_completed=jnp.asarray(samp["q_completed"]),
                old_logits=jnp.asarray(samp["old_logits"]),
                override_mask=jnp.asarray(samp["override_mask"]),
                dq_gain=jnp.asarray(samp["dq_gain"]),
                gamma_purif=jnp.asarray(samp["gamma_purif"]),
                tok_ext_u16=jnp.asarray(samp["tok_ext_u16"]),
                cand_feat_u16=jnp.asarray(samp["cand_feat_u16"]),
                valid_row_mask=jnp.asarray(samp["valid_row_mask"]),
            )

        (l_opd, _), g_opd = jax.value_and_grad(_opd_loss, has_aux=True)(a_p7)
        assert bool(jnp.isfinite(l_opd))
        for k in V73_WIRE_KEYS:
            assert float(jnp.linalg.norm(g_opd[k])) > 0.0, f"Buffer-OPD {k} got zero grad!"

    # 4. EvalInferParams / BootValInferParams roundtrip & Trainer v6->v7 league anchor auto-upgrade
    a_cfg6 = _tiny_cfg(is_priv_qcritic=False, wire_version=WIRE_VERSION_V72)
    q_cfg6 = _tiny_cfg(is_priv_qcritic=True, wire_version=WIRE_VERSION_V72)
    a_cfg7 = _tiny_cfg(is_priv_qcritic=False, wire_version=WIRE_VERSION_V73)
    q_cfg7 = _tiny_cfg(is_priv_qcritic=True, wire_version=WIRE_VERSION_V73)
    a_p6 = init_model_params(a_cfg6, seed=71)
    q_p6 = init_model_params(q_cfg6, seed=72)
    a_p7_up = ensure_v73_wire_params(a_p6, a_cfg7)
    q_p7_up = ensure_v73_wire_params(q_p6, q_cfg7)

    eval_inf = pack_eval_infer_params(a_p7_up, a_cfg7, None)
    eval_dict = eval_infer_params_to_dict(eval_inf)
    for k in V73_WIRE_KEYS:
        assert k in eval_dict
    boot_inf = pack_boot_val_infer_params(q_p7_up, q_cfg7, None)
    boot_dict = boot_val_infer_params_to_dict(boot_inf)
    assert "stem.w_ext" in boot_dict

    rl_tiny = V72RlConfig(
        wire_version=WIRE_VERSION_V73,
        num_cohorts=1,
        batch_per_cohort=4,
        horizon=2,
        num_minibatches=1,
        tv_critic_slots=0,
        fork_max_count=0,
        v73_new_layer_lr_mult=2.0,
    )
    trainer = Hydra3TpuTrainer(a_cfg7, q_cfg7, rl_tiny, pack_steps=1, auto_warmup_compile=False)
    opp_inf = trainer._get_opp_infer_for_slot(0, a_p6)
    assert opp_inf.stem_w_ext is not None
    assert opp_inf.scorer_w_hero_seat is not None
    assert opp_inf.scorer_chi_geom_emb is not None
    assert opp_inf.scorer_w_cand_feat is not None
    # Verify identity cache hit on same wire_v6 dict reference.
    assert trainer._get_opp_infer_for_slot(0, a_p6) is opp_inf

    # Verify _ensure_opt_state_compat upgrades a wire_v6 TrainState cleanly to wire_v7.
    st6 = make_initial_train_state(a_p6, q_p6, a_cfg6, q_cfg6, device=dev)
    st7 = trainer._ensure_opt_state_compat(st6)
    for k in V73_WIRE_KEYS:
        assert k in st7.actor and k in st7.actor_ema and k in st7.privq and k in st7.privq_ema
    assert "scorer.w_hero_seat" in st7.actor_opt.muon_m
    assert "stem.w_ext" in st7.actor_opt.adam_m
    assert count_params(st7.actor) > count_params(st6.actor)


def test_v73_scratch_init_opt_in() -> None:
    """Verify zero_init_v73=True preserves exact zeros while zero_init_v73=False uses native Gen-0 scales."""
    cfg_a = _tiny_cfg(wire_version=WIRE_VERSION_V73, is_priv_qcritic=False)
    p_zero = init_model_params(cfg_a, seed=31, zero_init_v73=True)
    p_scratch = init_model_params(cfg_a, seed=31, zero_init_v73=False)
    for k in V73_WIRE_KEYS:
        assert float(np.max(np.abs(np.asarray(p_zero[k])))) == 0.0, f"{k} must stay zero by default"
        arr = np.asarray(p_scratch[k], dtype=np.float32)
        assert np.all(np.isfinite(arr))
        rms = float(np.sqrt(np.mean(arr * arr)))
        assert 0.005 < rms < 0.25, f"unexpected scratch init RMS for {k}: {rms}"


def main() -> int:
    tests = (
        test_config_param_delta_and_hyperball_guard,
        test_wire_v6_to_v7_zero_init_exact_parity,
        test_one_step_symmetry_breaking_and_lr_mult,
        test_privq_allk_chosen_parity_and_chi_geom,
        test_buffers_opd_shards_and_trainer_v7_upgrade,
        test_v73_scratch_init_opt_in,
    )
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} Gate G4 v7.3 zero-init tests PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
