"""Host/device batch loading, synthetic batches, and prefetcher helpers."""

from __future__ import annotations

import argparse
import contextlib
import time
from typing import Any, cast

import jax
import numpy as np

from hydra3_tpu.cli.train_bc.config import estimate_sched_total_steps
from hydra3_tpu.cli.train_bc.types import (
    K_MAX,
    BcBatch,
    BcPrivqDeviceBatch,
    BcTrainConfig,
    _PrefetchedActorBatch,
)
from hydra3_tpu.config import (
    CAND_FEAT_COLS_V73,
    MAX_EVENTS_V72,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V72,
    V72ModelConfig,
    wire_has_cand_feat,
    wire_has_tok_ext,
)


def host_dict_to_device_batch(
    raw: dict[str, Any],
    device: jax.Device,
    actor_cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
    *,
    for_eval: bool = False,
) -> BcBatch:
    """Transfer ONLY required arrays of a host batch dict to `device` (cutting H2D by ~47%)."""
    is_cpu = device.platform == "cpu"

    def _put(arr: np.ndarray | None) -> jax.Array | None:
        if arr is None:
            return None
        return jax.device_put(np.array(arr, copy=True) if is_cpu else arr, device)

    need_tok_ext = actor_cfg.has_tok_ext
    need_cand_feat = actor_cfg.has_cand_feat
    need_ev = actor_cfg.enable_event_gru
    need_priv = bc_cfg.need_priv_extra
    need_b1 = (not for_eval) and bc_cfg.need_b1
    need_b2 = (not for_eval) and bc_cfg.need_b2
    need_rk4 = bc_cfg.need_final_rank4
    need_dpts = bc_cfg.need_kyoku_dpts
    need_cmask = bc_cfg.need_critic_mask

    raw_tuple = (
        raw["tok_pub_u16"],
        raw.get("priv_extra_u16") if need_priv else None,
        raw.get("tok_ext_u16") if need_tok_ext else None,
        raw.get("cand_feat_u16") if need_cand_feat else None,
        raw.get("events_u32") if need_ev else None,
        raw.get("event_lens_i32") if need_ev else None,
        raw["cand_desc_i8"],
        raw["cand_mask_u8"],
        raw["chosen_idx_i32"],
        raw["actor_weight_f32"],
        raw.get("forced_u8"),
        raw.get("final_rank4_u8") if need_rk4 else None,
        raw.get("kyoku_dpts_f32") if need_dpts else None,
        raw.get("critic_mask_f32") if need_cmask else None,
        raw.get("b1_target_u8") if need_b1 else None,
        raw.get("b2_wait_u8") if need_b2 else None,
        raw.get("b2_danger_u8") if need_b2 else None,
    )
    if is_cpu:
        return BcBatch(*(_put(x) for x in raw_tuple))
    return BcBatch(*jax.device_put(raw_tuple, device))


def host_privq_dict_to_device_batch(
    raw: dict[str, Any],
    device: jax.Device,
    privq_cfg: V72ModelConfig,
    bc_cfg: BcTrainConfig,
) -> BcPrivqDeviceBatch:
    """Transfer ONLY required arrays of a compacted host PrivQ batch dict to `device`."""
    is_cpu = device.platform == "cpu"

    def _put(arr: np.ndarray | None) -> jax.Array | None:
        if arr is None:
            return None
        return jax.device_put(np.array(arr, copy=True) if is_cpu else arr, device)

    need_tok_ext = privq_cfg.has_tok_ext
    need_cand_feat = privq_cfg.has_cand_feat
    need_ev = privq_cfg.enable_event_gru
    need_dpts = bc_cfg.critic_hlgauss_weight > 0.0

    raw_tuple = (
        raw["tok_pub_u16"],
        raw["priv_extra_u16"],
        raw.get("tok_ext_u16") if need_tok_ext else None,
        raw.get("cand_feat_u16") if need_cand_feat else None,
        raw.get("events_u32") if need_ev else None,
        raw.get("event_lens_i32") if need_ev else None,
        raw["cand_desc_i8"],
        raw["cand_mask_u8"],
        raw["chosen_idx_i32"],
        raw["final_rank4_u8"],
        raw.get("kyoku_dpts_f32") if need_dpts else None,
        raw["critic_mask_f32"],
    )
    vals = [_put(x) for x in raw_tuple] if is_cpu else list(jax.device_put(raw_tuple, device))
    (
        tok_pub_u16,
        priv_extra_u16,
        tok_ext_u16,
        cand_feat_u16,
        events_u32,
        event_lens_i32,
        cand_desc_i8,
        cand_mask_u8,
        chosen_idx_i32,
        final_rank4_u8,
        kyoku_dpts_f32,
        critic_mask_f32,
    ) = vals
    return BcPrivqDeviceBatch(
        tok_pub_u16=cast(jax.Array, tok_pub_u16),
        priv_extra_u16=cast(jax.Array, priv_extra_u16),
        tok_ext_u16=tok_ext_u16,
        cand_feat_u16=cand_feat_u16,
        events_u32=events_u32,
        event_lens_i32=event_lens_i32,
        cand_desc_i8=cast(jax.Array, cand_desc_i8),
        cand_mask_u8=cast(jax.Array, cand_mask_u8),
        chosen_idx_i32=cast(jax.Array, chosen_idx_i32),
        final_rank4_u8=cast(jax.Array, final_rank4_u8),
        kyoku_dpts_f32=kyoku_dpts_f32,
        critic_mask_f32=cast(jax.Array, critic_mask_f32),
    )


def make_synthetic_batch_np(
    rng: np.random.Generator,
    global_batch: int,
    *,
    wire_version: int = WIRE_VERSION_V72,
    max_events: int = MAX_EVENTS_V72,
    include_forced: bool = True,
    pad_tail: int = 0,
) -> dict[str, Any]:
    """Generate a valid synthetic Mahjong BC host batch matching `BcTpuPrefetcher.pop_batch()`."""
    G = int(global_batch)
    n_valid = max(0, G - max(0, int(pad_tail)))
    # Random BF16 tokens encoded directly as uint16 via float32 upper-16 bit-shift.
    tok_f32 = rng.normal(0.0, 0.25, size=(G, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    tok_pub_u16 = (tok_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    priv_f32 = rng.normal(0.0, 0.25, size=(G, SEQ_LEN, PRIV_EXTRA_COLS)).astype(np.float32)
    priv_extra_u16 = (priv_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)

    tok_ext_u16: np.ndarray | None = None
    cand_feat_u16: np.ndarray | None = None
    if wire_has_tok_ext(wire_version):
        ext_f32 = rng.normal(0.0, 0.25, size=(G, SEQ_LEN, TOK_EXT_COLS_V73)).astype(np.float32)
        tok_ext_u16 = (ext_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    if wire_has_cand_feat(wire_version):
        cf_f32 = rng.normal(0.0, 0.25, size=(G, K_MAX, CAND_FEAT_COLS_V73)).astype(np.float32)
        cand_feat_u16 = (cf_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)

    events_u32 = np.zeros((G, max_events), dtype=np.uint32)
    event_lens_i32 = rng.integers(4, min(max_events, 48) + 1, size=(G,), dtype=np.int32)
    for b in range(n_valid):
        el = int(event_lens_i32[b])
        seats = rng.integers(0, 4, size=(el,), dtype=np.uint32)
        kinds = rng.integers(1, 9, size=(el,), dtype=np.uint32)
        tiles = rng.integers(0, 37, size=(el,), dtype=np.uint32)
        turns = rng.integers(0, 8, size=(el,), dtype=np.uint32)
        events_u32[b, :el] = seats | (kinds << 2) | (tiles << 6) | (turns << 13)

    cand_desc_i8 = np.full((G, K_MAX, 16), -1, dtype=np.int8)
    cand_mask_u8 = np.zeros((G, K_MAX), dtype=np.uint8)
    chosen_idx_i32 = np.full((G,), -1, dtype=np.int32)
    actor_weight_f32 = np.zeros((G,), dtype=np.float32)
    forced_u8 = np.zeros((G,), dtype=np.uint8)
    final_rank4_u8 = np.full((G, 4), 255, dtype=np.uint8)
    kyoku_dpts_f32 = np.zeros((G,), dtype=np.float32)
    critic_mask_f32 = np.zeros((G,), dtype=np.float32)
    b1_target_u8 = np.zeros((G, 4, 37), dtype=np.uint8)
    b2_wait_u8 = np.zeros((G, 3, 34), dtype=np.uint8)
    b2_danger_u8 = np.zeros((G, 3, 34), dtype=np.uint8)

    lcs = rng.integers(2, 15, size=(n_valid,), dtype=np.int32)
    for b in range(n_valid):
        lc = int(lcs[b])
        cand_mask_u8[b, :lc] = 1
        for k in range(lc):
            face = (b + k * 3) % 34
            cand_desc_i8[b, k, 0] = np.int8(face)
            cand_desc_i8[b, k, 1] = np.int8(1)  # discard
            cand_desc_i8[b, k, 3] = np.int8(face)
            cand_desc_i8[b, k, 7] = np.int8(face)
        chosen_idx_i32[b] = int(rng.integers(0, lc))
        actor_weight_f32[b] = float(rng.uniform(0.5, 2.0))
        final_rank4_u8[b] = rng.permutation(4).astype(np.uint8)
        kyoku_dpts_f32[b] = float(rng.normal(0.0, 4000.0))
        critic_mask_f32[b] = 1.0
        # Valid unseen tile counts across 4 zones (3 opponents + wall) x 37 tiles.
        b1_target_u8[b, 0, :13] = 1
        b1_target_u8[b, 1, 13:26] = 1
        b1_target_u8[b, 2, 26:34] = 1
        b1_target_u8[b, 2, 34:37] = 1
        b1_target_u8[b, 3, :20] = 1
        b2_wait_u8[b, 0, (b % 34)] = 1
        b2_danger_u8[b, 0, (b % 34)] = 1

    if pad_tail > 0:
        event_lens_i32[n_valid:] = 0

    out: dict[str, Any] = {
        "slot_id": 0,
        "valid_count": n_valid,
        "dropped_forced": 0,
        "mismatches": 0,
        "rust_ms": 0.0,
        "encode_ms": 0.0,
        "tok_pub_u16": tok_pub_u16,
        "priv_extra_u16": priv_extra_u16,
        "tok_ext_u16": tok_ext_u16,
        "cand_feat_u16": cand_feat_u16,
        "events_u32": events_u32,
        "event_lens_i32": event_lens_i32,
        "cand_desc_i8": cand_desc_i8,
        "cand_mask_u8": cand_mask_u8,
        "chosen_idx_i32": chosen_idx_i32,
        "actor_weight_f32": actor_weight_f32,
        "final_rank4_u8": final_rank4_u8,
        "kyoku_dpts_f32": kyoku_dpts_f32,
        "critic_mask_f32": critic_mask_f32,
        "b1_target_u8": b1_target_u8,
        "b2_wait_u8": b2_wait_u8,
        "b2_danger_u8": b2_danger_u8,
    }
    if include_forced:
        out["forced_u8"] = forced_u8
    return out


def select_privq_val_metric(
    bc_cfg: BcTrainConfig, *, val_q_ce: float, val_v_ce: float, val_q_mse: float = 0.0
) -> float:
    """Return canonical best-checkpoint selection metric for PrivQCritic.

    - Pure-V Skip (`q_rk4_weight <= 0 and q_mse_weight <= 0`): `val_v_ce`.
    - Distributional Q (`q_rk4_weight > 0`): `val_q_ce + 0.5 * val_v_ce`.
    - Scalar Q-MSE only (`q_rk4_weight <= 0 and q_mse_weight > 0`): `val_q_mse + 0.5 * val_v_ce`.
    """
    if bc_cfg.pure_v_mode:
        return float(val_v_ce)
    if bc_cfg.q_rk4_weight > 0.0:
        return float(val_q_ce) + 0.5 * float(val_v_ce)
    return float(val_q_mse) + 0.5 * float(val_v_ce)


def create_bc_train_prefetcher(
    prefetcher_cls: Any,
    *,
    augment_mode: int = 0,
    **kwargs: Any,
) -> Any:
    """Construct train-stream `BcTpuPrefetcher` forwarding `augment_mode` with legacy fallback."""
    aug_m = int(augment_mode)
    if bool(kwargs.get("is_val", False)) and aug_m != 0:
        raise ValueError("Validation BcTpuPrefetcher must never enable augment_mode > 0")
    try:
        return prefetcher_cls(**kwargs, augment_mode=aug_m)
    except TypeError as exc:
        msg = str(exc)
        missing_kwarg = (
            ("augment_mode" in msg)
            or ("incompatible function arguments" in msg)
            or ("unexpected keyword" in msg)
        )
        if not missing_kwarg:
            raise
        if aug_m > 0:
            raise RuntimeError(
                f"--augment-mode={aug_m} requires a _mahcu_tpu_ext build supporting "
                "BcTpuPrefetcher(..., augment_mode=...); rebuild hydra3_tpu/cpp."
            ) from exc
        return prefetcher_cls(**kwargs)


def create_train_prefetcher(
    args: argparse.Namespace,
    *,
    train_dirs: list[str],
    val_dirs: list[str],
    bc_cfg: BcTrainConfig,
    eff_privq_bs: int,
    eff_rust_workers: int,
    eff_encode_workers: int,
) -> tuple[Any, Any, int, int, int, int]:
    """Create the train-stream prefetcher (or synthetic step budget) and manifest counts."""
    mext: Any = None
    pf: Any = None
    train_games = 0
    val_games = 0
    try:
        if args.synthetic_bench:
            max_steps = int(args.max_steps) if int(args.max_steps) > 0 else 40
            sched_total_steps = (
                int(args.sched_total_steps) if int(args.sched_total_steps) > 0 else max_steps
            )
        else:
            import _mahcu_tpu_ext as mext_mod

            mext = mext_mod
            pf = create_bc_train_prefetcher(
                mext.BcTpuPrefetcher,
                tables_dir=str(args.tables_dir),
                train_dirs=train_dirs,
                val_dirs=val_dirs,
                manifest_cache=str(args.manifest_cache),
                batch_size=bc_cfg.global_batch,
                wire_version=bc_cfg.wire_version,
                max_events=bc_cfg.max_events,
                max_cands=K_MAX,
                reservoir_decisions=int(args.reservoir_decisions),
                chunk_decisions=int(args.chunk_decisions),
                rust_workers=eff_rust_workers,
                encode_workers=eff_encode_workers,
                seed=int(args.seed),
                tenhou_00a9_only=bool(args.tenhou_00a9_only),
                privq_factorization_a=bool(bc_cfg.privq_factorization_a),
                critic_subsample_kyoku=bool(args.critic_subsample_kyoku),
                drop_forced=bool(args.drop_forced),
                privq_batch_size=int(eff_privq_bs),
                is_val=False,
                epochs=max(1, int(args.epochs)),
                augment_mode=int(args.augment_mode),
            )
            msum = pf.manifest_summary()
            train_games = int(msum.get("train_games", 0))
            val_games = int(msum.get("val_games", 0))
            if train_games <= 0:
                raise RuntimeError("BcTpuPrefetcher manifest contains 0 training games")
            max_steps = int(args.max_steps)
            sched_total_steps = estimate_sched_total_steps(
                train_games=train_games,
                epochs=max(1, int(args.epochs)),
                global_batch=bc_cfg.global_batch,
                max_steps=max_steps,
                sched_total_steps=int(args.sched_total_steps),
                drop_forced=bool(args.drop_forced),
            )
    except BaseException:
        if pf is not None:
            with contextlib.suppress(RuntimeError, OSError):
                pf.close()
        raise
    return mext, pf, train_games, val_games, max_steps, sched_total_steps


def build_synthetic_device_slots(
    args: argparse.Namespace,
    *,
    bc_cfg: BcTrainConfig,
    eff_privq_bs: int,
    compact_privq: bool,
    actor_cfg: V72ModelConfig,
    actor_bc_cfg: BcTrainConfig,
    privq_cfg: V72ModelConfig,
    device: jax.Device,
) -> tuple[list[BcBatch], list[int], list[BcPrivqDeviceBatch]]:
    """Prime the synthetic benchmark's two H2D double-buffer slots on device."""
    synth_dev_slots: list[BcBatch] = []
    synth_ev_trunc_counts: list[int] = []
    synth_pq_slots: list[BcPrivqDeviceBatch] = []
    if args.synthetic_bench:
        rng_s = np.random.default_rng(int(args.seed))
        for _ in range(2):
            h_syn = make_synthetic_batch_np(
                rng_s,
                bc_cfg.global_batch,
                wire_version=bc_cfg.wire_version,
                max_events=bc_cfg.max_events,
            )
            synth_ev_trunc_counts.append(
                int(np.count_nonzero(h_syn["event_lens_i32"] >= bc_cfg.max_events))
            )
            synth_dev_slots.append(
                host_dict_to_device_batch(h_syn, device, actor_cfg, actor_bc_cfg, for_eval=False)
            )
        jax.block_until_ready(synth_dev_slots)
        if compact_privq:
            for _ in range(2):
                h_pq_syn = make_synthetic_batch_np(
                    rng_s,
                    eff_privq_bs,
                    wire_version=bc_cfg.wire_version,
                    max_events=bc_cfg.max_events,
                )
                synth_pq_slots.append(
                    host_privq_dict_to_device_batch(h_pq_syn, device, privq_cfg, bc_cfg)
                )
            jax.block_until_ready(synth_pq_slots)
    return synth_dev_slots, synth_ev_trunc_counts, synth_pq_slots


def fetch_next_device_batch(
    step_idx_0: int,
    *,
    args: argparse.Namespace,
    max_steps: int,
    synth_dev_slots: list[BcBatch],
    synth_ev_trunc_counts: list[int],
    pf: Any,
    bc_cfg: BcTrainConfig,
    actor_cfg: V72ModelConfig,
    actor_bc_cfg: BcTrainConfig,
    device: jax.Device,
) -> _PrefetchedActorBatch | None:
    """Pop the next host batch (or synthetic slot) and transfer it to device."""
    if args.synthetic_bench:
        if max_steps > 0 and step_idx_0 >= max_steps:
            return None
        return _PrefetchedActorBatch(
            batch=synth_dev_slots[step_idx_0 & 1],
            slot_id=-1,
            valid_count=bc_cfg.global_batch,
            dropped_forced=0,
            mismatches=0,
            rust_ms=0.0,
            encode_ms=0.0,
            h2d_ms=0.0,
            host_wait_ms=0.0,
            ev_trunc_count=synth_ev_trunc_counts[step_idx_0 & 1],
        )
    assert pf is not None
    t_wait0 = time.perf_counter()
    h_batch = pf.pop_batch()
    host_wait_ms = (time.perf_counter() - t_wait0) * 1.0e3
    if h_batch is None:
        return None
    valid_n = int(h_batch["valid_count"])
    ev_lens_h = h_batch.get("event_lens_i32")
    ev_trunc_count = (
        int(np.count_nonzero(np.asarray(ev_lens_h)[:valid_n] >= bc_cfg.max_events))
        if (ev_lens_h is not None and valid_n > 0)
        else 0
    )
    t_h2d0 = time.perf_counter()
    d_batch = host_dict_to_device_batch(h_batch, device, actor_cfg, actor_bc_cfg, for_eval=False)
    h2d_ms = (time.perf_counter() - t_h2d0) * 1.0e3
    return _PrefetchedActorBatch(
        batch=d_batch,
        slot_id=int(h_batch["slot_id"]),
        valid_count=valid_n,
        dropped_forced=int(h_batch.get("dropped_forced", 0)),
        mismatches=int(h_batch.get("mismatches", 0)),
        rust_ms=float(h_batch.get("rust_ms", 0.0)),
        encode_ms=float(h_batch.get("encode_ms", 0.0)),
        h2d_ms=h2d_ms,
        host_wait_ms=host_wait_ms,
        ev_trunc_count=ev_trunc_count,
    )
