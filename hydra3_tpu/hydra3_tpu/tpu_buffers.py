"""Production TPU Critic Replay (On-HBM) & Delayed Terminal-Verified Critic Ring (Host RAM).

- CriticReplayRing: Stores compact critic-only training microbatches directly in TPU HBM
  (~540 MB/gen -> 4 gens = 2.16 GiB / 8 gens = 4.32 GiB out of 31.25 GiB v6e HBM).
  Performs SplitMix64-seeded Fisher-Yates group shuffling across past generations for
  decorrelated asymmetric critic replay (Miai C / Stage-2 recipe).
- TerminalVerifiedRing (Commit D.1 + E): Maintains S=4 pending snapshots per live lane
  in host Genoa RAM (slot 0 = exact uniform reservoir; slots 1..3 = strategic priority
  reservoir for Riichi/meld/Oorasu states). Stamps exact ground-truth 4-seat terminal
  ranks on `term_done == 1` with zero extra rollouts, providing co-accumulated TV
  batches + unbiased read-only EMA uniform evaluation batches.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class CriticReplayGroup(NamedTuple):
    """Compact critic-only microbatch group kept resident in TPU HBM (~17 MB per B=2048 group)."""

    tok_pub_bf16: jax.Array      # [B_micro, 39, 96] bf16
    priv_extra_bf16: jax.Array   # [B_micro, 39, 8] bf16
    events_u32: jax.Array        # [B_micro, 72] u32
    event_lens: jax.Array        # [B_micro] i32
    chosen_desc_i8: jax.Array    # [B_micro, 16] i8
    returns: jax.Array           # [B_micro] f32
    rank4_soft_tgt: jax.Array    # [B_micro, 4, 4] f32
    hlgauss_tgt: jax.Array       # [B_micro] f32
    hlgauss_mask: jax.Array      # [B_micro] f32


class CriticReplayRing:
    """On-HBM circular buffer of past generations' compact CriticReplayGroup slices."""

    def __init__(self, max_gens: int, groups_per_gen: int) -> None:
        self.max_gens = max(0, int(max_gens))
        self.groups_per_gen = int(groups_per_gen)
        self._gens: list[list[CriticReplayGroup]] = []
        self._write_idx = 0

    @property
    def num_gens(self) -> int:
        return len(self._gens)

    def push_generation(self, groups: list[CriticReplayGroup]) -> None:
        if self.max_gens <= 0:
            return
        if len(self._gens) < self.max_gens:
            self._gens.append(groups)
        else:
            self._gens[self._write_idx] = groups
            self._write_idx = (self._write_idx + 1) % self.max_gens

    def sample_shuffled_groups(self, count: int, seed: int) -> list[CriticReplayGroup]:
        """Return `count` groups sampled without replacement (when possible) via Fisher-Yates."""
        flat = [g for gen_grps in self._gens for g in gen_grps]
        if not flat or count <= 0:
            return []
        rng = np.random.default_rng(seed)
        if count <= len(flat):
            idx = rng.choice(len(flat), size=count, replace=False)
        else:
            idx = rng.choice(len(flat), size=count, replace=True)
        return [flat[int(i)] for i in idx]


class TerminalVerifiedRing:
    """Host-RAM Commit-D.1 + E Delayed Terminal-Verified Critic Ring (S=4 pending/lane)."""

    def __init__(
        self,
        num_cohorts: int,
        batch_per_cohort: int,
        u4: np.ndarray,
        *,
        slots_per_lane: int = 4,
        capacity: int = 16384,
        unif_eval_cap: int = 2048,
        seed: int = 777,
    ) -> None:
        self.C = int(num_cohorts)
        self.Bc = int(batch_per_cohort)
        self.L = self.C * self.Bc
        self.S = max(1, int(slots_per_lane))
        self.cap = max(256, int(capacity))
        self.unif_cap = max(256, int(unif_eval_cap))
        self.u4 = np.asarray(u4, dtype=np.float32)
        self.rng = np.random.default_rng(seed)

        # Pending snapshots per lane [L, S, ...] (~34 MB for L=1024, S=4)
        self.p_valid = np.zeros((self.L, self.S), dtype=np.bool_)
        self.p_prio = np.full((self.L, self.S), -1.0e9, dtype=np.float32)
        self.p_seen_unif = np.zeros((self.L,), dtype=np.int32)
        self.p_tok_pub = np.zeros((self.L, self.S, 39, 96), dtype=np.uint16)
        self.p_priv_ex = np.zeros((self.L, self.S, 39, 8), dtype=np.uint16)
        self.p_events = np.zeros((self.L, self.S, 72), dtype=np.uint32)
        self.p_ev_lens = np.zeros((self.L, self.S), dtype=np.int32)
        self.p_ch_desc = np.zeros((self.L, self.S, 16), dtype=np.int8)
        self.p_seat = np.zeros((self.L, self.S), dtype=np.int8)

        # Verified training ring [cap, ...] (~138 MB for cap=16384)
        self.v_tok_pub = np.zeros((self.cap, 39, 96), dtype=np.uint16)
        self.v_priv_ex = np.zeros((self.cap, 39, 8), dtype=np.uint16)
        self.v_events = np.zeros((self.cap, 72), dtype=np.uint32)
        self.v_ev_lens = np.zeros((self.cap,), dtype=np.int32)
        self.v_ch_desc = np.zeros((self.cap, 16), dtype=np.int8)
        self.v_ret = np.zeros((self.cap,), dtype=np.float32)
        self.v_rk4 = np.zeros((self.cap, 4, 4), dtype=np.float32)
        self.v_fill = 0
        self.v_ptr = 0
        self.v_committed_total = 0
        self.u_committed_total = 0
        self.verified_total = 0

        # Separate STRICTLY HELD-OUT UNIFORM-ONLY read-only EMA evaluation ring (Commit-E + P0.1).
        # Lanes satisfying _is_heldout_lane(gl) (1/8 independent matches, disjoint Philox walls)
        # commit ONLY slot 0 into u_* and NEVER enter v_* training targets. Training lanes commit
        # slots 0..S-1 ONLY into v_* and NEVER enter u_*.
        self.u_tok_pub = np.zeros((self.unif_cap, 39, 96), dtype=np.uint16)
        self.u_priv_ex = np.zeros((self.unif_cap, 39, 8), dtype=np.uint16)
        self.u_events = np.zeros((self.unif_cap, 72), dtype=np.uint32)
        self.u_ev_lens = np.zeros((self.unif_cap,), dtype=np.int32)
        self.u_ch_desc = np.zeros((self.unif_cap, 16), dtype=np.int8)
        self.u_ret = np.zeros((self.unif_cap,), dtype=np.float32)
        self.u_rk4 = np.zeros((self.unif_cap, 4, 4), dtype=np.float32)
        self.u_fill = 0
        self.u_ptr = 0
        self._dev_cache: tuple[jax.Array, ...] | None = None
        self._dev_cache_ver: int = -1
        self._dev_cache_device: jax.Device | None = None

    def is_heldout_lane(self, global_lane: int) -> bool:
        """Reserve 1/8 independent game lanes exclusively for read-only held-out TV calibration."""
        if self.L >= 8:
            return (int(global_lane) & 7) == 0
        if self.L >= 2:
            return int(global_lane) == 0
        return False

    def _heldout_mask_cohort(self, cohort: int) -> np.ndarray:
        base = cohort * self.Bc
        lanes = np.arange(base, base + self.Bc, dtype=np.int32)
        if self.L >= 8:
            return (lanes & 7) == 0
        if self.L >= 2:
            return lanes == 0
        return np.zeros((self.Bc,), dtype=np.bool_)

    def capture_step(
        self,
        cohort: int,
        tok_pub_u16: np.ndarray,      # [Bc, 39, 96]
        priv_extra_u16: np.ndarray,   # [Bc, 39, 8]
        events_u32: np.ndarray,       # [Bc, 72]
        event_lens: np.ndarray,       # [Bc]
        chosen_desc_i8: np.ndarray,   # [Bc, 16]
        actor_seat: np.ndarray,       # [Bc]
        legal_counts: np.ndarray,     # [Bc]
        call_opp: np.ndarray,         # [Bc] u8
        riichi_opp: np.ndarray,       # [Bc] u8
    ) -> None:
        """Sub-millisecond vectorized reservoir capture into pending slots (slot 0=unif, 1..S-1=priority)."""
        base = cohort * self.Bc
        lanes = np.arange(base, base + self.Bc, dtype=np.int32)
        active = legal_counts >= 2
        if not np.any(active):
            return

        # 1. Slot 0: Exact uniform reservoir across every non-trivial decision in the hanchan
        self.p_seen_unif[lanes] += active.astype(np.int32)
        u_draw = self.rng.random(self.Bc)
        take_u = active & (u_draw * np.maximum(self.p_seen_unif[lanes], 1) < 1.0)
        if np.any(take_u):
            idx = np.flatnonzero(take_u)
            gl = lanes[idx]
            self.p_valid[gl, 0] = True
            self.p_tok_pub[gl, 0] = tok_pub_u16[idx]
            self.p_priv_ex[gl, 0] = priv_extra_u16[idx]
            self.p_events[gl, 0] = events_u32[idx]
            self.p_ev_lens[gl, 0] = event_lens[idx]
            self.p_ch_desc[gl, 0] = chosen_desc_i8[idx]
            self.p_seat[gl, 0] = actor_seat[idx].astype(np.int8)

        # 2. Slots 1..S-1: Priority reservoir (training lanes ONLY; held-out calibration lanes
        # only ever commit uniform slot 0 and never enter training).
        if self.S > 1:
            train_active = active & (~self._heldout_mask_cohort(cohort))
            weight = 1.0 + 3.0 * riichi_opp.astype(np.float32) + 2.0 * call_opp.astype(np.float32)
            # Log-key = log(U) / weight (larger = higher priority)
            key = np.log(np.maximum(self.rng.random(self.Bc), 1.0e-7)).astype(np.float32) / weight
            sub_prio = self.p_prio[lanes, 1:]  # [Bc, S-1]
            min_slot = np.argmin(sub_prio, axis=1)  # [Bc] in 0..S-2
            min_val = sub_prio[np.arange(self.Bc), min_slot]
            take_p = train_active & (key > min_val)
            if np.any(take_p):
                idx = np.flatnonzero(take_p)
                gl = lanes[idx]
                sl = min_slot[idx] + 1
                self.p_valid[gl, sl] = True
                self.p_prio[gl, sl] = key[idx]
                self.p_tok_pub[gl, sl] = tok_pub_u16[idx]
                self.p_priv_ex[gl, sl] = priv_extra_u16[idx]
                self.p_events[gl, sl] = events_u32[idx]
                self.p_ev_lens[gl, sl] = event_lens[idx]
                self.p_ch_desc[gl, sl] = chosen_desc_i8[idx]
                self.p_seat[gl, sl] = actor_seat[idx].astype(np.int8)

    def commit_terminals(self, cohort: int, term_done: np.ndarray, term_rank4: np.ndarray) -> int:
        """Stamp exact terminal 4-seat ranks onto pending snapshots of finished hanchans."""
        done_local = np.flatnonzero(term_done)
        if done_local.size == 0:
            return 0
        base = cohort * self.Bc
        committed = 0
        for b in done_local:
            gl = base + int(b)
            ranks_abs = np.clip(term_rank4[b].astype(np.int32), 0, 3)  # [4] rank of abs seat p
            heldout = self.is_heldout_lane(gl)
            if heldout:
                # Match-level strictly held-out calibration lane: slot 0 -> u_* ONLY (never v_*!)
                if self.p_valid[gl, 0]:
                    seat = int(self.p_seat[gl, 0]) & 3
                    rel_onehot = np.zeros((4, 4), dtype=np.float32)
                    for rel in range(4):
                        abs_p = (seat + rel) & 3
                        rel_onehot[rel, ranks_abs[abs_p]] = 1.0
                    ret_hero = float(self.u4[ranks_abs[seat]])
                    up = self.u_ptr
                    self.u_tok_pub[up] = self.p_tok_pub[gl, 0]
                    self.u_priv_ex[up] = self.p_priv_ex[gl, 0]
                    self.u_events[up] = self.p_events[gl, 0]
                    self.u_ev_lens[up] = self.p_ev_lens[gl, 0]
                    self.u_ch_desc[up] = self.p_ch_desc[gl, 0]
                    self.u_ret[up] = ret_hero
                    self.u_rk4[up] = rel_onehot
                    self.u_ptr = (up + 1) % self.unif_cap
                    self.u_fill = min(self.u_fill + 1, self.unif_cap)
                    self.u_committed_total += 1
                    committed += 1
            else:
                # Training lane: commit all valid slots into v_* ONLY (never u_*!)
                for s in range(self.S):
                    if not self.p_valid[gl, s]:
                        continue
                    seat = int(self.p_seat[gl, s]) & 3
                    rel_onehot = np.zeros((4, 4), dtype=np.float32)
                    for rel in range(4):
                        abs_p = (seat + rel) & 3
                        rel_onehot[rel, ranks_abs[abs_p]] = 1.0
                    ret_hero = float(self.u4[ranks_abs[seat]])

                    wp = self.v_ptr
                    self.v_tok_pub[wp] = self.p_tok_pub[gl, s]
                    self.v_priv_ex[wp] = self.p_priv_ex[gl, s]
                    self.v_events[wp] = self.p_events[gl, s]
                    self.v_ev_lens[wp] = self.p_ev_lens[gl, s]
                    self.v_ch_desc[wp] = self.p_ch_desc[gl, s]
                    self.v_ret[wp] = ret_hero
                    self.v_rk4[wp] = rel_onehot
                    self.v_ptr = (wp + 1) % self.cap
                    self.v_fill = min(self.v_fill + 1, self.cap)
                    self.v_committed_total += 1
                    committed += 1

            # Clear pending slots for the newly reset hanchan
            self.p_valid[gl, :] = False
            self.p_prio[gl, :] = -1.0e9
            self.p_seen_unif[gl] = 0

        self.verified_total += committed
        return committed

    def _put_indices(
        self,
        idx: np.ndarray,
        tok_pub_arr: np.ndarray,
        priv_ex_arr: np.ndarray,
        ev_arr: np.ndarray,
        evl_arr: np.ndarray,
        desc_arr: np.ndarray,
        ret_arr: np.ndarray,
        rk4_arr: np.ndarray,
        device: jax.Device,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        d = jax.device_put(
            (
                tok_pub_arr[idx].copy(),
                priv_ex_arr[idx].copy(),
                ev_arr[idx].copy(),
                evl_arr[idx].copy(),
                desc_arr[idx].copy(),
                ret_arr[idx].copy(),
                rk4_arr[idx].copy(),
            ),
            device,
        )
        tok_priv = jnp.concatenate(
            [
                jax.lax.bitcast_convert_type(d[0], jnp.bfloat16),
                jax.lax.bitcast_convert_type(d[1], jnp.bfloat16),
            ],
            axis=-1,
        )
        return tok_priv, d[2], d[3], d[4], d[5], d[6]

    def _put_indices_split(
        self,
        idx: np.ndarray,
        tok_pub_arr: np.ndarray,
        priv_ex_arr: np.ndarray,
        ev_arr: np.ndarray,
        evl_arr: np.ndarray,
        desc_arr: np.ndarray,
        ret_arr: np.ndarray,
        rk4_arr: np.ndarray,
        device: jax.Device,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Transfer split-stem (tok_pub_bf16, priv_ex_bf16, ...) to TPU with ZERO 64 MB concat!"""
        d = jax.device_put(
            (
                tok_pub_arr[idx].copy(),
                priv_ex_arr[idx].copy(),
                ev_arr[idx].copy(),
                evl_arr[idx].copy(),
                desc_arr[idx].copy(),
                ret_arr[idx].copy(),
                rk4_arr[idx].copy(),
            ),
            device,
        )
        return (
            jax.lax.bitcast_convert_type(d[0], jnp.bfloat16),
            jax.lax.bitcast_convert_type(d[1], jnp.bfloat16),
            d[2],
            d[3],
            d[4],
            d[5],
            d[6],
        )

    def sync_verified_to_device(self, device: jax.Device) -> tuple[jax.Array, ...]:
        """Cache contiguous split-stem verified ring tensors in TPU HBM (re-syncs only on new commits)."""
        if (
            self._dev_cache is not None
            and self._dev_cache_ver == self.verified_total
            and self._dev_cache_device == device
        ):
            return self._dev_cache
        n = max(1, self.v_fill)
        d = jax.device_put(
            (
                self.v_tok_pub[:n].copy(),
                self.v_priv_ex[:n].copy(),
                self.v_events[:n].copy(),
                self.v_ev_lens[:n].copy(),
                self.v_ch_desc[:n].copy(),
                self.v_ret[:n].copy(),
                self.v_rk4[:n].copy(),
            ),
            device,
        )
        self._dev_cache = (
            jax.lax.bitcast_convert_type(d[0], jnp.bfloat16),
            jax.lax.bitcast_convert_type(d[1], jnp.bfloat16),
            d[2],
            d[3],
            d[4],
            d[5],
            d[6],
        )
        self._dev_cache_ver = self.verified_total
        self._dev_cache_device = device
        return self._dev_cache

    def sample_train_batch(self, batch_size: int, device: jax.Device):
        idx = self.rng.integers(0, self.v_fill, size=batch_size)
        return self._put_indices(
            idx, self.v_tok_pub, self.v_priv_ex, self.v_events, self.v_ev_lens,
            self.v_ch_desc, self.v_ret, self.v_rk4, device,
        )

    def sample_train_batch_split(self, batch_size: int, device: jax.Device):
        """Sample split-stem (tok_pub_bf16, priv_ex_bf16, ...) training batch with zero concat."""
        idx = self.rng.integers(0, self.v_fill, size=batch_size)
        return self._put_indices_split(
            idx, self.v_tok_pub, self.v_priv_ex, self.v_events, self.v_ev_lens,
            self.v_ch_desc, self.v_ret, self.v_rk4, device,
        )

    def sample_uniform_eval_batch(self, batch_size: int, device: jax.Device):
        replace = self.u_fill < batch_size
        idx = self.rng.choice(self.u_fill, size=batch_size, replace=replace)
        return self._put_indices(
            idx, self.u_tok_pub, self.u_priv_ex, self.u_events, self.u_ev_lens,
            self.u_ch_desc, self.u_ret, self.u_rk4, device,
        )

    def sample_uniform_eval_batch_split(self, batch_size: int, device: jax.Device):
        """Sample split-stem uniform held-out EMA eval batch with zero concat."""
        replace = self.u_fill < batch_size
        idx = self.rng.choice(self.u_fill, size=batch_size, replace=replace)
        return self._put_indices_split(
            idx, self.u_tok_pub, self.u_priv_ex, self.u_events, self.u_ev_lens,
            self.u_ch_desc, self.u_ret, self.u_rk4, device,
        )
