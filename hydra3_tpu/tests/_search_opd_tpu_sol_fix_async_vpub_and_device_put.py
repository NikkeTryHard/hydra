from __future__ import annotations

try:
    from _search_opd_tpu_common import (
        DESC_COL_DECLARE_RIICHI,
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        KIND_RIICHI_DISCARD,
        Any,
        eval_search_tpu,
        jax,
        jnp,
        np,
    )
except ModuleNotFoundError:
    from tests._search_opd_tpu_common import (
        DESC_COL_DECLARE_RIICHI,
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        KIND_RIICHI_DISCARD,
        Any,
        eval_search_tpu,
        jax,
        jnp,
        np,
    )


def test_sol_fix4_async_vpub_cleanup_overlap_and_parity() -> None:
    """Verify Fix #4: async phase='cleanup' overlaps 2 slots & matches sync 3-ply V_pub bit-identically."""
    events: list[tuple[str, int]] = []

    class _OverlapCleanupSp:
        def __init__(self) -> None:
            self.batch_size = 64
            self._slots = [self._mk() for _ in range(2)]

        @staticmethod
        def _mk() -> dict[str, Any]:
            return {
                "tok_pub_u16": np.zeros((64, 39, 128), dtype=np.uint16),
                "events_u32": np.zeros((64, 72), dtype=np.uint32),
                "event_lens": np.zeros((64,), dtype=np.int32),
                "desc_bk": np.zeros((64, 32, 16), dtype=np.int8),
                "legal_counts": np.full((64,), 4, dtype=np.int32),
                "root_seat": np.zeros((64,), dtype=np.int32),
                "actor_seat": np.zeros((64,), dtype=np.int32),
                "active": np.zeros((64,), dtype=np.uint8),
                "latched": np.zeros((64,), dtype=np.uint8),
                "leaf_util": np.zeros((64,), dtype=np.float32),
                "n_lanes": 0,
            }

        def load_stage2_wave(
            self, slot: int, sb_list: list[bytes], worlds: np.ndarray, cands: np.ndarray, **_: Any
        ) -> int:
            sv = self._slots[slot]
            sv["active"][:] = 0
            sv["latched"][:] = 0
            g_n, m_n = int(cands.shape[0]), int(cands.shape[1])
            k_n = int(worlds.shape[1])
            n_l = g_n * m_n * k_n
            sv["n_lanes"] = n_l
            for lane in range(n_l):
                gi = lane // (m_n * k_n)
                rid = int(sb_list[gi].decode("ascii"))
                sv["active"][lane] = 1
                sv["root_seat"][lane] = 2
                # Lane % 4 == 0 starts 3 plies away, 1 starts 2 away, 2 starts 1 away, 3 at Hero.
                sv["actor_seat"][lane] = (2 + 1 + (lane % 4)) & 3
                sv["tok_pub_u16"][lane, 0, 0] = np.uint16(10 * rid + lane)
                sv["leaf_util"][lane] = np.float32(0.0)
            events.append(("load", slot))
            return n_l

        def pack_slot_flat_pub_indexed_u32(
            self, slot: int, lane_idx: np.ndarray, bucket: int
        ) -> np.ndarray:
            events.append(("pack_idx", slot))
            sv = self._slots[slot]
            out = np.zeros((bucket,), dtype=np.uint32)
            out[: int(lane_idx.size)] = sv["tok_pub_u16"][lane_idx, 0, 0].astype(np.uint32)
            return out

        def step_wave(
            self, slot: int, acts: np.ndarray, *, skip_hero_turn: bool = False, **__: Any
        ) -> int:
            sv = self._slots[slot]
            n_l = int(sv["n_lanes"])
            events.append(("step_cleanup" if skip_hero_turn else "step_actor", slot))
            act_cnt = 0
            for lane in range(n_l):
                if sv["active"][lane] == 0:
                    continue
                if skip_hero_turn and sv["actor_seat"][lane] == sv["root_seat"][lane]:
                    act_cnt += 1
                    continue
                sv["actor_seat"][lane] = (int(sv["actor_seat"][lane]) + 1) & 3
                sv["tok_pub_u16"][lane, 0, 0] = np.uint16(
                    int(sv["tok_pub_u16"][lane, 0, 0]) + int(acts[lane]) + 1
                )
                # Latch lane 0 on cleanup when it reaches seat 0 to test early latch during cleanup!
                if skip_hero_turn and lane == 0 and sv["actor_seat"][lane] == 0:
                    sv["active"][lane] = 0
                    sv["latched"][lane] = 1
                    sv["leaf_util"][lane] = np.float32(0.777)
                else:
                    act_cnt += 1
            return act_cnt

        def get_slot_views(self, slot: int) -> dict[str, Any]:
            return self._slots[slot]

    def _vpub_eval(_p: Any, flat_u32: jax.Array) -> jax.Array:
        base = flat_u32.astype(jnp.float32) * np.float32(1.0e-3)
        return base[:, None] + jnp.array([[0.1, 0.2, 0.3, 0.4]], dtype=jnp.float32)

    # 2 subwaves (root 0 has m=1, root 1 has m=2 -> Slot 0 & Slot 1 run concurrently!).
    sp_ov = _OverlapCleanupSp()
    ad_ov = eval_search_tpu.NativeBeliefSearchAdapter(
        mext=None,
        eval_pool=None,
        search_pool_cpp=sp_ov,
        stage2_actor_fn=lambda _p, tok, *_: jnp.ones((tok.shape[0],), dtype=jnp.int32),
        stage2_actor_flat_jits={64: lambda _p, fl, _b: jnp.ones((fl.shape[0],), dtype=jnp.int32)},
        stage2_vpub_flat_jits={64: _vpub_eval},
        actor_params={},
        vpub_params={},
        payoff=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
        sharding=None,
        s2_cap=64,
        s2_buckets=(64,),
        open_leaf_mode="vpub_actor",
    )
    for gi in range(2):
        ad_ov._last_worlds[gi] = (
            str(gi).encode("ascii"),
            np.zeros((4, 4, 37), dtype=np.uint8),
            np.ones((4,), dtype=np.uint8),
            np.arange(32, dtype=np.int32),
        )
    sl_2 = np.zeros((2, 32), dtype=np.bool_)
    sl_2[0, 0] = True
    sl_2[1, :2] = True
    out_2slot = ad_ov.rollout_shortlist(np.array([0, 1], dtype=np.int32), sl_2, 4, 1)

    # Prove Slot 0 and Slot 1 interleaved during cleanup (Slot 1 stepped between Slot 0 cleanup steps)!
    c_steps = [slot for ev, slot in events if ev == "step_cleanup"]
    assert 0 in c_steps and 1 in c_steps, f"Expected both slots in cleanup, got {c_steps}"
    interleaved = any(c_steps[i] != c_steps[i + 1] for i in range(len(c_steps) - 1))
    assert interleaved, f"Cleanup plies must interleave across slots 0 & 1, got {c_steps}"

    # Bit-exact parity vs independent single-wave runs (equivalent to synchronous per-wave cleanup).
    for gi in range(2):
        sp_ref = _OverlapCleanupSp()
        ad_ref = eval_search_tpu.NativeBeliefSearchAdapter(
            mext=None,
            eval_pool=None,
            search_pool_cpp=sp_ref,
            stage2_actor_fn=lambda _p, tok, *_: jnp.ones((tok.shape[0],), dtype=jnp.int32),
            stage2_actor_flat_jits={
                64: lambda _p, fl, _b: jnp.ones((fl.shape[0],), dtype=jnp.int32)
            },
            stage2_vpub_flat_jits={64: _vpub_eval},
            actor_params={},
            vpub_params={},
            payoff=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
            sharding=None,
            s2_cap=64,
            s2_buckets=(64,),
            open_leaf_mode="vpub_actor",
        )
        ad_ref._last_worlds[gi] = ad_ov._last_worlds[gi]
        out_single = ad_ref.rollout_shortlist(
            np.array([gi], dtype=np.int32), sl_2[gi : gi + 1], 4, 1
        )
        assert np.array_equal(out_2slot["u_leaf"][gi], out_single["u_leaf"][0])
        assert np.array_equal(out_2slot["leaf_latched"][gi], out_single["leaf_latched"][0])


def test_sol_fix5_zeros_ban_dev_single_device_put_parity() -> None:
    """Verify Fix #5: _zeros_ban_dev[bucket] uses single-array device_put & matches 2-array parity."""
    seen_ban_objs: list[Any] = []
    seen_puts: list[str] = []

    class _BanMockSp:
        def __init__(self) -> None:
            self.batch_size = 64
            self._sv = {
                "tok_pub_u16": np.zeros((64, 39, 128), dtype=np.uint16),
                "events_u32": np.zeros((64, 72), dtype=np.uint32),
                "event_lens": np.zeros((64,), dtype=np.int32),
                "desc_bk": np.zeros((64, 32, 16), dtype=np.int8),
                "legal_counts": np.full((64,), 4, dtype=np.int32),
                "root_seat": np.zeros((64,), dtype=np.int32),
                "actor_seat": np.zeros((64,), dtype=np.int32),
                "active": np.zeros((64,), dtype=np.uint8),
                "latched": np.zeros((64,), dtype=np.uint8),
                "leaf_util": np.zeros((64,), dtype=np.float32),
            }
            self._n_l = 0

        def load_stage2_wave(
            self, slot: int, sb_list: list[bytes], worlds: np.ndarray, cands: np.ndarray, **_: Any
        ) -> int:
            del slot, sb_list
            self._n_l = int(cands.shape[0]) * int(cands.shape[1]) * int(worlds.shape[1])
            self._sv["active"][:] = 0
            self._sv["active"][: self._n_l] = 1
            self._sv["latched"][:] = 0
            self._sv["root_seat"][: self._n_l] = 0
            self._sv["actor_seat"][: self._n_l] = 0
            self._sv["leaf_util"][: self._n_l] = 0.0
            return self._n_l

        def pack_slot_flat_pub_u32(self, slot: int, bucket: int) -> np.ndarray:
            del slot
            return np.arange(bucket, dtype=np.uint32)

        def step_wave(self, slot: int, acts: np.ndarray, **__: Any) -> int:
            del slot
            self._sv["leaf_util"][: self._n_l] += acts[: self._n_l].astype(np.float32) + np.float32(
                0.5
            )
            return self._n_l

        def encode_open_leaves_priv(self, slot: int) -> None:
            del slot

        def pack_slot_flat_boot_u32(self, slot: int, bucket: int) -> np.ndarray:
            del slot
            return np.zeros((bucket,), dtype=np.uint32)

        def get_slot_views(self, slot: int) -> dict[str, Any]:
            del slot
            return self._sv

    def _actor_flat(_p: Any, flat_d: jax.Array, ban_d: jax.Array) -> jax.Array:
        seen_ban_objs.append(ban_d)
        return jnp.where(ban_d, jnp.int32(2), jnp.int32(1))

    sp_b = _BanMockSp()
    ad_b = eval_search_tpu.NativeBeliefSearchAdapter(
        mext=None,
        eval_pool=None,
        search_pool_cpp=sp_b,
        stage2_actor_fn=lambda *_: jnp.ones((64,), dtype=jnp.int32),
        stage2_actor_flat_jits={64: _actor_flat},
        stage2_boot_flat_jits={64: lambda _p, fl: jnp.zeros((fl.shape[0],), dtype=jnp.float32)},
        actor_params={},
        privq_boot_params={},
        payoff=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
        sharding=None,
        s2_cap=64,
        s2_buckets=(64,),
        open_leaf_mode="privq",
    )
    ad_b._last_worlds[0] = (
        b"sb",
        np.zeros((4, 4, 37), dtype=np.uint8),
        np.ones((4,), dtype=np.uint8),
        np.arange(32, dtype=np.int32),
    )
    sl_1 = np.zeros((1, 32), dtype=np.bool_)
    sl_1[0, :2] = True

    orig_device_put = jax.device_put

    def _spy_device_put(x: Any, *args: Any, **kwargs: Any) -> Any:
        seen_puts.append("tuple" if isinstance(x, tuple) else "single")
        return orig_device_put(x, *args, **kwargs)

    jax.device_put = _spy_device_put  # type: ignore[assignment]
    try:
        # 1. No Dama -> single-array device_put + reused device-resident _zeros_ban_dev[64].
        out_nodama = ad_b.rollout_shortlist(np.array([0], dtype=np.int32), sl_1, 4, 3)
        assert 64 in ad_b._zeros_ban_dev
        z_dev = ad_b._zeros_ban_dev[64]
        assert len(seen_ban_objs) == 3 and all(b is z_dev for b in seen_ban_objs)
        # 1 put for _zeros_ban_dev[64], 3 single puts for actor flat_u32, 1 single put for boot.
        assert all(p == "single" for p in seen_puts), f"Expected only single puts, got {seen_puts}"
        assert np.allclose(out_nodama["u_leaf"][0, :, :2], 0.0)

        # 2. With Dama on slot 0 (Hero turn) -> 2-array tuple device_put with ban_rii[lane]==True!
        seen_ban_objs.clear()
        seen_puts.clear()
        desc_d = np.zeros((1, 32, 16), dtype=np.int8)
        desc_d[0, 0, DESC_COL_KIND] = KIND_DISCARD
        desc_d[0, 0, DESC_COL_PRIMARY_FACE] = 5
        desc_d[0, 1, DESC_COL_KIND] = KIND_RIICHI_DISCARD
        desc_d[0, 1, DESC_COL_PRIMARY_FACE] = 5
        desc_d[0, 1, DESC_COL_DECLARE_RIICHI] = 1
        ad_b.rollout_shortlist(
            np.array([0], dtype=np.int32),
            sl_1,
            4,
            2,
            desc_bk=desc_d,
            legal_counts=np.array([2], dtype=np.int32),
        )
        assert len(seen_ban_objs) == 2
        assert all(b is not z_dev for b in seen_ban_objs)
        assert bool(np.all(np.asarray(seen_ban_objs[0])[:4]))
        assert not bool(np.any(np.asarray(seen_ban_objs[0])[4:]))
        assert seen_puts[:2] == ["tuple", "tuple"]
    finally:
        jax.device_put = orig_device_put  # type: ignore[assignment]
