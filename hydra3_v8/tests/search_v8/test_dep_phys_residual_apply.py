from __future__ import annotations

from ._common import (
    Any,
    Path,
    V8SearchConfig,
    V8SearchTelemetry,
    _pack_phys_word_v8,
    apply_dep_phys_residual_np,
    build_v8_summary_dict,
    np,
    patch,
    sample_hard_worlds,
    sys,
    types,
)


def test_wave27a_apply_dep_phys_residual_noop_clamp_ess_guard_and_runtime_wiring() -> None:
    """Verify exact 0-byte no-op, [-1.5, 1.5] clamp, per-root ESS guard, and runtime wiring."""

    def _ess_r(lw_v: np.ndarray) -> float:
        z = lw_v - float(np.max(lw_v))
        ex = np.exp(np.maximum(z, -700.0))
        w = ex / float(np.sum(ex))
        return (1.0 / float(np.sum(w * w))) / float(lw_v.size)

    g_sz, k_sz = 4, 64
    rng = np.random.default_rng(2727)
    base_lw = rng.normal(0.0, 0.25, size=(g_sz, k_sz))
    # Root 1: already sharp (ess_0 < eff_floor=0.05) so floor_g must cap at ess_0!
    base_lw[1] = -8.0
    base_lw[1, 0] = 0.0
    base_lw[1, 1] = -0.5
    # Root 2: moderate base_lw with some invalid worlds.
    wv = np.ones((g_sz, k_sz), dtype=np.uint8)
    wv[2, 50:] = 0
    # Root 3: n_v = 2 small valid subset.
    wv[3, 2:] = 0
    base_lw[3, :2] = [0.0, 0.2]

    tok = np.zeros((g_sz, 39, 128), dtype=np.uint16)
    phys = np.zeros((g_sz, k_sz, 3, 4), dtype=np.uint32)
    # Give first 4 worlds strong f0=1, f4=1, f5=1; remaining worlds 0 -> huge contrast!
    for g in range(g_sz):
        for k in range(4):
            phys[g, k, 0] = _pack_phys_word_v8([4], [4], opp_riichi=True, dora_red=4)
        for k in range(4, k_sz):
            phys[g, k, 0] = _pack_phys_word_v8([1, 2, 3], [], opp_riichi=True, dora_red=0)
    cand_m = np.zeros((g_sz, 34), dtype=np.float32)
    cand_m[:, 4] = 1.0

    # 1) Exact 0-byte no-op when gamma is None, empty, or all zeros.
    assert apply_dep_phys_residual_np(base_lw, wv, None, tok, None) is base_lw
    assert apply_dep_phys_residual_np(base_lw, wv, None, tok, ()) is base_lw
    assert apply_dep_phys_residual_np(base_lw, wv, None, tok, (0.0,) * 6) is base_lw

    # 2) Exact [-1.5, 1.5] residual clamping when ESS guard is disabled (eff_floor=0.0, flat base
    #    where all valid worlds get identical shift -> ESS stays 1.0, c=1.0).
    phys_same = np.broadcast_to(phys[:1, :1], (1, 8, 3, 4)).copy()
    lw_flat = np.zeros((1, 8), dtype=np.float64)
    wv_flat = np.ones((1, 8), dtype=np.uint8)
    out_pos = apply_dep_phys_residual_np(
        lw_flat, wv_flat, phys_same, tok[:1], (10.0, 0.0, 0.0, 0.0, 10.0, 10.0), cand_m[:1]
    )
    np.testing.assert_allclose(out_pos, 1.5, atol=1.0e-12)
    out_neg = apply_dep_phys_residual_np(
        lw_flat, wv_flat, phys_same, tok[:1], (-10.0, 0.0, 0.0, 0.0, -10.0, -10.0), cand_m[:1]
    )
    np.testing.assert_allclose(out_neg, -1.5, atol=1.0e-12)

    # 3) Strict per-root ESS preservation under adversarial huge gamma!
    huge_gamma = (500.0, -500.0, 500.0, 500.0, 500.0, 500.0)
    out_adv = apply_dep_phys_residual_np(
        base_lw, wv, phys, tok, huge_gamma, cand_tile_mask=cand_m, eff_floor=0.05, clamp=1.5
    )
    for g in range(g_sz):
        vi = np.flatnonzero(wv[g] > 0)
        n_v = int(vi.size)
        ess_0 = _ess_r(base_lw[g, vi])
        ess_1 = _ess_r(out_adv[g, vi])
        floor_g = min(ess_0, max(2.0 / float(n_v), max(0.05, 0.85 * ess_0)))
        assert ess_1 >= floor_g - 1.0e-12, f"root {g}: ess={ess_1} < floor={floor_g} (ess0={ess_0})"
        # Max pointwise perturbation never exceeds clamp=1.5.
        assert float(np.max(np.abs(out_adv[g, vi] - base_lw[g, vi]))) <= 1.5 + 1.0e-12
    # Invalid worlds untouched.
    np.testing.assert_array_equal(out_adv[2, 50:], base_lw[2, 50:])
    # Sharp root 1 (ess_0 < 0.05) never worsened below ess_0!
    assert _ess_r(base_lw[1]) < 0.05
    assert _ess_r(out_adv[1]) >= _ess_r(base_lw[1]) - 1.0e-12

    # 4) Runtime wiring inside sample_hard_worlds: 0 physics calls when dep_phys_gamma=() and
    #    exact residual shift applied right before infonce_systematic_resample_np when enabled!
    phys_calls = [0]

    class _DepMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *a: Any, K: int, **kw: Any
        ) -> dict[str, Any]:
            del sp, a, kw
            g = len(sb_list)
            w = np.zeros((g, K, 4, 37), dtype=np.uint8)
            for k in range(K):
                w[:, k, 0, 0] = k
            return {
                "worlds_4x37": w,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

        def compute_world_physics_batch(
            self, sp: Any, sb_list: list[bytes], w_arr: np.ndarray, *a: Any
        ) -> np.ndarray:
            del sp, sb_list, a
            phys_calls[0] += 1
            p_out = np.zeros((w_arr.shape[0], w_arr.shape[1], 3, 4), dtype=np.uint32)
            p_out[:, :4, 0] = _pack_phys_word_v8([4], [4], opp_riichi=True, dora_red=4)
            return p_out

    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.concatenate = lambda arrs, axis=0: np.concatenate(arrs, axis=axis)  # type: ignore[attr-defined]
    fake_jnp.repeat = lambda a, n, axis=0: np.repeat(a, n, axis=axis)  # type: ignore[attr-defined]
    fake_jax = types.ModuleType("jax")
    fake_jax.numpy = fake_jnp  # type: ignore[attr-defined]
    fake_jax.device_put = lambda x, sh: x  # type: ignore[attr-defined]
    fake_jax.device_get = lambda x: x  # type: ignore[attr-defined]

    with patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}):
        # With dep_phys_gamma=() and non-physics InfoNCE -> 0 calls to compute_world_physics_batch.
        cfg_off = V8SearchConfig(
            cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=8, k_prop=16, infonce_ckpt="ic.st"
        )
        w_off, _, _ = sample_hard_worlds(
            cfg=cfg_off,
            mext=_DepMext(),
            sp=None,
            telemetry=V8SearchTelemetry(),
            b2_logit_bias=0.0,
            infonce_score_fn=lambda p, e, w: np.zeros((w.shape[0], w.shape[1]), dtype=np.float32),
            infonce_params={"p": 1},
            infonce_use_physics=False,
            sharding=None,
            sb_list=[b"R" * 16],
            tok_h=np.zeros((1, 39, 128), dtype=np.uint16),
            b1_h=None,
            b2_h=None,
            enc_h=np.zeros((1, 39, 64), dtype=np.float32),
            seed_u64=2701,
            cand_tile_mask=cand_m[:1],
        )
        assert phys_calls[0] == 0

        # With positive dep_phys_gamma on f0/f4/f5 -> physics computed & worlds 0..3 enriched!
        cfg_on = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=8,
            k_prop=16,
            infonce_ckpt="ic.st",
            dep_phys_gamma=(1.0, 0.0, 0.0, 0.0, 1.0, 1.0),
        )
        w_on, _, _ = sample_hard_worlds(
            cfg=cfg_on,
            mext=_DepMext(),
            sp=None,
            telemetry=V8SearchTelemetry(),
            b2_logit_bias=0.0,
            infonce_score_fn=lambda p, e, w: np.zeros((w.shape[0], w.shape[1]), dtype=np.float32),
            infonce_params={"p": 1},
            infonce_use_physics=False,
            sharding=None,
            sb_list=[b"R" * 16],
            tok_h=np.zeros((1, 39, 128), dtype=np.uint16),
            b1_h=None,
            b2_h=None,
            enc_h=np.zeros((1, 39, 64), dtype=np.float32),
            seed_u64=2701,
            cand_tile_mask=cand_m[:1],
        )
        assert phys_calls[0] == 1
        assert int(np.sum(w_on[0, :, 0, 0] < 4)) > int(np.sum(w_off[0, :, 0, 0] < 4))

    # Verify build_v8_summary_dict serializes search_dep_phys_gamma cleanly.
    s_dict = build_v8_summary_dict(
        {},
        V8SearchTelemetry().to_dict(),
        cfg_on,
        vgrp_path=Path("vgrp.bin"),
        portfolio_paths=("a.st",),
        infonce_use_physics=False,
        b2_bias=0.0,
    )
    assert s_dict["search_dep_phys_gamma"] == [1.0, 0.0, 0.0, 0.0, 1.0, 1.0]
