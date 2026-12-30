from __future__ import annotations

try:
    from _edit_scorer_vmem_common import (
        PUBLIC_WIRE_WIDTH,
        Path,
        _import_mahcu_tpu_ext,
        _make_scorer_params,
        _max_abs,
        _weighted_loss,
        contextlib,
        edit_scorer_all_k_vmem,
        edit_scorer_chosen_vmem,
        edit_scorer_forward,
        esv,
        export,
        io,
        jax,
        jax_mesh,
        jnp,
        np,
        pl,
        re,
    )
except ModuleNotFoundError:
    from tests._edit_scorer_vmem_common import (
        PUBLIC_WIRE_WIDTH,
        Path,
        _import_mahcu_tpu_ext,
        _make_scorer_params,
        _max_abs,
        _weighted_loss,
        contextlib,
        edit_scorer_all_k_vmem,
        edit_scorer_chosen_vmem,
        edit_scorer_forward,
        esv,
        export,
        io,
        jax,
        jax_mesh,
        jnp,
        np,
        pl,
        re,
    )


# Test 4: Offline TPU v6e Mosaic Lowering & Structural Invariants


def test_mosaic_tpu_v6e_lowering_and_invariants() -> None:
    dev = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev
    )

    cfg_a, sc_a, _ = _make_scorer_params(is_priv=False, seed=61)
    cfg_q, sc_q, _ = _make_scorer_params(is_priv=True, seed=67)
    pa_specs = {k: jax.ShapeDtypeStruct(v.shape, v.dtype) for k, v in sc_a.items()}
    pq_specs = {k: jax.ShapeDtypeStruct(v.shape, v.dtype) for k, v in sc_q.items()}

    # 1. Verify StableHLO lowering across all production batch sizes (zero while/scatter/gather!)
    with jax.sharding.use_abstract_mesh(mesh):
        for B in (192, 444, 512, 2048):
            enc_s = jax.ShapeDtypeStruct((B, 39, 384), jnp.bfloat16)
            dbk_s = jax.ShapeDtypeStruct((B, 32, 16), jnp.int8)
            lc_s = jax.ShapeDtypeStruct((B,), jnp.int32)
            ch_s = jax.ShapeDtypeStruct((B, 16), jnp.int8)

            e_ak = export.export(
                jax.jit(
                    jax.grad(
                        lambda p, e, db, lc: jnp.mean(
                            edit_scorer_all_k_vmem(
                                p, cfg_a, e, desc_bk=db, legal_counts=lc, return_dense_bk=True
                            )[0]
                        ),
                        argnums=(0, 1),
                    )
                ),
                platforms=("tpu",),
            )(pa_specs, enc_s, dbk_s, lc_s)
            m_ak = e_ak.mlir_module()
            assert "stablehlo.while" not in m_ak, f"Unexpected searchsorted/while in all_k B={B}"
            assert "stablehlo.scatter" not in m_ak, f"Unexpected scatter in all_k B={B}"
            assert "stablehlo.gather" not in m_ak, f"Unexpected gather in all_k B={B}"
            assert "edit_scorer_all_k_vmem_fwd" in m_ak and "edit_scorer_all_k_vmem_bwd" in m_ak

            e_ch = export.export(
                jax.jit(
                    jax.grad(
                        lambda p, e, cd: _weighted_loss(
                            *edit_scorer_chosen_vmem(p, cfg_q, e, cd, emit_regret_head=True)
                        ),
                        argnums=(0, 1),
                    )
                ),
                platforms=("tpu",),
            )(pq_specs, enc_s, ch_s)
            m_ch = e_ch.mlir_module()
            assert (
                "stablehlo.while" not in m_ch
                and "stablehlo.scatter" not in m_ch
                and "stablehlo.gather" not in m_ch
            )
            assert "edit_scorer_chosen_vmem_fwd" in m_ch and "edit_scorer_chosen_vmem_bwd" in m_ch

            if B == 2048:
                ak_eqns = sum(1 for ln in m_ak.splitlines() if " = stablehlo." in ln)
                ch_eqns = sum(1 for ln in m_ch.splitlines() if " = stablehlo." in ln)
                assert ak_eqns < 450 and ch_eqns < 450, (
                    f"StableHLO too large: ak={ak_eqns}, ch={ch_eqns}"
                )
                print(
                    f"[PASS] TPU v6e StableHLO B=2048 | all_k_fb={len(m_ak)}B ({ak_eqns} eqns), "
                    f"chosen_fb={len(m_ch)}B ({ch_eqns} eqns) | while=0 scatter=0 gather=0"
                )

    # 2. Capture & audit Mosaic dialect IR for all 4 kernels: 0 i1 reshapes, 0 non-(8,128) loads!
    orig_pc = pl.pallas_call
    buf = io.StringIO()
    try:

        def _dbg_pc(*args, **kwargs):
            kwargs["debug"] = True
            return orig_pc(*args, **kwargs)

        pl.pallas_call = _dbg_pc
        esv._ALL_K_CORE_CACHE.clear()
        esv._CHOSEN_CORE_CACHE.clear()
        with contextlib.redirect_stdout(buf), jax.sharding.use_abstract_mesh(mesh):
            enc_s = jax.ShapeDtypeStruct((2048, 39, 384), jnp.bfloat16)
            dbk_s = jax.ShapeDtypeStruct((2048, 32, 16), jnp.int8)
            lc_s = jax.ShapeDtypeStruct((2048,), jnp.int32)
            ch_s = jax.ShapeDtypeStruct((2048, 16), jnp.int8)
            export.export(
                jax.jit(
                    jax.grad(
                        lambda p, e, db, lc: _weighted_loss(
                            *edit_scorer_all_k_vmem(
                                p,
                                cfg_q,
                                e,
                                desc_bk=db,
                                legal_counts=lc,
                                return_dense_bk=True,
                                emit_regret_head=True,
                            )
                        ),
                        argnums=(0, 1),
                    )
                ),
                platforms=("tpu",),
            )(pq_specs, enc_s, dbk_s, lc_s)
            export.export(
                jax.jit(
                    jax.grad(
                        lambda p, e, cd: _weighted_loss(
                            *edit_scorer_chosen_vmem(p, cfg_q, e, cd, emit_regret_head=True)
                        ),
                        argnums=(0, 1),
                    )
                ),
                platforms=("tpu",),
            )(pq_specs, enc_s, ch_s)
    finally:
        pl.pallas_call = orig_pc
        esv._ALL_K_CORE_CACHE.clear()
        esv._CHOSEN_CORE_CACHE.clear()

    parts = buf.getvalue().split("The Mosaic module for pallas_call ")
    assert len(parts) - 1 == 4, f"Expected 4 Mosaic modules, got {len(parts) - 1}"
    for p in parts[1:]:
        hdr = p.splitlines()[0]
        mlines = []
        for ln in p.splitlines()[1:]:
            if ln.startswith("The kernel jaxpr"):
                break
            mlines.append(ln)
        for ln in mlines:
            if "i1>" in ln:
                for bad in ("shape_cast", "broadcast", "extract", "concatenate"):
                    assert bad not in ln, f"Illegal i1 op in {hdr}: {ln.strip()}"
            if "vector.load" in ln:
                m = re.search(r"vector<([^>]+)>", ln)
                assert m is not None
                dims = [int(d) for d in m.group(1).split("x")[:-1]]
                if len(dims) >= 2:
                    assert dims[-1] % 128 == 0 and dims[-2] % 8 == 0, (
                        f"Unaligned load in {hdr}: {ln.strip()}"
                    )
    print(
        "[PASS] Mosaic dialect audit across all 4 kernels: 0 i1 reshapes/slices/bcasts, 0 non-(8,128) loads!"
    )


def test_cpp_host_desc_bk_and_partition_parity() -> None:
    mext = _import_mahcu_tpu_ext()
    tables_dir = str(Path(__file__).resolve().parents[2] / "mahcu" / "assets")
    B = 512
    pool = mext.MahCuTpuPool(tables_dir, B, 3, 8, 91000, 0, 16)
    pool.reset_cohort(0, True)
    pool.reset_cohort(1, False)

    rng = np.random.default_rng(808)
    for step in range(24):
        c = step & 1
        v = pool.views(c)
        assert v["desc_bk"].shape == (B, 32, 16) and v["desc_bk"].dtype == np.int8
        assert (
            v["tok_pub_pad128_u16"].shape == (B, 39, 128)
            and v["tok_pub_pad128_u16"].dtype == np.uint16
        )
        # Verify 4 KiB alignment for DMA zero-copy!
        assert v["desc_bk"].ctypes.data % 4096 == 0
        assert v["tok_pub_pad128_u16"].ctypes.data % 4096 == 0

        # 1. Bit-for-bit tok_pub_pad128_u16 parity (+ zero tail cols if wire < 128)
        assert np.array_equal(v["tok_pub_pad128_u16"][:, :, :PUBLIC_WIRE_WIDTH], v["tok_pub_u16"])
        if PUBLIC_WIRE_WIDTH < 128:
            assert np.all(v["tok_pub_pad128_u16"][:, :, PUBLIC_WIRE_WIDTH:] == 0)

        # 2. Bit-for-bit desc_bk vs desc_compact[cand_offsets + k] + exact zero invalid slots!
        desc_c = v["desc_compact"]
        offs = v["cand_offsets"]
        lcs = v["legal_counts"]
        desc_bk = v["desc_bk"]
        slot_k = np.arange(32, dtype=np.int32)[None, :]
        valid_bk = slot_k < lcs[:, None]
        flat_src = np.where(valid_bk, offs[:, None] + slot_k, 0)
        ref_bk = np.where(valid_bk[:, :, None], desc_c[flat_src], np.int8(0))
        assert np.array_equal(desc_bk, ref_bk), f"desc_bk mismatch at step {step}!"

        # 3. Verify pack_partitioned_step matches TPU gather bit-for-bit (bool & uint8 masks + overflow!)
        if step in (0, 7, 15, 23):
            use_minor_bool = rng.random(B) < 0.25  # ~25% minor (league/eval regime)
            mask_in = use_minor_bool if (step % 2 == 0) else use_minor_bool.astype(np.uint8)
            B_maj, B_min = 444, 192
            part = pool.pack_partitioned_step(c, mask_in, B_maj, B_min)
            idx_maj_ref = np.flatnonzero(~use_minor_bool)
            idx_min_ref = np.flatnonzero(use_minor_bool)
            n_maj_ref = int(idx_maj_ref.size)
            n_min_ref = int(idx_min_ref.size)
            assert part["n_maj"] == n_maj_ref and part["n_min"] == n_min_ref
            assert part["fits"] == (n_maj_ref <= B_maj and n_min_ref <= B_min)
            assert part["maj_tok_pad128_u16"].ctypes.data % 4096 == 0
            assert part["min_desc_bk"].ctypes.data % 4096 == 0

            nm_c = min(n_maj_ref, B_maj)
            nn_c = min(n_min_ref, B_min)
            assert np.array_equal(part["maj_idx"][:nm_c], idx_maj_ref[:nm_c])
            assert np.all(part["maj_idx"][nm_c:] == B)
            assert np.array_equal(part["maj_tok_u16"][:nm_c], v["tok_pub_u16"][idx_maj_ref[:nm_c]])
            assert np.array_equal(
                part["maj_tok_pad128_u16"][:nm_c], v["tok_pub_pad128_u16"][idx_maj_ref[:nm_c]]
            )
            assert np.array_equal(
                part["maj_events_u32"][:nm_c], v["events_u32"][idx_maj_ref[:nm_c]]
            )
            assert np.array_equal(
                part["maj_event_lens"][:nm_c], v["event_lens"][idx_maj_ref[:nm_c]]
            )
            assert np.array_equal(part["maj_desc_bk"][:nm_c], desc_bk[idx_maj_ref[:nm_c]])
            assert np.array_equal(part["maj_legal_counts"][:nm_c], lcs[idx_maj_ref[:nm_c]])
            assert np.array_equal(part["maj_cand_offsets"][:nm_c], offs[idx_maj_ref[:nm_c]])
            assert np.all(part["maj_legal_counts"][nm_c:] == 0)
            assert np.all(part["maj_desc_bk"][nm_c:] == 0)

            assert np.array_equal(part["min_idx"][:nn_c], idx_min_ref[:nn_c])
            assert np.all(part["min_idx"][nn_c:] == B)
            assert np.array_equal(part["min_tok_u16"][:nn_c], v["tok_pub_u16"][idx_min_ref[:nn_c]])
            assert np.array_equal(
                part["min_tok_pad128_u16"][:nn_c], v["tok_pub_pad128_u16"][idx_min_ref[:nn_c]]
            )
            assert np.array_equal(part["min_desc_bk"][:nn_c], desc_bk[idx_min_ref[:nn_c]])
            assert np.array_equal(part["min_legal_counts"][:nn_c], lcs[idx_min_ref[:nn_c]])
            assert np.all(part["min_legal_counts"][nn_c:] == 0)

            # Verify zero-scatter recombination via inv_slot!
            if part["fits"]:
                fake_all = rng.normal(size=(B, 32)).astype(np.float32)
                maj_out = np.zeros((B_maj, 32), dtype=np.float32)
                min_out = np.zeros((B_min, 32), dtype=np.float32)
                maj_out[:nm_c] = fake_all[idx_maj_ref]
                min_out[:nn_c] = fake_all[idx_min_ref]
                inv = part["inv_slot"]
                um = part["use_minor_u8"].astype(bool)
                recomb = np.where(
                    um[:, None], min_out[np.where(um, inv, 0)], maj_out[np.where(~um, inv, 0)]
                )
                assert np.array_equal(recomb, fake_all)

            # Verify deliberate overflow (fits=False, zero OOB crash!)
            ov = pool.pack_partitioned_step(c, np.ones((B,), dtype=np.bool_), 444, 192)
            assert ov["fits"] is False and ov["n_min"] == B and ov["n_maj"] == 0
            assert np.array_equal(ov["min_desc_bk"][:192], desc_bk[:192])

        # Step games forward with real legal actions
        acts = np.zeros((B,), dtype=np.int32)
        for g in range(B):
            lc = int(lcs[g])
            if lc > 0:
                acts[g] = int(v["cand_action_id"][int(offs[g]) + (step % lc)])
        pool.step_and_encode(c, acts, encode_priv=(c == 0), auto_reset=True)

    # 4. Verify clone_crn_pairs zeroes unused desc_bk lanes + end-to-end edit_scorer_all_k_vmem parity!
    pool.clone_crn_pairs(0, 2, np.arange(32, dtype=np.int32), 0x12345678)
    v2 = pool.views(2)
    assert np.all(v2["legal_counts"][64:] == 0)
    assert np.all(v2["desc_bk"][64:] == 0)

    v0 = pool.views(0)
    cfg, sc_p, _ = _make_scorer_params(is_priv=False, seed=71)
    enc_real = jnp.asarray(
        rng.normal(0.0, 0.4, (B, 39, 384)).astype(np.float32), dtype=jnp.bfloat16
    )
    r_real = edit_scorer_forward(
        sc_p,
        cfg,
        enc_real,
        jnp.asarray(v0["desc_compact"]),
        jnp.asarray(v0["cand_game_id"]),
        cand_offsets=jnp.asarray(v0["cand_offsets"]),
        legal_counts=jnp.asarray(v0["legal_counts"]),
        return_dense_bk=True,
    )
    v_real = edit_scorer_all_k_vmem(
        sc_p,
        cfg,
        enc_real,
        desc_bk=jnp.asarray(v0["desc_bk"]),
        legal_counts=jnp.asarray(v0["legal_counts"]),
        return_dense_bk=True,
        interpret=True,
    )
    real_abs = _max_abs(r_real[0], v_real[0])
    assert real_abs < 2e-5, f"End-to-end real C++ desc_bk parity failed: {real_abs}"
    print(
        f"[PASS] C++ host desc_bk + tok_pub_pad128 + pack_partitioned_step (bit-exact) + E2E vmem abs={real_abs:.2e}"
    )
