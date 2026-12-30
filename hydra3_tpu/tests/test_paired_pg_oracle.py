from __future__ import annotations

try:
    from _paired_pg_oracle_common import (
        _DIAG_CLI_PATH,
        _PAIRED_PG_DIR,
        U_AVOID4,
        U_FIRST,
        U_TOP2,
        U_TOTAL,
        Path,
        ast,
        np,
        placement_contrast_components,
        placement_utility_components,
    )
    from _paired_pg_oracle_mdp_sampler_surrogate_and_cli import (
        test_1_exact_finite_mdp_oracle_fp64,
        test_2_sequential_sampler_empirical_sharp_policy,
        test_3_jax_surrogate_loss_and_component_grad_parity,
        test_4_diag_cli_parser_and_synthetic_smoke,
    )
except ModuleNotFoundError:
    from tests._paired_pg_oracle_common import (
        _DIAG_CLI_PATH,
        _PAIRED_PG_DIR,
        U_AVOID4,
        U_FIRST,
        U_TOP2,
        U_TOTAL,
        Path,
        ast,
        np,
        placement_contrast_components,
        placement_utility_components,
    )
    from tests._paired_pg_oracle_mdp_sampler_surrogate_and_cli import (
        test_1_exact_finite_mdp_oracle_fp64,
        test_2_sequential_sampler_empirical_sharp_policy,
        test_3_jax_surrogate_loss_and_component_grad_parity,
        test_4_diag_cli_parser_and_synthetic_smoke,
    )


__all__ = [
    "test_1_exact_finite_mdp_oracle_fp64",
    "test_2_sequential_sampler_empirical_sharp_policy",
    "test_3_jax_surrogate_loss_and_component_grad_parity",
    "test_4_diag_cli_parser_and_synthetic_smoke",
    "test_no_hydra3_v8_imports_and_pl120_identities",
]


_TEST_PATH = Path(__file__).resolve()


def test_no_hydra3_v8_imports_and_pl120_identities() -> None:
    """Verify strict `hydra3_tpu` self-containment and exact PL120 decomposition identities."""
    for path in (*sorted(_PAIRED_PG_DIR.glob("*.py")), _DIAG_CLI_PATH, _TEST_PATH):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("hydra3_v8"), (
                        f"Forbidden hydra3_v8 import in {path.name}:{node.lineno}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("hydra3_v8"), (
                    f"Forbidden hydra3_v8 from-import in {path.name}:{node.lineno}"
                )

    assert U_TOTAL == (90.0, 50.0, -10.0, -130.0)
    assert U_FIRST == (30.0, -10.0, -10.0, -10.0)
    assert U_TOP2 == (30.0, 30.0, -30.0, -30.0)
    assert U_AVOID4 == (30.0, 30.0, 30.0, -90.0)

    ranks_all = np.arange(4, dtype=np.int32)
    u_tot, u_f, u_t, u_a = placement_utility_components(ranks_all, dtype=np.float64)
    assert np.array_equal(u_tot, np.array(U_TOTAL, dtype=np.float64))
    assert np.array_equal(u_f + u_t + u_a, u_tot)
    assert float(np.mean(u_tot)) == 0.0

    ra = np.repeat(ranks_all, 4)
    rb = np.tile(ranks_all, 4)
    du_tot, du_f, du_t, du_a = placement_contrast_components(ra, rb, dtype=np.float64)
    assert np.array_equal(du_f + du_t + du_a, du_tot)
    assert np.array_equal(du_tot, u_tot[ra] - u_tot[rb])


def main() -> int:
    tests = [
        test_no_hydra3_v8_imports_and_pl120_identities,
        test_1_exact_finite_mdp_oracle_fp64,
        test_2_sequential_sampler_empirical_sharp_policy,
        test_3_jax_surrogate_loss_and_component_grad_parity,
        test_4_diag_cli_parser_and_synthetic_smoke,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    print(f"ALL {len(tests)} PAIRED_PG ORACLE TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
