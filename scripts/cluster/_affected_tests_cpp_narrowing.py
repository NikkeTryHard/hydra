from __future__ import annotations

from pathlib import Path

from _affected_tests import (
    _gtest_filter_matches,
    is_comment_or_ws_only_cpp_diff,
    narrow_gtest_cases_for_diff,
)
from _affected_tests_common import _SAMPLE_GTEST_CU, _init_git_repo


def test_is_comment_or_ws_only_cpp_diff_true_cases() -> None:
    pre = (
        "// old header doc\n"
        "#pragma once\n"
        "#define KEEP_MACRO(x) \\\n"
        "    ((x) + 1)\n"
        "int add(int a, int b) {\n"
        "    /* block */\n"
        "    return a + b + 1'000'000;\n"
        "}\n"
    )
    post = (
        "// updated multi-line\r\n"
        "// doc comment\r\n"
        "#pragma once\r\n"
        "#define KEEP_MACRO(x) \\\r\n"
        "    ((x) + 1)\r\n"
        "\r\n"
        "int add(\r\n"
        "    int a,\r\n"
        "    int b) {\r\n"
        "    // inline note\r\n"
        "    return a + b + 1'000'000; /* trailing */\r\n"
        "}\r\n"
    )
    assert is_comment_or_ws_only_cpp_diff(pre, post) is True
    assert is_comment_or_ws_only_cpp_diff("int/*c*/x = 1;\n", "int x = 1;\n") is True


def test_is_comment_or_ws_only_cpp_diff_false_cases() -> None:
    # Real code / operator / token-boundary edits.
    assert is_comment_or_ws_only_cpp_diff("int x = 1;\n", "int x = 2;\n") is False
    assert is_comment_or_ws_only_cpp_diff("int x = a + + b;\n", "int x = a ++ b;\n") is False
    assert is_comment_or_ws_only_cpp_diff("int/*c*/x;\n", "intx;\n") is False
    assert is_comment_or_ws_only_cpp_diff("k<<<1, 2>>>(x);\n", "k<< <1, 2> >>(x);\n") is False

    # String, raw string (containing `//` and `/* */`), and char literal edits.
    assert (
        is_comment_or_ws_only_cpp_diff('const char* s = "a // b";\n', 'const char* s = "a";\n')
        is False
    )
    assert (
        is_comment_or_ws_only_cpp_diff('const char* s = "hi";\n', 'const char* s = "hi ";\n')
        is False
    )
    assert (
        is_comment_or_ws_only_cpp_diff(
            'const char* s = R"tag(a // not a comment /* x */)tag";\n',
            'const char* s = R"tag(a)tag";\n',
        )
        is False
    )
    assert is_comment_or_ws_only_cpp_diff("auto c = u8'a';\n", "auto c = u8'b';\n") is False

    # Preprocessor directives: ANY directive line change returns False conservatively.
    assert (
        is_comment_or_ws_only_cpp_diff("#define FOO 1\nint x;\n", "#define FOO 2\nint x;\n")
        is False
    )
    assert (
        is_comment_or_ws_only_cpp_diff(
            "#define FOO 1 // a\nint x;\n", "#define FOO 1 // b\nint x;\n"
        )
        is False
    )
    assert (
        is_comment_or_ws_only_cpp_diff(
            "#define FOO(x) \\\n  ((x) + 1)\n",
            "#define FOO(x) \\\n  ((x) + 2)\n",
        )
        is False
    )
    assert (
        is_comment_or_ws_only_cpp_diff(
            "#ifdef X\na();\n#endif\nb();\n",
            "#ifdef X\na();\nb();\n#endif\n",
        )
        is False
    )

    # Line-spliced `//` comment turning dead code into live code MUST return False.
    assert (
        is_comment_or_ws_only_cpp_diff("// comment \\\nbar();\n", "// comment\nbar();\n") is False
    )
    # Shifted `__LINE__` or malformed literals fail safe to False.
    assert is_comment_or_ws_only_cpp_diff("int n = __LINE__;\n", "\nint n = __LINE__;\n") is False
    assert is_comment_or_ws_only_cpp_diff("/* unterminated", "/* unterminated2") is False


def test_narrow_gtest_cases_for_diff_body_only_and_fail_safes(tmp_path: Path) -> None:
    rel = "hydra3_cpp/tests/gtest_demo.cu"
    _init_git_repo(tmp_path, {rel: _SAMPLE_GTEST_CU})
    fpath = tmp_path / rel

    # 1. Edit strictly inside CaseAlpha body -> ONLY DemoSuite.CaseAlpha.
    fpath.write_text(
        _SAMPLE_GTEST_CU.replace(
            "EXPECT_EQ(fn(2), 4);", "EXPECT_EQ(fn(2), 4);\n    EXPECT_GT(x, 0);"
        ),
        encoding="utf-8",
    )
    assert narrow_gtest_cases_for_diff(str(tmp_path), rel, "HEAD") == ("DemoSuite.CaseAlpha",)

    # 2. Pure insertion right after opening `{` and edit in CaseBeta -> sorted 2 cases.
    two_edit = _SAMPLE_GTEST_CU.replace(
        "TEST(DemoSuite, CaseAlpha) {\n",
        "TEST(DemoSuite, CaseAlpha) {\n    int extra = 0; (void)extra;\n",
    ).replace("EXPECT_EQ(y, 6);", "EXPECT_NE(y, 0);")
    fpath.write_text(two_edit, encoding="utf-8")
    assert narrow_gtest_cases_for_diff(str(tmp_path), rel, "HEAD") == (
        "DemoSuite.CaseAlpha",
        "DemoSuite.CaseBeta",
    )

    # 3. Edit strictly inside TEST_F body -> MyFixture.FixtureCase.
    fpath.write_text(
        _SAMPLE_GTEST_CU.replace("EXPECT_EQ(base_, 10);", "EXPECT_GE(base_, 10);"), encoding="utf-8"
    )
    assert narrow_gtest_cases_for_diff(str(tmp_path), rel, "HEAD") == ("MyFixture.FixtureCase",)

    # 4. Edit inside TEST_P body -> fail-safe None (runtime name carries Inst/ prefix).
    fpath.write_text(
        _SAMPLE_GTEST_CU.replace("EXPECT_TRUE(true);", "EXPECT_FALSE(false);"), encoding="utf-8"
    )
    assert narrow_gtest_cases_for_diff(str(tmp_path), rel, "HEAD") is None

    # 5. Edit in shared helper -> fail-safe None.
    fpath.write_text(_SAMPLE_GTEST_CU.replace("return v + 1;", "return v + 2;"), encoding="utf-8")
    assert narrow_gtest_cases_for_diff(str(tmp_path), rel, "HEAD") is None

    # 6. Edit in #include -> fail-safe None.
    fpath.write_text("#include <cstdint>\n" + _SAMPLE_GTEST_CU, encoding="utf-8")
    assert narrow_gtest_cases_for_diff(str(tmp_path), rel, "HEAD") is None

    # 7. Edit in fixture class -> fail-safe None.
    fpath.write_text(
        _SAMPLE_GTEST_CU.replace("int base_ = 10;", "int base_ = 20;"), encoding="utf-8"
    )
    assert narrow_gtest_cases_for_diff(str(tmp_path), rel, "HEAD") is None

    # 8. Adding `#define` or `#undef` EVEN INSIDE a TEST body -> fail-safe None.
    fpath.write_text(
        _SAMPLE_GTEST_CU.replace(
            "int y = shared_helper(5);", "#define LEAKY 1\n    int y = shared_helper(5);"
        ),
        encoding="utf-8",
    )
    assert narrow_gtest_cases_for_diff(str(tmp_path), rel, "HEAD") is None

    # 9. Renaming a TEST header -> fail-safe None.
    fpath.write_text(
        _SAMPLE_GTEST_CU.replace("TEST(DemoSuite, CaseBeta)", "TEST(DemoSuite, CaseBetaRenamed)"),
        encoding="utf-8",
    )
    assert narrow_gtest_cases_for_diff(str(tmp_path), rel, "HEAD") is None


def test_gtest_filter_matches_exact_and_negative_batches() -> None:
    assert _gtest_filter_matches("DemoSuite.CaseAlpha", "DemoSuite.CaseAlpha") is True
    assert _gtest_filter_matches("DemoSuite.CaseBeta", "DemoSuite.CaseAlpha") is False
    assert (
        _gtest_filter_matches("-DemoSuite.Heavy1:DemoSuite.Heavy2", "DemoSuite.CaseAlpha") is True
    )
    assert _gtest_filter_matches("-DemoSuite.Heavy1:DemoSuite.Heavy2", "DemoSuite.Heavy1") is False
    assert _gtest_filter_matches("DemoSuite.*", "DemoSuite.CaseAlpha") is True
