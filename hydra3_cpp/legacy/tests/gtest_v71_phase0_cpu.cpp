#include <gtest/gtest.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "../../src/cli_common.hpp"
#include "hydra3/build_info.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/config.hpp"
#include "hydra3/io_corpus.hpp"
#include "hydra3/io_safetensors.hpp"
#include "hydra3/v71/checkpoint.hpp"

namespace {

class TempPathGuard {
public:
    TempPathGuard(std::string_view tag, std::string_view ext) {
        static std::atomic<std::uint64_t> seq{0U};
        const std::uint64_t id = seq.fetch_add(1U, std::memory_order_relaxed);
        const std::string name = "hydra3_p0_gtest_" + std::to_string(::getpid()) + "_" +
            std::string(tag) + "_" + std::to_string(id) + std::string(ext);
        path_ = std::filesystem::temp_directory_path() / name;
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }

    ~TempPathGuard() {
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }

    TempPathGuard(const TempPathGuard&) = delete;
    TempPathGuard& operator=(const TempPathGuard&) = delete;
    TempPathGuard(TempPathGuard&&) = delete;
    TempPathGuard& operator=(TempPathGuard&&) = delete;

    [[nodiscard]] const std::filesystem::path& path() const noexcept {
        return path_;
    }

private:
    std::filesystem::path path_;
};

void write_text_file(const std::filesystem::path& path, std::string_view content) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out.is_open()) << "failed to open temp file: " << path;
    if (!content.empty()) {
        out.write(content.data(), static_cast<std::streamsize>(content.size()));
    }
    out.flush();
    ASSERT_TRUE(out.good()) << "failed writing temp file: " << path;
}

bool is_64_lower_hex(std::string_view s) noexcept {
    if (s.size() != 64U) {
        return false;
    }
    for (const char ch : s) {
        const bool digit = (ch >= '0' && ch <= '9');
        const bool hex = (ch >= 'a' && ch <= 'f');
        if (!digit && !hex) {
            return false;
        }
    }
    return true;
}

std::span<const std::byte> as_bytes(std::string_view sv) noexcept {
    return {reinterpret_cast<const std::byte*>(sv.data()), sv.size()};
}

std::vector<std::string> split_ws(std::string_view text) {
    std::istringstream iss{std::string(text)};
    std::vector<std::string> out;
    for (std::string tok; iss >> tok;) {
        out.push_back(std::move(tok));
    }
    return out;
}

hydra3::H3CorpHostData make_tiny_h3corp() {
    hydra3::H3CorpHostData d{};
    d.num_decisions = 2U;
    d.num_candidates = 3U;
    d.tokens.assign(
        2U * static_cast<std::size_t>(hydra3::kTokenCount * hydra3::kTokenWidth),
        static_cast<std::uint16_t>(0x3C00U)
    );
    d.desc_i8.assign(3U * static_cast<std::size_t>(hydra3::kActionWidth), std::int8_t{7});
    d.offsets = {0U, 1U};
    d.legal = {1U, 2U};
    d.chosen = {0U, 1U};
    d.seat = {0U, 1U};
    d.slot = {0U, 0U};
    d.target = {0.25F, -0.5F};
    hydra3::H3CorpGameRecord g{};
    g.seed = 42ULL;
    g.scores[0] = 35000;
    g.scores[1] = 25000;
    g.scores[2] = 20000;
    g.scores[3] = 20000;
    d.games.push_back(g);
    return d;
}

TEST(Phase0, BuildInfoPopulatedAndSha256Deterministic) {
    const hydra3::BuildInfo& bi = hydra3::get_build_info();
    ASSERT_NE(bi.git_sha, nullptr);
    ASSERT_NE(bi.git_branch, nullptr);
    ASSERT_NE(bi.git_diff_sha256, nullptr);
    EXPECT_FALSE(std::string_view(bi.git_sha).empty());
    EXPECT_FALSE(std::string_view(bi.git_branch).empty());

    // FIPS 180-4 / NIST SHA-256 vectors.
    EXPECT_EQ(
        hydra3::compute_sha256_bytes({}),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    EXPECT_EQ(
        hydra3::compute_sha256_bytes(as_bytes("abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    EXPECT_EQ(
        hydra3::compute_sha256_bytes(
            as_bytes("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")
        ),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );

    const std::string& self_sha = hydra3::compute_self_binary_sha256();
    EXPECT_TRUE(is_64_lower_hex(self_sha));
    EXPECT_EQ(self_sha, hydra3::compute_self_binary_sha256());
    EXPECT_EQ(self_sha, hydra3::compute_file_sha256("/proc/self/exe"));

    TempPathGuard missing("missing_sha", ".bin");
    EXPECT_TRUE(hydra3::compute_file_sha256(missing.path()).empty());

    TempPathGuard sample("abc_sha", ".txt");
    write_text_file(sample.path(), "abc");
    EXPECT_EQ(
        hydra3::compute_file_sha256(sample.path()),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );

    const std::string bj = hydra3::format_build_info_json();
    EXPECT_NE(bj.find("\"git_sha\":"), std::string::npos);
    EXPECT_NE(bj.find("\"binary_sha256\":"), std::string::npos);
    EXPECT_NE(bj.find(self_sha), std::string::npos);
}

TEST(Phase0, SafetensorsLineageRoundtrip) {
    hydra3::ModelConfig cfg{};
    hydra3::CheckpointMeta meta{};
    meta.config = cfg;
    meta.updates = 42U;
    meta.has_optimizer = true;
    meta.opt_cfg.lr = 2.5e-5F;
    meta.opt_cfg.beta2 = 0.95F;
    meta.opt_step = 123U;
    meta.has_rng = true;
    meta.rng_seed = 9001ULL;
    meta.run_id = "v71-phase0-run";
    meta.phase_idx = 2U;
    meta.parent_ckpt_path = "/data/parent_g10.safetensors";
    meta.parent_ckpt_sha256 = std::string(64U, 'a');
    meta.anchor_ckpt_sha256 = std::string(64U, 'b');
    meta.cli_argv_json = R"(["ppo","in.safetensors","out.safetensors"])";
    meta.provenance_json = R"({"stage":"phase0_unit"})";
    meta.arch_version = "v7.1";
    meta.precision = "bf16_sr";

    const std::string lin1 = hydra3::append_resume_lineage_json("", 1U, 10U, std::string(64U, '0'));
    meta.lineage_json =
        hydra3::append_resume_lineage_json(lin1, 2U, meta.updates, meta.parent_ckpt_sha256);

    const std::map<std::string, std::string> md = hydra3::build_checkpoint_metadata_map(
        cfg,
        cfg.parameter_count(),
        true,
        meta.opt_step,
        meta
    );
    ASSERT_NE(md.find("git_sha"), md.end());
    EXPECT_EQ(md.at("git_sha"), std::string(hydra3::get_build_info().git_sha));
    EXPECT_EQ(md.at("binary_sha256"), hydra3::compute_self_binary_sha256());

    TempPathGuard ckpt("lineage", ".safetensors");
    const std::array<float, 4> dummy{1.0F, 2.0F, 3.0F, 4.0F};
    const std::array<hydra3::StWriteTensor, 1> tensors{
        hydra3::StWriteTensor{
            "dummy.weight",
            hydra3::StDtype::F32,
            {4U},
            std::as_bytes(std::span<const float>(dummy)),
        },
    };
    hydra3::write_safetensors_atomic(ckpt.path(), tensors, md);

    const hydra3::SafeTensorsFile st(ckpt.path());
    ASSERT_NE(st.metadata().find("git_sha"), st.metadata().end());
    EXPECT_EQ(st.metadata().at("git_sha"), std::string(hydra3::get_build_info().git_sha));

    const hydra3::CheckpointMeta loaded = hydra3::read_checkpoint_meta(ckpt.path());
    EXPECT_EQ(loaded.updates, 42U);
    EXPECT_EQ(loaded.opt_step, 123U);
    EXPECT_EQ(loaded.run_id, "v71-phase0-run");
    EXPECT_EQ(loaded.phase_idx, 2U);
    EXPECT_EQ(loaded.parent_ckpt_path, "/data/parent_g10.safetensors");
    EXPECT_EQ(loaded.parent_ckpt_sha256, std::string(64U, 'a'));
    EXPECT_EQ(loaded.anchor_ckpt_sha256, std::string(64U, 'b'));
    EXPECT_EQ(loaded.cli_argv_json, R"(["ppo","in.safetensors","out.safetensors"])");
    EXPECT_EQ(loaded.provenance_json, R"({"stage":"phase0_unit"})");
    EXPECT_EQ(loaded.arch_version, "v7.1");
    EXPECT_EQ(loaded.precision, "bf16_sr");
    EXPECT_NE(loaded.lineage_json.find("\"phase_idx\":1"), std::string::npos);
    EXPECT_NE(loaded.lineage_json.find("\"phase_idx\":2"), std::string::npos);
    EXPECT_NE(loaded.lineage_json.find(meta.parent_ckpt_sha256), std::string::npos);

    // Legacy v2 metadata without Phase 0 provenance keys still parses cleanly.
    std::map<std::string, std::string> legacy_md;
    for (const char* k :
         {"format", "wire", "utility", "config", "updates", "dtype", "param_count", "opt", "rng"}) {
        legacy_md[k] = md.at(k);
    }
    const hydra3::CheckpointMeta legacy = hydra3::parse_checkpoint_metadata_map(legacy_md);
    EXPECT_EQ(legacy.updates, 42U);
    EXPECT_EQ(legacy.phase_idx, 0U);
    EXPECT_TRUE(legacy.run_id.empty());
    EXPECT_TRUE(legacy.lineage_json.empty());
    EXPECT_EQ(legacy.arch_version, "v7");
    EXPECT_EQ(legacy.precision, "fp32");
}

TEST(Phase0, PpoStartJsonContainsAllParsedFlags) {
    TempPathGuard init_tmp("ppo_init", ".safetensors");
    TempPathGuard anchor_tmp("ppo_anchor", ".safetensors");
    write_text_file(init_tmp.path(), "init-checkpoint-payload");
    write_text_file(anchor_tmp.path(), "anchor-checkpoint-payload");

    std::vector<std::string> argv{"ppo", init_tmp.path().string(), "/tmp/out.safetensors"};
    const std::vector<std::string> extra = split_ws(
        "--games 64 --generations 10 --epochs 1 --minibatch 512 --grad-accum 2 "
        "--lr 2.5e-5 --min-lr 1e-6 --precision bf16_sr --seed 777 --tables mahcu/assets "
        "--record /tmp/rec.h3corp --best-out /tmp/best.safetensors --league-dir /tmp/league "
        "--eval-at-start --eval-every 25 --eval-blocks 128 --eval-cohort 32 "
        "--eval-seed-val 9999 --eval-audit-blocks 64 --eval-prev-best /tmp/prev_best.safetensors "
        "--eval-ladder anchor,m1,m2 --lambda-ema 0.2 --lambda-min 3.0 --lambda-max 11.5 "
        "--chord-bc-dir /tmp/chord_dir --chord-dirs 2024,2025 --chord-manifest /tmp/chord.man "
        "--chord-tenhou-00a9-only --chord-workers 6 --val-bc-every 10 --val-bc-decisions 32768 "
        "--val-bc-dir /tmp/val_dir --val-bc-dirs 2026 --val-bc-manifest /tmp/val.man "
        "--val-bc-tenhou-00a9-only --val-bc-workers 4 --telemetry --verbose "
        "--run-id run-p0-test --phase-idx 3"
    );
    argv.insert(argv.end(), extra.begin(), extra.end());
    argv.push_back("--anchor-ckpt");
    argv.push_back(anchor_tmp.path().string());

    const hydra3::cli::PpoOptions opt = hydra3::cli::parse_ppo_options(argv);
    EXPECT_EQ(opt.precision_str, "bf16_sr");
    EXPECT_FALSE(opt.use_fp8);
    EXPECT_EQ(opt.run_id, "run-p0-test");
    EXPECT_EQ(opt.phase_idx, 3U);
    EXPECT_EQ(opt.eval_seed_val, 9999ULL);
    EXPECT_EQ(opt.eval_audit_blocks, 64);
    EXPECT_EQ(opt.eval_prev_best, std::filesystem::path("/tmp/prev_best.safetensors"));
    EXPECT_EQ(opt.eval_ladder, "anchor,m1,m2");
    EXPECT_EQ(opt.raw_argv, argv);

    const hydra3::cli::PpoOptions fp8_opt = hydra3::cli::parse_ppo_options(
        {"ppo", "a.safetensors", "b.safetensors", "--precision", "fp8"}
    );
    EXPECT_TRUE(fp8_opt.use_fp8);
    EXPECT_EQ(fp8_opt.precision_str, "fp8");
    EXPECT_THROW(
        (void)hydra3::cli::parse_ppo_options(
            {"ppo", "a.safetensors", "b.safetensors", "--precision", "int4"}
        ),
        std::invalid_argument
    );

    hydra3::OptimizerConfig opt_cfg{};
    opt_cfg.lr = opt.lr;
    opt_cfg.min_lr = opt.min_lr;
    opt_cfg.grad_accum = opt.grad_accum;
    hydra3::cli::PpoStartProvenance prov{};
    prov.gpu_name = "TestGPU";
    prov.cuda_runtime = 12080;
    prov.cuda_driver = 12080;

    const std::string json =
        hydra3::cli::format_ppo_start_json(opt, opt_cfg, 10ULL, 50U, 123456U, prov);
    EXPECT_TRUE(json.starts_with(R"({"event":"ppo_start")"));
    EXPECT_EQ(json.back(), '}');

    const std::vector<std::string> required_keys = split_ws(
        "git_sha git_branch git_dirty git_diff_sha256 binary_sha256 build_type cuda_archs "
        "init_ckpt_sha256 anchor_ckpt_sha256 gpu_name cuda_runtime cuda_driver "
        "anchor_ckpt best_out seed tables_dir league_dir eval_every eval_blocks eval_cohort "
        "eval_at_start eval_seed_val eval_audit_blocks eval_prev_best eval_ladder "
        "lambda_min lambda_max lambda_ema chord_bc_dir chord_dirs_csv chord_manifest "
        "chord_tenhou_00a9_only chord_workers val_bc_every val_bc_decisions val_bc_dir "
        "val_bc_dirs_csv val_bc_manifest val_bc_tenhou_00a9_only val_bc_workers "
        "record_path telemetry verbose run_id phase_idx raw_argv"
    );
    for (const std::string& key : required_keys) {
        const std::string needle = "\"" + key + "\":";
        EXPECT_NE(json.find(needle), std::string::npos) << "missing ppo_start key: " << key;
    }
    EXPECT_NE(json.find("\"run_id\":\"run-p0-test\""), std::string::npos);
    EXPECT_NE(json.find("\"phase_idx\":3"), std::string::npos);
    EXPECT_NE(json.find("\"raw_argv\":["), std::string::npos);
    EXPECT_NE(json.find("\"precision\":\"bf16_sr\""), std::string::npos);
    EXPECT_NE(json.find(hydra3::compute_file_sha256(init_tmp.path())), std::string::npos);
    EXPECT_NE(json.find(hydra3::compute_file_sha256(anchor_tmp.path())), std::string::npos);
}

TEST(Phase0, ManifestV1AndV2ParsingAndMismatchRejection) {
    TempPathGuard v1_man("man_v1", ".manifest");
    write_text_file(v1_man.path(), "#hydra3.mjai.manifest.v1 120 4 6 15 95\n/a.mjai.json.zst\n");
    const hydra3::cli::ManifestHeaderInfo h1 = hydra3::cli::read_manifest_header(v1_man.path());
    EXPECT_TRUE(h1.valid);
    EXPECT_EQ(h1.version, 1);
    EXPECT_EQ(h1.total_files, 120U);
    EXPECT_EQ(h1.skipped, 4U);
    EXPECT_EQ(h1.dupes, 6U);
    EXPECT_EQ(h1.val_count, 15U);
    EXPECT_EQ(h1.train_count, 95U);
    EXPECT_EQ(hydra3::cli::read_manifest_val_count(v1_man.path()), 15U);
    EXPECT_TRUE(hydra3::cli::validate_manifest_filter_sig(h1, "any-sig-for-v1"));

    // v2 manifest matching native/bc/src/index.rs (`# filter_sig=<sig>` on line 2).
    TempPathGuard v2_man("man_v2", ".manifest");
    write_text_file(
        v2_man.path(),
        "#hydra3.mjai.manifest.v2 105 1 2 22 80\n# filter_sig=v2-evd1-deadbeef\n/v.mjai.json\n"
    );
    const hydra3::cli::ManifestHeaderInfo h2 = hydra3::cli::read_manifest_header(v2_man.path());
    EXPECT_TRUE(h2.valid);
    EXPECT_EQ(h2.version, 2);
    EXPECT_EQ(h2.val_count, 22U);
    EXPECT_EQ(h2.train_count, 80U);
    EXPECT_EQ(h2.filter_sig, "v2-evd1-deadbeef");
    EXPECT_EQ(hydra3::cli::read_manifest_val_count(v2_man.path()), 22U);
    EXPECT_TRUE(hydra3::cli::validate_manifest_filter_sig(h2, "v2-evd1-deadbeef"));
    EXPECT_TRUE(hydra3::cli::validate_manifest_filter_sig(h2, ""));
    EXPECT_FALSE(hydra3::cli::validate_manifest_filter_sig(h2, "v2-evd1-00000000"));

    // v2 manifest with inline filter_sig on line 1.
    TempPathGuard v2_inline("man_v2_inline", ".manifest");
    write_text_file(
        v2_inline.path(),
        "#hydra3.mjai.manifest.v2 50 0 0 10 40 filter_sig=inline-sig-42\n"
    );
    const hydra3::cli::ManifestHeaderInfo h2i = hydra3::cli::read_manifest_header(v2_inline.path());
    EXPECT_TRUE(h2i.valid);
    EXPECT_EQ(h2i.version, 2);
    EXPECT_EQ(h2i.val_count, 10U);
    EXPECT_EQ(h2i.filter_sig, "inline-sig-42");
    EXPECT_TRUE(hydra3::cli::validate_manifest_filter_sig(h2i, "inline-sig-42"));
    EXPECT_FALSE(hydra3::cli::validate_manifest_filter_sig(h2i, "wrong-sig"));

    // Legacy broken magic string must be rejected.
    TempPathGuard bad_man("man_bad", ".manifest");
    write_text_file(bad_man.path(), "H3BC_MANIFEST_V1 10 0 0 5 5\n");
    const hydra3::cli::ManifestHeaderInfo hbad = hydra3::cli::read_manifest_header(bad_man.path());
    EXPECT_FALSE(hbad.valid);
    EXPECT_EQ(hydra3::cli::read_manifest_val_count(bad_man.path()), 0U);
    EXPECT_FALSE(hydra3::cli::validate_manifest_filter_sig(hbad, ""));

    TempPathGuard missing("man_missing", ".manifest");
    EXPECT_FALSE(hydra3::cli::read_manifest_header(missing.path()).valid);
    EXPECT_EQ(hydra3::cli::read_manifest_val_count(missing.path()), 0U);
}

TEST(Phase0, IoCorpusMalformedFileNoDoubleClose) {
    TempPathGuard missing("missing_corp", ".h3corp");
    EXPECT_THROW((void)hydra3::read_h3corp_header(missing.path()), std::runtime_error);
    EXPECT_THROW((void)hydra3::read_h3corp_host(missing.path(), true), std::runtime_error);

    TempPathGuard trunc("trunc_corp", ".h3corp");
    write_text_file(trunc.path(), "H3CORP01_short");
    EXPECT_THROW((void)hydra3::read_h3corp_header(trunc.path()), std::runtime_error);
    EXPECT_THROW((void)hydra3::read_h3corp_host(trunc.path(), true), std::runtime_error);

    TempPathGuard bad_magic("bad_magic", ".h3corp");
    write_text_file(bad_magic.path(), std::string(128U, 'X'));
    EXPECT_THROW((void)hydra3::read_h3corp_header(bad_magic.path()), std::runtime_error);
    EXPECT_THROW((void)hydra3::read_h3corp_host(bad_magic.path(), true), std::runtime_error);

    // Write valid corpus, verify roundtrip, then corrupt payload byte to exercise CRC mismatch path
    // that previously double-closed `fd` inside `read_h3corp_host`.
    TempPathGuard corp("valid_then_corrupt", ".h3corp");
    const hydra3::H3CorpHostData orig = make_tiny_h3corp();
    hydra3::write_h3corp_atomic(corp.path(), orig);
    const hydra3::H3CorpHeader hdr = hydra3::read_h3corp_header(corp.path());
    EXPECT_EQ(hdr.num_decisions, 2U);
    EXPECT_EQ(hdr.num_candidates, 3U);
    const hydra3::H3CorpHostData ok = hydra3::read_h3corp_host(corp.path(), true);
    EXPECT_EQ(ok.tokens, orig.tokens);
    EXPECT_EQ(ok.desc_i8, orig.desc_i8);

    {
        std::fstream rw(corp.path(), std::ios::in | std::ios::out | std::ios::binary);
        ASSERT_TRUE(rw.is_open());
        rw.seekg(static_cast<std::streamoff>(hdr.off_tokens));
        char b = 0;
        rw.read(&b, 1);
        ASSERT_TRUE(rw.good());
        b = static_cast<char>(static_cast<unsigned char>(b) ^ 0x5AU);
        rw.seekp(static_cast<std::streamoff>(hdr.off_tokens));
        rw.write(&b, 1);
        rw.flush();
        ASSERT_TRUE(rw.good());
    }
    for (int iter = 0; iter < 16; ++iter) {
        EXPECT_THROW((void)hydra3::read_h3corp_host(corp.path(), true), std::runtime_error);
    }
}

TEST(Phase0, FillGenerationSeedsCrnGroupGeneral) {
    std::vector<std::uint64_t> s1(8U), s2(8U), s4(8U);
    hydra3::cli::fill_generation_seeds(s1, 42ULL, "test/crn", 1);
    hydra3::cli::fill_generation_seeds(s2, 42ULL, "test/crn", 2);
    hydra3::cli::fill_generation_seeds(s4, 42ULL, "test/crn", 4);
    for (std::size_t i = 0U; i < 8U; ++i) {
        for (std::size_t j = i + 1U; j < 8U; ++j) {
            EXPECT_NE(s1[i], s1[j]);
        }
    }
    EXPECT_EQ(s2[0], s2[1]);
    EXPECT_NE(s2[1], s2[2]);
    EXPECT_EQ(s2[2], s2[3]);
    EXPECT_EQ(s2[6], s2[7]);
    EXPECT_EQ(s4[0], s4[1]);
    EXPECT_EQ(s4[0], s4[2]);
    EXPECT_EQ(s4[0], s4[3]);
    EXPECT_NE(s4[3], s4[4]);
    EXPECT_EQ(s4[4], s4[7]);
}

TEST(Phase0, V71ModelConfigsMatchAbsAndRelTolerance) {
    hydra3::v71::V71ModelConfig a{};
    hydra3::v71::V71ModelConfig b = a;
    EXPECT_TRUE(hydra3::v71::v71_model_configs_match(a, b));

    // Large field: 1 ULP around 30.0F is ~1.907e-6F (> 1e-6F); relative tol (3e-4F) must accept.
    a.logit_softcap = 30.0F;
    b.logit_softcap = std::nextafter(30.0F, 31.0F);
    EXPECT_TRUE(hydra3::v71::v71_model_configs_match(a, b));
    b.logit_softcap = 30.01F;
    EXPECT_FALSE(hydra3::v71::v71_model_configs_match(a, b));

    // Small field: rms_eps = 1e-5F with 5e-7F decimal rounding; absolute tol (1e-6F) must accept.
    b = a;
    a.rms_eps = 1.0e-5F;
    b.rms_eps = 1.05e-5F;
    EXPECT_TRUE(hydra3::v71::v71_model_configs_match(a, b));
    b.rms_eps = 2.0e-5F;
    EXPECT_FALSE(hydra3::v71::v71_model_configs_match(a, b));

    // Non-finite floats and integer field mismatches must be rejected.
    b = a;
    b.logit_softcap = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(hydra3::v71::v71_model_configs_match(a, b));
    b = a;
    b.rms_eps = std::numeric_limits<float>::infinity();
    EXPECT_FALSE(hydra3::v71::v71_model_configs_match(a, b));
    b = a;
    b.depth += 1;
    EXPECT_FALSE(hydra3::v71::v71_model_configs_match(a, b));
}

}  // namespace
