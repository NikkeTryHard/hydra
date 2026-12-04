#include "hydra3/config.hpp"
#include "hydra3/io_corpus.hpp"
#include "hydra3/io_safetensors.hpp"
#include "hydra3/seed.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* label) {
    if (!cond) {
        std::printf("FAIL: %s\n", label);
        ++g_failures;
    }
}

std::filesystem::path scratch_dir() {
    const char* home = std::getenv("HOME");
    const std::filesystem::path dir = (home != nullptr)
        ? (std::filesystem::path(home) / "tmp" / "hydra3_selftest")
        : std::filesystem::path("hydra3_selftest_tmp");
    std::filesystem::create_directories(dir);
    return dir;
}

void test_model_config() {
    hydra3::ModelConfig edit{};
    edit.validate();
    check(edit.parameter_count() == 923650U, "default edit param count == 923650");
    check(edit.head_dim() == 32, "default head_dim == 32");

    hydra3::ModelConfig plain{};
    plain.scorer = hydra3::ScorerKind::Plain;
    plain.validate();
    check(plain.parameter_count() == 840450U, "default plain param count == 840450");
}

void test_derive_seed() {
    // Pinned against numpy 2.5.5 SeedSequence (root=20261201).
    check(
        hydra3::derive_seed(20261201ULL, "eval/wall", 0ULL) == 14791650645439048778ULL,
        "derive_seed eval/wall #0"
    );
    check(
        hydra3::derive_seed(20261201ULL, "eval/wall", 1ULL) == 4694839049572911571ULL,
        "derive_seed eval/wall #1"
    );
    check(
        hydra3::derive_seed(20261201ULL, "eval/wall", 2ULL) == 943399206770482062ULL,
        "derive_seed eval/wall #2"
    );
    check(
        hydra3::derive_seed(20261201ULL, "test/checkpoint", 0ULL) == 11545083186817324605ULL,
        "derive_seed test/checkpoint #0"
    );
}

void test_safetensors_roundtrip() {
    const std::filesystem::path tmp = scratch_dir() / "st_roundtrip.safetensors";
    const std::array<float, 4> wf{1.25F, -0.5F, 3.75F, 0.0F};
    const std::array<std::int8_t, 6> di{-1, 0, 12, 33, 86, 1};
    const std::array<hydra3::StWriteTensor, 2> items{{
        {"w.alpha", hydra3::StDtype::F32, {2U, 2U}, std::as_bytes(std::span<const float>(wf))},
        {"in.desc", hydra3::StDtype::I8, {2U, 3U}, std::as_bytes(std::span<const std::int8_t>(di))},
    }};
    const std::map<std::string, std::string> meta{
        {"format", "hydra3.policy.v2"},
        {"wire", "3"},
        {"escaped", "line1\n\"quoted\"\\ok"},
    };
    hydra3::write_safetensors_atomic(tmp, items, meta);

    hydra3::SafeTensorsFile reader(tmp);
    check(reader.metadata().size() == 3U, "roundtrip metadata size");
    check(reader.metadata().at("escaped") == "line1\n\"quoted\"\\ok", "roundtrip JSON escape");
    const auto wf_out = reader.view<float>("w.alpha", hydra3::StDtype::F32);
    check(wf_out.size() == 4U && wf_out[0] == 1.25F && wf_out[2] == 3.75F, "roundtrip F32 data");
    const auto di_out = reader.view<std::int8_t>("in.desc", hydra3::StDtype::I8);
    check(di_out.size() == 6U && di_out[0] == -1 && di_out[4] == 86, "roundtrip I8 data");
    std::filesystem::remove(tmp);
}

void test_h3corp_roundtrip() {
    const std::filesystem::path tmp = scratch_dir() / "test_corpus.h3corp";
    hydra3::H3CorpHostData in{};
    in.num_decisions = 5U;
    in.num_candidates = 12U;
    const std::size_t tok_elems =
        static_cast<std::size_t>(hydra3::kTokenCount * hydra3::kTokenWidth);
    in.tokens.resize(5U * tok_elems);
    for (std::size_t i = 0U; i < in.tokens.size(); ++i) {
        in.tokens[i] = static_cast<std::uint16_t>((i * 17U + 3U) & 0xFFFFU);
    }
    in.desc_i8.resize(12U * static_cast<std::size_t>(hydra3::kActionWidth));
    for (std::size_t i = 0U; i < in.desc_i8.size(); ++i) {
        in.desc_i8[i] = static_cast<std::int8_t>(static_cast<int>(i % 88U) - 1);
    }
    in.offsets = {0U, 1U, 4U, 7U, 10U};
    in.legal = {1U, 3U, 3U, 3U, 2U};
    in.chosen = {0U, 2U, 1U, 0U, 1U};
    in.seat = {0U, 1U, 2U, 3U, 0U};
    in.slot = {0U, 0U, 1U, 1U, 1U};
    in.target = {1.5F, 0.5F, -0.5F, -1.5F, 1.5F};
    in.games = {
        hydra3::H3CorpGameRecord{111ULL, {32000, 27000, 22000, 19000}, {1, 2, 3, 4}, 0U},
        hydra3::H3CorpGameRecord{222ULL, {18000, 35000, 25000, 22000}, {4, 1, 2, 3}, 0U},
    };

    hydra3::write_h3corp_atomic(tmp, in);
    const auto out = hydra3::read_h3corp_host(tmp, true);
    check(out.num_decisions == in.num_decisions, "h3corp D match");
    check(out.num_candidates == in.num_candidates, "h3corp R match");
    check(out.tokens == in.tokens, "h3corp tokens bit-exact");
    check(out.desc_i8 == in.desc_i8, "h3corp desc_i8 bit-exact");
    check(
        out.offsets == in.offsets && out.legal == in.legal && out.chosen == in.chosen,
        "h3corp ragged meta bit-exact"
    );
    check(
        out.target == in.target && out.slot == in.slot && out.seat == in.seat,
        "h3corp target/slot/seat bit-exact"
    );
    check(out.forced_bits.size() == 1U && out.forced_bits[0] == 1U, "h3corp forced bitset exact");
    check(
        out.games.size() == 2U && out.games[1].seed == 222ULL && out.games[1].scores[1] == 35000,
        "h3corp games record bit-exact"
    );

    // Verify CRC32C detects single-bit payload corruption
    {
        std::fstream f(tmp, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(static_cast<std::streamoff>(sizeof(hydra3::H3CorpHeader) + 32U));
        char b = 0;
        f.read(&b, 1);
        b = static_cast<char>(b ^ 0x01);
        f.seekp(static_cast<std::streamoff>(sizeof(hydra3::H3CorpHeader) + 32U));
        f.write(&b, 1);
    }
    bool caught_crc = false;
    try {
        (void)hydra3::read_h3corp_host(tmp, true);
    } catch (const std::exception&) {
        caught_crc = true;
    }
    check(caught_crc, "h3corp CRC32C detects payload corruption");
    std::filesystem::remove(tmp);
}

#ifdef HYDRA3_HAS_BC_RUST
void test_hydra3_bc_rust() {
    const std::string sample_mjai =
        "{\"type\":\"start_game\"}\n"
        "{\"type\":\"start_kyoku\",\"bakaze\":\"E\",\"kyoku\":1,\"honba\":0,\"kyotaku\":0,"
        "\"oya\":0,\"scores\":[25000,25000,25000,25000],\"dora_marker\":\"1m\",\"tehais\":["
        "[\"1m\",\"2m\",\"3m\",\"4m\",\"5m\",\"6m\",\"7m\",\"8m\",\"9m\",\"2p\",\"3p\",\"4p\","
        "\"5m\"],"
        "[\"1p\",\"2p\",\"3p\",\"4p\",\"5p\",\"6p\",\"7p\",\"8p\",\"9p\",\"1s\",\"2s\",\"3s\","
        "\"E\"],"
        "[\"9s\",\"9s\",\"1s\",\"2s\",\"3s\",\"4s\",\"5s\",\"6s\",\"7s\",\"8s\",\"E\",\"S\",\"W\"],"
        "[\"1m\",\"2m\",\"3m\",\"4p\",\"5p\",\"6p\",\"7s\",\"8s\",\"9s\",\"N\",\"P\",\"F\",\"C\"]"
        "]}\n"
        "{\"type\":\"tsumo\",\"actor\":0,\"pai\":\"9s\"}\n"
        "{\"type\":\"reach\",\"actor\":0}\n"
        "{\"type\":\"dahai\",\"actor\":0,\"pai\":\"9s\",\"tsumogiri\":true}\n"
        "{\"type\":\"reach_accepted\",\"actor\":0}\n"
        "{\"type\":\"pon\",\"actor\":2,\"target\":0,\"pai\":\"9s\",\"consumed\":[\"9s\",\"9s\"]}\n"
        "{\"type\":\"dahai\",\"actor\":2,\"pai\":\"W\",\"tsumogiri\":false}\n"
        "{\"type\":\"tsumo\",\"actor\":3,\"pai\":\"5m\"}\n"
        "{\"type\":\"dahai\",\"actor\":3,\"pai\":\"5m\",\"tsumogiri\":true}\n"
        "{\"type\":\"hora\",\"actor\":0,\"target\":3,\"pai\":\"5m\",\"deltas\":[3000,0,0,-2000]}\n"
        "{\"type\":\"end_kyoku\"}\n"
        "{\"type\":\"end_game\"}\n";

    // 1. Direct replay test
    H3BcReplayResult rep{};
    const int rrc = h3_bc_replay_bytes(
        reinterpret_cast<const std::uint8_t*>(sample_mjai.data()),
        sample_mjai.size(),
        &rep
    );
    check(rrc == 0, "h3_bc_replay_bytes succeeded");
    check(rep.decisions >= 4U && rep.action_rows >= rep.decisions, "h3_bc_replay_bytes decisions");
    check(
        rep.scores[0] == 27000 && rep.scores[1] == 25000 && rep.scores[2] == 25000 &&
            rep.scores[3] == 23000 && rep.ranks[0] == 1U && rep.ranks[1] == 2U &&
            rep.ranks[2] == 3U && rep.ranks[3] == 4U,
        "h3_bc_replay_bytes scores/ranks"
    );
    const std::size_t n_dec_one = rep.decisions;
    h3_bc_replay_free(&rep);

    // 2. Index + dedup + stream + exact mid-game resume test
    const std::filesystem::path bc_dir = scratch_dir() / "mjai_corpus";
    std::filesystem::remove_all(bc_dir);
    std::filesystem::create_directories(bc_dir / "tenhou-houou-2024");
    std::filesystem::create_directories(bc_dir / "majsoul-throne-2025");
    auto write_file_str = [](const std::filesystem::path& p, const std::string& s) {
        std::ofstream f(p, std::ios::binary);
        f.write(s.data(), static_cast<std::streamsize>(s.size()));
    };
    write_file_str(bc_dir / "tenhou-houou-2024" / "game_a.mjai.json", sample_mjai);
    // Deliberate duplicate, used to check that indexing drops repeated games.
    write_file_str(bc_dir / "majsoul-throne-2025" / "game_a.mjai.json", sample_mjai);
    write_file_str(bc_dir / "tenhou-houou-2024" / "game_b.mjai.json", sample_mjai);
    write_file_str(bc_dir / "tenhou-houou-2024" / "game_c.mjai.json", sample_mjai);

    H3BcManifestSummary msum{};
    const std::string dir_s = bc_dir.string();
    H3BcManifest* man = h3_bc_index_corpus(dir_s.c_str(), 42ULL, 0U, nullptr, &msum);
    check(man != nullptr, "h3_bc_index_corpus succeeded");
    if (man != nullptr) {
        check(
            msum.train_count == 3U && msum.dupes_dropped == 1U,
            "h3_bc_index_corpus deduplicated duplicate game"
        );

        const std::size_t tok_e =
            static_cast<std::size_t>(hydra3::kTokenCount * hydra3::kTokenWidth);
        const std::size_t chunk_cap = 3U;  // deliberately splits a game across chunks
        const std::size_t act_cap = 256U;
        std::vector<std::uint16_t> tok_buf(chunk_cap * tok_e);
        std::vector<std::int8_t> act_buf(act_cap * static_cast<std::size_t>(hydra3::kActionWidth));
        std::vector<std::uint32_t> off_buf(chunk_cap);
        std::vector<std::uint8_t> lc_buf(chunk_cap), ch_buf(chunk_cap), fc_buf(chunk_cap);
        std::vector<float> tgt_buf(chunk_cap);
        H3BcChunkDst dst{
            tok_buf.data(),
            tok_buf.size(),
            act_buf.data(),
            act_buf.size(),
            off_buf.data(),
            off_buf.size(),
            lc_buf.data(),
            lc_buf.size(),
            ch_buf.data(),
            ch_buf.size(),
            tgt_buf.data(),
            tgt_buf.size(),
            fc_buf.data(),
            fc_buf.size()
        };

        // Full pass collecting all chosen indices + targets across chunks
        std::vector<std::uint8_t> full_chosen;
        std::vector<std::uint16_t> full_tok;
        std::size_t resume_game = 0U, resume_dec = 0U;
        bool captured_resume = false;
        std::size_t resume_prefix_len = 0U;

        H3BcStream* s1 = h3_bc_stream_open(man, 0, chunk_cap, act_cap, 2U, 0U, 0U, 1, 777ULL);
        check(s1 != nullptr, "h3_bc_stream_open full pass");
        if (s1 != nullptr) {
            H3BcChunkMeta cm{};
            while (h3_bc_stream_next(s1, &dst, &cm) == 1) {
                full_chosen.insert(
                    full_chosen.end(),
                    ch_buf.begin(),
                    ch_buf.begin() + static_cast<std::ptrdiff_t>(cm.decisions)
                );
                full_tok.insert(
                    full_tok.end(),
                    tok_buf.begin(),
                    tok_buf.begin() + static_cast<std::ptrdiff_t>(cm.decisions * tok_e)
                );
                if (!captured_resume && cm.next_decision_offset > 0U) {
                    resume_game = cm.next_game_cursor;
                    resume_dec = cm.next_decision_offset;
                    resume_prefix_len = full_chosen.size();
                    captured_resume = true;
                }
            }
            h3_bc_stream_close(s1);
        }
        check(full_chosen.size() == 3U * n_dec_one, "h3_bc stream full pass decision count");
        check(captured_resume, "h3_bc stream split mid-game for resume test");

        // Resume from (resume_game, resume_dec) and assert that the suffix is bit-exact.
        std::vector<std::uint8_t> res_chosen;
        std::vector<std::uint16_t> res_tok;
        H3BcStream* s2 =
            h3_bc_stream_open(man, 0, chunk_cap, act_cap, 2U, resume_game, resume_dec, 1, 777ULL);
        check(s2 != nullptr, "h3_bc_stream_open resume pass");
        if (s2 != nullptr) {
            H3BcChunkMeta cm{};
            while (h3_bc_stream_next(s2, &dst, &cm) == 1) {
                res_chosen.insert(
                    res_chosen.end(),
                    ch_buf.begin(),
                    ch_buf.begin() + static_cast<std::ptrdiff_t>(cm.decisions)
                );
                res_tok.insert(
                    res_tok.end(),
                    tok_buf.begin(),
                    tok_buf.begin() + static_cast<std::ptrdiff_t>(cm.decisions * tok_e)
                );
            }
            h3_bc_stream_close(s2);
        }
        check(
            resume_prefix_len + res_chosen.size() == full_chosen.size(),
            "h3_bc mid-game resume exact decision count"
        );
        bool exact_suffix = (resume_prefix_len + res_chosen.size() == full_chosen.size());
        if (exact_suffix) {
            for (std::size_t i = 0U; i < res_chosen.size(); ++i) {
                if (res_chosen[i] != full_chosen[resume_prefix_len + i]) {
                    exact_suffix = false;
                    break;
                }
            }
            if (exact_suffix &&
                std::memcmp(
                    res_tok.data(),
                    full_tok.data() + resume_prefix_len * tok_e,
                    res_tok.size() * sizeof(std::uint16_t)
                ) != 0) {
                exact_suffix = false;
            }
        }
        check(exact_suffix, "h3_bc mid-game resume bit-exact tokens & chosen suffix");
        h3_bc_manifest_free(man);
    }

    // 3. Filtered index test: allowlist + temporal val-dirs + tenhou-00a9-only
    {
        std::filesystem::remove_all(bc_dir);
        std::filesystem::create_directories(bc_dir / "tenhou-houou-2024");
        std::filesystem::create_directories(bc_dir / "tenhou-houou-2025");
        std::filesystem::create_directories(bc_dir / "majsoul-jade-2024");
        write_file_str(
            bc_dir / "tenhou-houou-2024" / "2024010100gm-00a9-0000-11111111.mjai.json",
            sample_mjai
        );
        write_file_str(
            bc_dir / "tenhou-houou-2024" / "2024010100gm-00e9-0000-22222222.mjai.json",
            sample_mjai
        );
        write_file_str(
            bc_dir / "tenhou-houou-2025" / "2025010100gm-00a9-0000-33333333.mjai.json",
            sample_mjai
        );
        write_file_str(
            bc_dir / "majsoul-jade-2024" / "240101_00000000-0000-0000-0000-000000000001.mjai.json",
            sample_mjai
        );

        H3BcManifestSummary fsum{};
        H3BcManifest* fman = h3_bc_index_corpus_filtered(
            dir_s.c_str(),
            42ULL,
            0U,
            nullptr,
            "tenhou-houou-2024",
            "tenhou-houou-2025",
            1,
            &fsum
        );
        check(fman != nullptr, "h3_bc_index_corpus_filtered succeeded");
        if (fman != nullptr) {
            check(
                fsum.train_count == 1U && fsum.val_count == 1U && fsum.skipped_non_mjai == 1U,
                "filtered manifest enforces allow_dirs, val_dirs, and 00a9-only"
            );
            h3_bc_manifest_free(fman);
        }
    }
    std::filesystem::remove_all(bc_dir);
}
#endif

void test_pinned_fixture(const std::filesystem::path& fixture_path) {
    if (!std::filesystem::exists(fixture_path)) {
        std::printf("SKIP: fixture not present at %s\n", fixture_path.c_str());
        return;
    }
    hydra3::SafeTensorsFile st(fixture_path);
    check(st.metadata().at("format") == "hydra3.parity_fixture.v1", "fixture format tag");
    check(st.metadata().at("wire") == "3", "fixture wire == 3");
    check(st.tensors().size() == 379U, "fixture has 379 tensors");
    check(st.has_tensor("w.encoder.features.weight"), "fixture has encoder.features.weight");
    check(st.has_tensor("in.actions_ragged_i8"), "fixture has ragged int8 actions");
    check(st.has_tensor("ref_fp32.logits"), "fixture has ref_fp32.logits");
    check(
        st.has_tensor("grad_fp32.score.net.3.weight"),
        "fixture has grad_fp32.score.net.3.weight"
    );
    const auto losses = st.view<float>("step10.losses", hydra3::StDtype::F32);
    check(
        losses.size() == 10U && std::isfinite(losses[0]) && losses[9] < losses[0],
        "fixture step10 losses finite and decreasing"
    );
}

}  // namespace

int main(int argc, char** argv) {
    test_model_config();
    test_derive_seed();
    test_safetensors_roundtrip();
    test_h3corp_roundtrip();
#ifdef HYDRA3_HAS_BC_RUST
    test_hydra3_bc_rust();
#endif
    if (argc > 1) {
        test_pinned_fixture(argv[1]);
    }
    if (g_failures == 0) {
        std::printf("OK: hydra3_selftest passed\n");
        return 0;
    }
    std::printf("FAIL: hydra3_selftest had %d failures\n", g_failures);
    return 1;
}
