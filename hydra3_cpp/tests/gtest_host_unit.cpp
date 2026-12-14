#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <vector>

#include "hydra3/config.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/io_corpus.hpp"
#include "hydra3/io_safetensors.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/slot_layout.hpp"
#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/observation.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/wall.hpp"

namespace {

class TempPathGuard {
public:
    TempPathGuard(std::string_view tag, std::string_view ext) {
        static std::atomic<std::uint64_t> temp_seq{0U};
        const std::uint64_t seq = temp_seq.fetch_add(1U, std::memory_order_relaxed);
        const std::string filename = "hydra3_gtest_" + std::to_string(::getpid()) + "_" +
            std::string(tag) + "_" + std::to_string(seq) + std::string(ext);
        path_ = std::filesystem::temp_directory_path() / filename;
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

void write_bytes_to_file(const std::filesystem::path& path, std::span<const std::byte> data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out.is_open()) << "Failed to open temp file: " << path;
    if (!data.empty()) {
        out.write(
            reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size())
        );
    }
    out.flush();
    ASSERT_TRUE(out.good()) << "Failed writing temp file: " << path;
}

void write_safetensors_raw(
    const std::filesystem::path& path,
    std::uint64_t header_len,
    std::string_view header_json,
    std::span<const std::byte> payload
) {
    std::vector<std::byte> bytes(sizeof(header_len) + header_json.size() + payload.size());
    if (bytes.data() == nullptr) {
        return;
    }
    std::memcpy(bytes.data(), &header_len, sizeof(header_len));
    if (!header_json.empty()) {
        std::memcpy(bytes.data() + sizeof(header_len), header_json.data(), header_json.size());
    }
    if (!payload.empty()) {
        std::memcpy(
            bytes.data() + sizeof(header_len) + header_json.size(),
            payload.data(),
            payload.size()
        );
    }
    write_bytes_to_file(path, bytes);
}

std::filesystem::path resolve_assets_dir() {
#ifdef HYDRA3_TEST_ASSETS_DIR
    return {HYDRA3_TEST_ASSETS_DIR};
#else
    return {"mahcu/assets"};
#endif
}

bool load_test_tables(mahcu::TableSet& tables_out, std::string& skip_reason) {
    const std::filesystem::path assets_dir = resolve_assets_dir();
    if (!std::filesystem::exists(assets_dir) ||
        !std::filesystem::exists(assets_dir / "hand_cache.bin")) {
        skip_reason = "mahcu assets directory not present at " + assets_dir.string();
        return false;
    }
    std::string err;
    if (!mahcu::load_tables(assets_dir.string(), tables_out, err)) {
        skip_reason = "failed to load mahcu tables from " + assets_dir.string() + ": " + err;
        return false;
    }
    return true;
}

void clear_state_padding(mahcu::State& state) {
    auto* round = reinterpret_cast<unsigned char*>(&state.round);
    constexpr std::size_t kDealerEnd =
        offsetof(mahcu::RoundState, dealer) + sizeof(mahcu::RoundState::dealer);
    constexpr std::size_t kOrderPoints = offsetof(mahcu::RoundState, order_points);
    std::memset(round + kDealerEnd, 0, kOrderPoints - kDealerEnd);

    constexpr std::size_t kLastRoundField =
        offsetof(mahcu::RoundState, can_robbing_kan) + sizeof(mahcu::RoundState::can_robbing_kan);
    std::memset(round + kLastRoundField, 0, sizeof(mahcu::RoundState) - kLastRoundField);

    auto* base = reinterpret_cast<unsigned char*>(&state);
    constexpr std::size_t kLastStateField =
        offsetof(mahcu::State, truncated) + sizeof(mahcu::State::truncated);
    std::memset(base + kLastStateField, 0, sizeof(mahcu::State) - kLastStateField);
}

void clear_observation_padding(mahcu::Observation& obs) {
    auto* base = reinterpret_cast<unsigned char*>(&obs);
    constexpr std::size_t kRoundLimitEnd =
        offsetof(mahcu::Observation, round_limit) + sizeof(mahcu::Observation::round_limit);
    constexpr std::size_t kHonba = offsetof(mahcu::Observation, honba);
    std::memset(base + kRoundLimitEnd, 0, kHonba - kRoundLimitEnd);
}

void verify_state_invariants(const mahcu::State& state) {
    ASSERT_GE(state.current_player, 0);
    ASSERT_LT(state.current_player, mahcu::kPlayers);

    for (int seat = 0; seat < mahcu::kPlayers; ++seat) {
        for (int face = 0; face < mahcu::kTileTypes; ++face) {
            const int count = state.players.hand[seat][face];
            EXPECT_GE(count, 0) << "seat=" << seat << " tile=" << face;
            EXPECT_LE(count, mahcu::kCopiesPerTile) << "seat=" << seat << " tile=" << face;
        }
        for (int face = 0; face < mahcu::kTileTypesWithRed; ++face) {
            const int count = state.players.hand_with_red[seat][face];
            EXPECT_GE(count, 0) << "seat=" << seat << " red_face=" << face;
            EXPECT_LE(count, mahcu::kCopiesPerTile) << "seat=" << seat << " red_face=" << face;
        }
        EXPECT_LE(state.players.hand_with_red[seat][34], 1);
        EXPECT_LE(state.players.hand_with_red[seat][35], 1);
        EXPECT_LE(state.players.hand_with_red[seat][36], 1);

        for (int face = 0; face < mahcu::kTileTypes; ++face) {
            int expected = state.players.hand_with_red[seat][face];
            if (face == 4) {
                expected += state.players.hand_with_red[seat][34];
            } else if (face == 13) {
                expected += state.players.hand_with_red[seat][35];
            } else if (face == 22) {
                expected += state.players.hand_with_red[seat][36];
            }
            EXPECT_EQ(state.players.hand[seat][face], expected)
                << "seat=" << seat << " tile=" << face;
        }
    }

    int legal_count = 0;
    const int cur = state.current_player;
    for (int action = 0; action < mahcu::kMaxActions; ++action) {
        const mahcu::u8 mask_val = state.legal_action_mask[action];
        EXPECT_TRUE(mask_val == 0U || mask_val == 1U) << "action=" << action;
        EXPECT_EQ(mask_val, state.players.legal_action_mask[cur][action]) << "action=" << action;
        if (mask_val != 0U) {
            ++legal_count;
        }
    }
    EXPECT_GT(legal_count, 0);
}

int find_first_illegal_in_range(const mahcu::State& state, int begin, int end_exclusive) {
    for (int action = begin; action < end_exclusive; ++action) {
        if (state.legal_action_mask[action] == 0U) {
            return action;
        }
    }
    return -1;
}

hydra3::H3CorpHostData make_synthetic_corpus() {
    hydra3::H3CorpHostData in{};
    in.num_decisions = 3U;
    in.num_candidates = 7U;
    const auto tok_elems = static_cast<std::size_t>(hydra3::kTokenCount) *
        static_cast<std::size_t>(hydra3::kTokenWidth);
    in.tokens.resize(3U * tok_elems);
    for (std::size_t i = 0U; i < in.tokens.size(); ++i) {
        in.tokens[i] = static_cast<std::uint16_t>((i * 29U + 7U) & 0xFFFFU);
    }
    in.desc_i8.resize(7U * static_cast<std::size_t>(hydra3::kActionWidth));
    for (std::size_t i = 0U; i < in.desc_i8.size(); ++i) {
        in.desc_i8[i] = static_cast<std::int8_t>(static_cast<int>(i % 80U) - 10);
    }
    in.offsets = {0U, 2U, 3U};
    in.legal = {2U, 1U, 4U};
    in.chosen = {1U, 0U, 3U};
    in.seat = {0U, 1U, 2U};
    in.slot = {0U, 0U, 1U};
    in.target = {1.5F, -0.25F, -1.75F};
    in.games = {
        hydra3::H3CorpGameRecord{101ULL, {31000, 26000, 23000, 20000}, {1, 2, 3, 4}, 0U},
        hydra3::H3CorpGameRecord{202ULL, {19000, 34000, 27000, 20000}, {4, 1, 2, 3}, 0U},
    };
    return in;
}

TEST(HostUnit, SafetensorsRoundTripF32AndMetadata) {
    TempPathGuard guard("st_roundtrip", ".safetensors");

    const std::array<float, 6> encoder_w{1.25F, -0.5F, 3.75F, -0.0F, 1.0e-6F, 42.5F};
    const std::array<float, 4> bias_w{0.0F, -123.456F, 7.890123F, 1024.0F};
    const std::array<float, 1> scalar_w{-6.75F};

    const std::array<hydra3::StWriteTensor, 3> items{{
        {
            "encoder.weight",
            hydra3::StDtype::F32,
            {2U, 3U},
            std::as_bytes(std::span<const float>(encoder_w)),
        },
        {
            "bias",
            hydra3::StDtype::F32,
            {4U},
            std::as_bytes(std::span<const float>(bias_w)),
        },
        {
            "scalar",
            hydra3::StDtype::F32,
            {},
            std::as_bytes(std::span<const float>(scalar_w)),
        },
    }};
    const std::map<std::string, std::string> meta{
        {"format", "hydra3.unit.v1"},
        {"wire", "3"},
        {"escaped", "line1\n\t\"quoted\"\\slash"},
    };

    hydra3::write_safetensors_atomic(guard.path(), items, meta);

    const hydra3::SafeTensorsFile reader(guard.path());
    EXPECT_EQ(reader.metadata(), meta);
    ASSERT_EQ(reader.tensors().size(), 3U);
    EXPECT_TRUE(reader.has_tensor("encoder.weight"));
    EXPECT_TRUE(reader.has_tensor("bias"));
    EXPECT_TRUE(reader.has_tensor("scalar"));
    EXPECT_FALSE(reader.has_tensor("missing"));

    EXPECT_EQ(reader.info("encoder.weight").dtype, hydra3::StDtype::F32);
    EXPECT_EQ(reader.info("encoder.weight").shape, (std::vector<std::size_t>{2U, 3U}));
    EXPECT_EQ(reader.info("bias").shape, (std::vector<std::size_t>{4U}));
    EXPECT_TRUE(reader.info("scalar").shape.empty());
    EXPECT_EQ(reader.info("scalar").numel(), 1U);

    const auto out_enc = reader.view<float>("encoder.weight", hydra3::StDtype::F32);
    ASSERT_EQ(out_enc.size(), encoder_w.size());
    for (std::size_t i = 0U; i < encoder_w.size(); ++i) {
        EXPECT_EQ(
            std::bit_cast<std::uint32_t>(out_enc[i]),
            std::bit_cast<std::uint32_t>(encoder_w[i])
        );
    }

    const auto out_bias = reader.view<float>("bias", hydra3::StDtype::F32);
    ASSERT_EQ(out_bias.size(), bias_w.size());
    for (std::size_t i = 0U; i < bias_w.size(); ++i) {
        EXPECT_EQ(
            std::bit_cast<std::uint32_t>(out_bias[i]),
            std::bit_cast<std::uint32_t>(bias_w[i])
        );
    }

    const auto out_scalar = reader.view<float>("scalar", hydra3::StDtype::F32);
    ASSERT_EQ(out_scalar.size(), 1U);
    EXPECT_EQ(
        std::bit_cast<std::uint32_t>(out_scalar[0]),
        std::bit_cast<std::uint32_t>(scalar_w[0])
    );

    EXPECT_THROW(static_cast<void>(reader.info("missing")), std::runtime_error);
    EXPECT_THROW(
        static_cast<void>(reader.view<std::int32_t>("bias", hydra3::StDtype::I32)),
        std::runtime_error
    );
}

TEST(HostUnit, SafetensorsRejectsMalformedFiles) {
    // 1. Zero-byte file.
    {
        TempPathGuard guard("st_empty", ".safetensors");
        write_bytes_to_file(guard.path(), {});
        EXPECT_THROW(static_cast<void>(hydra3::SafeTensorsFile(guard.path())), std::runtime_error);
    }

    // 2. Truncated header (header_len exceeds remaining file size).
    {
        TempPathGuard guard("st_trunc", ".safetensors");
        write_safetensors_raw(guard.path(), 128ULL, "{\"a\":{", {});
        EXPECT_THROW(static_cast<void>(hydra3::SafeTensorsFile(guard.path())), std::runtime_error);
    }

    // 3. Invalid JSON header.
    {
        TempPathGuard guard("st_bad_json", ".safetensors");
        constexpr std::string_view kBadJson = "{not_valid_json ";
        write_safetensors_raw(
            guard.path(),
            static_cast<std::uint64_t>(kBadJson.size()),
            kBadJson,
            {}
        );
        EXPECT_THROW(static_cast<void>(hydra3::SafeTensorsFile(guard.path())), std::runtime_error);
    }

    // 4. Out-of-bounds tensor byte offsets (payload too short for [0, 8]).
    {
        TempPathGuard guard("st_oob_short", ".safetensors");
        constexpr std::string_view kHeader =
            R"({"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})";
        const std::array<std::byte, 4> short_payload{};
        write_safetensors_raw(
            guard.path(),
            static_cast<std::uint64_t>(kHeader.size()),
            kHeader,
            short_payload
        );
        EXPECT_THROW(static_cast<void>(hydra3::SafeTensorsFile(guard.path())), std::runtime_error);
    }

    // 5. Nonexistent file.
    {
        TempPathGuard guard("st_missing", ".safetensors");
        EXPECT_THROW(static_cast<void>(hydra3::SafeTensorsFile(guard.path())), std::runtime_error);
    }
}

TEST(HostUnit, SeedAndPrngDeterminism) {
    // Pinned against numpy 2.5.5 SeedSequence (root=20261201).
    EXPECT_EQ(hydra3::derive_seed(20261201ULL, "eval/wall", 0ULL), 14791650645439048778ULL);
    EXPECT_EQ(hydra3::derive_seed(20261201ULL, "eval/wall", 1ULL), 4694839049572911571ULL);

    // Identical arguments yield identical seeds; distinct inputs yield distinct seeds.
    std::set<std::uint64_t> unique_seeds;
    for (std::uint64_t idx = 0U; idx < 64U; ++idx) {
        const std::uint64_t s1 = hydra3::derive_seed(42ULL, "rollout/deal", idx);
        const std::uint64_t s2 = hydra3::derive_seed(42ULL, "rollout/deal", idx);
        EXPECT_EQ(s1, s2);
        unique_seeds.insert(s1);
        unique_seeds.insert(hydra3::derive_seed(42ULL, "eval/deal", idx));
        unique_seeds.insert(hydra3::derive_seed(43ULL, "rollout/deal", idx));
    }
    EXPECT_EQ(unique_seeds.size(), 64U * 3U);

    // WallRng / splitmix64 / rng_below determinism, bounds, and distribution sanity.
    mahcu::WallRng rng_a{0x123456789ABCDEF0ULL};
    mahcu::WallRng rng_b{0x123456789ABCDEF0ULL};
    mahcu::WallRng rng_other{mahcu::lane_seed(0x123456789ABCDEF0ULL, 1)};
    bool saw_difference = false;
    for (int i = 0; i < 256; ++i) {
        const mahcu::u64 va = mahcu::splitmix64(rng_a.state);
        const mahcu::u64 vb = mahcu::splitmix64(rng_b.state);
        const mahcu::u64 vo = mahcu::splitmix64(rng_other.state);
        EXPECT_EQ(va, vb);
        if (va != vo) {
            saw_difference = true;
        }
    }
    EXPECT_TRUE(saw_difference);

    constexpr mahcu::u32 kBound = 17U;
    std::array<int, kBound> buckets{};
    mahcu::WallRng dist_rng{hydra3::derive_seed(99ULL, "prng/dist", 0ULL)};
    for (int i = 0; i < 4096; ++i) {
        const mahcu::u32 v = mahcu::rng_below(dist_rng, kBound);
        ASSERT_LT(v, kBound);
        ++buckets[v];
    }
    for (mahcu::u32 b = 0U; b < kBound; ++b) {
        EXPECT_GT(buckets[b], 100) << "bucket=" << b;
    }

    // Wall shuffle determinism and tile-count conservation.
    std::array<mahcu::i8, mahcu::kPhysicalTiles> wall1{};
    std::array<mahcu::i8, mahcu::kPhysicalTiles> wall2{};
    std::array<mahcu::i8, mahcu::kPhysicalTiles> wall3{};
    mahcu::shuffle_wall(777ULL, 0U, wall1.data());
    mahcu::shuffle_wall(777ULL, 0U, wall2.data());
    mahcu::shuffle_wall(777ULL, 1U, wall3.data());
    EXPECT_EQ(wall1, wall2);
    EXPECT_NE(wall1, wall3);

    std::array<int, mahcu::kTileTypesWithRed> face_counts{};
    for (const mahcu::i8 tile : wall1) {
        ASSERT_GE(tile, 0);
        ASSERT_LT(tile, mahcu::kTileTypesWithRed);
        ++face_counts[static_cast<std::size_t>(tile)];
    }
    for (int face = 0; face < mahcu::kTileTypes; ++face) {
        const int expected = mahcu::is_five_type(face) ? 3 : 4;
        EXPECT_EQ(face_counts[static_cast<std::size_t>(face)], expected) << "face=" << face;
    }
    EXPECT_EQ(face_counts[34], 1);
    EXPECT_EQ(face_counts[35], 1);
    EXPECT_EQ(face_counts[36], 1);
}

TEST(HostUnit, CorpusHeaderAndRoundTrip) {
    TempPathGuard guard("h3corp_rt", ".h3corp");
    const hydra3::H3CorpHostData in = make_synthetic_corpus();

    hydra3::write_h3corp_atomic(guard.path(), in);

    const hydra3::H3CorpHeader hdr = hydra3::read_h3corp_header(guard.path());
    EXPECT_EQ(std::memcmp(hdr.magic, hydra3::kH3CorpMagic.data(), hydra3::kH3CorpMagic.size()), 0);
    EXPECT_EQ(hdr.version, hydra3::kH3CorpVersion);
    EXPECT_EQ(hdr.wire, static_cast<std::uint32_t>(hydra3::kWireVersion));
    EXPECT_EQ(hdr.num_decisions, in.num_decisions);
    EXPECT_EQ(hdr.num_candidates, in.num_candidates);
    EXPECT_EQ(hdr.num_games, in.games.size());

    const hydra3::H3CorpHostData out = hydra3::read_h3corp_host(guard.path(), true);
    EXPECT_EQ(out.num_decisions, in.num_decisions);
    EXPECT_EQ(out.num_candidates, in.num_candidates);
    EXPECT_EQ(out.tokens, in.tokens);
    EXPECT_EQ(out.desc_i8, in.desc_i8);
    EXPECT_EQ(out.offsets, in.offsets);
    EXPECT_EQ(out.legal, in.legal);
    EXPECT_EQ(out.chosen, in.chosen);
    EXPECT_EQ(out.seat, in.seat);
    EXPECT_EQ(out.slot, in.slot);
    ASSERT_EQ(out.target.size(), in.target.size());
    for (std::size_t i = 0U; i < in.target.size(); ++i) {
        EXPECT_EQ(
            std::bit_cast<std::uint32_t>(out.target[i]),
            std::bit_cast<std::uint32_t>(in.target[i])
        );
    }
    ASSERT_EQ(out.forced_bits.size(), 1U);
    EXPECT_EQ(out.forced_bits[0], 0b010U);
    ASSERT_EQ(out.games.size(), in.games.size());
    EXPECT_EQ(out.games[0].seed, in.games[0].seed);
    EXPECT_EQ(out.games[1].seed, in.games[1].seed);
    EXPECT_EQ(out.games[1].scores[1], 34000);

    // Payload corruption must be caught when verify_crc is enabled.
    {
        std::fstream f(guard.path(), std::ios::in | std::ios::out | std::ios::binary);
        ASSERT_TRUE(f.is_open());
        const auto pos = static_cast<std::streamoff>(hdr.off_tokens + 4U);
        f.seekg(pos);
        char b = 0;
        f.read(&b, 1);
        b = static_cast<char>(b ^ 0x01);
        f.seekp(pos);
        f.write(&b, 1);
        f.flush();
    }
    EXPECT_THROW(
        static_cast<void>(hydra3::read_h3corp_host(guard.path(), true)),
        std::runtime_error
    );

    // Invalid magic.
    {
        TempPathGuard bad_magic("h3corp_bad_magic", ".h3corp");
        hydra3::write_h3corp_atomic(bad_magic.path(), in);
        std::fstream f(bad_magic.path(), std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(0);
        const char bad = 'X';
        f.write(&bad, 1);
        f.flush();
        EXPECT_THROW(
            static_cast<void>(hydra3::read_h3corp_header(bad_magic.path())),
            std::runtime_error
        );
        EXPECT_THROW(
            static_cast<void>(hydra3::read_h3corp_host(bad_magic.path(), true)),
            std::runtime_error
        );
    }

    // Invalid version.
    {
        TempPathGuard bad_ver("h3corp_bad_ver", ".h3corp");
        hydra3::write_h3corp_atomic(bad_ver.path(), in);
        std::fstream f(bad_ver.path(), std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(static_cast<std::streamoff>(offsetof(hydra3::H3CorpHeader, version)));
        const std::uint32_t bad_version = hydra3::kH3CorpVersion + 99U;
        f.write(reinterpret_cast<const char*>(&bad_version), sizeof(bad_version));
        f.flush();
        EXPECT_THROW(
            static_cast<void>(hydra3::read_h3corp_header(bad_ver.path())),
            std::runtime_error
        );
        EXPECT_THROW(
            static_cast<void>(hydra3::read_h3corp_host(bad_ver.path(), true)),
            std::runtime_error
        );
    }

    // Truncated files (header-truncated and payload-truncated).
    {
        TempPathGuard trunc_hdr("h3corp_trunc_hdr", ".h3corp");
        const std::array<std::byte, 32> short_hdr{};
        write_bytes_to_file(trunc_hdr.path(), short_hdr);
        EXPECT_THROW(
            static_cast<void>(hydra3::read_h3corp_header(trunc_hdr.path())),
            std::runtime_error
        );
        EXPECT_THROW(
            static_cast<void>(hydra3::read_h3corp_host(trunc_hdr.path(), true)),
            std::runtime_error
        );

        TempPathGuard trunc_body("h3corp_trunc_body", ".h3corp");
        hydra3::write_h3corp_atomic(trunc_body.path(), in);
        std::filesystem::resize_file(trunc_body.path(), sizeof(hydra3::H3CorpHeader));
        EXPECT_THROW(
            static_cast<void>(hydra3::read_h3corp_header(trunc_body.path())),
            std::runtime_error
        );
        EXPECT_THROW(
            static_cast<void>(hydra3::read_h3corp_host(trunc_body.path(), true)),
            std::runtime_error
        );
    }
}

TEST(HostUnit, ModelConfigValidationAndHeadDim) {
    const hydra3::ModelConfig def{};
    EXPECT_NO_THROW(def.validate());
    EXPECT_EQ(def.head_dim(), 32);
    EXPECT_EQ(def.parameter_count(), 923650U);
    EXPECT_EQ(def.scorer_name(), "edit");

    hydra3::ModelConfig plain{};
    plain.scorer = hydra3::ScorerKind::Plain;
    EXPECT_NO_THROW(plain.validate());
    EXPECT_EQ(plain.head_dim(), 32);
    EXPECT_EQ(plain.parameter_count(), 840450U);
    EXPECT_EQ(plain.scorer_name(), "plain");

    const hydra3::ModelConfig wide{256, 6, 8, 512, hydra3::ScorerKind::Edit};
    EXPECT_NO_THROW(wide.validate());
    EXPECT_EQ(wide.head_dim(), 32);

    const hydra3::ModelConfig single_head{64, 2, 1, 128, hydra3::ScorerKind::Plain};
    EXPECT_NO_THROW(single_head.validate());
    EXPECT_EQ(single_head.head_dim(), 64);

    auto expect_invalid = [](hydra3::ModelConfig cfg) {
        EXPECT_THROW(cfg.validate(), std::invalid_argument);
    };
    expect_invalid({0, 4, 4, 384, hydra3::ScorerKind::Edit});
    expect_invalid({-128, 4, 4, 384, hydra3::ScorerKind::Edit});
    expect_invalid({128, 0, 4, 384, hydra3::ScorerKind::Edit});
    expect_invalid({128, -2, 4, 384, hydra3::ScorerKind::Edit});
    expect_invalid({128, 4, 0, 384, hydra3::ScorerKind::Edit});
    expect_invalid({128, 4, -4, 384, hydra3::ScorerKind::Edit});
    expect_invalid({128, 4, 4, 0, hydra3::ScorerKind::Edit});
    expect_invalid({128, 4, 4, -384, hydra3::ScorerKind::Edit});
    expect_invalid({128, 4, 3, 384, hydra3::ScorerKind::Edit});
    expect_invalid({100, 4, 8, 384, hydra3::ScorerKind::Plain});
}

TEST(HostUnit, MahcuCpuNeverNegativeTileCounts) {
    mahcu::TableSet table_set;
    std::string skip_reason;
    if (!load_test_tables(table_set, skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }
    const mahcu::Tables& tables = table_set.view;
    const mahcu::EngineConfig config{};

    for (int game = 0; game < 16; ++game) {
        const mahcu::u64 seed =
            mahcu::u64{0x9E3779B97F4A7C15ULL} + static_cast<mahcu::u64>(game) * mahcu::u64{1009U};
        mahcu::State state{};
        mahcu::u32 deal = 0U;
        mahcu::reset_with_seed(tables, state, seed, deal, config);
        verify_state_invariants(state);

        mahcu::WallRng policy_rng{seed ^ 0xCAFEBABE12345678ULL};
        for (int step = 0; step < 120 && !state.terminated && !state.truncated; ++step) {
            if (step == 0 || step == 15 || step == 40) {
                const std::array<int, 4> probes{
                    find_first_illegal_in_range(state, 0, mahcu::kTileTypesWithRed),
                    find_first_illegal_in_range(
                        state,
                        mahcu::kTileTypesWithRed,
                        mahcu::kActionTsumogiri
                    ),
                    find_first_illegal_in_range(state, mahcu::kActionTsumo, mahcu::kMaxActions),
                    mahcu::kMaxActions,
                };
                for (const int illegal_action : probes) {
                    if (illegal_action < 0) {
                        continue;
                    }
                    mahcu::State probed = state;
                    mahcu::u32 probed_deal = deal;
                    const int loser = state.current_player;
                    mahcu::step_with_seed(
                        tables,
                        probed,
                        illegal_action,
                        seed,
                        probed_deal,
                        config
                    );
                    EXPECT_TRUE(probed.terminated);
                    for (int seat = 0; seat < mahcu::kPlayers; ++seat) {
                        const float expected_reward = (seat == loser) ? -1.0F : 3.0F;
                        EXPECT_EQ(probed.rewards[seat], expected_reward);
                    }
                    verify_state_invariants(probed);
                }
            }

            const int action = mahcu::choose_self_play_action(state, policy_rng);
            ASSERT_GE(action, 0);
            ASSERT_LT(action, mahcu::kMaxActions);
            ASSERT_EQ(state.legal_action_mask[action], 1U);
            mahcu::step_with_seed(tables, state, action, seed, deal, config);
            verify_state_invariants(state);
        }
    }
}

TEST(HostUnit, MahcuCpuDeterministicReplay) {
    mahcu::TableSet table_set;
    std::string skip_reason;
    if (!load_test_tables(table_set, skip_reason)) {
        GTEST_SKIP() << skip_reason;
    }
    const mahcu::Tables& tables = table_set.view;
    const mahcu::EngineConfig config{};

    constexpr mahcu::u64 kSeed = 0x51A7E5C3D2B1F009ULL;
    mahcu::State state_a{};
    mahcu::State state_b{};
    std::memset(static_cast<void*>(&state_a), 0, sizeof(state_a));
    std::memset(static_cast<void*>(&state_b), 0, sizeof(state_b));
    mahcu::u32 deal_a = 0U;
    mahcu::u32 deal_b = 0U;

    mahcu::reset_with_seed(tables, state_a, kSeed, deal_a, config);
    mahcu::reset_with_seed(tables, state_b, kSeed, deal_b, config);

    mahcu::WallRng policy_rng{0xC0FFEE9876543210ULL};
    for (int step = 0; step < 150; ++step) {
        mahcu::State cmp_a = state_a;
        mahcu::State cmp_b = state_b;
        clear_state_padding(cmp_a);
        clear_state_padding(cmp_b);
        ASSERT_TRUE(
            std::ranges::equal(
                std::as_bytes(std::span<const mahcu::State, 1>(&cmp_a, 1)),
                std::as_bytes(std::span<const mahcu::State, 1>(&cmp_b, 1))
            )
        ) << "step="
          << step;
        ASSERT_EQ(deal_a, deal_b) << "step=" << step;
        for (int seat = 0; seat < mahcu::kPlayers; ++seat) {
            ASSERT_EQ(
                std::bit_cast<std::uint32_t>(state_a.rewards[seat]),
                std::bit_cast<std::uint32_t>(state_b.rewards[seat])
            );
        }

        mahcu::Observation obs_a{};
        mahcu::Observation obs_b{};
        mahcu::observe(tables, state_a, obs_a);
        mahcu::observe(tables, state_b, obs_b);
        clear_observation_padding(obs_a);
        clear_observation_padding(obs_b);
        ASSERT_TRUE(
            std::ranges::equal(
                std::as_bytes(std::span<const mahcu::Observation, 1>(&obs_a, 1)),
                std::as_bytes(std::span<const mahcu::Observation, 1>(&obs_b, 1))
            )
        ) << "step="
          << step;

        if (state_a.terminated || state_a.truncated) {
            mahcu::reset_with_seed(tables, state_a, kSeed, deal_a, config);
            mahcu::reset_with_seed(tables, state_b, kSeed, deal_b, config);
            continue;
        }

        const int action = mahcu::choose_self_play_action(state_a, policy_rng);
        ASSERT_EQ(state_a.legal_action_mask[action], 1U);
        mahcu::step_with_seed(tables, state_a, action, kSeed, deal_a, config);
        mahcu::step_with_seed(tables, state_b, action, kSeed, deal_b, config);
    }

    // Distinct seeds must produce distinct initial observations/states.
    mahcu::State state_other{};
    std::memset(static_cast<void*>(&state_other), 0, sizeof(state_other));
    mahcu::u32 deal_other = 0U;
    mahcu::reset_with_seed(tables, state_other, kSeed + 1ULL, deal_other, config);
    clear_state_padding(state_other);
    mahcu::State cmp_a = state_a;
    clear_state_padding(cmp_a);
    EXPECT_FALSE(
        std::ranges::equal(
            std::as_bytes(std::span<const mahcu::State, 1>(&cmp_a, 1)),
            std::as_bytes(std::span<const mahcu::State, 1>(&state_other, 1))
        )
    );
}

TEST(HostUnit, SlotLayoutExactInvariants) {
    using hydra3::BcRichMetricSlot;
    using hydra3::EpochGradStatSlot;
    using hydra3::EvalSideStatSlot;
    using hydra3::ExactKlStatSlot;
    using hydra3::Fp8BwdSlot;
    using hydra3::Fp8FwdSlot;
    using hydra3::LossMetricSlot;
    using hydra3::slot_idx;

    EXPECT_EQ(slot_idx(LossMetricSlot::Count), 10U);
    EXPECT_EQ(slot_idx(ExactKlStatSlot::Count), 4U);
    EXPECT_EQ(slot_idx(EvalSideStatSlot::Count), 11U);
    EXPECT_EQ(slot_idx(BcRichMetricSlot::Count), 32U);
    EXPECT_EQ(slot_idx(EpochGradStatSlot::Total), 7U);

    constexpr std::array<Fp8FwdSlot, 4> kFwdSlots{
        Fp8FwdSlot::LnAttn,
        Fp8FwdSlot::AttnOut,
        Fp8FwdSlot::LnFf,
        Fp8FwdSlot::FfAct,
    };
    constexpr std::array<Fp8BwdSlot, 4> kBwdSlots{
        Fp8BwdSlot::DResFf,
        Fp8BwdSlot::DFf0,
        Fp8BwdSlot::DResAttn,
        Fp8BwdSlot::DQkv,
    };

    for (const int depth : {1, 2, 4, 8, 12, 16}) {
        const int tile_slot = hydra3::fp8_tile_slot(depth);
        const int qkv_base = hydra3::fp8_qkv_base(depth);
        const int e4m3_slots = hydra3::fp8_e4m3_slots(depth);
        const int bwd_base = hydra3::fp8_bwd_base(depth);
        const int dtile_slot = hydra3::fp8_dtile_slot(depth);
        const int total_slots = hydra3::fp8_total_train_slots(depth);

        EXPECT_EQ(tile_slot, 4 * depth);
        EXPECT_EQ(qkv_base, 4 * depth + 1 + hydra3::kFp8ReservedPostTileSlots);
        EXPECT_EQ(e4m3_slots, 5 * depth + 5);
        EXPECT_EQ(bwd_base, e4m3_slots);
        EXPECT_EQ(dtile_slot, 9 * depth + 5);
        EXPECT_EQ(total_slots, 9 * depth + 6);

        std::set<int> e4m3_used;
        std::set<int> e5m2_used;

        EXPECT_GE(tile_slot, 0);
        EXPECT_LT(tile_slot, e4m3_slots);
        EXPECT_TRUE(e4m3_used.insert(tile_slot).second);

        for (int layer = 0; layer < depth; ++layer) {
            for (const Fp8FwdSlot s : kFwdSlots) {
                const int slot = hydra3::fp8_fwd_slot(layer, s);
                EXPECT_GE(slot, 0);
                EXPECT_LT(slot, 4 * depth);
                EXPECT_NE(slot, tile_slot);
                EXPECT_LT(slot, e4m3_slots);
                EXPECT_TRUE(e4m3_used.insert(slot).second)
                    << "depth=" << depth << " layer=" << layer;
            }
            const int qkv_slot = hydra3::fp8_qkv_slot(depth, layer);
            EXPECT_GE(qkv_slot, 4 * depth + 5);
            EXPECT_LE(qkv_slot, 5 * depth + 4);
            EXPECT_NE(qkv_slot, tile_slot);
            EXPECT_LT(qkv_slot, e4m3_slots);
            EXPECT_TRUE(e4m3_used.insert(qkv_slot).second)
                << "depth=" << depth << " layer=" << layer;

            for (const Fp8BwdSlot s : kBwdSlots) {
                const int bslot = hydra3::fp8_bwd_slot(depth, layer, s);
                EXPECT_GE(bslot, bwd_base);
                EXPECT_LT(bslot, dtile_slot);
                EXPECT_LE(bslot, total_slots - 1);
                EXPECT_TRUE(e5m2_used.insert(bslot).second)
                    << "depth=" << depth << " layer=" << layer;
            }
        }

        EXPECT_GE(dtile_slot, bwd_base);
        EXPECT_LE(dtile_slot, total_slots - 1);
        EXPECT_TRUE(e5m2_used.insert(dtile_slot).second);

        for (int r = 1; r <= hydra3::kFp8ReservedPostTileSlots; ++r) {
            const int rslot = tile_slot + r;
            EXPECT_LT(rslot, qkv_base);
            EXPECT_FALSE(e4m3_used.contains(rslot));
        }

        EXPECT_EQ(
            e4m3_used.size(),
            static_cast<std::size_t>(e4m3_slots - hydra3::kFp8ReservedPostTileSlots)
        );
        EXPECT_EQ(e5m2_used.size(), static_cast<std::size_t>(total_slots - bwd_base));
    }
}

TEST(HostUnit, G4DeviceProfileAndRtx5070Preservation) {
    using hydra3::make_device_profile;
    constexpr std::size_t kM = std::size_t{1024U} * 1024U;
    constexpr std::size_t kG = kM * 1024U;

    const auto rtx = make_device_profile(48, 48U * kM, 30U * kM, 128U * kM, 12U * kG, false);
    EXPECT_FALSE(rtx.is_g4);
    EXPECT_FALSE(rtx.forced_g4_env);
    EXPECT_EQ(rtx.enc_train_chunk_w512, 256);
    EXPECT_EQ(rtx.enc_rollout_chunk_w512, 128);
    EXPECT_EQ(rtx.sm_grid(3U), 144U);
    EXPECT_EQ(rtx.sm_grid(6U), 288U);
    EXPECT_EQ(rtx.sm_grid_i(3), 144);
    EXPECT_EQ(rtx.cublas_ws_bytes, 32U * kM);
    EXPECT_EQ(rtx.cublas_splitk_max_ws, 0U);
    EXPECT_EQ(rtx.cublas_splitk_sweep_lim, 4);
    EXPECT_EQ(rtx.cublas_splitk_min_k, 4096);
    EXPECT_FALSE(rtx.cublas_use_g4_splitk_grid);
    EXPECT_FALSE(rtx.cublas_probe_inplace_dw);
    EXPECT_EQ(rtx.init_perm_cap, 2U * kM);
    EXPECT_FALSE(rtx.enable_w512_attnres_l2_persist);
    EXPECT_FALSE(rtx.use_wide_bucket_steps);
    EXPECT_EQ(rtx.anchor_chunk_b, 1024);
    EXPECT_EQ(rtx.anchor_cand_cap, 16384);

    const auto g4 = make_device_profile(188, 128U * kM, 64U * kM, 128U * kM, 96U * kG, false);
    EXPECT_TRUE(g4.is_g4);
    EXPECT_FALSE(g4.forced_g4_env);
    EXPECT_EQ(g4.enc_train_chunk_w512, 1024);
    EXPECT_EQ(g4.enc_rollout_chunk_w512, 256);
    EXPECT_EQ(g4.sm_grid(3U), 564U);
    EXPECT_EQ(g4.sm_grid(6U), 1128U);
    EXPECT_EQ(g4.sm_grid_i(6), 1128);
    EXPECT_EQ(g4.cublas_ws_bytes, 128U * kM);
    EXPECT_EQ(g4.cublas_splitk_max_ws, 0U);
    EXPECT_EQ(g4.cublas_splitk_sweep_lim, 8);
    EXPECT_EQ(g4.cublas_splitk_min_k, 2048);
    EXPECT_TRUE(g4.cublas_use_g4_splitk_grid);
    EXPECT_TRUE(g4.cublas_probe_inplace_dw);
    EXPECT_EQ(g4.init_perm_cap, 8U * kM);
    EXPECT_TRUE(g4.enable_w512_attnres_l2_persist);
    EXPECT_TRUE(g4.use_wide_bucket_steps);
    EXPECT_EQ(g4.anchor_chunk_b, 2048);
    EXPECT_EQ(g4.anchor_cand_cap, 32768);

    const auto h100 =
        make_device_profile(114, 50U * kM, 25U * kM, 128U * kM, 80U * kG, false, 9, 0);
    EXPECT_TRUE(h100.is_g4);
    EXPECT_TRUE(h100.is_h100);
    EXPECT_EQ(h100.cc_major, 9);
    EXPECT_EQ(h100.cc_minor, 0);
    EXPECT_FALSE(h100.forced_g4_env);
    EXPECT_EQ(h100.sm_grid(6U), 684U);
    EXPECT_EQ(h100.cublas_ws_bytes, 128U * kM);
    EXPECT_EQ(h100.cublas_splitk_max_ws, 16U * kM);
    EXPECT_FALSE(h100.cublas_use_g4_splitk_grid);
    EXPECT_TRUE(h100.cublas_use_h100_splitk_grid);
    EXPECT_TRUE(h100.cublas_probe_hopper_clusters);
    EXPECT_TRUE(h100.cublas_probe_inplace_dw);
    EXPECT_EQ(h100.h100_enc_strip_batch, 0);
    EXPECT_FALSE(h100.enable_w512_attnres_l2_persist);
    EXPECT_EQ(h100.anchor_chunk_b, 2048);

    const auto forced =
        make_device_profile(48, 48U * kM, 30U * kM, 128U * kM, 12U * kG, true, 12, 0);
    EXPECT_TRUE(forced.is_g4);
    EXPECT_FALSE(forced.is_h100);
    EXPECT_EQ(forced.cc_major, 12);
    EXPECT_TRUE(forced.forced_g4_env);
    EXPECT_EQ(forced.enc_train_chunk_w512, 256);
    EXPECT_EQ(forced.enc_rollout_chunk_w512, 128);
    EXPECT_EQ(forced.sm_grid(6U), 288U);
    EXPECT_EQ(forced.cublas_ws_bytes, 32U * kM);
    EXPECT_EQ(forced.init_perm_cap, 2U * kM);
    EXPECT_FALSE(forced.enable_w512_attnres_l2_persist);
    EXPECT_EQ(forced.anchor_chunk_b, 1024);
    EXPECT_EQ(forced.anchor_cand_cap, 16384);
}

TEST(HostUnit, WallRngAdjacentGamesAndDealsAreIndependent) {
    constexpr int kGames = 1024;
    constexpr int kHandSize = 13;
    constexpr mahcu::u64 kBaseSeed = 72285ULL;

    auto shared_opening_tiles = [](const std::array<mahcu::i8, mahcu::kPhysicalTiles>& a,
                                   const std::array<mahcu::i8, mahcu::kPhysicalTiles>& b) -> int {
        std::array<int, mahcu::kTileTypesWithRed> ca{};
        std::array<int, mahcu::kTileTypesWithRed> cb{};
        // Opening hand for seat 0 comes from the top of the dealt wall.
        for (int i = 0; i < kHandSize; ++i) {
            ++ca[static_cast<std::size_t>(a[static_cast<std::size_t>(i)])];
            ++cb[static_cast<std::size_t>(b[static_cast<std::size_t>(i)])];
        }
        int shared = 0;
        for (int t = 0; t < mahcu::kTileTypesWithRed; ++t) {
            shared += std::min(ca[static_cast<std::size_t>(t)], cb[static_cast<std::size_t>(t)]);
        }
        return shared;
    };

    // 1. Verify all 1024 * 135 initial shuffle RNG states are distinct (regression from 1,158).
    std::unordered_set<mahcu::u64> distinct_states;
    distinct_states.reserve(static_cast<std::size_t>(kGames) * 140U);
    std::vector<std::array<mahcu::i8, mahcu::kPhysicalTiles>> walls_d0(
        static_cast<std::size_t>(kGames)
    );
    std::vector<std::array<mahcu::i8, mahcu::kPhysicalTiles>> walls_d1(
        static_cast<std::size_t>(kGames)
    );
    for (int g = 0; g < kGames; ++g) {
        const mahcu::u64 s = mahcu::lane_seed(kBaseSeed, g);
        mahcu::WallRng rng = mahcu::wall_rng_init(s, 0U);
        for (int idx = mahcu::kPhysicalTiles - 1; idx > 0; --idx) {
            (void)mahcu::splitmix64(rng.state);
            distinct_states.insert(rng.state);
        }
        mahcu::shuffle_wall(s, 0U, walls_d0[static_cast<std::size_t>(g)].data());
        mahcu::shuffle_wall(s, 1U, walls_d1[static_cast<std::size_t>(g)].data());
    }
    EXPECT_EQ(distinct_states.size(), static_cast<std::size_t>(kGames) * 135U);

    // 2. Adjacent games at B=1024 must match the independent expectation (~3.87, NOT 9.61).
    double sum_adj = 0.0;
    for (int g = 0; g + 1 < kGames; ++g) {
        sum_adj += static_cast<double>(shared_opening_tiles(
            walls_d0[static_cast<std::size_t>(g)],
            walls_d0[static_cast<std::size_t>(g + 1)]
        ));
    }
    const double mean_adj = sum_adj / static_cast<double>(kGames - 1);
    EXPECT_GT(mean_adj, 3.55) << "mean_adj=" << mean_adj;
    EXPECT_LT(mean_adj, 4.20) << "mean_adj=" << mean_adj;

    // 3. Consecutive deals within the same game must also be independent (~3.87).
    double sum_deal = 0.0;
    for (int g = 0; g < kGames; ++g) {
        sum_deal += static_cast<double>(shared_opening_tiles(
            walls_d0[static_cast<std::size_t>(g)],
            walls_d1[static_cast<std::size_t>(g)]
        ));
    }
    const double mean_deal = sum_deal / static_cast<double>(kGames);
    EXPECT_GT(mean_deal, 3.55) << "mean_deal=" << mean_deal;
    EXPECT_LT(mean_deal, 4.20) << "mean_deal=" << mean_deal;

    // 4. Duplicate-deal pairing stays 100% bit-identical for matching (seed, deal).
    std::array<mahcu::i8, mahcu::kPhysicalTiles> dup_a{};
    std::array<mahcu::i8, mahcu::kPhysicalTiles> dup_b{};
    const mahcu::u64 dup_seed = mahcu::lane_seed(kBaseSeed, 42);
    mahcu::shuffle_wall(dup_seed, 3U, dup_a.data());
    mahcu::shuffle_wall(dup_seed, 3U, dup_b.data());
    EXPECT_EQ(dup_a, dup_b);
}

}  // namespace
