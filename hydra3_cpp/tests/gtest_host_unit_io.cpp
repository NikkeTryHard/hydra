#include <gtest/gtest.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "hydra3/config.hpp"
#include "hydra3/io_corpus.hpp"
#include "hydra3/io_safetensors.hpp"
#include "hydra3/slot_layout.hpp"

namespace {

class TempPathGuard {
public:
    TempPathGuard(std::string_view tag, std::string_view ext) {
        static std::atomic<std::uint64_t> temp_seq{0U};
        const std::uint64_t seq = temp_seq.fetch_add(1U, std::memory_order_relaxed);
        const std::string filename = "hydra3_gtest_io_" + std::to_string(::getpid()) + "_" +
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

TEST(HostUnit, SafetensorsRejectsOverflowSizeMismatchAndMisalignment) {
    // 1. StTensorInfo::numel() rejects 64-bit product overflow.
    {
        hydra3::StTensorInfo ti{};
        ti.dtype = hydra3::StDtype::F32;
        ti.shape = {std::size_t{1U} << 32U, std::size_t{1U} << 32U};
        EXPECT_THROW(static_cast<void>(ti.numel()), std::overflow_error);
    }

    // 2. Parser rejects shape-product wraparound (4294967296 * 4294967296 == 0 mod 2^64).
    {
        TempPathGuard guard("st_ovf_shape", ".safetensors");
        constexpr std::string_view kHeader =
            R"({"w":{"dtype":"F32","shape":[4294967296,4294967296],"data_offsets":[0,0]}})";
        write_safetensors_raw(
            guard.path(),
            static_cast<std::uint64_t>(kHeader.size()),
            kHeader,
            {}
        );
        EXPECT_THROW(static_cast<void>(hydra3::SafeTensorsFile(guard.path())), std::runtime_error);
    }

    // 3. Parser rejects numel * dtype_bytes wraparound (2^62 * 4 == 0 mod 2^64).
    {
        TempPathGuard guard("st_ovf_bytes", ".safetensors");
        constexpr std::string_view kHeader =
            R"({"w":{"dtype":"F32","shape":[4611686018427387904],"data_offsets":[0,0]}})";
        write_safetensors_raw(
            guard.path(),
            static_cast<std::uint64_t>(kHeader.size()),
            kHeader,
            {}
        );
        EXPECT_THROW(static_cast<void>(hydra3::SafeTensorsFile(guard.path())), std::runtime_error);
    }

    // 4. Writer rejects overflowing shape before touching disk.
    {
        TempPathGuard guard("st_write_ovf", ".safetensors");
        const std::array<hydra3::StWriteTensor, 1> items{{
            {
                "bad",
                hydra3::StDtype::F32,
                {std::size_t{1U} << 32U, std::size_t{1U} << 32U},
                {},
            },
        }};
        EXPECT_THROW(
            hydra3::write_safetensors_atomic(guard.path(), items, {}),
            std::overflow_error
        );
    }

    // 5. view<T> rejects sizeof(T) != st_dtype_bytes(expected) and safely aligns unaligned
    //    third-party safetensors payloads via an aligned copy without alignment UB.
    {
        TempPathGuard guard("st_align_size", ".safetensors");
        // Pad header to 8 bytes so data_base_ is 8B-aligned; tensor `b` at [1,5] is misaligned for
        // F32 (offset 1), while `c` is an empty F32 tensor at [1,1] and `a` is an aligned U8.
        std::string hdr =
            R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"b":{"dtype":"F32","shape":[1],"data_offsets":[1,5]},"c":{"dtype":"F32","shape":[0],"data_offsets":[1,1]}})";
        while ((hdr.size() % 8U) != 0U) {
            hdr.push_back(' ');
        }
        std::array<std::byte, 5> payload{};
        payload[0] = std::byte{0x2AU};
        const float expected_b = 3.5F;
        std::memcpy(payload.data() + 1, &expected_b, sizeof(expected_b));
        write_safetensors_raw(guard.path(), static_cast<std::uint64_t>(hdr.size()), hdr, payload);

        const hydra3::SafeTensorsFile reader(guard.path());
        const auto view_a = reader.view<std::uint8_t>("a", hydra3::StDtype::U8);
        ASSERT_EQ(view_a.size(), 1U);
        EXPECT_EQ(view_a[0], 0x2AU);
        EXPECT_TRUE(reader.view<float>("c", hydra3::StDtype::F32).empty());
        EXPECT_THROW(
            static_cast<void>(reader.view<double>("b", hydra3::StDtype::F32)),
            std::runtime_error
        );
        const auto view_b = reader.view<float>("b", hydra3::StDtype::F32);
        ASSERT_EQ(view_b.size(), 1U);
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(view_b.data()) % alignof(float), 0U);
        EXPECT_FLOAT_EQ(view_b[0], expected_b);
    }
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

TEST(HostUnit, CorpusRejectsHeaderLayoutOverflow) {
    hydra3::H3CorpHeader hdr{};
    constexpr std::uint64_t kHuge = std::numeric_limits<std::uint64_t>::max() / 16U;
    EXPECT_THROW(
        static_cast<void>(hydra3::layout_h3corp_header(hdr, kHuge, 0U, 0U)),
        std::overflow_error
    );
    EXPECT_THROW(
        static_cast<void>(hydra3::layout_h3corp_header(hdr, 0U, kHuge, 0U)),
        std::overflow_error
    );
    EXPECT_THROW(
        static_cast<void>(hydra3::layout_h3corp_header(hdr, 0U, 0U, kHuge)),
        std::overflow_error
    );

    // Crafted header with valid CRC32C and overflowing num_decisions must be rejected.
    hydra3::H3CorpHeader crafted{};
    std::memcpy(crafted.magic, hydra3::kH3CorpMagic.data(), hydra3::kH3CorpMagic.size());
    crafted.version = hydra3::kH3CorpVersion;
    crafted.wire = static_cast<std::uint32_t>(hydra3::kWireVersion);
    crafted.num_decisions = std::numeric_limits<std::uint64_t>::max() / 2U;
    crafted.header_crc32c = hydra3::compute_h3corp_header_crc(crafted);
    EXPECT_THROW(hydra3::validate_h3corp_header(crafted, sizeof(crafted)), std::runtime_error);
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

}  // namespace
