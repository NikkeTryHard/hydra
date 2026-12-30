#include "nb_common.hpp"
#include "nb_slices_helpers.hpp"

using namespace hydra3::tpu_nb;

void bind_constants_and_slices(nb::module_& m) {
    m.attr("AIVAT_CHANNELS") = nb::int_(mahcu::kAivatChannels);
    m.attr("DS4_PTS_RAW_POINTS") = nb::bool_(hydra3::tpu_host::kDs4PtsRawPoints);
    m.attr("DS4_PTS_UNIT_PTS") = nb::float_(hydra3::tpu_host::kDs4PtsUnitPts);
    m.attr("MAHCU_STATE_SIZEOF") = nb::int_(sizeof(mahcu::State));
    m.attr("WIRE_VERSION_V72") = nb::int_(mahcu::kWireVersionV72);
    m.attr("MAX_EVENTS_V72") = nb::int_(mahcu::kMaxEventsV72);
    m.attr("WIRE_VERSION_V73") = nb::int_(mahcu::kWireVersionV73);
    m.attr("MAX_EVENTS_V73") = nb::int_(mahcu::kMaxEventsV73);
    m.attr("TOK_EXT_COLS_V73") = nb::int_(mahcu::kTokExtColsV73);
    m.attr("CAND_FEAT_COLS_V73") = nb::int_(mahcu::kCandFeatColsV73);
    m.attr("WIRE_VERSION_V8") = nb::int_(hydra3::tpu_host::kTpuWireVersionV8);
    m.attr("MAX_EVENTS_V8") = nb::int_(hydra3::tpu_host::kTpuMaxEventsV8);
    m.attr("TOK_EXT_COLS_V8") = nb::int_(hydra3::tpu_host::kTpuV8ExtWidth);
    m.attr("PUBLIC_WIRE_WIDTH") = nb::int_(hydra3::tpu_host::kTpuTokenWidthV72);
    m.attr("PRIV_EXTRA_COLS") = nb::int_(hydra3::tpu_host::kTpuPrivExtraColsV72);
    m.attr("PRIV_WIRE_WIDTH") = nb::int_(hydra3::tpu_host::kTpuPrivTokenWidthV72);
    m.attr("TOK_TILE_U32_WORDS") = nb::int_(hydra3::tpu_host::kTokTileU32Words);
    m.attr("TOK_META_U16_ELEMS") = nb::int_(hydra3::tpu_host::kTokMetaU16Elems);
    m.attr("TOK_META_ROWS") = nb::int_(hydra3::tpu_host::kTokMetaRows);
    m.attr("H3GRP2_HEADER_BYTES") = nb::int_(mahcu::kH3Grp2HeaderBytes);
    m.attr("H3GRP2_PAYLOAD_FLOATS") = nb::int_(mahcu::kH3Grp2PayloadFloats);
    m.attr("H3GRP2_TOTAL_BYTES") = nb::int_(mahcu::kH3Grp2TotalBytes);
    m.attr("AIVAT_V28_CHANNELS") = nb::int_(hydra3::tpu_host::kAivat28Channels);

    m.def(
        "aivat_rl_chan_scale",
        []() {
            const std::size_t n = static_cast<std::size_t>(mahcu::kAivatChannels);
            auto* data = new float[n];
            std::memcpy(data, mahcu::kAivatRlChanScale, n * sizeof(float));
            nb::capsule owner(data, [](void* p) noexcept {
                delete[] static_cast<float*>(p);
            });
            const std::size_t shape[1] = {n};
            return nb::ndarray<nb::numpy, float>(data, 1U, shape, owner);
        },
        "Return exact 20-element float32 VR-2 channel conditioning scales matching CUDA AIVAT."
    );

    m.def(
        "flat_part_slices",
        &flat_part_slices_py,
        nb::arg("b_maj"),
        nb::arg("b_min"),
        nb::arg("wire_version") = mahcu::kWireVersionV72,
        nb::arg("packed_tok_pub") = false,
        "Compute exact 128-u32-aligned (start_u32, end_u32) slices for flat 1D u32 partition H2D."
    );
    m.def(
        "flat_pub_slices",
        &flat_pub_slices_py,
        nb::arg("bucket_size"),
        nb::arg("wire_version") = mahcu::kWireVersionV72,
        nb::arg("packed_tok_pub") = false,
        "Compute exact 128-u32-aligned (start_u32, end_u32) slices for BeliefSearchPool flat_pub "
        "H2D."
    );
    m.def(
        "flat_part4_slices",
        &flat_part4_slices_py,
        nb::arg("b_h"),
        nb::arg("b_o0"),
        nb::arg("b_o1"),
        nb::arg("b_o2"),
        nb::arg("wire_version") = mahcu::kWireVersionV72,
        nb::arg("packed_tok_pub") = false,
        "Compute exact 128-u32-aligned (start_u32, end_u32) slices for 4-bucket flat 1D u32 H2D."
    );
    m.def(
        "flat_raw_k_slices",
        &flat_raw_k_slices_py,
        nb::arg("K"),
        nb::arg("Bc"),
        nb::arg("wire_version") = mahcu::kWireVersionV72,
        nb::arg("packed_tok_pub") = false,
        "Compute exact 128-u32-aligned (start_u32, end_u32) slices for flat 1D u32 K-step "
        "RolloutRawStep H2D."
    );
}
