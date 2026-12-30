#include <string>

#include "v73_wire_ext_cpu_ref.hpp"
#include "wire_gpu_test_support.hpp"

TEST(V72WireGpu, V73WireExtCandFeatReadingTargetsAndS3Equivariance) {
    mahcu::TableSet ts{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;

    DevBuf<mahcu::u32> d_shanten(ts.shanten.size());
    DevBuf<mahcu::u32> d_hand(ts.hand.size());
    DevBuf<mahcu::u8> d_suit_flags(ts.suit_flags.size());
    DevBuf<mahcu::u32> d_yaku(ts.yaku.size());
    d_shanten.copy_from(ts.shanten);
    d_hand.copy_from(ts.hand);
    d_suit_flags.copy_from(ts.suit_flags);
    d_yaku.copy_from(ts.yaku);
    mahcu::Tables dev_tables = ts.view;
    dev_tables.shanten = d_shanten.ptr;
    dev_tables.hand_bits = d_hand.ptr;
    dev_tables.suit_flags = d_suit_flags.ptr;
    dev_tables.yaku = d_yaku.ptr;

    const auto h_states = build_v73_fixture_states(ts);
    const auto refs = build_v73_cpu_refs(ts, h_states);
    verify_v73_dense_packet(ts, h_states, refs);
    verify_v73_public_state(dev_tables, h_states, refs);
    verify_v73_s3_equivariance(ts, h_states);
}
