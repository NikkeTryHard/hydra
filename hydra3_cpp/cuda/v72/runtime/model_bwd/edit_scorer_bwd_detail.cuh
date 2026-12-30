#pragma once

#include "bwd_kernel_args_detail.cuh"
#include "bwd_math_detail.cuh"

namespace hydra3::v72 {

struct DecodedDescFusedBwd {
    std::uint32_t scal_mask;
    std::uint32_t uniq_face_pack;
    std::uint32_t uniq_n_pack;
    std::uint32_t uniq_red_mask;
    std::int8_t kind;
    std::int8_t src;
    std::int8_t pri;
    std::int8_t chi_geom;
    std::uint8_t flags;  // bit 0: src_ok, bit 1: pri_ok
    std::uint8_t uniq_cnt;
    std::uint8_t pad0;
    std::uint8_t pad1;
};

static_assert(sizeof(DecodedDescFusedBwd) == 24U, "compact 24B descriptor");

__device__ __forceinline__ int unpack_s8_u32_bwd(
    std::uint32_t word,
    unsigned int byte_idx
) noexcept {
    return static_cast<int>(
        static_cast<std::int8_t>(static_cast<std::uint8_t>((word >> (byte_idx * 8U)) & 0xFFU))
    );
}

__device__ __forceinline__ uint4 load_desc16_bwd(const std::int8_t* row) noexcept {
    if ((reinterpret_cast<std::uintptr_t>(row) & 15U) == 0U) {
        return __ldg(reinterpret_cast<const uint4*>(row));
    }
    auto pack4 = [](const std::int8_t* p) -> std::uint32_t {
        return static_cast<std::uint32_t>(static_cast<std::uint8_t>(p[0])) |
            (static_cast<std::uint32_t>(static_cast<std::uint8_t>(p[1])) << 8U) |
            (static_cast<std::uint32_t>(static_cast<std::uint8_t>(p[2])) << 16U) |
            (static_cast<std::uint32_t>(static_cast<std::uint8_t>(p[3])) << 24U);
    };
    return make_uint4(pack4(row), pack4(row + 4), pack4(row + 8), pack4(row + 12));
}

__device__ __forceinline__ void red_global_add_v4_f32_bwd(
    float* addr,
    float a,
    float b,
    float c,
    float d
) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("red.global.v4.f32.add [%0], {%1, %2, %3, %4};\n" ::"l"(addr),
                 "f"(a),
                 "f"(b),
                 "f"(c),
                 "f"(d)
                 : "memory");
#else
    atomicAdd(addr + 0, a);
    atomicAdd(addr + 1, b);
    atomicAdd(addr + 2, c);
    atomicAdd(addr + 3, d);
#endif
}

__device__ __forceinline__ DecodedDescFusedBwd
decode_desc_fused_bwd(const std::int8_t* row) noexcept {
    const uint4 q = load_desc16_bwd(row);
    DecodedDescFusedBwd d{};
    const int kr = unpack_s8_u32_bwd(q.x, 1U);
    const int kind = (kr < 0) ? 0 : ((kr >= kV72ActionKindCount) ? (kV72ActionKindCount - 1) : kr);
    const int src = unpack_s8_u32_bwd(q.x, 2U);
    const bool src_ok = (src >= 0 && src < kV72SeatTokens);
    const int pri = unpack_s8_u32_bwd(q.x, 3U);
    const bool pri_ok = (pri >= 0 && pri < kV72TileFaces);
    d.kind = static_cast<std::int8_t>(kind);
    d.src = src_ok ? static_cast<std::int8_t>(src) : static_cast<std::int8_t>(-1);
    d.pri = pri_ok ? static_cast<std::int8_t>(pri) : static_cast<std::int8_t>(-1);
    d.flags = static_cast<std::uint8_t>((src_ok ? 1U : 0U) | (pri_ok ? 2U : 0U));

    const int rf0 = unpack_s8_u32_bwd(q.y, 3U);
    const int rf1 = unpack_s8_u32_bwd(q.z, 0U);
    const int rf2 = unpack_s8_u32_bwd(q.z, 1U);
    const int rf3 = unpack_s8_u32_bwd(q.z, 2U);
    const int rr0 = unpack_s8_u32_bwd(q.z, 3U);
    const int rr1 = unpack_s8_u32_bwd(q.w, 0U);
    const int rr2 = unpack_s8_u32_bwd(q.w, 1U);
    const int rr3 = unpack_s8_u32_bwd(q.w, 2U);

    int chi_geom = -1;
    if (kind == 4 && pri_ok) {
        if (rf0 >= 0 && rf0 < kV72TileFaces && rf1 >= 0 && rf1 < kV72TileFaces) {
            const int lo_r = (rf0 < rf1) ? rf0 : rf1;
            const int hi_r = (rf0 > rf1) ? rf0 : rf1;
            if (lo_r == pri + 1 && hi_r == pri + 2) {
                chi_geom = 0;
            } else if (lo_r == pri - 1 && hi_r == pri + 1) {
                chi_geom = 1;
            } else if (lo_r == pri - 2 && hi_r == pri - 1) {
                chi_geom = 2;
            }
        }
    }
    d.chi_geom = static_cast<std::int8_t>(chi_geom);

    std::uint32_t sm = ((pri_ok && unpack_s8_u32_bwd(q.y, 0U) > 0) ? 1U : 0U) |
        ((unpack_s8_u32_bwd(q.y, 1U) > 0) ? 2U : 0U) |
        ((unpack_s8_u32_bwd(q.y, 2U) > 0) ? 4U : 0U) |
        ((unpack_s8_u32_bwd(q.w, 3U) > 0) ? 8U : 0U) | (src_ok ? 16U : 0U) | (pri_ok ? 32U : 0U);

    std::uint32_t rem_pack = 0xFFFFFFFFU;
    std::uint32_t rred_mask = 0U;
    auto push_rem = [&](unsigned int ju, int rf, int rr) {
        if (rf >= 0 && rf < kV72TileFaces) {
            rem_pack &= ~(0xFFU << (ju * 8U));
            rem_pack |= (static_cast<std::uint32_t>(rf) << (ju * 8U));
            sm |= (1U << (6U + ju));
            if (rr > 0) {
                rred_mask |= (1U << ju);
                sm |= (1U << (10U + ju));
            }
        }
    };
    push_rem(0U, rf0, rr0);
    push_rem(1U, rf1, rr1);
    push_rem(2U, rf2, rr2);
    push_rem(3U, rf3, rr3);
    d.scal_mask = sm;

    int uc = 0;
    std::uint32_t uf_pack = 0U;
    std::uint32_t un_pack = 0U;
    std::uint32_t ur_mask = 0U;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t f = (rem_pack >> (static_cast<unsigned int>(i) * 8U)) & 0xFFU;
        if (f == 0xFFU) {
            continue;
        }
        bool seen = false;
#pragma unroll
        for (int j = 0; j < i; ++j) {
            if (((rem_pack >> (static_cast<unsigned int>(j) * 8U)) & 0xFFU) == f) {
                seen = true;
            }
        }
        if (seen) {
            continue;
        }
        std::uint32_t cnt = 0U;
        std::uint32_t has_r = 0U;
#pragma unroll
        for (int j = i; j < 4; ++j) {
            if (((rem_pack >> (static_cast<unsigned int>(j) * 8U)) & 0xFFU) == f) {
                ++cnt;
                has_r |= ((rred_mask >> static_cast<unsigned int>(j)) & 1U);
            }
        }
        const unsigned int ucu = static_cast<unsigned int>(uc);
        uf_pack |= (f << (ucu * 8U));
        un_pack |= (((cnt > 4U ? 4U : cnt) - 1U) << (ucu * 2U));
        ur_mask |= (has_r << ucu);
        ++uc;
    }
    d.uniq_cnt = static_cast<std::uint8_t>(uc);
    d.uniq_face_pack = uf_pack;
    d.uniq_n_pack = un_pack;
    d.uniq_red_mask = ur_mask;
    return d;
}

}  // namespace hydra3::v72
