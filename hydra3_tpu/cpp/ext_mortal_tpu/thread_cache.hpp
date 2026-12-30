#pragma once

namespace hydra3::tpu_ext {
// Thread-local L2/L3-resident SP hash cache: compact 32 B keys (512 KiB for 2^14 slots) +
// sequential bump-allocated float arena reset per hand (keeps active footprint in 1 MiB L2).
struct alignas(64) MortalThreadCache {
    static constexpr int kDefaultCacheBits = 14;

    std::vector<detail::SpCpuCacheKey> keys;
    std::vector<float> val_arena;
    detail::ObsScratch obs_scratch{};
    alignas(64) float sp_not_tsumo_p[124][kMortalMaxSpTurns] = {};
    std::uint32_t mask = 0U;
    std::uint32_t gen = 0U;
    std::uint32_t val_cursor = 0U;
    std::uint32_t val_cap = 0U;

    explicit MortalThreadCache(int cache_bits = kDefaultCacheBits) {
        init(cache_bits);
    }

    MortalThreadCache(const MortalThreadCache&) = delete;
    MortalThreadCache& operator=(const MortalThreadCache&) = delete;
    MortalThreadCache(MortalThreadCache&&) noexcept = default;
    MortalThreadCache& operator=(MortalThreadCache&&) noexcept = default;

    void init(int cache_bits) {
        const int bits = mahcu::clamp_int(cache_bits, 8, 20);
        const std::size_t n = std::size_t{1U} << static_cast<unsigned>(bits);
        keys.assign(n, detail::SpCpuCacheKey{});
        const std::size_t vcap = n * 48U;
        val_arena.resize(vcap);
        mask = static_cast<std::uint32_t>(n - 1U);
        gen = 0U;
        val_cursor = 0U;
        val_cap = static_cast<std::uint32_t>(vcap);
    }

    void bump_gen() noexcept {
        val_cursor = 0U;
        ++gen;
        if (gen >= 0xFFFFFFF0U) {
            std::fill(keys.begin(), keys.end(), detail::SpCpuCacheKey{});
            gen = 1U;
        }
    }

    void prefetch_h(std::uint32_t h0) const noexcept {
        __builtin_prefetch(&keys[h0 & mask & ~3U], 0, 1);
    }

    HYDRA3_MORTAL_ALWAYS_INLINE const float* lookup_ptr_h(
        std::uint32_t h0,
        std::uint32_t hm,
        std::uint32_t hp,
        std::uint32_t hs,
        std::uint32_t hz,
        std::uint32_t dk,
        std::uint32_t kind_sh
    ) const noexcept {
        const std::uint32_t base = h0 & mask & ~3U;
        const std::uint32_t g = gen;
        const detail::SpCpuCacheKey* const kptr = keys.data();
        const std::uint32_t m = mask;
        for (std::uint32_t probe = 0U; probe < 8U; ++probe) {
            const detail::SpCpuCacheKey& k = kptr[(base + probe) & m];
            if (k.gen != g) {
                return nullptr;
            }
            if (k.hm == hm &&
                ((k.hp ^ hp) | (k.hs ^ hs) | (k.hz ^ hz) | (k.drawn_key ^ dk) |
                 (k.kind_sh ^ kind_sh)) == 0U) {
                return val_arena.data() + k.val_off;
            }
        }
        return nullptr;
    }

    HYDRA3_MORTAL_ALWAYS_INLINE bool lookup_h(
        std::uint32_t h0,
        std::uint32_t hm,
        std::uint32_t hp,
        std::uint32_t hs,
        std::uint32_t hz,
        std::uint32_t dk,
        std::uint32_t kind_sh,
        int sh,
        int t_min,
        int T,
        float* out_tp,
        float* out_wp,
        float* out_ev
    ) const noexcept {
        const float* src = lookup_ptr_h(h0, hm, hp, hs, hz, dk, kind_sh);
        if (src == nullptr) {
            return false;
        }
        const int len = T - t_min;
        if (len > 0) {
            if (sh > 0) {
                const float* s_wp = src + len;
                const float* s_ev = s_wp + len;
                for (int i = 0; i < len; ++i) {
                    out_tp[t_min + i] = src[i];
                    out_wp[t_min + i] = s_wp[i];
                    out_ev[t_min + i] = s_ev[i];
                }
            } else {
                const float* s_ev = src + len;
                for (int i = 0; i < len; ++i) {
                    out_wp[t_min + i] = src[i];
                    out_ev[t_min + i] = s_ev[i];
                }
            }
        }
        return true;
    }

    bool lookup(
        std::uint32_t hm,
        std::uint32_t hp,
        std::uint32_t hs,
        std::uint32_t hz,
        std::uint32_t dk,
        std::uint32_t kind_sh,
        int sh,
        int t_min,
        int T,
        float* out_tp,
        float* out_wp,
        float* out_ev
    ) const noexcept {
        const std::uint32_t h0 = detail::hash_sp_key(hm, hp, hs, hz, dk, kind_sh);
        return lookup_h(h0, hm, hp, hs, hz, dk, kind_sh, sh, t_min, T, out_tp, out_wp, out_ev);
    }

    void store_h(
        std::uint32_t h0,
        std::uint32_t hm,
        std::uint32_t hp,
        std::uint32_t hs,
        std::uint32_t hz,
        std::uint32_t dk,
        std::uint32_t kind_sh,
        int sh,
        int t_min,
        int T,
        const float* in_tp,
        const float* in_wp,
        const float* in_ev
    ) noexcept {
        const int len = T - t_min;
        const std::uint32_t need =
            (len > 0) ? static_cast<std::uint32_t>(len * ((sh > 0) ? 3 : 2)) : 0U;
        if (val_cursor + need > val_cap) {
            return;
        }
        const std::uint32_t base = h0 & mask & ~3U;
        const std::uint32_t g = gen;
        const std::uint32_t m = mask;
        detail::SpCpuCacheKey* const kptr = keys.data();
        std::uint32_t dst_idx = (base + (h0 & 3U)) & m;
        for (std::uint32_t probe = 0U; probe < 8U; ++probe) {
            const std::uint32_t idx = (base + probe) & m;
            const detail::SpCpuCacheKey& k = kptr[idx];
            if (k.gen != g) {
                dst_idx = idx;
                break;
            }
            if (k.hm == hm &&
                ((k.hp ^ hp) | (k.hs ^ hs) | (k.hz ^ hz) | (k.drawn_key ^ dk) |
                 (k.kind_sh ^ kind_sh)) == 0U) {
                return;
            }
        }
        const std::uint32_t off = val_cursor;
        val_cursor = off + need;
        detail::SpCpuCacheKey& dk_slot = kptr[dst_idx];
        dk_slot.gen = g;
        dk_slot.val_off = off;
        dk_slot.hm = hm;
        dk_slot.hp = hp;
        dk_slot.hs = hs;
        dk_slot.hz = hz;
        dk_slot.drawn_key = dk;
        dk_slot.kind_sh = kind_sh;
        if (len > 0) {
            float* dst = val_arena.data() + off;
            if (sh > 0) {
                float* d_wp = dst + len;
                float* d_ev = d_wp + len;
                for (int i = 0; i < len; ++i) {
                    dst[i] = in_tp[t_min + i];
                    d_wp[i] = in_wp[t_min + i];
                    d_ev[i] = in_ev[t_min + i];
                }
            } else {
                float* d_ev = dst + len;
                for (int i = 0; i < len; ++i) {
                    dst[i] = in_wp[t_min + i];
                    d_ev[i] = in_ev[t_min + i];
                }
            }
        }
    }

    void store(
        std::uint32_t hm,
        std::uint32_t hp,
        std::uint32_t hs,
        std::uint32_t hz,
        std::uint32_t dk,
        std::uint32_t kind_sh,
        int sh,
        int t_min,
        int T,
        const float* in_tp,
        const float* in_wp,
        const float* in_ev
    ) noexcept {
        const std::uint32_t h0 = detail::hash_sp_key(hm, hp, hs, hz, dk, kind_sh);
        store_h(h0, hm, hp, hs, hz, dk, kind_sh, sh, t_min, T, in_tp, in_wp, in_ev);
    }
};
}  // namespace hydra3::tpu_ext
