#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace hydra3::tpu_host {

// Best-effort transparent hugepages hint for >= 2 MiB slabs on Linux (reduces 4 KiB TLB misses
// when VM THP is madvise-only; ignores return value so restricted kernels never fail).
inline void advise_hugepage(void* ptr, std::size_t bytes) noexcept {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    constexpr std::size_t kMinHugepageBytes = 2U * 1024U * 1024U;
    if (ptr == nullptr || bytes < kMinHugepageBytes) {
        return;
    }
    static const std::size_t kPageSize = []() noexcept -> std::size_t {
        const long ps = ::sysconf(_SC_PAGESIZE);
        return (ps > 0) ? static_cast<std::size_t>(ps) : 4096U;
    }();
    const std::uintptr_t raw_addr = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uintptr_t aligned_addr = raw_addr & ~(kPageSize - 1U);
    const std::size_t delta = static_cast<std::size_t>(raw_addr - aligned_addr);
    const std::size_t aligned_len = ((bytes + delta + kPageSize - 1U) / kPageSize) * kPageSize;
    (void)::madvise(reinterpret_cast<void*>(aligned_addr), aligned_len, MADV_HUGEPAGE);
#else
    (void)ptr;
    (void)bytes;
#endif
}

template <typename T>
struct AlignedSlab {
    std::shared_ptr<void> owner;
    T* ptr = nullptr;
    std::size_t count = 0;

    AlignedSlab() = default;

    explicit AlignedSlab(std::size_t n) {
        allocate(n);
    }

    ~AlignedSlab() = default;

    AlignedSlab(const AlignedSlab&) = delete;
    AlignedSlab& operator=(const AlignedSlab&) = delete;

    AlignedSlab(AlignedSlab&& o) noexcept : owner(std::move(o.owner)), ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0;
    }

    AlignedSlab& operator=(AlignedSlab&& o) noexcept {
        if (this != &o) {
            owner = std::move(o.owner);
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }

    void allocate(std::size_t n) {
        reset();
        count = n;
        if (n == 0) {
            return;
        }
        constexpr std::size_t kHugepageAlign = 2U * 1024U * 1024U;
        const std::size_t bytes = ((n * sizeof(T) + 4095U) / 4096U) * 4096U;
        void* p = nullptr;
        int rc = 1;
        if (bytes >= kHugepageAlign) {
            rc = posix_memalign(&p, kHugepageAlign, bytes);
        }
        if (rc != 0 || p == nullptr) {
            p = nullptr;
            rc = posix_memalign(&p, 4096U, bytes);
        }
        if (rc != 0 || p == nullptr) {
            count = 0;
            throw std::bad_alloc();
        }
        advise_hugepage(p, bytes);
        std::memset(p, 0, bytes);
        try {
            owner = std::shared_ptr<void>(p, [](void* q) noexcept {
                std::free(q);
            });
        } catch (...) {
            std::free(p);
            count = 0;
            throw;
        }
        ptr = static_cast<T*>(p);
    }

    void alias(const std::shared_ptr<void>& shared_owner, T* sub_ptr, std::size_t n) noexcept {
        owner = shared_owner;
        ptr = sub_ptr;
        count = n;
    }

    void reset() noexcept {
        owner.reset();
        ptr = nullptr;
        count = 0;
    }
};

inline std::size_t align128_u32(std::size_t n) noexcept {
    return ((n + 127U) / 128U) * 128U;
}

}  // namespace hydra3::tpu_host
