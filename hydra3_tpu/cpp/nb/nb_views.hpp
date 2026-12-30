#pragma once

#include "../tpu_aligned_slab.hpp"
#include "nb_common.hpp"

namespace hydra3::tpu_nb {

template <typename T, std::size_t N>
nb::ndarray<nb::numpy, T> view_nd(
    const hydra3::tpu_host::AlignedSlab<T>& slab,
    const std::size_t (&shape)[N]
) {
    if (!slab.owner) {
        return nb::ndarray<nb::numpy, T>(slab.ptr, N, shape);
    }
    auto* holder = new std::shared_ptr<void>(slab.owner);
    nb::capsule owner(holder, [](void* p) noexcept {
        delete static_cast<std::shared_ptr<void>*>(p);
    });
    return nb::ndarray<nb::numpy, T>(slab.ptr, N, shape, std::move(owner));
}

template <typename T, std::size_t N>
nb::ndarray<nb::numpy, T> view_shared_nd(
    T* ptr,
    const std::shared_ptr<void>& owner_sp,
    const std::size_t (&shape)[N]
) {
    if (!owner_sp) {
        return nb::ndarray<nb::numpy, T>(ptr, N, shape);
    }
    auto* holder = new std::shared_ptr<void>(owner_sp);
    nb::capsule owner(holder, [](void* p) noexcept {
        delete static_cast<std::shared_ptr<void>*>(p);
    });
    return nb::ndarray<nb::numpy, T>(ptr, N, shape, std::move(owner));
}

template <typename T, std::size_t N>
nb::ndarray<nb::numpy, T> copy_ptr_nd(
    const T* src,
    std::size_t n_elems,
    const std::size_t (&shape)[N]
) {
    auto* data = new T[std::max<std::size_t>(1U, n_elems)]{};
    if (n_elems > 0U && src != nullptr) {
        std::memcpy(data, src, n_elems * sizeof(T));
    }
    nb::capsule owner(data, [](void* p) noexcept {
        delete[] static_cast<T*>(p);
    });
    return nb::ndarray<nb::numpy, T>(data, N, shape, std::move(owner));
}

template <typename T, std::size_t N>
nb::ndarray<nb::numpy, T> view_shared_nd_or_empty(
    T* ptr,
    const std::shared_ptr<void>& owner_sp,
    const std::size_t (&shape)[N]
) {
    std::size_t total = 1U;
    for (std::size_t i = 0; i < N; ++i) {
        total *= shape[i];
    }
    if (total == 0U || ptr == nullptr || !owner_sp) {
        return copy_ptr_nd<T>(nullptr, 0U, shape);
    }
    return view_shared_nd(ptr, owner_sp, shape);
}

template <typename T, std::size_t N>
nb::ndarray<nb::numpy, T> view_nd_or_empty(
    const hydra3::tpu_host::AlignedSlab<T>& slab,
    const std::size_t (&shape)[N]
) {
    if (slab.count == 0U || !slab.owner) {
        return copy_ptr_nd<T>(nullptr, 0U, shape);
    }
    return view_nd(slab, shape);
}

template <typename T>
void delete_owned_array_capsule(void* p) noexcept {
    delete[] static_cast<T*>(p);
}

template <typename T, std::size_t N>
nb::ndarray<nb::numpy, T> wrap_owned_nd(std::unique_ptr<T[]>& buf, const std::size_t (&shape)[N]) {
    T* raw = buf.release();
    nb::capsule owner(raw, &delete_owned_array_capsule<T>);
    return nb::ndarray<nb::numpy, T>(raw, N, shape, std::move(owner));
}

}  // namespace hydra3::tpu_nb
