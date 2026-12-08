/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda/memory_pool>
#include <cuda/std/span>
#include <cuda/stream>
#include <utility>
#include <vector>

#include <datasketches/cuda/detail/kll/policy.cuh>
#include <datasketches/cuda/detail/kll/sketch_impl.hpp>

namespace datasketches::cuda {

//! @brief GPU KLL quantile sketch with compact serialization compatible with
//! datasketches::kll_sketch.
//!
//! `update` sorts a batch on the device and keeps the items that KLL
//! compactions of the whole batch leave, which is at most a few times `k`
//! items. They are merged into a datasketches::kll_sketch on the host, which
//! also does merge and serialization, so no device memory is retained between
//! calls. Large updates are split so scratch memory stays bounded.
//!
//! Compaction draws random bits, as in datasketches-cpp, so two sketches of
//! the same items differ in their bytes once the sketch has compacted. They
//! agree on the item count, the extreme items, and the rank error bound.
//!
//! NaN items are ignored. Every device operation takes an explicit
//! `cuda::stream_ref` and completes before returning. Accessors therefore take
//! no stream. `merge` and `serialize_compact` run on the host and do not use
//! their stream.
//!
//! @tparam T Item type: `float`, `double`, or `std::int64_t`.
//! @tparam MR Device-accessible memory resource type. Defaults to
//!   `::cuda::device_memory_pool_ref`.
template <class T, class MR = ::cuda::device_memory_pool_ref>
class kll_sketch {
 public:
  using value_type = T;

  static constexpr std::uint16_t default_k = detail::kll::default_k;

  //! @brief Construct an empty sketch.
  //!
  //! @param[in] stream CUDA stream.
  //! @param[in] mr Memory resource for the device scratch of `update`.
  //! @param[in] k Controls the size and the rank error of the sketch.
  //! @throws std::invalid_argument if `k` is outside [8, 65535].
  kll_sketch(::cuda::stream_ref stream, MR mr, std::uint16_t k = default_k);

  kll_sketch(const kll_sketch&)            = delete;
  kll_sketch& operator=(const kll_sketch&) = delete;
  kll_sketch(kll_sketch&&)                 = default;
  kll_sketch& operator=(kll_sketch&&)      = default;
  ~kll_sketch()                            = default;

  //! @brief Bulk update on a caller-provided stream.
  //!
  //! Completes the update before returning; an empty range is a no-op.
  //! Chunks commit independently. If a later allocation fails, earlier chunks
  //! remain merged.
  //!
  //! @tparam RandomAccessIt Random-access iterator type over device-accessible
  //!   items.
  //! @param[in] stream CUDA stream for device work.
  //! @param[in] first Beginning of the item range.
  //! @param[in] last End of the item range.
  //! @throws std::invalid_argument if `last` precedes `first`.
  template <class RandomAccessIt>
  void update(::cuda::stream_ref stream, RandomAccessIt first, RandomAccessIt last);

  //! @brief Merge another sketch into this one. The sketches may differ in `k`.
  //!
  //! @param[in] stream CUDA stream.
  //! @param[in] other Sketch to merge.
  template <class OtherMR>
  void merge(::cuda::stream_ref stream, const kll_sketch<T, OtherMR>& other);

  //! @brief Whether no item has been taken.
  [[nodiscard]] bool is_empty() const noexcept;

  //! @brief Whether the sketch has compacted, so ranks are estimates.
  [[nodiscard]] bool is_estimation_mode() const noexcept;

  //! @brief Configured `k`.
  [[nodiscard]] std::uint16_t get_k() const noexcept;

  //! @brief Number of items taken.
  [[nodiscard]] std::uint64_t get_n() const noexcept;

  //! @brief Number of items retained.
  [[nodiscard]] std::uint32_t get_num_retained() const noexcept;

  //! @brief Serialize as a compact KLL image.
  //!
  //! @param[in] stream CUDA stream.
  //! @return Bytes that datasketches::kll_sketch<T> deserializes.
  [[nodiscard]] std::vector<std::uint8_t> serialize_compact(::cuda::stream_ref stream) const;

  //! @brief Deserialize a compact KLL image.
  //!
  //! Synchronizes `stream` before reading the host-accessible byte span.
  //!
  //! @param[in] stream CUDA stream.
  //! @param[in] bytes Exactly one image of a datasketches::kll_sketch<T>.
  //! @param[in] mr Memory resource for the device scratch of `update`.
  //! @return Sketch holding the image.
  //! @throws std::invalid_argument if `bytes` is not a valid image.
  [[nodiscard]] static kll_sketch deserialize(::cuda::stream_ref stream,
                                              ::cuda::std::span<const std::uint8_t> bytes,
                                              MR mr);

 private:
  template <class, class>
  friend class kll_sketch;  // Allow merge across memory-resource specializations.

  explicit kll_sketch(detail::kll::sketch_impl<T, MR> impl);

  detail::kll::sketch_impl<T, MR> impl_;  // Implementation details.
};

}  // namespace datasketches::cuda

#include <datasketches/cuda/detail/kll/kll.inl>
