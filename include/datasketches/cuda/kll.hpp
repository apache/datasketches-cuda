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
//! The retained items stay on the device. `update` appends the items of a
//! batch to a chunk of up to 64 MiB. A full chunk is sorted, compacted as a
//! whole, and merged into the levels; `merge` and `serialize_compact` do the
//! same with a chunk that is not full and leave the sketch they read as it is.
//! A merge concatenates the levels of all its inputs, sorts them by level and
//! item with CUB radix sort, and compacts each level at most once.
//! `merge_serialized` merges compact images that way, a chunk of items at a
//! time.
//!
//! Compaction draws random bits, as in datasketches-cpp, so two sketches of
//! the same items differ in their bytes once the sketch has compacted. They
//! agree on `n`, `min_item`, `max_item`, and the rank error bound.
//!
//! NaN items are ignored. Accessors take no stream and describe the sketch
//! that `serialize_compact` writes. A moved-from sketch is empty.
//!
//! Every device operation takes an explicit `cuda::stream_ref` and completes
//! before returning.
//!
//! **Stream lifetime.** The caller MUST keep the stream supplied at
//! construction, deserialization, or `merge_serialized` alive until the sketch
//! is destroyed. Retained buffers are rebound to that stream for
//! stream-ordered deallocation.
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
  //! @param[in] stream CUDA stream used for stream-ordered initialization.
  //! @param[in] mr Memory resource for device allocations.
  //! @param[in] k Controls the size and the rank error of the sketch.
  //! @throws std::invalid_argument if `k` is outside [8, 65535].
  kll_sketch(::cuda::stream_ref stream, MR mr, std::uint16_t k = default_k);

  kll_sketch(const kll_sketch&)            = delete;
  kll_sketch& operator=(const kll_sketch&) = delete;
  kll_sketch(kll_sketch&& other);
  kll_sketch& operator=(kll_sketch&& other);
  ~kll_sketch() = default;

  //! @brief Bulk update on a caller-provided stream.
  //!
  //! Reads the range and counts its items before returning; an empty range is
  //! a no-op. Chunks commit independently. If a later allocation fails,
  //! earlier chunks remain counted.
  //!
  //! @tparam RandomAccessIt Random-access iterator type over device-accessible
  //!   items.
  //!
  //! @param[in] stream CUDA stream this operation is executed in.
  //! @param[in] first Iterator to the first item to update.
  //! @param[in] last Iterator past the last item to update.
  //! @throws std::invalid_argument if `last` precedes `first` or `n` would
  //!   exceed 2^63 - 1.
  template <class RandomAccessIt>
  void update(::cuda::stream_ref stream, RandomAccessIt first, RandomAccessIt last);

  //! @brief Merge another sketch into this one. The sketches may differ in `k`.
  //!
  //! @tparam OtherMR Memory resource type of `other`.
  //!
  //! @param[in] stream CUDA stream this operation is executed in.
  //! @param[in] other Sketch to merge.
  //! @throws std::invalid_argument if `n` would exceed 2^63 - 1.
  template <class OtherMR>
  void merge(::cuda::stream_ref stream, const kll_sketch<T, OtherMR>& other);

  //! @brief Whether no item has been seen.
  //!
  //! @return True iff the sketch is empty.
  [[nodiscard]] bool is_empty() const noexcept;

  //! @brief Whether the sketch has compacted, so ranks are estimates.
  //!
  //! @return True iff the sketch is in estimation mode.
  [[nodiscard]] bool is_estimation_mode() const noexcept;

  //! @brief Configured `k`.
  //!
  //! @return The `k` of the sketch.
  [[nodiscard]] std::uint16_t get_k() const noexcept;

  //! @brief Number of items seen.
  //!
  //! @return `n`.
  [[nodiscard]] std::uint64_t get_n() const noexcept;

  //! @brief Number of items retained.
  //!
  //! @return The number of retained items.
  [[nodiscard]] std::uint32_t get_num_retained() const noexcept;

  //! @brief Serialize as a compact KLL image.
  //!
  //! @param[in] stream CUDA stream this operation is executed in.
  //! @return Bytes that datasketches::kll_sketch<T> deserializes.
  [[nodiscard]] std::vector<std::uint8_t> serialize_compact(::cuda::stream_ref stream) const;

  //! @brief Deserialize a compact KLL image.
  //!
  //! Checks the items on the device.
  //!
  //! @param[in] stream CUDA stream this operation is executed in.
  //! @param[in] bytes Exactly one image of a datasketches::kll_sketch<T>.
  //! @param[in] mr Memory resource for device allocations.
  //! @return Sketch holding the image.
  //! @throws std::invalid_argument if `bytes` is not a valid image.
  [[nodiscard]] static kll_sketch deserialize(::cuda::stream_ref stream,
                                              ::cuda::std::span<const std::uint8_t> bytes,
                                              MR mr);

  //! @brief Merge compact KLL images into one sketch.
  //!
  //! Equal to merging the deserialized images into an empty sketch of `k`, in
  //! one sort and one pass of compactions per chunk of items.
  //!
  //! @param[in] stream CUDA stream this operation is executed in.
  //! @param[in] images Images of datasketches::kll_sketch<T>; they may differ
  //!   in `k`.
  //! @param[in] mr Memory resource for device allocations.
  //! @param[in] k Controls the size and the rank error of the sketch.
  //! @return Sketch of `k` holding every image.
  //! @throws std::invalid_argument if `k` is outside [8, 65535], an image is
  //!   not valid, or `n` would exceed 2^63 - 1.
  [[nodiscard]] static kll_sketch merge_serialized(
    ::cuda::stream_ref stream,
    ::cuda::std::span<const ::cuda::std::span<const std::uint8_t>> images,
    MR mr,
    std::uint16_t k = default_k);

 private:
  template <class, class>
  friend class kll_sketch;  // Allow merge across memory-resource specializations.

  detail::kll::sketch_impl<T, MR> impl_;
};

}  // namespace datasketches::cuda

#include <datasketches/cuda/detail/kll/kll.inl>
