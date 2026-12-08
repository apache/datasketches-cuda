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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda/iterator>
#include <cuda/memory_pool>
#include <cuda/std/span>
#include <cuda/stream>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <cub/device/device_transform.cuh>

#include <cuda/experimental/container.cuh>
#include <cuda/experimental/execution.cuh>
#include <cuda/experimental/memory_resource.cuh>

#include <kll_sketch.hpp>

#include <datasketches/cuda/detail/common/error.hpp>
#include <datasketches/cuda/detail/common/utility.hpp>
#include <datasketches/cuda/detail/kll/policy.cuh>
#include <datasketches/cuda/detail/kll/preamble.hpp>
#include <datasketches/cuda/detail/kll/tuning.cuh>

namespace datasketches::cuda::detail::kll {

template <class T, class MR = ::cuda::device_memory_pool_ref>
struct sketch_impl {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double> ||
                  std::is_same_v<T, std::int64_t>,
                "kll_sketch items are float, double, or std::int64_t");

  using host_sketch_type = ::datasketches::kll_sketch<T>;
  using env_type         = ::cuda::experimental::env_t<::cuda::mr::device_accessible>;

  MR mr_;
  std::size_t chunk_items_;  // Items sorted at once; tests lower it.
  host_sketch_type sketch_;

  sketch_impl(MR mr, std::uint16_t k) : sketch_impl(std::move(mr), host_sketch_type(k)) {}

  sketch_impl(MR mr, host_sketch_type sketch)
    : mr_(std::move(mr)), chunk_items_(tuning::chunk_items), sketch_(std::move(sketch))
  {
  }

  sketch_impl(const sketch_impl&)            = delete;
  sketch_impl& operator=(const sketch_impl&) = delete;
  sketch_impl(sketch_impl&&)                 = default;
  sketch_impl& operator=(sketch_impl&&)      = default;

  [[nodiscard]] env_type env(::cuda::stream_ref stream) const { return env_type{mr_, stream}; }

  template <class U>
  [[nodiscard]] ::cuda::device_buffer<U> make_buffer(::cuda::stream_ref stream,
                                                     std::size_t count) const
  {
    return ::cuda::make_buffer<U, ::cuda::mr::device_accessible>(
      stream, mr_, count, ::cuda::no_init);
  }

  // Reduce a sorted chunk to its summary on the device and merge it on the host.
  void merge_sorted(::cuda::stream_ref stream, const T* sorted, std::size_t count)
  {
    const auto height     = summary_height(count, sketch_.get_k());
    std::uint64_t offsets = 0;
    for (std::uint8_t level = 0; level < height; ++level) {
      offsets |= std::uint64_t{::datasketches::random_utils::random_bit()} << level;
    }

    std::vector<T> summary(2 + height + (count >> height));
    auto device_summary = make_buffer<T>(stream, summary.size());
    DATASKETCHES_CUDA_TRY(
      cub::DeviceTransform::Transform(::cuda::make_counting_iterator(std::uint64_t{0}),
                                      device_summary.data(),
                                      static_cast<std::int64_t>(summary.size()),
                                      summary_item<T>{sorted, count, offsets, height},
                                      env(stream)));
    DATASKETCHES_CUDA_TRY(cudaMemcpyAsync(summary.data(),
                                          device_summary.data(),
                                          summary.size() * sizeof(T),
                                          cudaMemcpyDeviceToHost,
                                          stream.get()));
    stream.sync();

    const auto image = summary_image(summary, count, height, sketch_.get_k());
    sketch_.merge(host_sketch_type::deserialize(image.data(), image.size()));
  }

  template <class RandomAccessIt>
  void update(::cuda::stream_ref stream, RandomAccessIt first, RandomAccessIt last)
  {
    const auto distance = last - first;
    if (distance < 0) {
      throw std::invalid_argument("kll_sketch::update requires a non-negative range");
    }
    const auto count = static_cast<std::size_t>(distance);
    if (count == 0) return;

    const auto capacity = std::min(count, chunk_items_);
    auto items          = make_buffer<T>(stream, capacity);
    auto alternate      = make_buffer<T>(stream, capacity);
    auto selected       = make_buffer<std::uint64_t>(stream, 1);
    for (std::size_t offset = 0; offset < count; offset += capacity) {
      DATASKETCHES_CUDA_TRY(
        cub::DeviceSelect::If(first + offset,
                              items.data(),
                              selected.data(),
                              static_cast<std::int64_t>(std::min(capacity, count - offset)),
                              is_item<T>{},
                              env(stream)));
      const auto taken = read_count(stream, selected);
      if (taken == 0) continue;

      cub::DoubleBuffer<T> keys(items.data(), alternate.data());
      DATASKETCHES_CUDA_TRY(cub::DeviceRadixSort::SortKeys(
        keys, static_cast<std::int64_t>(taken), 0, static_cast<int>(sizeof(T) * 8), env(stream)));
      merge_sorted(stream, keys.Current(), taken);
    }
  }

  template <class OtherMR>
  void merge(const sketch_impl<T, OtherMR>& other)
  {
    sketch_.merge(other.sketch_);
  }

  [[nodiscard]] std::vector<std::uint8_t> serialize_compact() const { return sketch_.serialize(); }

  [[nodiscard]] static sketch_impl deserialize(::cuda::std::span<const std::uint8_t> bytes, MR mr)
  {
    check_compact<T>(bytes);
    return sketch_impl(std::move(mr), host_sketch_type::deserialize(bytes.data(), bytes.size()));
  }
};

}  // namespace datasketches::cuda::detail::kll
