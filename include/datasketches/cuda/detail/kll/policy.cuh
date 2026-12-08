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

#include <cuda/std/cmath>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>

#include <kll_sketch.hpp>

namespace datasketches::cuda::detail::kll {

inline constexpr ::cuda::std::uint16_t default_k = ::datasketches::kll_constants::DEFAULT_K;
inline constexpr ::cuda::std::uint8_t m          = ::datasketches::kll_constants::DEFAULT_M;

//! @brief Whether an update takes an item. NaN is ignored, as in datasketches-cpp.
template <class T>
struct is_item {
  [[nodiscard]] __host__ __device__ constexpr bool operator()(const T& item) const noexcept
  {
    if constexpr (::cuda::std::is_floating_point_v<T>) {
      return !::cuda::std::isnan(item);
    } else {
      return true;
    }
  }
};

//! @brief Item in a slot of the summary of a sorted chunk.
//!
//! The summary is what `height` KLL compactions of the whole chunk leave. A
//! compaction keeps every other item from a random offset and, if the count is
//! odd, leaves the first item at its level. Composed, level `height` holds
//! every 2^height-th item, and a lower level holds one item if its bit of
//! `count` is set. Slots: minimum, maximum, the item of each lower level (read
//! only if that level holds one), then the items of level `height`.
template <class T>
struct summary_item {
  const T* sorted;
  ::cuda::std::uint64_t count;
  ::cuda::std::uint64_t offsets;  // Bit `level` is the offset of the compaction at `level`.
  ::cuda::std::uint8_t height;

  [[nodiscard]] __host__ __device__ constexpr T operator()(
    ::cuda::std::uint64_t slot) const noexcept
  {
    if (slot == 0) return sorted[0];
    if (slot == 1) return sorted[count - 1];
    const auto position = slot - 2;
    const auto level    = position < height ? position : height;
    const auto mask     = (::cuda::std::uint64_t{1} << level) - 1;
    return sorted[(count & mask) + (offsets & mask) + ((position - level) << height)];
  }
};

}  // namespace datasketches::cuda::detail::kll
