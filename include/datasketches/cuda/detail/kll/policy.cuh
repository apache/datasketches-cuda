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

#include <cuda/std/array>
#include <cuda/std/cmath>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>

#include <cub/thread/thread_search.cuh>

#include <kll_sketch.hpp>

namespace datasketches::cuda::detail::kll {

inline constexpr ::cuda::std::uint16_t default_k = ::datasketches::kll_constants::DEFAULT_K;
inline constexpr ::cuda::std::uint8_t m          = ::datasketches::kll_constants::DEFAULT_M;
// The most levels kll_helper::level_capacity takes.
inline constexpr ::cuda::std::uint8_t max_num_levels = 61;
// Stands for a level in the entries of min_item and max_item, so that the
// sort by level puts them behind every level.
inline constexpr ::cuda::std::uint8_t min_max_level = max_num_levels;

//! @brief As kll_sketch::check_update_item in datasketches-cpp: NaN is ignored.
template <class T>
struct check_update_item {
  [[nodiscard]] __host__ __device__ constexpr bool operator()(const T& item) const noexcept
  {
    if constexpr (::cuda::std::is_floating_point_v<T>) {
      return !::cuda::std::isnan(item);
    } else {
      return true;
    }
  }
};

//! @brief One level of an input of merge_levels, or its min_item and max_item.
struct input_level {
  ::cuda::std::uint32_t begin;     // First position in the work buffer.
  ::cuda::std::uint32_t min_item;  // Position of the input's min_item; max_item follows it.
  ::cuda::std::uint8_t level;      // min_max_level for min_item and max_item.
  bool is_sorted;

  [[nodiscard]] __host__ __device__ friend constexpr bool operator<(
    ::cuda::std::uint32_t position, const input_level& level) noexcept
  {
    return position < level.begin;
  }
};

//! @brief Level of the item at a position of the work buffer.
struct item_level {
  const input_level* levels;
  ::cuda::std::uint32_t num_levels;

  [[nodiscard]] __device__ ::cuda::std::uint8_t operator()(
    ::cuda::std::uint32_t position) const noexcept
  {
    return levels[cub::UpperBound(levels, num_levels, position) - 1].level;
  }
};

//! @brief Whether the item at a position of the work buffer breaks a rule of
//! a compact image: it is NaN, it is smaller than the item before it in a
//! sorted level, or it is outside min_item and max_item of its input.
template <class T>
struct check_sorting {
  const T* items;
  const input_level* levels;
  ::cuda::std::uint32_t num_levels;

  [[nodiscard]] __device__ ::cuda::std::uint64_t operator()(
    ::cuda::std::uint32_t position) const noexcept
  {
    const auto& level = levels[cub::UpperBound(levels, num_levels, position) - 1];
    const auto& item  = items[position];
    return !check_update_item<T>{}(item) ||
           (level.is_sorted && position > level.begin && item < items[position - 1]) ||
           item < items[level.min_item] || items[level.min_item + 1] < item;
  }
};

//! @brief Item at a position of the levels a sorted chunk compacts to.
//!
//! A compaction of the whole chunk keeps the first item at its level if the
//! count is odd and every other item of the rest from a random offset.
//! Composed, level `num_compactions` holds every 2^num_compactions-th item,
//! and a lower level holds one item if its bit of `size` is set. Positions:
//! min_item, max_item, the item of each lower level that holds one, then the
//! items of level `num_compactions`.
template <class T>
struct chunk_item {
  const T* sorted;
  ::cuda::std::uint64_t size;
  ::cuda::std::uint64_t offsets;  // Bit `level` is the offset of the compaction at `level`.
  ::cuda::std::uint8_t num_compactions;

  [[nodiscard]] __device__ T operator()(::cuda::std::uint64_t position) const noexcept
  {
    if (position == 0) return sorted[0];
    if (position == 1) return sorted[size - 1];
    position -= 2;
    ::cuda::std::uint8_t level = 0;
    for (; level < num_compactions; ++level) {
      if (((size >> level) & 1) == 0) continue;
      if (position == 0) break;
      --position;
    }
    const auto mask = (::cuda::std::uint64_t{1} << level) - 1;
    return sorted[(size & mask) + (offsets & mask) + (position << num_compactions)];
  }
};

//! @brief Item at a position of the items compress_counts leaves: min_item,
//! max_item, then the levels. A level is read from its first item at a stride.
template <class T>
struct compressed_item {
  struct level_items {
    const T* first;
    ::cuda::std::ptrdiff_t stride;
  };

  ::cuda::std::array<level_items, max_num_levels> levels;
  ::cuda::std::array<::cuda::std::uint32_t, max_num_levels + 1> out_levels;
  ::cuda::std::uint8_t num_levels;
  const T* min_item;
  const T* max_item;

  [[nodiscard]] __device__ T operator()(::cuda::std::uint32_t position) const noexcept
  {
    if (position == 0) return *min_item;
    if (position == 1) return *max_item;
    position -= 2;
    const auto level = cub::UpperBound(out_levels.data(), num_levels, position) - 1;
    return levels[level].first[(position - out_levels[level]) * levels[level].stride];
  }
};

}  // namespace datasketches::cuda::detail::kll
