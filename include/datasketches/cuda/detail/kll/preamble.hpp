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
#include <cstring>
#include <cuda/std/bit>
#include <cuda/std/span>
#include <stdexcept>
#include <vector>

#include <kll_helper.hpp>

#include <datasketches/cuda/detail/common/utility.hpp>
#include <datasketches/cuda/detail/kll/policy.cuh>

namespace datasketches::cuda::detail::kll {

inline constexpr std::uint8_t family              = 15;
inline constexpr std::uint8_t short_preamble_ints = 2;
inline constexpr std::uint8_t full_preamble_ints  = 5;
inline constexpr std::uint8_t serial_version      = 1;
inline constexpr std::size_t short_preamble_bytes = 8;
inline constexpr std::size_t full_preamble_bytes  = 20;

inline constexpr std::uint8_t flag_empty             = 1U << 0;
inline constexpr std::uint8_t flag_level_zero_sorted = 1U << 1;
inline constexpr std::uint8_t flag_single_item       = 1U << 2;

//! @brief Items in a summary of `count` items after `height` compactions.
[[nodiscard]] inline std::uint64_t summary_retained(std::uint64_t count,
                                                    std::uint8_t height) noexcept
{
  const auto below = count & ((std::uint64_t{1} << height) - 1);
  return static_cast<std::uint64_t>(::cuda::std::popcount(below)) + (count >> height);
}

//! @brief Fewest compactions after which a chunk of `count` items fits the
//! levels of a sketch of `k`.
[[nodiscard]] inline std::uint8_t summary_height(std::uint64_t count, std::uint16_t k)
{
  std::uint8_t height = 0;
  while (summary_retained(count, height) >
         ::datasketches::kll_helper::compute_total_capacity(k, m, height + 1)) {
    ++height;
  }
  return height;
}

//! @brief Compact image of a sketch of `k` that holds the summary of a chunk.
//!
//! @param summary Summary slots as `summary_item` lays them out.
template <class T>
[[nodiscard]] std::vector<std::uint8_t> summary_image(const std::vector<T>& summary,
                                                      std::uint64_t count,
                                                      std::uint8_t height,
                                                      std::uint16_t k)
{
  const std::uint8_t num_levels = height + 1;
  const auto retained           = summary_retained(count, height);
  const auto items_offset       = full_preamble_bytes + num_levels * sizeof(std::uint32_t);

  std::vector<std::uint8_t> bytes(items_offset + (2 + retained) * sizeof(T), 0);
  bytes[0] = full_preamble_ints;
  bytes[1] = serial_version;
  bytes[2] = family;
  write_at(bytes, 4, k);
  bytes[6] = m;
  write_at(bytes, 8, count);
  write_at(bytes, 16, k);
  bytes[18] = num_levels;

  // A level starts where the levels below it end; the last one ends at the capacity.
  auto level_begin = static_cast<std::uint32_t>(
    ::datasketches::kll_helper::compute_total_capacity(k, m, num_levels) - retained);
  auto item = bytes.data() + items_offset;
  std::memcpy(item, summary.data(), 2 * sizeof(T));
  item += 2 * sizeof(T);
  for (std::uint8_t level = 0; level < height; ++level) {
    write_at(bytes, full_preamble_bytes + level * sizeof(std::uint32_t), level_begin);
    if ((count >> level) & 1) {
      std::memcpy(item, &summary[2 + level], sizeof(T));
      item += sizeof(T);
      ++level_begin;
    }
  }
  write_at(bytes, full_preamble_bytes + height * sizeof(std::uint32_t), level_begin);
  std::memcpy(item, summary.data() + 2 + height, (count >> height) * sizeof(T));
  return bytes;
}

//! @brief Check that `bytes` is a compact image that datasketches-cpp can
//! deserialize and merge.
template <class T>
void check_compact(::cuda::std::span<const std::uint8_t> bytes)
{
  if (bytes.size() < short_preamble_bytes) {
    throw std::invalid_argument("kll_sketch::deserialize: image shorter than the preamble");
  }
  const auto flags  = bytes[3];
  const bool empty  = (flags & flag_empty) != 0;
  const bool single = (flags & flag_single_item) != 0;
  if (empty || single) {
    if (bytes.size() != short_preamble_bytes + (empty ? 0 : sizeof(T))) {
      throw std::invalid_argument("kll_sketch::deserialize: image size mismatch");
    }
    return;
  }
  if (bytes.size() < full_preamble_bytes) {
    throw std::invalid_argument("kll_sketch::deserialize: truncated preamble");
  }

  const auto k          = read_at<std::uint16_t>(bytes, 4);
  const auto n          = read_at<std::uint64_t>(bytes, 8);
  const auto num_levels = bytes[18];
  if (k < ::datasketches::kll_constants::MIN_K) {
    throw std::invalid_argument("kll_sketch::deserialize: k is out of range");
  }
  if (n == 0 || num_levels == 0 || num_levels > ::datasketches::kll_helper::ub_on_num_levels(n)) {
    throw std::invalid_argument("kll_sketch::deserialize: invalid number of levels");
  }

  const auto items_offset = full_preamble_bytes + num_levels * sizeof(std::uint32_t);
  if (bytes.size() < items_offset) {
    throw std::invalid_argument("kll_sketch::deserialize: truncated levels");
  }
  std::vector<std::uint32_t> levels(num_levels + std::size_t{1});
  std::memcpy(
    levels.data(), bytes.data() + full_preamble_bytes, items_offset - full_preamble_bytes);
  levels.back() = ::datasketches::kll_helper::compute_total_capacity(k, m, num_levels);
  if (!std::is_sorted(levels.begin(), levels.end())) {
    throw std::invalid_argument("kll_sketch::deserialize: levels are not ordered");
  }
  const std::size_t retained = levels.back() - levels.front();
  if (bytes.size() != items_offset + (2 + retained) * sizeof(T)) {
    throw std::invalid_argument("kll_sketch::deserialize: image size mismatch");
  }
  if (::datasketches::kll_helper::sum_the_sample_weights(num_levels, levels.data()) != n) {
    throw std::invalid_argument("kll_sketch::deserialize: level weights do not sum to n");
  }

  std::vector<T> items(retained);
  std::memcpy(items.data(), bytes.data() + items_offset + 2 * sizeof(T), retained * sizeof(T));
  const bool level_zero_sorted = (flags & flag_level_zero_sorted) != 0;
  for (std::uint8_t level = level_zero_sorted ? 0 : 1; level < num_levels; ++level) {
    if (!std::is_sorted(items.begin() + (levels[level] - levels.front()),
                        items.begin() + (levels[level + 1] - levels.front()))) {
      throw std::invalid_argument("kll_sketch::deserialize: level items are not ordered");
    }
  }
}

}  // namespace datasketches::cuda::detail::kll
