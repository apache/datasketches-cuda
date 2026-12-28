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

#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda/std/span>
#include <limits>
#include <stdexcept>
#include <string>

#include <kll_helper.hpp>

#include <datasketches/cuda/detail/common/utility.hpp>
#include <datasketches/cuda/detail/kll/policy.cuh>

namespace datasketches::cuda::detail::kll {

// The layout constants of datasketches-cpp kll_sketch, which are private there.
inline constexpr std::size_t empty_size_bytes       = 8;
inline constexpr std::size_t data_start_single_item = 8;
inline constexpr std::size_t data_start             = 20;
inline constexpr std::uint8_t serial_version_1      = 1;
inline constexpr std::uint8_t serial_version_2      = 2;
inline constexpr std::uint8_t family                = 15;
inline constexpr std::uint8_t preamble_ints_short   = 2;
inline constexpr std::uint8_t preamble_ints_full    = 5;

inline constexpr std::uint8_t flag_is_empty             = 1U << 0;
inline constexpr std::uint8_t flag_is_level_zero_sorted = 1U << 1;
inline constexpr std::uint8_t flag_is_single_item       = 1U << 2;

// datasketches-java keeps n in a signed 64-bit integer.
inline constexpr std::uint64_t max_n = std::numeric_limits<std::int64_t>::max();

// Offsets of the levels of a sketch, with room for the level compress_counts adds.
using levels_type = std::array<std::uint32_t, max_num_levels + 2>;

//! @brief Preamble of a compact image and where its items are.
struct compact_image {
  std::uint16_t k;
  std::uint16_t min_k;
  std::uint64_t n;
  std::uint8_t num_levels;
  bool is_level_zero_sorted;
  std::uint32_t num_retained;
  ::cuda::std::span<const std::uint8_t> bytes;
  const std::uint8_t* items;  // min_item, max_item, the levels; the item in the single-item form.

  //! @brief Offsets of the levels in the retained items.
  [[nodiscard]] levels_type levels() const
  {
    levels_type result{};
    for (std::uint8_t level = 1; level < num_levels; ++level) {
      result[level] = read_at<std::uint32_t>(bytes, data_start + level * sizeof(std::uint32_t)) -
                      read_at<std::uint32_t>(bytes, data_start);
    }
    result[num_levels] = num_retained;
    return result;
  }
};

//! @brief Check everything of a compact image that is not an item.
//!
//! @return The preamble, with `num_retained` zero for the empty form.
//! @throws std::invalid_argument if `bytes` is not a compact image of `T`.
template <class T>
[[nodiscard]] compact_image parse_compact(::cuda::std::span<const std::uint8_t> bytes)
{
  const auto require = [](bool valid, const char* what) {
    if (!valid) throw std::invalid_argument(std::string{"kll_sketch: invalid image: "} + what);
  };
  require(bytes.size() >= empty_size_bytes, "shorter than the preamble");
  const auto flags          = bytes[3];
  const bool is_empty       = (flags & flag_is_empty) != 0;
  const bool is_single_item = (flags & flag_is_single_item) != 0;
  require(bytes[0] == (is_empty || is_single_item ? preamble_ints_short : preamble_ints_full),
          "preamble ints");
  require(bytes[1] == serial_version_1 || bytes[1] == serial_version_2, "serial version");
  require(bytes[2] == family, "family");
  require((flags >> 3) == 0 && !(is_empty && is_single_item), "flags");

  compact_image image{};
  image.bytes                = bytes;
  image.k                    = read_at<std::uint16_t>(bytes, 4);
  image.min_k                = image.k;
  image.num_levels           = 1;
  image.is_level_zero_sorted = (flags & flag_is_level_zero_sorted) != 0;
  require(image.k >= ::datasketches::kll_constants::MIN_K, "k");
  require(bytes[6] == m, "m");
  if (is_empty) {
    require(bytes.size() == empty_size_bytes, "size");
    return image;
  }
  if (is_single_item) {
    require(bytes.size() == data_start_single_item + sizeof(T), "size");
    image.n            = 1;
    image.num_retained = 1;
    image.items        = bytes.data() + data_start_single_item;
    return image;
  }

  require(bytes.size() >= data_start, "shorter than the preamble");
  image.n          = read_at<std::uint64_t>(bytes, 8);
  image.min_k      = read_at<std::uint16_t>(bytes, 16);
  image.num_levels = bytes[18];
  require(image.n >= 2 && image.n <= max_n, "n");
  require(image.min_k >= ::datasketches::kll_constants::MIN_K && image.min_k <= image.k, "min_k");
  require(image.num_levels >= 1 && image.num_levels <= max_num_levels, "num_levels");
  const auto items_offset = data_start + image.num_levels * sizeof(std::uint32_t);
  require(bytes.size() >= items_offset, "shorter than the levels array");

  // Every level takes its weight off n, so a sum that wraps modulo 2^64 is seen.
  const auto capacity =
    ::datasketches::kll_helper::compute_total_capacity(image.k, m, image.num_levels);
  auto remaining = image.n;
  auto begin     = read_at<std::uint32_t>(bytes, data_start);
  auto size      = begin;
  require(begin <= capacity, "levels");
  image.num_retained = capacity - begin;
  for (std::uint8_t level = 0; level < image.num_levels; ++level) {
    const auto end = level + 1 < image.num_levels
                       ? read_at<std::uint32_t>(bytes, data_start + (level + 1) * sizeof(begin))
                       : capacity;
    require(end >= begin, "levels");
    size = end - begin;
    require(size <= remaining >> level, "level weights");
    remaining -= std::uint64_t{size} << level;
    begin = end;
  }
  require(remaining == 0, "level weights");
  require(size != 0, "empty top level");
  require(bytes.size() == items_offset + (2 + std::size_t{image.num_retained}) * sizeof(T), "size");
  image.items = bytes.data() + items_offset;
  return image;
}

}  // namespace datasketches::cuda::detail::kll
