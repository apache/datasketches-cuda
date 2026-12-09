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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda/devices>
#include <cuda/memory_pool>
#include <cuda/std/span>
#include <cuda/stream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/random.h>
#include <thrust/sequence.h>
#include <thrust/shuffle.h>

#include <catch2/catch_test_macros.hpp>

#include <kll_sketch.hpp>

#include <datasketches/cuda/kll.hpp>

namespace {

using image_type = std::vector<std::uint8_t>;
using span_type  = ::cuda::std::span<const std::uint8_t>;

// The items first, first + 1, ..., in ascending or shuffled order.
template <class T>
thrust::device_vector<T> make_items(std::size_t count, std::size_t first = 0, bool shuffled = true)
{
  thrust::device_vector<T> items(count);
  thrust::sequence(thrust::device, items.begin(), items.end(), static_cast<T>(first));
  if (shuffled) {
    thrust::shuffle(thrust::device, items.begin(), items.end(), thrust::default_random_engine{});
  }
  return items;
}

// Image of a CPU sketch updated with 0, 1, ..., count - 1. A query sorts level
// zero and sets IS_LEVEL_ZERO_SORTED.
template <class T>
image_type cpu_image(std::size_t count, std::uint16_t k, bool queried = true)
{
  datasketches::kll_sketch<T> sketch(k);
  for (std::size_t i = 0; i < count; ++i) {
    sketch.update(static_cast<T>(i));
  }
  if (queried && count != 0) (void)sketch.get_rank(T{0});
  return sketch.serialize();
}

template <class T>
datasketches::kll_sketch<T> cpu_sketch(const image_type& image)
{
  return datasketches::kll_sketch<T>::deserialize(image.data(), image.size());
}

// Checks a CPU sketch of the items 0, 1, ..., count - 1.
template <class T>
void check_sketch(const datasketches::kll_sketch<T>& sketch, std::size_t count)
{
  REQUIRE(sketch.get_n() == count);
  REQUIRE(sketch.get_min_item() == T{0});
  REQUIRE(sketch.get_max_item() == static_cast<T>(count - 1));

  double error = 0.0;
  for (std::size_t item = 0; item < count; item += count / 1000 + 1) {
    const auto rank = static_cast<double>(item) / static_cast<double>(count);
    error = std::max(error, std::abs(sketch.get_rank(static_cast<T>(item), false) - rank));
  }
  REQUIRE(error <= sketch.get_normalized_rank_error(false));
}

template <class T>
void compare_exact(std::size_t count)
{
  constexpr std::uint16_t k = 200;
  ::cuda::stream stream{::cuda::devices[0]};
  auto mr = ::cuda::device_default_memory_pool(::cuda::devices[0]);

  datasketches::cuda::kll_sketch<T> sketch(stream, mr, k);
  const auto items = make_items<T>(count);
  sketch.update(stream, items.begin(), items.end());

  REQUIRE(sketch.is_empty() == (count == 0));
  REQUIRE_FALSE(sketch.is_estimation_mode());
  REQUIRE(sketch.get_k() == k);
  REQUIRE(sketch.get_n() == count);
  REQUIRE(sketch.get_num_retained() == count);
  REQUIRE(sketch.serialize_compact(stream) == cpu_image<T>(count, k));
}

template <class T>
void check_estimation(std::uint16_t k)
{
  constexpr std::size_t count = 1'000'003;
  ::cuda::stream stream{::cuda::devices[0]};
  auto mr = ::cuda::device_default_memory_pool(::cuda::devices[0]);

  datasketches::cuda::kll_sketch<T> sketch(stream, mr, k);
  const auto items = make_items<T>(count);
  sketch.update(stream, items.begin(), items.end());

  // The accessors describe the image before it is written.
  REQUIRE(sketch.is_estimation_mode());
  REQUIRE(sketch.get_n() == count);
  const auto num_retained = sketch.get_num_retained();
  const auto image        = sketch.serialize_compact(stream);
  const auto cpu          = cpu_sketch<T>(image);
  REQUIRE(num_retained == cpu.get_num_retained());
  check_sketch(cpu, count);

  // Reading leaves the sketch as it is, and moving from it leaves it empty.
  REQUIRE(sketch.serialize_compact(stream) == image);
  const auto moved = std::move(sketch);
  REQUIRE(moved.serialize_compact(stream) == image);
  REQUIRE(sketch.serialize_compact(stream) == cpu_image<T>(0, k));
}

// A full image of int64 items 0, 1, ... with `sizes[level]` items per level.
image_type full_image(std::uint16_t k, std::uint64_t n, const std::vector<std::uint32_t>& sizes)
{
  using item_type            = std::int64_t;
  const auto num_levels      = static_cast<std::uint8_t>(sizes.size());
  const auto capacity        = datasketches::kll_helper::compute_total_capacity(k, 8, num_levels);
  std::uint32_t num_retained = 0;
  for (const auto size : sizes) {
    num_retained += size;
  }
  const std::size_t items_offset = 20 + 4 * sizes.size();
  image_type image(items_offset + (2 + num_retained) * sizeof(item_type));
  auto put = [&](std::size_t offset, auto value) {
    std::memcpy(image.data() + offset, &value, sizeof(value));
  };
  put(0, std::uint8_t{5});
  put(1, std::uint8_t{1});
  put(2, std::uint8_t{15});
  put(4, k);
  put(6, std::uint8_t{8});
  put(8, n);
  put(16, k);
  put(18, num_levels);
  auto offset = capacity - num_retained;
  for (std::size_t level = 0; level < sizes.size(); ++level) {
    put(20 + 4 * level, offset);
    offset += sizes[level];
  }
  put(items_offset, item_type{0});
  put(items_offset + sizeof(item_type), item_type{num_retained} - 1);
  for (std::uint32_t i = 0; i < num_retained; ++i) {
    put(items_offset + (2 + i) * sizeof(item_type), item_type{i});
  }
  return image;
}

}  // namespace

TEST_CASE("KLL exact mode matches CPU bytes", "[kll][parity]")
{
  // Without a compaction the image is that of a CPU sketch with a sorted level zero.
  for (const std::size_t count : {0, 1, 200}) {
    compare_exact<std::int64_t>(count);
    compare_exact<double>(count);
    compare_exact<float>(count);
  }
}

TEST_CASE("KLL ignores NaN items", "[kll][parity]")
{
  constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
  ::cuda::stream stream{::cuda::devices[0]};
  auto mr = ::cuda::device_default_memory_pool(::cuda::devices[0]);

  datasketches::cuda::kll_sketch<double> sketch(stream, mr);
  thrust::device_vector<double> items(4, nan);
  sketch.update(stream, items.begin(), items.end());
  REQUIRE(sketch.is_empty());

  items = std::vector<double>{nan, 2.0, 0.0, nan, 1.0};
  sketch.update(stream, items.begin(), items.end());
  REQUIRE(sketch.serialize_compact(stream) == cpu_image<double>(3, sketch.get_k()));
}

TEST_CASE("KLL estimation mode keeps n, min_item, max_item, and rank error", "[kll][estimation]")
{
  check_estimation<std::int64_t>(200);
  check_estimation<float>(1024);
}

TEST_CASE("KLL chunks keep n, min_item, max_item, and rank error", "[kll][chunking]")
{
  // With a lowered chunk size, update() compacts several chunks and a merge
  // of images takes them in several chunks.
  constexpr std::size_t count = 100'001;
  ::cuda::stream stream{::cuda::devices[0]};
  auto mr         = ::cuda::device_default_memory_pool(::cuda::devices[0]);
  using impl_type = datasketches::cuda::detail::kll::sketch_impl<std::int64_t>;

  const auto items = make_items<std::int64_t>(count, 0, false);
  impl_type sketch(stream, mr, 200);
  sketch.chunk_items_ = 4'096;
  sketch.update(stream, items.begin(), items.begin() + 30'000);
  sketch.update(stream, items.begin() + 30'000, items.end());
  const auto image = sketch.serialize_compact(stream);
  check_sketch(cpu_sketch<std::int64_t>(image), count);

  const auto more = make_items<std::int64_t>(count, count, false);
  impl_type other(stream, mr, 200);
  other.update(stream, more.begin(), more.end());
  const auto other_image = other.serialize_compact(stream);
  const std::vector<span_type> images{{image.data(), image.size()},
                                      {other_image.data(), other_image.size()}};
  impl_type merged(stream, mr, 200);
  merged.chunk_items_ = 4;
  merged.merge(stream, {images.data(), images.size()});
  check_sketch(cpu_sketch<std::int64_t>(merged.serialize_compact(stream)), 2 * count);
}

TEST_CASE("KLL merges with CPU sketches", "[kll][merge][serialization]")
{
  constexpr std::size_t count = 50'001;
  ::cuda::stream stream{::cuda::devices[0]};
  auto mr = ::cuda::device_default_memory_pool(::cuda::devices[0]);

  datasketches::cuda::kll_sketch<double> sketch(stream, mr, 200);
  auto items = make_items<double>(count, 0, false);
  sketch.update(stream, items.begin(), items.end());

  datasketches::kll_sketch<double> cpu(400);
  for (std::size_t item = count; item < 2 * count; ++item) {
    cpu.update(static_cast<double>(item));
  }
  const auto cpu_bytes = cpu.serialize();
  sketch.merge(stream,
               datasketches::cuda::kll_sketch<double>::deserialize(
                 stream, {cpu_bytes.data(), cpu_bytes.size()}, mr));
  REQUIRE(sketch.get_k() == 200);
  items = make_items<double>(count, 2 * count, false);
  sketch.update(stream, items.begin(), items.end());
  check_sketch(cpu_sketch<double>(sketch.serialize_compact(stream)), 3 * count);
}

TEST_CASE("KLL merges serialized images", "[kll][merge][serialization]")
{
  using sketch_type = datasketches::cuda::kll_sketch<double>;
  ::cuda::stream stream{::cuda::devices[0]};
  auto mr = ::cuda::device_default_memory_pool(::cuda::devices[0]);

  REQUIRE(sketch_type::merge_serialized(stream, {}, mr, 400).is_empty());

  // Empty, single-item, exact and compacted images, the last one from the CPU.
  std::vector<image_type> images;
  std::size_t count = 0;
  for (const std::size_t size : {0, 1, 150, 30'000, 70'000}) {
    sketch_type sketch(stream, mr, 200);
    const auto items = make_items<double>(size, count);
    sketch.update(stream, items.begin(), items.end());
    images.push_back(sketch.serialize_compact(stream));
    count += size;
  }
  datasketches::kll_sketch<double> cpu(100);
  for (std::size_t i = 0; i < 20'000; ++i) {
    cpu.update(static_cast<double>(count++));
  }
  images.push_back(cpu.serialize());

  std::vector<span_type> spans;
  for (const auto& image : images) {
    spans.emplace_back(image.data(), image.size());
  }
  const auto merged = sketch_type::merge_serialized(stream, {spans.data(), spans.size()}, mr, 400);
  REQUIRE(merged.get_k() == 400);
  const auto image = merged.serialize_compact(stream);
  std::uint16_t min_k{};
  std::memcpy(&min_k, image.data() + 16, sizeof(min_k));
  REQUIRE(min_k == 100);
  check_sketch(cpu_sketch<double>(image), count);
}

TEST_CASE("KLL validates constructor and compact image", "[kll][validation]")
{
  using sketch_type = datasketches::cuda::kll_sketch<std::int64_t>;
  ::cuda::stream stream{::cuda::devices[0]};
  auto mr = ::cuda::device_default_memory_pool(::cuda::devices[0]);

  REQUIRE_THROWS_AS(sketch_type(stream, mr, 7), std::invalid_argument);

  auto requires_invalid = [&](const image_type& bytes) {
    const span_type span{bytes.data(), bytes.size()};
    REQUIRE_THROWS_AS(sketch_type::deserialize(stream, span, mr), std::invalid_argument);
    REQUIRE_THROWS_AS(sketch_type::merge_serialized(stream, {&span, 1}, mr), std::invalid_argument);
  };
  auto altered = [](image_type bytes, std::size_t offset, std::uint8_t value) {
    bytes[offset] = value;
    return bytes;
  };

  sketch_type sketch(stream, mr);
  const auto items = make_items<std::int64_t>(10'000);
  sketch.update(stream, items.begin(), items.end());
  const auto image = sketch.serialize_compact(stream);

  requires_invalid({image.begin(), image.begin() + 7});
  requires_invalid({image.begin(), image.end() - 1});
  auto trailing = image;
  trailing.push_back(0);
  requires_invalid(trailing);
  requires_invalid(altered(image, 2, 1));               // family
  requires_invalid(altered(image, 3, image[3] | 8));    // unknown flag
  requires_invalid(altered(image, 4, 7));               // k
  requires_invalid(altered(image, 8, image[8] + 1));    // n against the level weights
  requires_invalid(altered(image, 15, 0x80));           // n of 2^63 or more
  requires_invalid(altered(image, 16, 7));              // min_k
  requires_invalid(altered(image, 18, image[18] + 1));  // num_levels
  auto unordered = image;
  std::swap_ranges(unordered.end() - 16, unordered.end() - 8, unordered.end() - 8);
  requires_invalid(unordered);
  auto below_min_item = image;
  const std::int64_t large{5'000};
  std::memcpy(below_min_item.data() + 20 + 4 * image[18], &large, sizeof(large));
  requires_invalid(below_min_item);

  // k is checked in the single-item form too.
  requires_invalid(altered(cpu_image<std::int64_t>(1, 200), 4, 7));

  // Images datasketches-cpp takes: weights that wrap modulo 2^64 to n, and an
  // empty top level. Without the 16 items that wrap, the first one is valid.
  const auto n = (std::uint64_t{7} << 60) + 187;
  std::vector<std::uint32_t> sizes{7, 6, 6, 6, 6};
  sizes.resize(61, 0);
  sizes.back() = 7 + 16;
  requires_invalid(full_image(8, n, sizes));
  requires_invalid(full_image(200, 24, {2, 3, 4, 0}));
  sizes.back()     = 7;
  const auto valid = full_image(8, n, sizes);
  auto restored    = sketch_type::deserialize(stream, {valid.data(), valid.size()}, mr);
  REQUIRE(restored.get_n() == n);
  REQUIRE(restored.serialize_compact(stream) == valid);
  // n cannot pass 2^63 - 1.
  REQUIRE_THROWS_AS(restored.merge(stream, restored), std::invalid_argument);
}

TEST_CASE("KLL rejects NaN items of a compact image", "[kll][validation]")
{
  using sketch_type = datasketches::cuda::kll_sketch<double>;
  ::cuda::stream stream{::cuda::devices[0]};
  auto mr = ::cuda::device_default_memory_pool(::cuda::devices[0]);

  // A NaN in a level zero that is not sorted, as min_item, and as the single item.
  const auto nan      = std::numeric_limits<double>::quiet_NaN();
  const auto exact    = cpu_image<double>(150, 200, false);
  const auto single   = cpu_image<double>(1, 200);
  const auto with_nan = [&](image_type bytes, std::size_t offset) {
    std::memcpy(bytes.data() + offset, &nan, sizeof(nan));
    return bytes;
  };
  for (const auto& bytes : {with_nan(exact, exact.size() - sizeof(nan)),
                            with_nan(exact, 20 + 4),
                            with_nan(single, 8)}) {
    REQUIRE_THROWS_AS(sketch_type::deserialize(stream, {bytes.data(), bytes.size()}, mr),
                      std::invalid_argument);
  }
}
