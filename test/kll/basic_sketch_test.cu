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
#include <cuda/devices>
#include <cuda/memory_pool>
#include <cuda/std/span>
#include <cuda/stream>
#include <limits>
#include <stdexcept>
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

// Image of a CPU sketch updated with 0, 1, ..., count - 1.
template <class T>
std::vector<std::uint8_t> cpu_image(std::size_t count, std::uint16_t k)
{
  datasketches::kll_sketch<T> sketch(k);
  for (std::size_t i = 0; i < count; ++i) {
    sketch.update(static_cast<T>(i));
  }
  return sketch.serialize();
}

template <class T>
datasketches::kll_sketch<T> cpu_sketch(const std::vector<std::uint8_t>& image)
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

  REQUIRE(sketch.is_estimation_mode());
  REQUIRE(sketch.get_n() == count);
  const auto cpu = cpu_sketch<T>(sketch.serialize_compact(stream));
  REQUIRE(sketch.get_num_retained() == cpu.get_num_retained());
  check_sketch(cpu, count);
}

}  // namespace

TEST_CASE("KLL exact mode matches CPU bytes", "[kll][parity]")
{
  // Without a compaction the image is that of a CPU sketch updated in order.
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

TEST_CASE("KLL estimation mode keeps the count, extremes, and rank error", "[kll][estimation]")
{
  check_estimation<std::int64_t>(200);
  check_estimation<double>(1024);
}

TEST_CASE("KLL batch splitting keeps the count, extremes, and rank error", "[kll][chunking]")
{
  // The split is the caller's and, with a lowered chunk size, update()'s own.
  constexpr std::size_t count = 100'001;
  ::cuda::stream stream{::cuda::devices[0]};
  auto mr = ::cuda::device_default_memory_pool(::cuda::devices[0]);

  datasketches::cuda::detail::kll::sketch_impl<std::int64_t> sketch(mr, 200);
  sketch.chunk_items_ = 4'096;
  const auto items    = make_items<std::int64_t>(count, 0, false);
  sketch.update(stream, items.begin(), items.begin() + 30'000);
  sketch.update(stream, items.begin() + 30'000, items.end());

  check_sketch(cpu_sketch<std::int64_t>(sketch.serialize_compact()), count);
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

  SECTION("CPU merges a GPU image")
  {
    cpu.merge(cpu_sketch<double>(sketch.serialize_compact(stream)));
    check_sketch(cpu, 2 * count);
  }

  SECTION("GPU merges a CPU image and keeps updating")
  {
    sketch.merge(stream,
                 datasketches::cuda::kll_sketch<double>::deserialize(
                   stream, {cpu_bytes.data(), cpu_bytes.size()}, mr));
    REQUIRE(sketch.get_k() == 200);
    items = make_items<double>(count, 2 * count, false);
    sketch.update(stream, items.begin(), items.end());
    check_sketch(cpu_sketch<double>(sketch.serialize_compact(stream)), 3 * count);
  }
}

TEST_CASE("KLL validates constructor and compact image", "[kll][validation]")
{
  using sketch_type = datasketches::cuda::kll_sketch<std::int64_t>;
  ::cuda::stream stream{::cuda::devices[0]};
  auto mr = ::cuda::device_default_memory_pool(::cuda::devices[0]);

  REQUIRE_THROWS_AS(sketch_type(stream, mr, 7), std::invalid_argument);

  sketch_type sketch(stream, mr);
  const auto items = make_items<std::int64_t>(10'000);
  sketch.update(stream, items.begin(), items.end());
  const auto image = sketch.serialize_compact(stream);

  auto requires_invalid = [&](const std::vector<std::uint8_t>& bytes) {
    REQUIRE_THROWS_AS(sketch_type::deserialize(stream, {bytes.data(), bytes.size()}, mr),
                      std::invalid_argument);
  };
  auto altered = [&](std::size_t offset, std::uint8_t value) {
    auto bytes    = image;
    bytes[offset] = value;
    return bytes;
  };

  requires_invalid({image.begin(), image.begin() + 7});
  requires_invalid({image.begin(), image.end() - 1});
  auto trailing = image;
  trailing.push_back(0);
  requires_invalid(trailing);
  requires_invalid(altered(2, 1));               // family
  requires_invalid(altered(4, 7));               // k
  requires_invalid(altered(8, image[8] + 1));    // n against the level weights
  requires_invalid(altered(18, image[18] + 1));  // number of levels
  auto unordered = image;
  std::swap_ranges(unordered.end() - 16, unordered.end() - 8, unordered.end() - 8);
  requires_invalid(unordered);
}
