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

#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <cuda/devices>
#include <cuda/memory_pool>
#include <cuda/std/cstddef>
#include <cuda/std/span>
#include <cuda/stream>
#include <thrust/device_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <catch2/catch_test_macros.hpp>

#include <datasketches/cuda/theta.hpp>

#include "cpu_reference.hpp"

namespace {

template <class T>
void compare_typed(const std::vector<T>& values)
{
  constexpr std::uint8_t lg_k     = 12;
  thrust::device_vector<T> device = values;
  ::cuda::stream stream{::cuda::devices[0]};
  auto mr = ::cuda::device_default_memory_pool(::cuda::devices[0]);
  datasketches::cuda::theta_sketch<T> gpu(stream, mr, lg_k);
  gpu.update(stream, device.begin(), device.end());
  REQUIRE(gpu.serialize_compact(stream) == theta_test::cpu_image(values, lg_k, 9001));
}

template <class T>
std::vector<T> random_integrals(std::size_t count, std::uint64_t seed)
{
  std::mt19937_64 rng(seed);
  std::vector<T> values(count);
  for (auto& value : values)
    value = static_cast<T>(rng());
  return values;
}

// One key per row of a strings-style layout: row i is chars[offsets[i], offsets[i + 1]).
struct row_bytes {
  const ::cuda::std::byte* chars;
  const std::int64_t* offsets;

  __host__ __device__ ::cuda::std::span<const ::cuda::std::byte> operator()(std::size_t row) const
  {
    return {chars + offsets[row], static_cast<std::size_t>(offsets[row + 1] - offsets[row])};
  }
};

struct device_strings {
  thrust::device_vector<::cuda::std::byte> chars;
  thrust::device_vector<std::int64_t> offsets;

  explicit device_strings(const std::vector<std::string>& values)
  {
    std::vector<::cuda::std::byte> host_chars;
    std::vector<std::int64_t> host_offsets{0};
    for (const auto& value : values) {
      for (const char c : value)
        host_chars.push_back(static_cast<::cuda::std::byte>(c));
      host_offsets.push_back(static_cast<std::int64_t>(host_chars.size()));
    }
    chars   = host_chars;
    offsets = host_offsets;
  }

  [[nodiscard]] auto begin() const
  {
    return thrust::make_transform_iterator(thrust::counting_iterator<std::size_t>(0),
                                           row_bytes{chars.data().get(), offsets.data().get()});
  }
};

// Updates once per batch, as one sketch fed in several calls.
void compare_bytes(const std::vector<std::vector<std::string>>& batches, float p = 1.0F)
{
  constexpr std::uint8_t lg_k = 12;
  ::cuda::stream stream{::cuda::devices[0]};
  auto mr = ::cuda::device_default_memory_pool(::cuda::devices[0]);
  datasketches::cuda::theta_sketch<::cuda::std::span<const ::cuda::std::byte>> gpu(
    stream, mr, lg_k, 9001, p);
  std::vector<std::string> all;
  for (const auto& batch : batches) {
    const device_strings device(batch);
    gpu.update(stream, device.begin(), device.begin() + batch.size());
    all.insert(all.end(), batch.begin(), batch.end());
  }
  REQUIRE(gpu.serialize_compact(stream) == theta_test::cpu_image(all, lg_k, 9001, p));
}

std::string random_bytes(std::size_t length, std::mt19937_64& rng)
{
  std::string value(length, '\0');
  for (auto& c : value)
    c = static_cast<char>(rng());
  return value;
}

}  // namespace

TEST_CASE("Theta byte-range hashing matches CPU", "[theta][parity][typed]")
{
  std::mt19937_64 rng(10);

  // Every tail length of the hash, with zero and high bytes.
  std::vector<std::string> by_length;
  for (std::size_t length = 1; length <= 70; ++length) {
    for (int i = 0; i < 4; ++i)
      by_length.push_back(random_bytes(length, rng));
  }
  compare_bytes({by_length});

  // Estimation mode, with duplicates and with empty keys, which are ignored.
  std::vector<std::string> many;
  for (int i = 0; i < 6000; ++i)
    many.push_back(random_bytes(1 + rng() % 40, rng));
  const std::vector<std::string> duplicates(many.begin(), many.begin() + 500);
  many.insert(many.end(), duplicates.begin(), duplicates.end());
  many.insert(many.begin() + 100, 50, std::string{});
  compare_bytes({many});
  compare_bytes({many}, 0.5F);
  compare_bytes({by_length, many, by_length});
}

TEST_CASE("Theta ignores empty byte ranges like CPU", "[theta][parity][typed]")
{
  const std::vector<std::string> empties(10, std::string{});

  // Only ignored keys: the sketch stays empty, also when sampling.
  compare_bytes({empties});
  compare_bytes({empties}, 0.5F);

  // Ignored keys around other keys add nothing.
  compare_bytes({empties, {"a", "bc", ""}, empties});

  // Keys that sampling rejects are seen: the sketch is not empty.
  compare_bytes({{"a", "bc", ""}}, 1e-9F);
  compare_bytes({empties, {"a", "bc", ""}}, 1e-9F);
}

TEST_CASE("Theta primitive integer hashing matches CPU", "[theta][parity][typed]")
{
  compare_typed(random_integrals<std::uint64_t>(3000, 1));
  compare_typed(random_integrals<std::int64_t>(3000, 2));
  compare_typed(random_integrals<std::uint32_t>(3000, 3));
  compare_typed(random_integrals<std::int32_t>(3000, 4));
  compare_typed(random_integrals<std::uint16_t>(3000, 5));
  compare_typed(random_integrals<std::int16_t>(3000, 6));
  compare_typed(random_integrals<std::uint8_t>(3000, 7));
  compare_typed(random_integrals<std::int8_t>(3000, 8));
}

TEST_CASE("Theta floating-point normalization matches CPU", "[theta][parity][typed]")
{
  std::mt19937_64 rng(9);
  std::uniform_real_distribution<double> doubles(-1e12, 1e12);
  std::uniform_real_distribution<float> floats(-1e6F, 1e6F);

  std::vector<double> double_values;
  std::vector<float> float_values;
  for (int i = 0; i < 3000; ++i) {
    double_values.push_back(doubles(rng));
    float_values.push_back(floats(rng));
  }
  double_values.push_back(0.0);
  double_values.push_back(-0.0);
  double_values.push_back(std::numeric_limits<double>::quiet_NaN());
  float_values.push_back(0.0F);
  float_values.push_back(-0.0F);
  float_values.push_back(std::numeric_limits<float>::quiet_NaN());

  compare_typed(double_values);
  compare_typed(float_values);
}
