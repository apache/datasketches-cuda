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

#include <cuda/functional>
#include <cuda/std/algorithm>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/span>

#include <cuda_runtime.h>

#include <datasketches/cuda/detail/common/normalizing_hasher.cuh>

namespace datasketches::cuda::detail::theta {

inline constexpr ::cuda::std::uint64_t max_theta   = 0x7fffffffffffffffULL;
inline constexpr ::cuda::std::uint8_t min_lg_k     = 5;
inline constexpr ::cuda::std::uint8_t max_lg_k     = 26;
inline constexpr ::cuda::std::uint8_t default_lg_k = 12;

template <class Key>
struct theta_hash {
  detail::normalizing_hasher<Key> hasher;

  __host__ __device__ explicit constexpr theta_hash(::cuda::std::uint64_t seed) noexcept
    : hasher(seed)
  {
  }

  [[nodiscard]] __host__ __device__ constexpr ::cuda::std::uint64_t operator()(
    const Key& key) const noexcept
  {
    // DataSketches Theta uses the low MurmurHash3 word and an unsigned shift
    // by one, reserving zero as an empty-table sentinel.
    return static_cast<::cuda::std::uint64_t>(hasher(key)) >> 1;
  }
};

//! @brief Key type of a variable-length key: one contiguous range of bytes.
using byte_range = ::cuda::std::span<const ::cuda::std::byte>;

// datasketches-cpp hashes a string or a raw byte range as the bytes it holds
// and ignores an empty string. A zero hash is never retained.
template <>
struct theta_hash<byte_range> {
  ::cuda::hash<const ::cuda::std::byte, ::cuda::hash_algorithm::murmurhash3_x64_128> hasher;

  __host__ __device__ explicit constexpr theta_hash(::cuda::std::uint64_t seed) noexcept
    : hasher(seed)
  {
  }

  [[nodiscard]] __host__ __device__ ::cuda::std::uint64_t operator()(byte_range key) const noexcept
  {
    return key.empty() ? ::cuda::std::uint64_t{0}
                       : static_cast<::cuda::std::uint64_t>(hasher(key)) >> 1;
  }
};

// Device predicate indicating whether a byte-range key is filled, that is, not
// empty. An update ignores a key that is not filled.
struct key_is_filled {
  [[nodiscard]] __host__ __device__ bool operator()(byte_range key) const noexcept
  {
    return !key.empty();
  }
};

struct screen_hash {
  ::cuda::std::uint64_t theta;

  [[nodiscard]] __host__ __device__ constexpr bool operator()(
    ::cuda::std::uint64_t hash) const noexcept
  {
    return hash != 0 && hash < theta;
  }
};

struct membership_filter {
  const ::cuda::std::uint64_t* other;
  ::cuda::std::size_t other_size;
  ::cuda::std::uint64_t theta;
  bool keep_matches;

  [[nodiscard]] __host__ __device__ bool operator()(::cuda::std::uint64_t hash) const noexcept
  {
    if (!screen_hash{theta}(hash)) return false;
    return ::cuda::std::binary_search(other, other + other_size, hash) == keep_matches;
  }
};

}  // namespace datasketches::cuda::detail::theta
