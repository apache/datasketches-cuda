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

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda/std/span>
#include <cuda/stream>
#include <vector>

#include <cuda_runtime.h>

#include <cuda/experimental/container.cuh>

#include <datasketches/cuda/detail/common/error.hpp>

namespace datasketches::cuda::detail {

template <class T>
void write_at(std::vector<std::uint8_t>& bytes, std::size_t offset, const T& value)
{
  std::memcpy(bytes.data() + offset, &value, sizeof(T));
}

template <class T>
T read_at(::cuda::std::span<const std::uint8_t> bytes, std::size_t offset)
{
  T value{};
  std::memcpy(&value, bytes.data() + offset, sizeof(T));
  return value;
}

//! @brief Read a count that a device algorithm wrote. Synchronizes `stream`.
[[nodiscard]] inline std::size_t read_count(::cuda::stream_ref stream,
                                            const ::cuda::device_buffer<std::uint64_t>& count)
{
  std::uint64_t host_count{};
  DATASKETCHES_CUDA_TRY(cudaMemcpyAsync(
    &host_count, count.data(), sizeof(host_count), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  return static_cast<std::size_t>(host_count);
}

}  // namespace datasketches::cuda::detail
