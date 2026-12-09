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

#include <cstdint>
#include <cuda/devices>
#include <cuda/iterator>
#include <cuda/memory_pool>
#include <cuda/std/cstdint>
#include <cuda/std/span>
#include <cuda/stream>
#include <vector>

#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/transform.h>

#include <datasketches/cuda/kll.hpp>

#include <nvbench/nvbench.cuh>

namespace {

using item_type = double;

struct generate_item {
  __host__ __device__ item_type operator()(::cuda::std::uint64_t index) const noexcept
  {
    ::cuda::std::uint64_t value = index + 0x9e3779b97f4a7c15ULL;
    value ^= value >> 30;
    value *= 0xbf58476d1ce4e5b9ULL;
    value ^= value >> 27;
    value *= 0x94d049bb133111ebULL;
    value ^= value >> 31;
    return static_cast<item_type>(value >> 11);
  }
};

thrust::device_vector<item_type> make_items(std::size_t count)
{
  thrust::device_vector<item_type> items(count);
  thrust::transform(thrust::device,
                    ::cuda::counting_iterator<::cuda::std::uint64_t>{0},
                    ::cuda::counting_iterator<::cuda::std::uint64_t>{count},
                    items.begin(),
                    generate_item{});
  return items;
}

//! @brief Cost of filling an empty sketch and writing its image, which compacts the chunk.
void kll_update_cold(nvbench::state& state)
{
  const auto num_items = static_cast<std::size_t>(state.get_int64("Items"));
  const auto k         = static_cast<std::uint16_t>(state.get_int64("K"));

  const auto items = make_items(num_items);
  auto mr          = ::cuda::device_default_memory_pool(::cuda::devices[0]);

  state.add_element_count(num_items, "Items");
  state.add_global_memory_reads<item_type>(num_items);

  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch& launch) {
    ::cuda::stream_ref stream{launch.get_stream()};
    datasketches::cuda::kll_sketch<item_type> sketch(stream, mr, k);
    sketch.update(stream, items.begin(), items.end());
    (void)sketch.serialize_compact(stream);
  });
}

//! @brief Cost of feeding a fixed item count through many small update() calls.
void kll_update_batched(nvbench::state& state)
{
  const auto num_items = static_cast<std::size_t>(state.get_int64("Items"));
  const auto batch     = static_cast<std::size_t>(state.get_int64("Batch"));
  const auto k         = static_cast<std::uint16_t>(state.get_int64("K"));

  const auto items = make_items(num_items);
  auto mr          = ::cuda::device_default_memory_pool(::cuda::devices[0]);

  state.add_element_count(num_items, "Items");
  state.add_global_memory_reads<item_type>(num_items);

  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch& launch) {
    ::cuda::stream_ref stream{launch.get_stream()};
    datasketches::cuda::kll_sketch<item_type> sketch(stream, mr, k);
    for (std::size_t offset = 0; offset < num_items; offset += batch) {
      const auto end = std::min(offset + batch, num_items);
      sketch.update(stream, items.begin() + offset, items.begin() + end);
    }
    (void)sketch.serialize_compact(stream);
  });
}

//! @brief Cost of merging the compact images of sketches of `Items` items each.
void kll_merge_serialized(nvbench::state& state)
{
  using sketch_type     = datasketches::cuda::kll_sketch<item_type>;
  const auto num_images = static_cast<std::size_t>(state.get_int64("Images"));
  const auto num_items  = static_cast<std::size_t>(state.get_int64("Items"));
  const auto k          = static_cast<std::uint16_t>(state.get_int64("K"));

  const auto items = make_items(num_images * num_items);
  auto mr          = ::cuda::device_default_memory_pool(::cuda::devices[0]);

  ::cuda::stream setup_stream{::cuda::devices[0]};
  std::vector<std::vector<std::uint8_t>> images;
  std::vector<::cuda::std::span<const std::uint8_t>> spans;
  for (std::size_t offset = 0; offset < items.size(); offset += num_items) {
    sketch_type sketch(setup_stream, mr, k);
    sketch.update(setup_stream, items.begin() + offset, items.begin() + offset + num_items);
    images.push_back(sketch.serialize_compact(setup_stream));
    spans.emplace_back(images.back().data(), images.back().size());
  }

  state.add_element_count(num_images, "Images");

  state.exec(nvbench::exec_tag::sync, [&](nvbench::launch& launch) {
    ::cuda::stream_ref stream{launch.get_stream()};
    (void)sketch_type::merge_serialized(stream, {spans.data(), spans.size()}, mr, k);
  });
}

}  // namespace

NVBENCH_BENCH(kll_update_cold)
  .set_name("kll_update_cold")
  .add_int64_axis("Items", {1 << 20, 1 << 24, 100'000'000})
  .add_int64_axis("K", {200, 1024});

NVBENCH_BENCH(kll_update_batched)
  .set_name("kll_update_batched")
  .add_int64_axis("Items", {1 << 24})
  .add_int64_axis("Batch", {1 << 16, 1 << 20, 1 << 24})
  .add_int64_axis("K", {200});

NVBENCH_BENCH(kll_merge_serialized)
  .set_name("kll_merge_serialized")
  .add_int64_axis("Images", {1, 64, 1024})
  .add_int64_axis("Items", {1 << 16})
  .add_int64_axis("K", {200, 1024});
