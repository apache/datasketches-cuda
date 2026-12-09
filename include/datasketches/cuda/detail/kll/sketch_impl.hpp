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
#include <cuda/iterator>
#include <cuda/memory_pool>
#include <cuda/std/bit>
#include <cuda/std/functional>
#include <cuda/std/span>
#include <cuda/stream>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include <cub/device/device_merge.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_select.cuh>
#include <cub/device/device_transform.cuh>

#include <cuda/experimental/container.cuh>
#include <cuda/experimental/execution.cuh>
#include <cuda/experimental/memory_resource.cuh>

#include <kll_sketch.hpp>

#include <datasketches/cuda/detail/common/error.hpp>
#include <datasketches/cuda/detail/common/utility.hpp>
#include <datasketches/cuda/detail/kll/policy.cuh>
#include <datasketches/cuda/detail/kll/preamble.hpp>
#include <datasketches/cuda/detail/kll/tuning.cuh>

namespace datasketches::cuda::detail::kll {

template <class T, class MR = ::cuda::device_memory_pool_ref>
struct sketch_impl {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double> ||
                  std::is_same_v<T, std::int64_t>,
                "kll_sketch items are float, double, or std::int64_t");

  using compress_result = ::datasketches::kll_helper::compress_result;
  using env_type        = ::cuda::experimental::env_t<::cuda::mr::device_accessible>;

  //! @brief The retained items of a sketch and where its levels are.
  struct retained_items {
    ::cuda::device_buffer<T> items;  // min_item, max_item, then the levels.
    levels_type levels{};            // Offsets of the levels in `items`.
    std::uint8_t num_levels{1};
    bool is_level_zero_sorted{false};
  };

  MR mr_;
  ::cuda::stream_ref allocation_stream_;
  std::size_t chunk_items_;  // Items of a full chunk; tests lower it.
  std::uint16_t k_;
  std::uint16_t min_k_;
  std::uint64_t n_{0};
  retained_items retained_;
  // The items of level 0 that update appended since the last compaction of a chunk.
  ::cuda::device_buffer<T> chunk_;
  std::size_t chunk_size_{0};
  // Bit `level` is the offset of the compaction at `level`: of the chunk, and
  // of the levels in merge_levels. Reading a sketch does not change it, so the
  // offsets of the compactions a read runs are drawn when the sketch changes.
  std::uint64_t chunk_offsets_{0};
  std::uint64_t level_offsets_{0};

  sketch_impl(::cuda::stream_ref stream, MR mr, std::uint16_t k)
    : mr_(std::move(mr)),
      allocation_stream_(stream),
      chunk_items_(tuning::chunk_bytes / sizeof(T)),
      k_(check_k(k)),
      min_k_(k),
      retained_{make_buffer<T>(stream, 0)},
      chunk_(make_buffer<T>(stream, 0))
  {
    draw_offsets();
  }

  sketch_impl(const sketch_impl&)            = delete;
  sketch_impl& operator=(const sketch_impl&) = delete;
  sketch_impl(sketch_impl&&)                 = default;
  sketch_impl& operator=(sketch_impl&&)      = default;

  //! @brief Leave this sketch empty.
  //!
  //! @return The sketch as it was.
  [[nodiscard]] sketch_impl release()
  {
    return std::exchange(*this, sketch_impl(allocation_stream_, mr_, k_));
  }

  static std::uint16_t check_k(std::uint16_t k)
  {
    if (k < ::datasketches::kll_constants::MIN_K) {
      throw std::invalid_argument("kll_sketch k must be in [8, 65535]");
    }
    return k;
  }

  [[nodiscard]] env_type env(::cuda::stream_ref stream) const { return env_type{mr_, stream}; }

  template <class U>
  [[nodiscard]] ::cuda::device_buffer<U> make_buffer(::cuda::stream_ref stream,
                                                     std::size_t count) const
  {
    return ::cuda::make_buffer<U, ::cuda::mr::device_accessible>(
      stream, mr_, count, ::cuda::no_init);
  }

  template <class U>
  static void copy(::cuda::stream_ref stream,
                   U* destination,
                   const void* source,
                   std::size_t count,
                   cudaMemcpyKind kind)
  {
    if (count == 0) return;
    DATASKETCHES_CUDA_TRY(
      cudaMemcpyAsync(destination, source, count * sizeof(U), kind, stream.get()));
  }

  void draw_offsets()
  {
    for (auto* offsets : {&chunk_offsets_, &level_offsets_}) {
      *offsets = 0;
      for (std::uint8_t level = 0; level < max_num_levels; ++level) {
        *offsets |= std::uint64_t{::datasketches::random_utils::random_bit()} << level;
      }
    }
  }

  static void check_n(std::uint64_t n, std::uint64_t count)
  {
    if (count > max_n - n) throw std::invalid_argument("kll_sketch: n exceeds 2^63 - 1");
  }

  //! @brief Offsets of the levels a chunk of `size` items compacts to: the
  //! fewest compactions of the whole chunk after which it fits a sketch of `k`.
  //!
  //! @return Their number, one more than the number of compactions.
  [[nodiscard]] static std::uint8_t chunk_levels(std::uint64_t size,
                                                 std::uint16_t k,
                                                 levels_type& levels)
  {
    for (std::uint8_t level = 0;; ++level) {
      const auto pop = size >> level;  // What level `level` holds if it is the top one.
      if (levels[level] + pop <=
          ::datasketches::kll_helper::compute_total_capacity(k, m, level + 1)) {
        levels[level + 1] = levels[level] + static_cast<std::uint32_t>(pop);
        return level + 1;
      }
      levels[level + 1] = levels[level] + (pop & 1);
    }
  }

  //! @brief The compactions of kll_helper::general_compress, decided on the
  //! counts of the levels.
  //!
  //! Unlike there, a level is left alone while the items fit the capacity
  //! (`<=` for `<`), so a sketch of exactly `k` items is not compacted, as in
  //! kll_sketch::update.
  [[nodiscard]] static compress_result compress_counts(std::uint16_t k,
                                                       std::uint8_t num_levels_in,
                                                       levels_type in_levels,
                                                       levels_type& out_levels)
  {
    using ::datasketches::kll_helper;
    compress_result result{num_levels_in,
                           kll_helper::compute_total_capacity(k, m, num_levels_in),
                           in_levels[num_levels_in] - in_levels[0]};
    out_levels[0] = 0;
    for (std::uint8_t level = 0; level < result.final_num_levels; ++level) {
      const bool is_top = level == result.final_num_levels - 1;
      if (is_top) in_levels[level + 2] = in_levels[level + 1];
      const auto raw_pop = in_levels[level + 1] - in_levels[level];
      if (result.final_num_items <= result.final_capacity ||
          raw_pop < kll_helper::level_capacity(k, result.final_num_levels, level, m)) {
        out_levels[level + 1] = out_levels[level] + raw_pop;
        continue;
      }
      const auto half_adj_pop = raw_pop / 2;
      out_levels[level + 1]   = out_levels[level] + (raw_pop & 1);
      result.final_num_items -= half_adj_pop;
      in_levels[level + 1] -= half_adj_pop;
      if (is_top) {
        ++result.final_num_levels;
        result.final_capacity += kll_helper::level_capacity(k, result.final_num_levels, 0, m);
      }
    }
    return result;
  }

  //! @brief What compress_counts leaves of the levels and the chunk.
  [[nodiscard]] compress_result compressed() const
  {
    levels_type chunk{};
    const auto chunk_num_levels = chunk_levels(chunk_size_, k_, chunk);
    levels_type in_levels{};
    const auto add = [&](const levels_type& levels, std::uint8_t num_levels) {
      for (std::uint8_t level = 0; level < num_levels; ++level) {
        in_levels[level + 1] += levels[level + 1] - levels[level];
      }
    };
    add(retained_.levels, retained_.num_levels);
    add(chunk, chunk_num_levels);
    std::partial_sum(in_levels.begin(), in_levels.end(), in_levels.begin());
    levels_type out_levels{};
    return compress_counts(
      k_, std::max(retained_.num_levels, chunk_num_levels), in_levels, out_levels);
  }

  // Appends the entries of an input that begins at `begin` of the work buffer:
  // min_item and max_item, then its levels that hold items.
  static void add_input(std::vector<input_level>& input_levels,
                        std::uint32_t begin,
                        const levels_type& levels,
                        std::uint8_t num_levels,
                        bool is_level_zero_sorted)
  {
    input_levels.push_back({begin, begin, min_max_level, true});
    for (std::uint8_t level = 0; level < num_levels; ++level) {
      if (levels[level] == levels[level + 1]) continue;
      input_levels.push_back(
        {begin + 2 + levels[level], begin, level, level != 0 || is_level_zero_sorted});
    }
  }

  //! @brief Items this sketch takes in a work buffer: its levels and the
  //! levels its chunk compacts to, each behind their min_item and max_item.
  [[nodiscard]] std::size_t num_input_items() const
  {
    levels_type levels{};
    const auto num_levels = chunk_levels(chunk_size_, k_, levels);
    return retained_.items.size() + (chunk_size_ == 0 ? 0 : 2 + levels[num_levels]);
  }

  // Writes this sketch at `begin` of `workbuf` as inputs of merge_levels: its
  // levels, then the levels its chunk compacts to. `chunk` holds the items of
  // the chunk and is sorted here.
  void add_inputs(::cuda::stream_ref stream,
                  T* chunk,
                  T* workbuf,
                  std::uint32_t begin,
                  std::vector<input_level>& input_levels) const
  {
    if (retained_.items.size() != 0) {
      copy(stream,
           workbuf + begin,
           retained_.items.data(),
           retained_.items.size(),
           cudaMemcpyDeviceToDevice);
      add_input(input_levels,
                begin,
                retained_.levels,
                retained_.num_levels,
                retained_.is_level_zero_sorted);
      begin += static_cast<std::uint32_t>(retained_.items.size());
    }
    if (chunk_size_ == 0) return;
    auto alternate = make_buffer<T>(stream, chunk_size_);
    cub::DoubleBuffer<T> keys(chunk, alternate.data());
    DATASKETCHES_CUDA_TRY(cub::DeviceRadixSort::SortKeys(
      keys, chunk_size_, 0, static_cast<int>(sizeof(T) * 8), env(stream)));
    levels_type levels{};
    const auto num_levels = chunk_levels(chunk_size_, k_, levels);
    add_input(input_levels, begin, levels, num_levels, true);
    DATASKETCHES_CUDA_TRY(cub::DeviceTransform::Transform(
      ::cuda::make_counting_iterator(std::uint64_t{0}),
      workbuf + begin,
      2 + std::size_t{levels[num_levels]},
      chunk_item<T>{
        keys.Current(), chunk_size_, chunk_offsets_, static_cast<std::uint8_t>(num_levels - 1)},
      env(stream)));
  }

  [[nodiscard]] ::cuda::device_buffer<T> copy_chunk(::cuda::stream_ref stream) const
  {
    auto chunk = make_buffer<T>(stream, chunk_size_);
    copy(stream, chunk.data(), chunk_.data(), chunk_size_, cudaMemcpyDeviceToDevice);
    return chunk;
  }

  [[nodiscard]] ::cuda::device_buffer<input_level> to_device(
    ::cuda::stream_ref stream, const std::vector<input_level>& input_levels) const
  {
    auto levels = make_buffer<input_level>(stream, input_levels.size());
    copy(stream, levels.data(), input_levels.data(), levels.size(), cudaMemcpyHostToDevice);
    return levels;
  }

  // Sorts the inputs in `workbuf` by (level, item) and compacts each level at
  // most once as compress_counts decides on the counts.
  [[nodiscard]] retained_items merge_levels(
    ::cuda::stream_ref stream,
    ::cuda::device_buffer<T> workbuf,
    const std::vector<input_level>& input_levels,
    const ::cuda::device_buffer<input_level>& device_levels) const
  {
    const auto size = static_cast<std::uint32_t>(workbuf.size());
    levels_type in_levels{};
    std::uint8_t num_levels_in = 1;
    for (std::size_t i = 0; i < input_levels.size(); ++i) {
      const auto level = input_levels[i].level;
      const auto end   = i + 1 < input_levels.size() ? input_levels[i + 1].begin : size;
      in_levels[level + 1] += end - input_levels[i].begin;
      if (level != min_max_level) num_levels_in = std::max<std::uint8_t>(num_levels_in, level + 1);
    }
    std::partial_sum(in_levels.begin(), in_levels.end(), in_levels.begin());

    auto item_levels      = make_buffer<std::uint8_t>(stream, size);
    auto alternate_levels = make_buffer<std::uint8_t>(stream, size);
    auto alternate        = make_buffer<T>(stream, size);
    DATASKETCHES_CUDA_TRY(cub::DeviceTransform::Transform(
      ::cuda::make_counting_iterator(std::uint32_t{0}),
      item_levels.data(),
      size,
      item_level{device_levels.data(), static_cast<std::uint32_t>(device_levels.size())},
      env(stream)));
    cub::DoubleBuffer<T> items(workbuf.data(), alternate.data());
    cub::DoubleBuffer<std::uint8_t> levels(item_levels.data(), alternate_levels.data());
    DATASKETCHES_CUDA_TRY(cub::DeviceRadixSort::SortPairs(
      items, levels, size, 0, static_cast<int>(sizeof(T) * 8), env(stream)));
    DATASKETCHES_CUDA_TRY(cub::DeviceRadixSort::SortPairs(
      levels, items, size, 0, ::cuda::std::bit_width<unsigned>(min_max_level), env(stream)));
    const T* sorted = items.Current();

    levels_type out_levels{};
    const auto result = compress_counts(k_, num_levels_in, in_levels, out_levels);
    compressed_item<T> item{};
    item.num_levels = result.final_num_levels;
    item.min_item   = sorted + in_levels[min_max_level];
    item.max_item   = sorted + size - 1;
    std::copy_n(out_levels.begin(), item.out_levels.size(), item.out_levels.begin());

    std::vector<::cuda::device_buffer<T>> merged;  // The levels that took items from below.
    const T* first         = sorted;
    std::ptrdiff_t stride  = 1;
    std::uint32_t half_pop = 0;  // Items the level below moves up, from `first` at `stride`.
    for (std::uint8_t level = 0; level < result.final_num_levels; ++level) {
      const auto raw_pop = in_levels[level + 1] - in_levels[level];
      if (half_pop == 0) {
        first  = sorted + in_levels[level];
        stride = 1;
      } else if (raw_pop != 0) {
        merged.push_back(make_buffer<T>(stream, half_pop + raw_pop));
        DATASKETCHES_CUDA_TRY(
          cub::DeviceMerge::MergeKeys(::cuda::make_strided_iterator(first, stride),
                                      std::int64_t{half_pop},
                                      sorted + in_levels[level],
                                      std::int64_t{raw_pop},
                                      merged.back().data(),
                                      ::cuda::std::less<>{},
                                      env(stream)));
        first  = merged.back().data();
        stride = 1;
      }
      item.levels[level] = {first, stride};
      // A compacted level keeps its first item if its count is odd and moves
      // every other item of the rest up.
      const auto out_pop = out_levels[level + 1] - out_levels[level];
      half_pop           = (raw_pop + half_pop - out_pop) / 2;
      if (half_pop != 0) {
        first += (out_pop + ((level_offsets_ >> level) & 1)) * stride;
        stride *= 2;
      }
    }

    auto next = make_buffer<T>(stream, 2 + std::size_t{result.final_num_items});
    DATASKETCHES_CUDA_TRY(
      cub::DeviceTransform::Transform(::cuda::make_counting_iterator(std::uint32_t{0}),
                                      next.data(),
                                      next.size(),
                                      item,
                                      env(stream)));
    return {std::move(next), out_levels, result.final_num_levels, true};
  }

  // The levels and the chunk of this sketch as merge_levels leaves them.
  // `chunk` holds the items of the chunk and is sorted here.
  [[nodiscard]] retained_items compact_chunk(::cuda::stream_ref stream, T* chunk) const
  {
    std::vector<input_level> input_levels;
    auto workbuf = make_buffer<T>(stream, num_input_items());
    add_inputs(stream, chunk, workbuf.data(), 0, input_levels);
    return merge_levels(stream, std::move(workbuf), input_levels, to_device(stream, input_levels));
  }

  // Makes `retained` the retained items of this sketch, whose chunk went into
  // them. The work on `stream` ends first: the buffers of a sketch are freed
  // on the stream of its constructor.
  void install(::cuda::stream_ref stream, retained_items retained)
  {
    stream.sync();
    retained.items.set_stream(allocation_stream_);
    retained_   = std::move(retained);
    chunk_      = make_buffer<T>(allocation_stream_, 0);
    chunk_size_ = 0;
    draw_offsets();
  }

  template <class RandomAccessIt>
  void update(::cuda::stream_ref stream, RandomAccessIt first, RandomAccessIt last)
  {
    const auto distance = last - first;
    if (distance < 0) {
      throw std::invalid_argument("kll_sketch::update requires a non-negative range");
    }
    const auto count = static_cast<std::size_t>(distance);
    if (count == 0) return;
    check_n(n_, count);

    auto selected = make_buffer<std::uint64_t>(stream, 1);
    for (std::size_t offset = 0; offset < count;) {
      const auto size = std::min(count - offset, chunk_items_ - chunk_size_);
      if (chunk_size_ + size > chunk_.size()) {
        auto next = make_buffer<T>(
          stream,
          std::min(chunk_items_,
                   std::max(chunk_size_ + size, tuning::chunk_growth * chunk_.size())));
        copy(stream, next.data(), chunk_.data(), chunk_size_, cudaMemcpyDeviceToDevice);
        next.set_stream(allocation_stream_);
        chunk_.set_stream(stream);  // Freed behind the copy.
        chunk_ = std::move(next);
      }
      DATASKETCHES_CUDA_TRY(cub::DeviceSelect::If(first + offset,
                                                  chunk_.data() + chunk_size_,
                                                  selected.data(),
                                                  static_cast<std::int64_t>(size),
                                                  check_update_item<T>{},
                                                  env(stream)));
      const auto num_selected = read_count(stream, selected);
      chunk_size_ += num_selected;
      n_ += num_selected;
      offset += size;
      draw_offsets();
      if (chunk_size_ == chunk_items_) install(stream, compact_chunk(stream, chunk_.data()));
    }
  }

  template <class OtherMR>
  void merge(::cuda::stream_ref stream, const sketch_impl<T, OtherMR>& other)
  {
    if (other.n_ == 0) return;
    check_n(n_, other.n_);
    // Read before this sketch changes: `other` may be this sketch.
    const auto min_k =
      other.compressed().final_num_levels > 1 ? std::min(min_k_, other.min_k_) : min_k_;
    auto other_chunk = other.copy_chunk(stream);
    const auto begin = static_cast<std::uint32_t>(num_input_items());
    std::vector<input_level> input_levels;
    auto workbuf = make_buffer<T>(stream, begin + other.num_input_items());
    add_inputs(stream, chunk_.data(), workbuf.data(), 0, input_levels);
    other.add_inputs(stream, other_chunk.data(), workbuf.data(), begin, input_levels);
    install(
      stream,
      merge_levels(stream, std::move(workbuf), input_levels, to_device(stream, input_levels)));
    min_k_ = min_k;
    n_ += other.n_;
  }

  // Copies the items of an image to the device as min_item, max_item and the levels.
  static void copy_items(::cuda::stream_ref stream, const compact_image& image, T* destination)
  {
    if (image.n == 1) {
      for (auto* item = destination; item != destination + 3; ++item) {
        copy(stream, item, image.items, 1, cudaMemcpyHostToDevice);
      }
    } else {
      copy(stream, destination, image.items, 2 + image.num_retained, cudaMemcpyHostToDevice);
    }
  }

  // As kll_sketch::check_sorting in datasketches-cpp, for the images in
  // [begin, end) of `items`. Synchronizes `stream`.
  void check_sorting(::cuda::stream_ref stream,
                     const T* items,
                     std::uint32_t begin,
                     std::uint32_t end,
                     const ::cuda::device_buffer<input_level>& device_levels) const
  {
    auto invalid = make_buffer<std::uint64_t>(stream, 1);
    DATASKETCHES_CUDA_TRY(cub::DeviceReduce::TransformReduce(
      ::cuda::make_counting_iterator(begin),
      invalid.data(),
      end - begin,
      ::cuda::std::plus<std::uint64_t>{},
      kll::check_sorting<T>{
        items, device_levels.data(), static_cast<std::uint32_t>(device_levels.size())},
      std::uint64_t{0},
      env(stream)));
    if (read_count(stream, invalid) != 0) {
      throw std::invalid_argument(
        "kll_sketch: invalid image: an item is NaN, out of order or outside min_item and max_item");
    }
  }

  // Merges compact images, as many at once as hold at most a chunk of items.
  void merge(::cuda::stream_ref stream,
             ::cuda::std::span<const ::cuda::std::span<const std::uint8_t>> images)
  {
    std::vector<compact_image> parsed;
    parsed.reserve(images.size());
    for (const auto bytes : images) {
      parsed.push_back(parse_compact<T>(bytes));
    }

    for (auto first = parsed.cbegin(); first != parsed.cend();) {
      const auto begin = static_cast<std::uint32_t>(num_input_items());
      auto size        = std::size_t{begin};
      auto last        = first;
      do {
        size += last->n == 0 ? 0 : 2 + last->num_retained;
      } while (++last != parsed.cend() && size + 2 + last->num_retained <= begin + chunk_items_);

      std::vector<input_level> input_levels;
      auto workbuf = make_buffer<T>(stream, size);
      add_inputs(stream, chunk_.data(), workbuf.data(), 0, input_levels);
      auto n      = n_;
      auto min_k  = min_k_;
      auto offset = begin;
      for (; first != last; ++first) {
        if (first->n == 0) continue;
        check_n(n, first->n);
        copy_items(stream, *first, workbuf.data() + offset);
        add_input(
          input_levels, offset, first->levels(), first->num_levels, first->is_level_zero_sorted);
        n += first->n;
        if (first->num_levels > 1) min_k = std::min(min_k, first->min_k);
        offset += 2 + first->num_retained;
      }
      if (offset == begin) continue;
      const auto device_levels = to_device(stream, input_levels);
      check_sorting(stream, workbuf.data(), begin, offset, device_levels);
      install(stream, merge_levels(stream, std::move(workbuf), input_levels, device_levels));
      n_     = n;
      min_k_ = min_k;
    }
  }

  void load_compact(::cuda::stream_ref stream, const compact_image& image)
  {
    if (image.n == 0) return;
    retained_items retained{make_buffer<T>(stream, 2 + std::size_t{image.num_retained}),
                            image.levels(),
                            image.num_levels,
                            image.is_level_zero_sorted};
    std::vector<input_level> input_levels;
    add_input(input_levels, 0, retained.levels, retained.num_levels, retained.is_level_zero_sorted);
    copy_items(stream, image, retained.items.data());
    check_sorting(stream,
                  retained.items.data(),
                  0,
                  static_cast<std::uint32_t>(retained.items.size()),
                  to_device(stream, input_levels));
    retained_ = std::move(retained);
    n_        = image.n;
    min_k_    = image.min_k;
  }

  [[nodiscard]] std::vector<std::uint8_t> serialize_compact(::cuda::stream_ref stream) const
  {
    if (chunk_size_ == 0) return serialize_compact(stream, retained_);
    auto chunk = copy_chunk(stream);
    return serialize_compact(stream, compact_chunk(stream, chunk.data()));
  }

  [[nodiscard]] std::vector<std::uint8_t> serialize_compact(::cuda::stream_ref stream,
                                                            const retained_items& retained) const
  {
    const bool is_empty       = n_ == 0;
    const bool is_single_item = n_ == 1;
    const bool is_short       = is_empty || is_single_item;
    const auto items_offset =
      is_short ? data_start_single_item : data_start + retained.num_levels * sizeof(std::uint32_t);
    // The single-item form holds the item alone, which is behind min_item and max_item.
    const std::size_t first = is_single_item ? 2 : 0;

    std::vector<std::uint8_t> bytes(items_offset + (retained.items.size() - first) * sizeof(T), 0);
    bytes[0] = is_short ? preamble_ints_short : preamble_ints_full;
    bytes[1] = is_single_item ? serial_version_2 : serial_version_1;
    bytes[2] = family;
    bytes[3] = (is_empty ? flag_is_empty : 0) |
               (retained.is_level_zero_sorted ? flag_is_level_zero_sorted : 0) |
               (is_single_item ? flag_is_single_item : 0);
    write_at(bytes, 4, k_);
    bytes[6] = m;
    if (!is_short) {
      write_at(bytes, 8, n_);
      write_at(bytes, 16, min_k_);
      bytes[18] = retained.num_levels;
      // A level starts where the levels below it end; the last one ends at the capacity.
      const auto begin =
        ::datasketches::kll_helper::compute_total_capacity(k_, m, retained.num_levels) -
        retained.levels[retained.num_levels];
      for (std::uint8_t level = 0; level < retained.num_levels; ++level) {
        write_at(bytes, data_start + level * sizeof(std::uint32_t), begin + retained.levels[level]);
      }
    }
    copy(stream,
         bytes.data() + items_offset,
         retained.items.data() + first,
         (retained.items.size() - first) * sizeof(T),
         cudaMemcpyDeviceToHost);
    stream.sync();
    return bytes;
  }
};

}  // namespace datasketches::cuda::detail::kll
