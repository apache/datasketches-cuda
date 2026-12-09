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

namespace datasketches::cuda {

template <class T, class MR>
kll_sketch<T, MR>::kll_sketch(::cuda::stream_ref stream, MR mr, std::uint16_t k)
  : impl_(stream, std::move(mr), k)
{
}

template <class T, class MR>
kll_sketch<T, MR>::kll_sketch(kll_sketch&& other) : impl_(other.impl_.release())
{
}

template <class T, class MR>
kll_sketch<T, MR>& kll_sketch<T, MR>::operator=(kll_sketch&& other)
{
  impl_ = other.impl_.release();
  return *this;
}

template <class T, class MR>
template <class RandomAccessIt>
void kll_sketch<T, MR>::update(::cuda::stream_ref stream, RandomAccessIt first, RandomAccessIt last)
{
  impl_.update(stream, first, last);
}

template <class T, class MR>
template <class OtherMR>
void kll_sketch<T, MR>::merge(::cuda::stream_ref stream, const kll_sketch<T, OtherMR>& other)
{
  impl_.merge(stream, other.impl_);
}

template <class T, class MR>
bool kll_sketch<T, MR>::is_empty() const noexcept
{
  return impl_.n_ == 0;
}

template <class T, class MR>
bool kll_sketch<T, MR>::is_estimation_mode() const noexcept
{
  return impl_.compressed().final_num_levels > 1;
}

template <class T, class MR>
std::uint16_t kll_sketch<T, MR>::get_k() const noexcept
{
  return impl_.k_;
}

template <class T, class MR>
std::uint64_t kll_sketch<T, MR>::get_n() const noexcept
{
  return impl_.n_;
}

template <class T, class MR>
std::uint32_t kll_sketch<T, MR>::get_num_retained() const noexcept
{
  return impl_.compressed().final_num_items;
}

template <class T, class MR>
std::vector<std::uint8_t> kll_sketch<T, MR>::serialize_compact(::cuda::stream_ref stream) const
{
  return impl_.serialize_compact(stream);
}

template <class T, class MR>
kll_sketch<T, MR> kll_sketch<T, MR>::deserialize(::cuda::stream_ref stream,
                                                 ::cuda::std::span<const std::uint8_t> bytes,
                                                 MR mr)
{
  stream.sync();
  const auto image = detail::kll::parse_compact<T>(bytes);
  kll_sketch sketch(stream, std::move(mr), image.k);
  sketch.impl_.load_compact(stream, image);
  return sketch;
}

template <class T, class MR>
kll_sketch<T, MR> kll_sketch<T, MR>::merge_serialized(
  ::cuda::stream_ref stream,
  ::cuda::std::span<const ::cuda::std::span<const std::uint8_t>> images,
  MR mr,
  std::uint16_t k)
{
  stream.sync();
  kll_sketch sketch(stream, std::move(mr), k);
  sketch.impl_.merge(stream, images);
  return sketch;
}

}  // namespace datasketches::cuda
