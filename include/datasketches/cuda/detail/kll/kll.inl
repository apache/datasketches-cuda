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
kll_sketch<T, MR>::kll_sketch(::cuda::stream_ref, MR mr, std::uint16_t k) : impl_(std::move(mr), k)
{
}

template <class T, class MR>
kll_sketch<T, MR>::kll_sketch(detail::kll::sketch_impl<T, MR> impl) : impl_(std::move(impl))
{
}

template <class T, class MR>
template <class RandomAccessIt>
void kll_sketch<T, MR>::update(::cuda::stream_ref stream, RandomAccessIt first, RandomAccessIt last)
{
  impl_.update(stream, first, last);
}

template <class T, class MR>
template <class OtherMR>
void kll_sketch<T, MR>::merge(::cuda::stream_ref, const kll_sketch<T, OtherMR>& other)
{
  impl_.merge(other.impl_);
}

template <class T, class MR>
bool kll_sketch<T, MR>::is_empty() const noexcept
{
  return impl_.sketch_.is_empty();
}

template <class T, class MR>
bool kll_sketch<T, MR>::is_estimation_mode() const noexcept
{
  return impl_.sketch_.is_estimation_mode();
}

template <class T, class MR>
std::uint16_t kll_sketch<T, MR>::get_k() const noexcept
{
  return impl_.sketch_.get_k();
}

template <class T, class MR>
std::uint64_t kll_sketch<T, MR>::get_n() const noexcept
{
  return impl_.sketch_.get_n();
}

template <class T, class MR>
std::uint32_t kll_sketch<T, MR>::get_num_retained() const noexcept
{
  return impl_.sketch_.get_num_retained();
}

template <class T, class MR>
std::vector<std::uint8_t> kll_sketch<T, MR>::serialize_compact(::cuda::stream_ref) const
{
  return impl_.serialize_compact();
}

template <class T, class MR>
kll_sketch<T, MR> kll_sketch<T, MR>::deserialize(::cuda::stream_ref stream,
                                                 ::cuda::std::span<const std::uint8_t> bytes,
                                                 MR mr)
{
  stream.sync();
  return kll_sketch(detail::kll::sketch_impl<T, MR>::deserialize(bytes, std::move(mr)));
}

}  // namespace datasketches::cuda
