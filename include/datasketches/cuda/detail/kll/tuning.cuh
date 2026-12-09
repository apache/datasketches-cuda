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

#include <cuda/std/cstddef>

namespace datasketches::cuda::detail::kll {

struct tuning {
  // The most bytes of items sorted at once: a chunk of the items of an update or
  // of the images of a merge. Bounds the memory a sketch holds and the scratch
  // memory of the sort independently of the input size and the item type.
  static constexpr ::cuda::std::size_t chunk_bytes = ::cuda::std::size_t{1} << 26;
  // The chunk buffer grows by this factor, so a small sketch holds little memory.
  static constexpr ::cuda::std::size_t chunk_growth = 2;
};

}  // namespace datasketches::cuda::detail::kll
