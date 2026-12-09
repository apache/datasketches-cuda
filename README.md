<!--
    Licensed to the Apache Software Foundation (ASF) under one
    or more contributor license agreements.  See the NOTICE file
    distributed with this work for additional information
    regarding copyright ownership.  The ASF licenses this file
    to you under the Apache License, Version 2.0 (the
    "License"); you may not use this file except in compliance
    with the License.  You may obtain a copy of the License at

      http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing,
    software distributed under the License is distributed on an
    "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
    KIND, either express or implied.  See the License for the
    specific language governing permissions and limitations
    under the License.
-->

# Apache® DataSketches™ Core CUDA Library Component

> **Note:** This project is experimental and under active development. APIs and
> behavior may change without notice.

This is the core CUDA component of the DataSketches library.  It contains sketching algorithms that can be accessed directly from user applications.

Note that we have parallel core library components for Java, C++, Python, GO, and Rush implementations of many of the same sketch algorithms:

- [datasketches-java](https://github.com/apache/datasketches-java)
- [datasketches-cpp](https://github.com/apache/datasketches-cpp)
- [datasketches-python](https://github.com/apache/datasketches-python)
- [datasketches-go](https://github.com/apache/datasketches-go)
- [datasketches-rust](https://github.com/apache/datasketches-rust)

Please visit the main [DataSketches website](https://datasketches.apache.org) for more information.

If you are interested in making contributions to this site, please see our [Community](https://datasketches.apache.org/docs/Community/) page for how to contact us.

## Scope

This is a header-only INTERFACE library. It implements HyperLogLog with the
`HLL_8` target type, an initial GPU Theta sketch with union, intersection,
and A-not-B, and a KLL quantile sketch. HLL images, ordered, uncompressed
compact Theta v3 images, and compact KLL images are compatible with
`datasketches-cpp`. Other sketch families and variants remain on the roadmap
(see [Known Issues](#known-issues)).

HLL example:

```cpp
#include <cuda/devices>
#include <cuda/memory_pool>
#include <cuda/stream>
#include <datasketches/cuda/hll.hpp>

cuda::stream stream{cuda::devices[0]};
auto mr = cuda::device_default_memory_pool(cuda::devices[0]);

datasketches::cuda::hll_sketch<std::uint64_t> sketch(stream, mr, /*lgK=*/12);
sketch.update(stream, dev_keys.begin(), dev_keys.end());
double estimate = sketch.get_estimate(stream);

auto bytes = sketch.serialize_compact(stream);    // GPU -> CPU wire format
auto cpu   = datasketches::hll_sketch::deserialize(bytes.data(), bytes.size());
```

`hll_sketch` is a thin handle around `detail::hll::sketch_impl`, which in turn
owns a `cuda::experimental::cuco::hyperloglog` parameterized by a
`detail::hll::policy` (matching hash, bit-slicing, and seed). Construction and
CUDA-touching member functions take an explicit `cuda::stream_ref` as the first
argument; construction and deserialization also require an explicit device
memory resource. Streams used with `update_async` or `merge_async` must be
synchronized or otherwise ordered before the sketch is destroyed.

Theta example:

```cpp
#include <datasketches/cuda/theta.hpp>

datasketches::cuda::theta_sketch<std::uint64_t> a(stream, mr, /*lg_k=*/12);
datasketches::cuda::theta_sketch<std::uint64_t> b(stream, mr, /*lg_k=*/12);
a.update(stream, dev_a.begin(), dev_a.end());
b.update(stream, dev_b.begin(), dev_b.end());

a.intersect(stream, b);
double estimate = a.get_estimate();

auto bytes = a.serialize_compact(stream);
auto cpu = datasketches::compact_theta_sketch::deserialize(
  bytes.data(), bytes.size());
```

`theta_sketch` keeps ordered hashes in device memory. Each update chunk runs a
kernel that hashes, screens against theta, drops nearby duplicates, and
compacts the survivors, then folds them in with CUB radix sort, unique, and
merge. Updates are split so theta tightens partway through a large batch and
the survivors of one pass fit a budget of `max(2^22, 16*k)` hashes, bounding
scratch memory independently of the batch size. Batch and set operations
synchronize because result counts size later allocations, so prefer fewer,
larger updates over many small ones.

KLL example:

```cpp
#include <datasketches/cuda/kll.hpp>

datasketches::cuda::kll_sketch<double> sketch(stream, mr, /*k=*/200);
sketch.update(stream, dev_items.begin(), dev_items.end());

auto bytes = sketch.serialize_compact(stream);
auto cpu   = datasketches::kll_sketch<double>::deserialize(bytes.data(), bytes.size());
double median = cpu.get_quantile(0.5);
```

`kll_sketch` keeps the retained items on the device. `update` appends a batch
to a chunk of up to 64 MiB of items. A full chunk, and any chunk before a merge
or a serialization, is sorted with CUB radix sort and compacted as a whole,
bounding scratch memory independently of the batch size. A merge concatenates
the levels of its inputs, sorts them by level and item with two radix sorts,
and compacts each level at most once; `merge_serialized` merges compact images
that way, a chunk of items at a time.
Compaction draws random bits, so the bytes of two sketches of the same items
differ once the sketch has compacted, as with two `datasketches-cpp` sketches.

## Build & Runtime Dependencies

Required:

- CMake >= 3.30
- A C++17-capable host compiler (GCC 13.2+ verified; older GCC may work if it accepts C++17 and is supported by the CUDA toolkit)
- CUDA Toolkit >= 12.0 (12.4 verified)
- An NVIDIA GPU supported by the active CUDA Toolkit (configured via
  `CMAKE_CUDA_ARCHITECTURES`; defaults to `native`). Theta requires compute
  capability 7.0 or newer because its screen kernel uses warp match intrinsics.

Fetched automatically via CPM at configure time (no manual install required):

- [NVIDIA/cccl](https://github.com/NVIDIA/cccl) — pinned to commit `084c5e6673faff38b8d2785982c01be055025b29` on the CCCL `3.6.0` release branch. This should move to the CCCL `3.6.0` release once it is tagged.
- [apache/datasketches-cpp](https://github.com/apache/datasketches-cpp) `5.3.0` (fall-back if `find_package(DataSketches 5.0.0 CONFIG)` does not locate a system install)
- [Catch2](https://github.com/catchorg/Catch2) `3.5.3` (test-only)
- [NVIDIA/nvbench](https://github.com/NVIDIA/nvbench) (benchmark-only, fetched when `BUILD_BENCHMARKS=ON`)

## Compilation and Test

Standard CMake workflow:

```bash
cmake -B build
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Common options:

- `-DBUILD_TESTS=OFF` to skip building tests (defaults to `ON` at top level, `OFF` when consumed via `add_subdirectory`/CPM)
- `-DBUILD_BENCHMARKS=ON` to build the nvbench benchmarks (defaults to `OFF`; binaries land in `build/benchmarks`)
- `-DCMAKE_CUDA_ARCHITECTURES=<arch>` to target a specific GPU (e.g. `80` for A100; defaults to `native`)
- `-DCPM_CCCL_SOURCE=/path/to/local/cccl` to point CPM at a local CCCL checkout instead of fetching

Optional developer targets (added at top-level configure when `clang-format` is on `PATH`):

```bash
cmake --build build --target format        # format the tree in place
cmake --build build --target format-check  # dry-run, non-zero on diff
```

A `.pre-commit-config.yaml` is also provided for automatic formatting of
staged files on `git commit`. Install once with `pre-commit install`.

## Consuming the library

Either `add_subdirectory` / CPM:

```cmake
add_subdirectory(path/to/datasketches-cuda)
target_link_libraries(my_target PRIVATE datasketches::cuda)
```

Or `find_package` after installing:

```cmake
find_package(datasketches_cuda CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE datasketches::cuda)
```

The installed package config propagates CUDAToolkit, CCCL, and
datasketches-cpp through `find_dependency`. These dependencies are not bundled
or installed by `datasketches_cuda`, so downstream `find_package` consumers
must make them discoverable through `CMAKE_PREFIX_PATH` or the normal CMake
package search paths. Consumption via `add_subdirectory` or CPM works without
additional dependency setup.

## Known Issues

- **HLL_8 only.** `HLL_4` and `HLL_6` packing are not yet implemented; constructing with those throws `std::invalid_argument`. `AuxHashMap` (the HLL_4 exception table) is also pending.
- **Initial Theta surface.** Theta currently accepts primitive numeric keys,
  byte-range keys (`cuda::std::span<const cuda::std::byte>`, for strings and
  raw bytes), and ordered, uncompressed compact-v3 images. Unordered or
  update-sketch images, compressed v4, and legacy wire versions are pending.
  Imported images must fit the destination's `2^lg_k` entries: trim a CPU update
  sketch before compacting it, or use a larger destination `lg_k`. Sampling
  probabilities below `2^-63` are rejected because their hash threshold rounds
  to zero.
- **Initial KLL surface.** KLL takes `float`, `double`, and `std::int64_t`
  items. Rank and quantile queries are not on the GPU sketch; read them from
  the image with `datasketches-cpp`.
- **No LIST / SET deserialization.** The wire format's small-cardinality modes are rejected at parse. Sketches must already be in HLL mode.
- **Round-trip diverges on `FLAGS` (oooFlag) and `hipAccum`.** GPU output always sets `oooFlag=1` (pins CPU side to the Composite estimator) and `hipAccum=0` (no HIP tracking on parallel atomic update). All other bytes round-trip exactly.
- **CCCL is pinned to an untagged commit.** Until upstream tags CCCL `3.6.0`, `cmake/thirdparty/get_cccl.cmake` uses `CPMFindPackage` with version `3.6.0` and a pinned CCCL release-branch commit. An installed CCCL that reports version `3.6.0` is used instead and must provide cudax; an explicit `CPM_CCCL_SOURCE` override stays available for development.
- **GPU runtime validation.** CI compiles the test binaries across the supported
  build matrix and runs them on a GPU using the latest configuration. Run
  `ctest --test-dir build --output-on-failure` on a host with a supported GPU
  to validate runtime behavior and CPU/GPU parity locally.
