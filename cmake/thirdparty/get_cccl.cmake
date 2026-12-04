# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

# NVIDIA/cccl provides CCCL (which includes cudax). CCCL 3.6.0 is not tagged
# yet, so pin a commit of its release branch. An installed CCCL that reports
# version 3.6.0 is used instead of the pinned commit and must provide cudax.
#
# TODO(find_package): once NVIDIA/cccl tags CCCL 3.6.0, replace the commit pin
# with that release version, e.g.:
#
#   find_package(CCCL X.Y.Z CONFIG QUIET COMPONENTS cudax)
#   if(CCCL_FOUND)
#     message(STATUS "datasketches_cuda: using installed CCCL ${CCCL_VERSION}")
#     return()
#   endif()
#   message(STATUS "datasketches_cuda: CCCL >= X.Y.Z not found -- fetching via CPM")
#
# CCCL_ENABLE_UNSTABLE must stay ON: cccl/CMakeLists.txt gates CCCL_ENABLE_CUDAX
# behind it, and hll/include/hll_sketch.hpp uses cuda::experimental::cuco::hyperloglog.
#
# Developer override: -DCPM_CCCL_SOURCE=/path/to/local/cccl (CPM-native).
if(NOT COMMAND CPMFindPackage)
  include(${CMAKE_CURRENT_LIST_DIR}/../get_cpm.cmake)
endif()

function(find_and_configure_cccl)
  set(_cccl_version 3.6.0)
  set(_cccl_tag 084c5e6673faff38b8d2785982c01be055025b29)
  message(WARNING
    "datasketches_cuda: using untagged CCCL@${_cccl_tag} as version ${_cccl_version} "
    "(TODO switch to the CCCL ${_cccl_version} release once it is tagged)")
  CPMFindPackage(
    NAME CCCL
    VERSION ${_cccl_version}
    GITHUB_REPOSITORY NVIDIA/cccl
    GIT_TAG ${_cccl_tag}
    GIT_SHALLOW FALSE
    FIND_PACKAGE_ARGUMENTS "EXACT CONFIG COMPONENTS cudax"
    OPTIONS
      "CCCL_ENABLE_TESTING OFF"
      "CCCL_ENABLE_EXAMPLES OFF"
      "CCCL_ENABLE_BENCHMARKS OFF"
      "CCCL_ENABLE_UNSTABLE ON"
  )
endfunction()

find_and_configure_cccl()
