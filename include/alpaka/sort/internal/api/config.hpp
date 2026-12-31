/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

// Vendor sort backend availability, derived like the BLAS/FFT modules from the CMake-provided dependency
// definitions, the active language mode and vendor header presence. This header never includes a vendor header.

#if defined(ALPAKA_LANG_CUDA) && ALPAKA_LANG_CUDA
#    define ALPAKAV_SORT_THIS_TU_LANG_CUDA 1
#else
#    define ALPAKAV_SORT_THIS_TU_LANG_CUDA 0
#endif

#if ALPAKAV_SORT_THRUST_OMP && (!ALPAKAV_SORT_THRUST_CUDA || ALPAKAV_SORT_THIS_TU_LANG_CUDA)                          \
    && __has_include(<thrust/sort.h>)
#    define ALPAKAV_HAS_SORT_THRUST_OMP 1
#else
#    define ALPAKAV_HAS_SORT_THRUST_OMP 0
#endif

#if ALPAKAV_SORT_THRUST_TBB && !ALPAKAV_SORT_THRUST_CUDA && __has_include(<thrust/sort.h>)
#    define ALPAKAV_HAS_SORT_THRUST_TBB 1
#else
#    define ALPAKAV_HAS_SORT_THRUST_TBB 0
#endif

#if ALPAKAV_SORT_THRUST_CUDA && ALPAKAV_SORT_THIS_TU_LANG_CUDA && ALPAKAV_DEP_THRUST && __has_include(<thrust/sort.h>)
#    define ALPAKAV_HAS_SORT_THRUST_CUDA 1
#else
#    define ALPAKAV_HAS_SORT_THRUST_CUDA 0
#endif

#if ALPAKA_LANG_HIP && ALPAKAV_SORT_ROCTHRUST && __has_include(<thrust/sort.h>)
#    define ALPAKAV_HAS_SORT_ROCTHRUST 1
#else
#    define ALPAKAV_HAS_SORT_ROCTHRUST 0
#endif

#if ALPAKA_LANG_ONEAPI && ALPAKAV_SORT_ONEDPL && __has_include(<oneapi/dpl/algorithm>)
#    define ALPAKAV_HAS_SORT_ONEDPL 1
#else
#    define ALPAKAV_HAS_SORT_ONEDPL 0
#endif
