/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <alpaka/alpaka.hpp>

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "alpaka/sort.hpp"

#if defined(ALPAKA_LANG_ONEAPI) && ALPAKA_LANG_ONEAPI
#    include <sycl/sycl.hpp>
#endif

namespace alpakaVendor::test
{
    template<typename T_Api>
    consteval bool isSortBackendEnabledForApi()
    {
        using Api = std::remove_cvref_t<T_Api>;
        if constexpr(std::same_as<Api, alpaka::api::Host>)
            return true; // the standard-library serial backend is always available
        else if constexpr(std::same_as<Api, alpaka::api::Cuda>)
            return ALPAKAV_HAS_SORT_THRUST_CUDA != 0;
        else if constexpr(std::same_as<Api, alpaka::api::Hip>)
            return ALPAKAV_HAS_SORT_ROCTHRUST != 0;
        else if constexpr(std::same_as<Api, alpaka::api::OneApi>)
            return ALPAKAV_HAS_SORT_ONEDPL != 0;
        else
            return false;
    }

    template<alpaka::concepts::Api T_Api, alpaka::concepts::DeviceKind T_DeviceKind>
    consteval bool isSortBackendEnabledForDevice(alpaka::onHost::Device<T_Api, T_DeviceKind> const&)
    {
        return isSortBackendEnabledForApi<T_Api>();
    }

    /** Whether the sorting module has a backend for the given device API and executor.
     *
     * Host devices always provide the serial backend. The OpenMP and TBB executors depend on the corresponding
     * Thrust host backend, while device APIs depend on their vendor sorting backend. ``AnyExecutor`` is not
     * resolved here because the default executor is resolved from the queue device by the API before dispatch;
     * callers resolve the default executor first and pass it to this helper.
     */
    template<alpaka::concepts::Api T_Api, alpaka::concepts::DeviceKind T_DeviceKind, alpaka::concepts::Executor T_Exec>
    consteval bool isSortBackendEnabledFor(alpaka::onHost::Device<T_Api, T_DeviceKind> const&, T_Exec const&)
    {
        using Api = std::remove_cvref_t<T_Api>;
        using Exec = std::remove_cvref_t<T_Exec>;
        if constexpr(std::same_as<Api, alpaka::api::Host>)
        {
            if constexpr(std::same_as<Exec, alpaka::exec::CpuSerial>)
                return true;
            else if constexpr(std::same_as<Exec, alpaka::exec::CpuOmpBlocks>)
                return ALPAKAV_HAS_SORT_THRUST_OMP != 0;
            else if constexpr(std::same_as<Exec, alpaka::exec::CpuTbbBlocks>)
                return ALPAKAV_HAS_SORT_THRUST_TBB != 0;
            else
                return true; // AnyExecutor is resolved by the library before dispatch
        }
        else
            return isSortBackendEnabledForApi<Api>();
    }
} // namespace alpakaVendor::test

namespace alpakaVendor::test::sort
{
    constexpr std::array<size_t, 13> SortSizes = {0, 1, 2, 3, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025};
    constexpr size_t LargeSeededSize = 65537;
    constexpr size_t VeryLargeSeededSize = 1'048'579;

    enum class Distribution
    {
        Ascending,
        Descending,
        AllEqual,
        DuplicateHeavy,
        AlternatingExtremes,
        RandomSeeded,
        NearlySorted
    };

    constexpr std::array<Distribution, 7> AllDistributions
        = {Distribution::Ascending,
           Distribution::Descending,
           Distribution::AllEqual,
           Distribution::DuplicateHeavy,
           Distribution::AlternatingExtremes,
           Distribution::RandomSeeded,
           Distribution::NearlySorted};

    template<typename T>
    std::vector<T> makeData(Distribution distribution, size_t count, uint64_t seed = 0x5EED'1234u)
    {
        std::vector<T> values(count);
        std::mt19937_64 rng(seed);
        switch(distribution)
        {
        case Distribution::Ascending:
            for(size_t i = 0u; i < count; ++i)
                values[i] = static_cast<T>(i);
            break;
        case Distribution::Descending:
            for(size_t i = 0u; i < count; ++i)
                values[i] = static_cast<T>(count - i);
            break;
        case Distribution::AllEqual:
            for(size_t i = 0u; i < count; ++i)
                values[i] = static_cast<T>(42);
            break;
        case Distribution::DuplicateHeavy:
            for(size_t i = 0u; i < count; ++i)
                values[i] = static_cast<T>(rng() % 5u);
            break;
        case Distribution::AlternatingExtremes:
            for(size_t i = 0u; i < count; ++i)
            {
                if constexpr(std::is_floating_point_v<T>)
                    values[i] = (i % 2u == 0u) ? static_cast<T>(-1.0e6) : static_cast<T>(1.0e6);
                else
                    values[i] = (i % 2u == 0u) ? std::numeric_limits<T>::lowest() : std::numeric_limits<T>::max();
            }
            break;
        case Distribution::RandomSeeded:
            for(size_t i = 0u; i < count; ++i)
                values[i] = static_cast<T>(rng());
            break;
        case Distribution::NearlySorted:
            for(size_t i = 0u; i < count; ++i)
                values[i] = static_cast<T>(i);
            for(size_t i = 1u; i + 1u < count; i += 97u)
                std::swap(values[i], values[i + 1u]);
            if(count > 3u)
                std::swap(values[0], values[count - 1u]);
            break;
        }
        return values;
    }

    struct RecordKey
    {
        uint32_t tag = 0u;
        int16_t payload = 0;
    };

    struct RecordTagLess
    {
        ALPAKA_FN_HOST_ACC bool operator()(RecordKey const& a, RecordKey const& b) const
        {
            if(a.tag != b.tag)
                return a.tag < b.tag;
            return a.payload < b.payload;
        }
    };

    struct RecordPayloadLess
    {
        ALPAKA_FN_HOST_ACC bool operator()(RecordKey const& a, RecordKey const& b) const
        {
            if(a.payload != b.payload)
                return a.payload < b.payload;
            return a.tag < b.tag;
        }
    };

    /** Device-safe NaN-last ascending comparator: all NaNs are equivalent and sort after all numbers. */
    struct NaNLastLess
    {
        template<typename T>
        ALPAKA_FN_HOST_ACC bool operator()(T const& a, T const& b) const
        {
            bool const aNaN = a != a;
            bool const bNaN = b != b;
            if(aNaN || bNaN)
                return !aNaN && bNaN;
            return a < b;
        }
    };

    /** Device-safe NaN-last descending comparator: all NaNs are equivalent and sort after all numbers. */
    struct NaNLastGreater
    {
        template<typename T>
        ALPAKA_FN_HOST_ACC bool operator()(T const& a, T const& b) const
        {
            bool const aNaN = a != a;
            bool const bNaN = b != b;
            if(aNaN || bNaN)
                return !aNaN && bNaN;
            return a > b;
        }
    };

    /** Custom bucket order comparator: order by bucket 2, then 0, then 1, then by value. */
    struct BucketOrderLess
    {
        ALPAKA_FN_HOST_ACC static constexpr int bucket(int value)
        {
            int remainder = value % 3;
            if(remainder < 0)
                remainder += 3;
            return remainder == 2 ? 0 : remainder == 0 ? 1 : 2;
        }

        ALPAKA_FN_HOST_ACC bool operator()(int a, int b) const
        {
            int const bucketA = bucket(a);
            int const bucketB = bucket(b);
            if(bucketA != bucketB)
                return bucketA < bucketB;
            return a < b;
        }
    };

    template<typename T_View>
    using ViewElement_t = std::remove_cv_t<alpaka::GetValueType_t<std::remove_cvref_t<T_View>>>;

    /** Independent logical element offsets (in elements) computed directly from extents and byte pitches. */
    template<typename T_View>
    std::vector<size_t> logicalOffsets(T_View const& view)
    {
        constexpr size_t rank = std::remove_cvref_t<T_View>::dim();
        using Element = ViewElement_t<T_View>;
        auto extentsVec = alpaka::onHost::getExtents(view);
        auto pitchesVec = alpaka::onHost::getPitches(view);
        size_t count = 1u;
        for(size_t d = 0u; d < rank; ++d)
            count *= static_cast<size_t>(extentsVec[d]);
        std::vector<size_t> offsets;
        offsets.reserve(count);
        for(size_t flat = 0u; flat < count; ++flat)
        {
            size_t remaining = flat;
            size_t offset = 0u;
            for(size_t d = rank; d-- > 0u;)
            {
                size_t const extent = static_cast<size_t>(extentsVec[d]);
                if(extent == 1u)
                    continue;
                size_t const coordinate = remaining % extent;
                remaining /= extent;
                offset += coordinate * (static_cast<size_t>(pitchesVec[d]) / sizeof(Element));
            }
            offsets.push_back(offset);
        }
        return offsets;
    }

    template<typename T_View>
    std::vector<ViewElement_t<T_View>> readLogical(T_View const& view)
    {
        using Element = ViewElement_t<T_View>;
        auto const* base = view.data();
        std::vector<Element> values;
        auto offsets = logicalOffsets(view);
        values.reserve(offsets.size());
        for(auto offset : offsets)
            values.push_back(base[offset]);
        return values;
    }

    template<typename T_View>
    void writeLogical(T_View& view, std::vector<ViewElement_t<T_View>> const& values)
    {
        auto* base = view.data();
        auto offsets = logicalOffsets(view);
        REQUIRE(offsets.size() == values.size());
        for(size_t i = 0u; i < offsets.size(); ++i)
            base[offsets[i]] = values[i];
    }

    /** Independent per-slice logical offsets for an axis; slices enumerate non-axis coordinates row-major. */
    template<unsigned T_Axis, typename T_View>
    std::vector<std::vector<size_t>> logicalSliceOffsets(T_View const& view)
    {
        constexpr size_t rank = std::remove_cvref_t<T_View>::dim();
        using Element = ViewElement_t<T_View>;
        auto extentsVec = alpaka::onHost::getExtents(view);
        auto pitchesVec = alpaka::onHost::getPitches(view);
        size_t sliceCount = 1u;
        for(size_t d = 0u; d < rank; ++d)
        {
            if(d != T_Axis)
                sliceCount *= static_cast<size_t>(extentsVec[d]);
        }
        size_t const sliceLength = static_cast<size_t>(extentsVec[T_Axis]);
        std::vector<std::vector<size_t>> slices(sliceCount);
        for(size_t slice = 0u; slice < sliceCount; ++slice)
        {
            size_t remaining = slice;
            size_t baseOffset = 0u;
            for(size_t d = rank; d-- > 0u;)
            {
                if(d == T_Axis)
                    continue;
                size_t const extent = static_cast<size_t>(extentsVec[d]);
                if(extent == 1u)
                    continue;
                size_t const coordinate = remaining % extent;
                remaining /= extent;
                baseOffset += coordinate * (static_cast<size_t>(pitchesVec[d]) / sizeof(Element));
            }
            slices[slice].reserve(sliceLength);
            size_t const axisPitch = static_cast<size_t>(pitchesVec[T_Axis]) / sizeof(Element);
            for(size_t k = 0u; k < sliceLength; ++k)
                slices[slice].push_back(baseOffset + k * axisPitch);
        }
        return slices;
    }

    /** Allocate a 1D device buffer with at least one element so empty logical views still have a valid pointer. */
    template<typename T, typename T_Device>
    [[nodiscard]] inline auto allocDeviceCount(T_Device const& device, size_t count)
    {
        return alpaka::onHost::alloc<T>(device, alpaka::Vec<size_t, 1u>{count == 0u ? 1u : count});
    }

    /** Whether the device supports double precision sorting; oneAPI devices are queried for the fp64 aspect. */
    template<typename T_Device>
    inline bool deviceSupportsDouble(T_Device const& device)
    {
#if defined(ALPAKA_LANG_ONEAPI) && ALPAKA_LANG_ONEAPI
        using Api = std::remove_cvref_t<decltype(alpaka::getApi(device))>;
        if constexpr(std::same_as<Api, alpaka::api::OneApi>)
        {
            if(device.getNativeHandle().first.template get_info<sycl::info::device::double_fp_config>().size() != 0)
                return true;
            // Uses WARN instead of alpaka's SUCCEED+return because the same TEST_CASE also covers other types.
            WARN(
                "Skipping double-precision (fp64) sort cases: OneApi device "
                << alpaka::onHost::getName(device)
                << " does not support double precision (fp64). For Intel Arc GPUs, enable fp64 emulation with "
                   "`IGC_EnableDPEmulation=1 OverrideDefaultFP64Settings=1` (compile device code with `-O0` to "
                   "avoid an IGC double comparison miscompile).");
            return false;
        }
        else
        {
            (void) device;
            return true;
        }
#else
        (void) device;
        return true;
#endif
    }

    /** Host-to-device copy into a 1D device buffer, completed before returning.
     *
     * Callers often pass temporary vectors and the host staging pointer would otherwise dangle while an asynchronous
     * queue (for example SYCL) is still copying. Waiting here keeps the staging storage alive for the copy.
     */
    template<typename T_Queue, typename T_HostDevice, typename T_Buffer, typename T>
    void uploadToDevice(T_Queue& queue, T_HostDevice const& hostDevice, T_Buffer& buffer, std::vector<T> const& values)
    {
        if(values.empty())
            return;
        using Vec1 = alpaka::Vec<size_t, 1u>;
        auto hostView = alpaka::makeView(hostDevice, const_cast<T*>(values.data()), Vec1{values.size()});
        auto deviceView = alpaka::makeView(buffer);
        alpaka::onHost::memcpy(queue, deviceView, hostView);
        alpaka::onHost::wait(queue);
    }

    /** Queue-ordered device-to-host copy from a 1D device buffer; waits on the queue before returning. */
    template<typename T, typename T_Queue, typename T_HostDevice, typename T_Buffer>
    std::vector<T> downloadFromDevice(T_Queue& queue, T_HostDevice const& hostDevice, T_Buffer& buffer, size_t count)
    {
        if(count == 0u)
            return {};
        using Vec1 = alpaka::Vec<size_t, 1u>;
        std::vector<T> values(count);
        auto hostView = alpaka::makeView(hostDevice, values.data(), Vec1{count});
        auto deviceView = alpaka::makeView(buffer);
        alpaka::onHost::memcpy(queue, hostView, deviceView);
        alpaka::onHost::wait(queue);
        return values;
    }

    template<typename T_View>
    std::vector<uint8_t> snapshotBytes(T_View const& view, size_t byteCount)
    {
        if(byteCount == 0u)
            return {};
        auto const* begin = reinterpret_cast<uint8_t const*>(view.data());
        return std::vector<uint8_t>(begin, begin + byteCount);
    }

    /** Assert that every allocation byte that is not part of a logical element kept its sentinel value. */
    template<typename T_View>
    void checkPaddingUntouched(
        T_View const& view,
        void const* allocationBegin,
        size_t allocationBytes,
        std::vector<uint8_t> const& snapshotBefore)
    {
        using Element = ViewElement_t<T_View>;
        REQUIRE(snapshotBefore.size() == allocationBytes);
        auto const* current = reinterpret_cast<uint8_t const*>(allocationBegin);
        auto const* viewBegin = reinterpret_cast<uint8_t const*>(view.data());
        size_t const baseOffset = static_cast<size_t>(viewBegin - current);
        std::vector<bool> logical(allocationBytes, false);
        auto offsets = logicalOffsets(view);
        for(auto offset : offsets)
        {
            size_t const byteStart = baseOffset + offset * sizeof(Element);
            REQUIRE(byteStart + sizeof(Element) <= allocationBytes);
            for(size_t b = 0u; b < sizeof(Element); ++b)
                logical[byteStart + b] = true;
        }
        for(size_t i = 0u; i < allocationBytes; ++i)
        {
            if(!logical[i] && current[i] != snapshotBefore[i])
            {
                INFO("padding byte " << i << " was modified");
                CHECK(current[i] == snapshotBefore[i]);
            }
        }
    }

    template<typename T, typename T_Compare>
    std::vector<T> sortedCopy(std::vector<T> values, T_Compare compare, bool stable = false)
    {
        if(stable)
            std::stable_sort(values.begin(), values.end(), compare);
        else
            std::sort(values.begin(), values.end(), compare);
        return values;
    }

    template<typename T_Key, typename T_Compare>
    std::vector<size_t> stableOrderOfKeys(std::vector<T_Key> const& keys, T_Compare compare)
    {
        std::vector<size_t> order(keys.size());
        for(size_t i = 0u; i < keys.size(); ++i)
            order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return compare(keys[a], keys[b]); });
        return order;
    }

    /** Diagnostic substring reported when the sorting backend for the given executor is not compiled in. */
    template<typename T_Exec>
    char const* missingSortBackendNeedle()
    {
        using Exec = std::remove_cvref_t<T_Exec>;
        if constexpr(std::same_as<Exec, alpaka::exec::CpuOmpBlocks>)
        {
#if defined(ALPAKAV_SORT_HOST_OMP_MIXED_CUDA_TU) && ALPAKAV_SORT_HOST_OMP_MIXED_CUDA_TU
            return "mixed CUDA+OpenMP";
#else
            return "alpaka_DEP_OMP=ON and alpakaV_DEP_THRUST=ON";
#endif
        }
        else if constexpr(std::same_as<Exec, alpaka::exec::CpuTbbBlocks>)
            return "alpaka_DEP_TBB=ON and alpakaV_DEP_THRUST=ON";
        else if constexpr(std::same_as<Exec, alpaka::exec::GpuCuda>)
            return "alpaka_DEP_CUDA=ON and alpakaV_DEP_THRUST=ON";
        else if constexpr(std::same_as<Exec, alpaka::exec::GpuHip>)
            return "alpaka_DEP_HIP=ON and alpakaV_DEP_ROCTHRUST=ON";
        else if constexpr(std::same_as<Exec, alpaka::exec::OneApi>)
            return "alpaka_DEP_ONEAPI=ON and alpakaV_DEP_ONEDPL=ON";
        else
            return "alpaka::sort";
    }

    /** Assert that a sorting call with an unavailable backend throws an actionable diagnostic. */
    template<typename T_Exec, typename T_Call>
    void expectSortBackendUnavailable(T_Call&& call)
    {
        auto const needle = missingSortBackendNeedle<T_Exec>();
        try
        {
            call();
            FAIL("expected the unavailable sorting backend to throw std::invalid_argument");
        }
        catch(std::invalid_argument const& error)
        {
            CHECK_THAT(std::string{error.what()}, Catch::Matchers::ContainsSubstring(needle));
        }
    }

    inline void checkSameBytes(std::vector<uint8_t> const& a, std::vector<uint8_t> const& b)
    {
        REQUIRE(a.size() == b.size());
        if(a.empty())
            return;
        CHECK(std::memcmp(a.data(), b.data(), a.size()) == 0);
    }
} // namespace alpakaVendor::test::sort
