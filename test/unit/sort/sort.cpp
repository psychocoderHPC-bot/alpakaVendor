/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <algorithm>
#include <alpakaTest/deviceHelper.hpp>
#include <alpakaTest/sortHelpers.hpp>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "test.hpp"

using namespace alpakaVendor::test;
using namespace alpakaVendor::test::sort;

namespace
{
    constexpr int Sentinel = static_cast<int>(0xA5A5'A5A5u);

    struct OffsetComparator
    {
        int offset = 0;

        ALPAKA_FN_HOST_ACC bool operator()(int a, int b) const
        {
            return offset + a < offset + b;
        }
    };

    struct NoexceptLessThrowingGreater
    {
        bool operator<(NoexceptLessThrowingGreater const&) const noexcept
        {
            return true;
        }

        bool operator>(NoexceptLessThrowingGreater const&) const noexcept
        {
            return false;
        }
    };

    static_assert(
        noexcept(alpaka::sort::Less{}(
            std::declval<NoexceptLessThrowingGreater const&>(),
            std::declval<NoexceptLessThrowingGreater const&>()))
        == true);
    static_assert(
        noexcept(alpaka::sort::Greater{}(
            std::declval<NoexceptLessThrowingGreater const&>(),
            std::declval<NoexceptLessThrowingGreater const&>()))
        == false);

    template<typename T, typename T_Device, typename T_Queue, typename T_Exec>
    void runSortSizeMatrix(T_Device const& device, T_Queue& queue, T_Exec const& exec, bool runDescending)
    {
        auto hostDevice = alpaka::onHost::makeHostDevice();
        using Vec1 = alpaka::Vec<std::size_t, 1u>;
        for(std::size_t size : SortSizes)
        {
            for(auto distribution : AllDistributions)
            {
                auto original = makeData<T>(distribution, size);
                auto buffer = allocDeviceCount<T>(device, size);
                auto view = alpaka::makeView(device, buffer.data(), Vec1{size});

                uploadToDevice(queue, hostDevice, buffer, original);
                alpaka::sort::onHost::sortAll(queue, exec, view);
                auto ascending = downloadFromDevice<T>(queue, hostDevice, buffer, size);
                if(ascending != sortedCopy(original, std::less<T>{}))
                    FAIL(
                        "ascending sort mismatch for size=" << size
                                                            << " distribution=" << static_cast<int>(distribution));

                if(runDescending)
                {
                    uploadToDevice(queue, hostDevice, buffer, original);
                    alpaka::sort::onHost::sortAll(queue, exec, view, alpaka::sort::Greater{});
                    auto descending = downloadFromDevice<T>(queue, hostDevice, buffer, size);
                    if(descending != sortedCopy(original, std::greater<T>{}))
                        FAIL(
                            "descending sort mismatch for size=" << size << " distribution="
                                                                 << static_cast<int>(distribution));
                }
            }
        }
    }

    template<typename T, typename T_Device, typename T_Queue, typename T_Exec>
    void runLargeSort(
        T_Device const& device,
        T_Queue& queue,
        T_Exec const& exec,
        Distribution distribution,
        std::size_t size,
        std::uint64_t seed)
    {
        auto hostDevice = alpaka::onHost::makeHostDevice();
        using Vec1 = alpaka::Vec<std::size_t, 1u>;
        auto original = makeData<T>(distribution, size, seed);
        auto buffer = allocDeviceCount<T>(device, size);
        auto view = alpaka::makeView(device, buffer.data(), Vec1{size});
        uploadToDevice(queue, hostDevice, buffer, original);
        alpaka::sort::onHost::sortAll(queue, exec, view);
        CHECK(downloadFromDevice<T>(queue, hostDevice, buffer, size) == sortedCopy(original, std::less<T>{}));
    }

    template<unsigned T_Axis, typename T_View, typename T_Compare>
    void checkAxisSortedSlices(
        T_View const& originalView,
        T_View const& resultView,
        T_Compare compare,
        bool stable = false)
    {
        using Element = ViewElement_t<T_View>;
        auto const originalSlices = logicalSliceOffsets<T_Axis>(originalView);
        auto const resultSlices = logicalSliceOffsets<T_Axis>(resultView);
        REQUIRE(originalSlices.size() == resultSlices.size());
        auto const* originalBase = originalView.data();
        auto const* resultBase = resultView.data();
        for(std::size_t slice = 0u; slice < originalSlices.size(); ++slice)
        {
            REQUIRE(originalSlices[slice].size() == resultSlices[slice].size());
            std::vector<Element> originalValues;
            std::vector<Element> resultValues;
            originalValues.reserve(originalSlices[slice].size());
            resultValues.reserve(resultSlices[slice].size());
            for(std::size_t k = 0u; k < originalSlices[slice].size(); ++k)
            {
                originalValues.push_back(originalBase[originalSlices[slice][k]]);
                resultValues.push_back(resultBase[resultSlices[slice][k]]);
            }
            CHECK(resultValues == sortedCopy(originalValues, compare, stable));
        }
    }

    template<unsigned T_Axis, typename T_Device, typename T_Queue, typename T_Exec, typename T_HostDevice>
    void run3DAxisSort(
        T_Device const& device,
        T_Queue& queue,
        T_Exec const& exec,
        T_HostDevice const& hostDevice,
        std::vector<int> const& original,
        bool descending,
        bool stable)
    {
        using Vec3 = alpaka::Vec<std::size_t, 3u>;
        auto buffer = allocDeviceCount<int>(device, original.size());
        uploadToDevice(queue, hostDevice, buffer, original);
        auto view = alpaka::makeView(device, buffer.data(), Vec3{2u, 2u, 3u});
        if(descending && stable)
            alpaka::sort::onHost::stableSortAlong(
                queue,
                exec,
                view,
                alpaka::sort::Axis<T_Axis>{},
                alpaka::sort::Greater{});
        else if(descending)
            alpaka::sort::onHost::sortAlong(queue, exec, view, alpaka::sort::Axis<T_Axis>{}, alpaka::sort::Greater{});
        else if(stable)
            alpaka::sort::onHost::stableSortAlong(queue, exec, view, alpaka::sort::Axis<T_Axis>{});
        else
            alpaka::sort::onHost::sortAlong(queue, exec, view, alpaka::sort::Axis<T_Axis>{});
        auto result = downloadFromDevice<int>(queue, hostDevice, buffer, original.size());
        auto originalHostView = alpaka::makeView(hostDevice, const_cast<int*>(original.data()), Vec3{2u, 2u, 3u});
        auto resultHostView = alpaka::makeView(hostDevice, result.data(), Vec3{2u, 2u, 3u});
        if(descending)
            checkAxisSortedSlices<T_Axis>(originalHostView, resultHostView, std::greater<int>{}, stable);
        else
            checkAxisSortedSlices<T_Axis>(originalHostView, resultHostView, std::less<int>{}, stable);
    }

    template<typename T>
    void checkNaNLastSorted(std::vector<T> const& actual, std::vector<T> const& expected)
    {
        REQUIRE(actual.size() == expected.size());
        for(std::size_t i = 0u; i < expected.size(); ++i)
        {
            if(expected[i] != expected[i])
                CHECK(actual[i] != actual[i]);
            else
                CHECK(actual[i] == expected[i]);
        }
    }

    template<typename T_Exec>
    char const* missingSortBackendNeedle()
    {
        if constexpr(std::same_as<T_Exec, alpaka::exec::CpuOmpBlocks>)
        {
#if defined(ALPAKAV_SORT_HOST_OMP_MIXED_CUDA_TU) && ALPAKAV_SORT_HOST_OMP_MIXED_CUDA_TU
            return "mixed CUDA+OpenMP";
#else
            return "alpaka_DEP_OMP=ON and alpakaV_DEP_THRUST=ON";
#endif
        }
        else if constexpr(std::same_as<T_Exec, alpaka::exec::CpuTbbBlocks>)
            return "alpaka_DEP_TBB=ON and alpakaV_DEP_THRUST=ON";
        else if constexpr(std::same_as<T_Exec, alpaka::exec::GpuCuda>)
            return "alpaka_DEP_CUDA=ON and alpakaV_DEP_THRUST=ON";
        else if constexpr(std::same_as<T_Exec, alpaka::exec::GpuHip>)
            return "alpaka_DEP_HIP=ON and alpakaV_DEP_ROCTHRUST=ON";
        else if constexpr(std::same_as<T_Exec, alpaka::exec::OneApi>)
            return "alpaka_DEP_ONEAPI=ON and alpakaV_DEP_ONEDPL=ON";
        else
            return "alpaka::sort";
    }
} // namespace

TEMPLATE_LIST_TEST_CASE("sort sizes distributions and types", "[unit][sort]", TestBackends)
{
    auto deviceExec = getDeviceExecutorOrSkipTest(TestType::makeDict());
    auto device = getDevice(deviceExec);
    auto exec = getExecutor(deviceExec);
    if constexpr(!isSortBackendEnabledFor(device, exec))
    {
        SKIP("No sorting backend enabled for this device and executor.");
    }
    else
    {
        auto queue = device.makeQueue();
        runSortSizeMatrix<std::int32_t>(device, queue, exec, true);
        runSortSizeMatrix<std::uint32_t>(device, queue, exec, false);
        runSortSizeMatrix<std::int64_t>(device, queue, exec, false);
        runSortSizeMatrix<std::uint64_t>(device, queue, exec, false);
        runSortSizeMatrix<float>(device, queue, exec, false);
        if(deviceSupportsDouble(device))
            runSortSizeMatrix<double>(device, queue, exec, false);

        for(auto distribution : AllDistributions)
        {
            runLargeSort<std::int32_t>(
                device,
                queue,
                exec,
                distribution,
                LargeSeededSize,
                0x1234u + static_cast<unsigned>(distribution));
        }
        runLargeSort<std::uint64_t>(device, queue, exec, Distribution::RandomSeeded, VeryLargeSeededSize, 0xBEEFu);
    }
}

TEMPLATE_LIST_TEST_CASE("sort families aliases and axes", "[unit][sort]", TestBackends)
{
    auto deviceExec = getDeviceExecutorOrSkipTest(TestType::makeDict());
    auto device = getDevice(deviceExec);
    auto exec = getExecutor(deviceExec);
    if constexpr(!isSortBackendEnabledFor(device, exec))
    {
        SKIP("No sorting backend enabled for this device and executor.");
    }
    else
    {
        auto queue = device.makeQueue();
        auto hostDevice = alpaka::onHost::makeHostDevice();
        using Vec1 = alpaka::Vec<std::size_t, 1u>;
        using Vec2 = alpaka::Vec<std::size_t, 2u>;
        using Vec3 = alpaka::Vec<std::size_t, 3u>;

        // 1D short aliases: sort and stableSort.
        {
            std::vector<int> const original{5, 1, 4, 2, 3, 2};
            auto buffer = allocDeviceCount<int>(device, original.size());
            auto view = alpaka::makeView(device, buffer.data(), Vec1{original.size()});
            uploadToDevice(queue, hostDevice, buffer, original);
            alpaka::sort::onHost::sort(queue, exec, view);
            CHECK(
                downloadFromDevice<int>(queue, hostDevice, buffer, original.size())
                == sortedCopy(original, std::less<int>{}));

            uploadToDevice(queue, hostDevice, buffer, original);
            alpaka::sort::onHost::stableSort(queue, exec, view);
            CHECK(
                downloadFromDevice<int>(queue, hostDevice, buffer, original.size())
                == sortedCopy(original, std::less<int>{}, true));
        }

        // 2D and 3D sortAll / stableSortAll.
        {
            std::vector<int> const original{9, 2, 7, 4, 8, 3, 6, 5, 1, 0, 11, 10};
            auto buffer = allocDeviceCount<int>(device, original.size());
            uploadToDevice(queue, hostDevice, buffer, original);
            auto view2 = alpaka::makeView(device, buffer.data(), Vec2{3u, 4u});
            alpaka::sort::onHost::sortAll(queue, exec, view2);
            CHECK(
                downloadFromDevice<int>(queue, hostDevice, buffer, original.size())
                == sortedCopy(original, std::less<int>{}));

            uploadToDevice(queue, hostDevice, buffer, original);
            auto view3 = alpaka::makeView(device, buffer.data(), Vec3{2u, 2u, 3u});
            alpaka::sort::onHost::stableSortAll(queue, exec, view3);
            CHECK(
                downloadFromDevice<int>(queue, hostDevice, buffer, original.size())
                == sortedCopy(original, std::less<int>{}, true));
        }

        // Axis sort for 2D rows and columns.
        {
            std::vector<int> const original{9, 2, 7, 4, 8, 3};
            auto buffer = allocDeviceCount<int>(device, original.size());
            uploadToDevice(queue, hostDevice, buffer, original);
            auto view = alpaka::makeView(device, buffer.data(), Vec2{2u, 3u});
            alpaka::sort::onHost::sortAlong(queue, exec, view, alpaka::sort::Axis<1>{});
            CHECK(
                downloadFromDevice<int>(queue, hostDevice, buffer, original.size())
                == std::vector<int>{2, 7, 9, 3, 4, 8});

            uploadToDevice(queue, hostDevice, buffer, original);
            alpaka::sort::onHost::sortAlong(queue, exec, view, alpaka::sort::Axis<0>{});
            CHECK(
                downloadFromDevice<int>(queue, hostDevice, buffer, original.size())
                == std::vector<int>{4, 2, 3, 9, 8, 7});

            uploadToDevice(queue, hostDevice, buffer, original);
            alpaka::sort::onHost::sortAll(queue, exec, view);
            CHECK(
                downloadFromDevice<int>(queue, hostDevice, buffer, original.size())
                == std::vector<int>{2, 3, 4, 7, 8, 9});

            uploadToDevice(queue, hostDevice, buffer, original);
            alpaka::sort::onHost::stableSortAlong(queue, exec, view, alpaka::sort::Axis<1>{});
            CHECK(
                downloadFromDevice<int>(queue, hostDevice, buffer, original.size())
                == std::vector<int>{2, 7, 9, 3, 4, 8});
        }

        // Every axis of a 3D view with default and descending comparator.
        {
            std::vector<int> const original{5, 1, 4, 2, 3, 0, 9, 7, 8, 6, 11, 10};
            run3DAxisSort<0u>(device, queue, exec, hostDevice, original, false, false);
            run3DAxisSort<1u>(device, queue, exec, hostDevice, original, false, true);
            run3DAxisSort<2u>(device, queue, exec, hostDevice, original, true, false);
        }
    }
}

TEMPLATE_LIST_TEST_CASE("sort comparators records nan and signed zero", "[unit][sort]", TestBackends)
{
    auto deviceExec = getDeviceExecutorOrSkipTest(TestType::makeDict());
    auto device = getDevice(deviceExec);
    auto exec = getExecutor(deviceExec);
    if constexpr(!isSortBackendEnabledFor(device, exec))
    {
        SKIP("No sorting backend enabled for this device and executor.");
    }
    else
    {
        auto queue = device.makeQueue();
        auto hostDevice = alpaka::onHost::makeHostDevice();
        using Vec1 = alpaka::Vec<std::size_t, 1u>;

        // Less / Greater defaults.
        {
            std::vector<int> const original{5, 1, 4, 2, 3, 2};
            auto buffer = allocDeviceCount<int>(device, original.size());
            auto view = alpaka::makeView(device, buffer.data(), Vec1{original.size()});
            uploadToDevice(queue, hostDevice, buffer, original);
            alpaka::sort::onHost::sort(queue, exec, view);
            CHECK(
                downloadFromDevice<int>(queue, hostDevice, buffer, original.size())
                == sortedCopy(original, std::less<int>{}));

            uploadToDevice(queue, hostDevice, buffer, original);
            alpaka::sort::onHost::sort(queue, exec, view, alpaka::sort::Greater{});
            CHECK(
                downloadFromDevice<int>(queue, hostDevice, buffer, original.size())
                == sortedCopy(original, std::greater<int>{}));
        }

        // Custom bucket order comparator.
        {
            std::vector<int> const original{-5, 4, 3, 2, 1, 0, -1, -2, 9, 8};
            auto buffer = allocDeviceCount<int>(device, original.size());
            auto view = alpaka::makeView(device, buffer.data(), Vec1{original.size()});
            uploadToDevice(queue, hostDevice, buffer, original);
            alpaka::sort::onHost::sort(queue, exec, view, BucketOrderLess{});
            CHECK(
                downloadFromDevice<int>(queue, hostDevice, buffer, original.size())
                == sortedCopy(original, BucketOrderLess{}));

            uploadToDevice(queue, hostDevice, buffer, original);
            alpaka::sort::onHost::stableSort(queue, exec, view, BucketOrderLess{});
            CHECK(
                downloadFromDevice<int>(queue, hostDevice, buffer, original.size())
                == sortedCopy(original, BucketOrderLess{}, true));
        }

        // Record keys with custom field comparators.
        {
            std::vector<RecordKey>
                original{RecordKey{2u, 5}, RecordKey{1u, 9}, RecordKey{2u, -1}, RecordKey{1u, 2}, RecordKey{3u, 0}};
            auto buffer = allocDeviceCount<RecordKey>(device, original.size());
            auto view = alpaka::makeView(device, buffer.data(), Vec1{original.size()});
            uploadToDevice(queue, hostDevice, buffer, original);
            alpaka::sort::onHost::sort(queue, exec, view, RecordPayloadLess{});
            auto result = downloadFromDevice<RecordKey>(queue, hostDevice, buffer, original.size());
            auto expected = sortedCopy(original, RecordPayloadLess{});
            REQUIRE(result.size() == expected.size());
            for(std::size_t i = 0u; i < result.size(); ++i)
            {
                CHECK(result[i].tag == expected[i].tag);
                CHECK(result[i].payload == expected[i].payload);
            }

            uploadToDevice(queue, hostDevice, buffer, original);
            alpaka::sort::onHost::stableSort(queue, exec, view, RecordTagLess{});
            auto stableResult = downloadFromDevice<RecordKey>(queue, hostDevice, buffer, original.size());
            auto stableExpected = sortedCopy(original, RecordTagLess{}, true);
            REQUIRE(stableResult.size() == stableExpected.size());
            for(std::size_t i = 0u; i < stableResult.size(); ++i)
            {
                CHECK(stableResult[i].tag == stableExpected[i].tag);
                CHECK(stableResult[i].payload == stableExpected[i].payload);
            }

            // Stable duplicate records.
            std::vector<RecordKey> duplicates;
            for(std::int16_t i = 0; i < 40; ++i)
                duplicates.push_back(RecordKey{static_cast<std::uint32_t>(i % 4), static_cast<std::int16_t>(39 - i)});
            auto duplicateBuffer = allocDeviceCount<RecordKey>(device, duplicates.size());
            auto duplicateView = alpaka::makeView(device, duplicateBuffer.data(), Vec1{duplicates.size()});
            uploadToDevice(queue, hostDevice, duplicateBuffer, duplicates);
            alpaka::sort::onHost::stableSort(queue, exec, duplicateView, RecordTagLess{});
            auto duplicateResult
                = downloadFromDevice<RecordKey>(queue, hostDevice, duplicateBuffer, duplicates.size());
            auto duplicateExpected = sortedCopy(duplicates, RecordTagLess{}, true);
            REQUIRE(duplicateResult.size() == duplicateExpected.size());
            for(std::size_t i = 0u; i < duplicateResult.size(); ++i)
            {
                CHECK(duplicateResult[i].tag == duplicateExpected[i].tag);
                CHECK(duplicateResult[i].payload == duplicateExpected[i].payload);
            }
        }

        // NaN-last comparator and descending NaN-last.
        {
            float const nan = std::numeric_limits<float>::quiet_NaN();
            float const inf = std::numeric_limits<float>::infinity();
            std::vector<float> const original{nan, 2.0f, -inf, nan, 0.0f, inf, -1.0f, nan, -0.0f};
            auto buffer = allocDeviceCount<float>(device, original.size());
            auto view = alpaka::makeView(device, buffer.data(), Vec1{original.size()});
            uploadToDevice(queue, hostDevice, buffer, original);
            alpaka::sort::onHost::sort(queue, exec, view, NaNLastLess{});
            auto result = downloadFromDevice<float>(queue, hostDevice, buffer, original.size());
            checkNaNLastSorted(result, sortedCopy(original, NaNLastLess{}));
            REQUIRE(result.size() == original.size());
            for(std::size_t i = 0u; i < 6u; ++i)
                CHECK(result[i] == result[i]);
            for(std::size_t i = 6u; i < result.size(); ++i)
                CHECK(result[i] != result[i]);

            uploadToDevice(queue, hostDevice, buffer, original);
            alpaka::sort::onHost::sort(queue, exec, view, NaNLastGreater{});
            auto greaterResult = downloadFromDevice<float>(queue, hostDevice, buffer, original.size());
            checkNaNLastSorted(greaterResult, sortedCopy(original, NaNLastGreater{}));

            uploadToDevice(queue, hostDevice, buffer, original);
            alpaka::sort::onHost::stableSort(queue, exec, view, NaNLastLess{});
            auto stableResult = downloadFromDevice<float>(queue, hostDevice, buffer, original.size());
            checkNaNLastSorted(stableResult, sortedCopy(original, NaNLastLess{}, true));
        }

        // Signed zero equivalence and stability.
        {
            float const negZero = -0.0f;
            float const posZero = 0.0f;
            std::vector<float> const original{posZero, 1.0f, negZero, posZero, -1.0f, negZero};
            auto buffer = allocDeviceCount<float>(device, original.size());
            auto view = alpaka::makeView(device, buffer.data(), Vec1{original.size()});
            uploadToDevice(queue, hostDevice, buffer, original);
            alpaka::sort::onHost::stableSort(queue, exec, view);
            auto result = downloadFromDevice<float>(queue, hostDevice, buffer, original.size());
            REQUIRE(result.size() == 6u);
            CHECK(result[0] == -1.0f);
            CHECK(result[5] == 1.0f);
            CHECK(!std::signbit(result[1]));
            CHECK(std::signbit(result[2]));
            CHECK(!std::signbit(result[3]));
            CHECK(std::signbit(result[4]));
        }

        // Numeric extremes.
        {
            std::vector<std::int32_t> const intValues{
                std::numeric_limits<std::int32_t>::max(),
                std::numeric_limits<std::int32_t>::min(),
                0,
                -1,
                1,
                std::numeric_limits<std::int32_t>::max(),
                std::numeric_limits<std::int32_t>::min()};
            auto intBuffer = allocDeviceCount<std::int32_t>(device, intValues.size());
            auto intView = alpaka::makeView(device, intBuffer.data(), Vec1{intValues.size()});
            uploadToDevice(queue, hostDevice, intBuffer, intValues);
            alpaka::sort::onHost::sort(queue, exec, intView);
            CHECK(
                downloadFromDevice<std::int32_t>(queue, hostDevice, intBuffer, intValues.size())
                == sortedCopy(intValues, std::less<std::int32_t>{}));

            float const inf = std::numeric_limits<float>::infinity();
            float const lowest = std::numeric_limits<float>::lowest();
            float const max = std::numeric_limits<float>::max();
            std::vector<double> const doubleValues{
                static_cast<double>(inf),
                static_cast<double>(-inf),
                static_cast<double>(lowest),
                static_cast<double>(max),
                0.0,
                -0.0};
            if(deviceSupportsDouble(device))
            {
                auto doubleBuffer = allocDeviceCount<double>(device, doubleValues.size());
                auto doubleView = alpaka::makeView(device, doubleBuffer.data(), Vec1{doubleValues.size()});
                uploadToDevice(queue, hostDevice, doubleBuffer, doubleValues);
                alpaka::sort::onHost::sort(queue, exec, doubleView);
                CHECK(
                    downloadFromDevice<double>(queue, hostDevice, doubleBuffer, doubleValues.size())
                    == sortedCopy(doubleValues, std::less<double>{}));
            }
        }

        // Comparator copy lifetime: the comparator leaves scope before the queue is waited.
        {
            std::vector<int> const original{5, 2, 8, 1, 9};
            auto buffer = allocDeviceCount<int>(device, original.size());
            auto view = alpaka::makeView(device, buffer.data(), Vec1{original.size()});
            uploadToDevice(queue, hostDevice, buffer, original);
            {
                OffsetComparator comparator{10};
                alpaka::sort::onHost::sort(queue, exec, view, comparator);
            }
            alpaka::onHost::wait(queue);
            CHECK(
                downloadFromDevice<int>(queue, hostDevice, buffer, original.size())
                == std::vector<int>{1, 2, 5, 8, 9});
        }
    }
}

TEMPLATE_LIST_TEST_CASE("sort layouts padding guards and axes", "[unit][sort]", TestBackends)
{
    auto deviceExec = getDeviceExecutorOrSkipTest(TestType::makeDict());
    auto device = getDevice(deviceExec);
    auto exec = getExecutor(deviceExec);
    if constexpr(!isSortBackendEnabledFor(device, exec))
    {
        SKIP("No sorting backend enabled for this device and executor.");
    }
    else
    {
        auto queue = device.makeQueue();
        auto hostDevice = alpaka::onHost::makeHostDevice();
        using Vec1 = alpaka::Vec<std::size_t, 1u>;
        using Vec2 = alpaka::Vec<std::size_t, 2u>;
        using Vec3 = alpaka::Vec<std::size_t, 3u>;
        using Vec4 = alpaka::Vec<std::size_t, 4u>;

        // 2D row-padded view with prefix and suffix guard elements.
        {
            constexpr std::size_t rows = 3u;
            constexpr std::size_t cols = 4u;
            constexpr std::size_t rowPitch = 7u;
            constexpr std::size_t prefix = 5u;
            constexpr std::size_t suffix = 4u;
            constexpr std::size_t storageSize = prefix + rows * rowPitch + suffix;
            std::vector<int> hostStorage(storageSize, Sentinel);
            auto hostBase = alpaka::makeView(hostDevice, hostStorage.data(), Vec1{storageSize});
            auto hostView = alpaka::makeView(
                hostDevice,
                hostStorage.data() + prefix,
                Vec2{rows, cols},
                Vec2{rowPitch * sizeof(int), sizeof(int)});
            auto const values = makeData<int>(Distribution::RandomSeeded, rows * cols, 11u);
            writeLogical(hostView, values);
            auto const snapshot = snapshotBytes(hostBase, storageSize * sizeof(int));

            auto buffer = allocDeviceCount<int>(device, storageSize);
            auto deviceView = alpaka::makeView(
                device,
                buffer.data() + prefix,
                Vec2{rows, cols},
                Vec2{rowPitch * sizeof(int), sizeof(int)});
            uploadToDevice(queue, hostDevice, buffer, hostStorage);
            alpaka::sort::onHost::sortAll(queue, exec, deviceView);
            auto result = downloadFromDevice<int>(queue, hostDevice, buffer, storageSize);
            auto resultView = alpaka::makeView(
                hostDevice,
                result.data() + prefix,
                Vec2{rows, cols},
                Vec2{rowPitch * sizeof(int), sizeof(int)});
            CHECK(readLogical(resultView) == sortedCopy(values, std::less<int>{}));
            checkPaddingUntouched(resultView, result.data(), result.size() * sizeof(int), snapshot);
        }

        // 3D plane-padded view.
        {
            constexpr std::size_t d0 = 2u;
            constexpr std::size_t d1 = 3u;
            constexpr std::size_t d2 = 4u;
            constexpr std::size_t rowPitch = 6u;
            constexpr std::size_t planePitch = 3u * rowPitch + 2u;
            constexpr std::size_t storageSize = d0 * planePitch + 3u;
            std::vector<int> hostStorage(storageSize, Sentinel);
            auto hostView = alpaka::makeView(
                hostDevice,
                hostStorage.data(),
                Vec3{d0, d1, d2},
                Vec3{planePitch * sizeof(int), rowPitch * sizeof(int), sizeof(int)});
            auto const values = makeData<int>(Distribution::DuplicateHeavy, d0 * d1 * d2, 13u);
            writeLogical(hostView, values);
            auto const snapshot = snapshotBytes(hostView, storageSize * sizeof(int));

            auto buffer = allocDeviceCount<int>(device, storageSize);
            auto deviceView = alpaka::makeView(
                device,
                buffer.data(),
                Vec3{d0, d1, d2},
                Vec3{planePitch * sizeof(int), rowPitch * sizeof(int), sizeof(int)});
            uploadToDevice(queue, hostDevice, buffer, hostStorage);
            alpaka::sort::onHost::sortAll(queue, exec, deviceView);
            auto result = downloadFromDevice<int>(queue, hostDevice, buffer, storageSize);
            auto resultView = alpaka::makeView(
                hostDevice,
                result.data(),
                Vec3{d0, d1, d2},
                Vec3{planePitch * sizeof(int), rowPitch * sizeof(int), sizeof(int)});
            CHECK(readLogical(resultView) == sortedCopy(values, std::less<int>{}));
            checkPaddingUntouched(resultView, result.data(), result.size() * sizeof(int), snapshot);
        }

        // Offset subview of a contiguous 2D matrix with prefix and suffix guards.
        {
            constexpr std::size_t rows = 4u;
            constexpr std::size_t cols = 5u;
            constexpr std::size_t storageSize = rows * cols;
            std::vector<int> hostStorage(storageSize, Sentinel);
            auto hostBase = alpaka::makeView(hostDevice, hostStorage.data(), Vec1{storageSize});
            auto hostFull = alpaka::makeView(hostDevice, hostStorage.data(), Vec2{rows, cols});
            auto hostSub = hostFull.getSubView(Vec2{1u, 1u}, Vec2{2u, 3u});
            auto const values = makeData<int>(Distribution::Descending, 2u * 3u, 17u);
            writeLogical(hostSub, values);
            auto const snapshot = snapshotBytes(hostBase, storageSize * sizeof(int));

            auto buffer = allocDeviceCount<int>(device, storageSize);
            auto deviceFull = alpaka::makeView(device, buffer.data(), Vec2{rows, cols});
            auto deviceSub = deviceFull.getSubView(Vec2{1u, 1u}, Vec2{2u, 3u});
            uploadToDevice(queue, hostDevice, buffer, hostStorage);
            alpaka::sort::onHost::sortAll(queue, exec, deviceSub);
            auto result = downloadFromDevice<int>(queue, hostDevice, buffer, storageSize);
            auto resultFull = alpaka::makeView(hostDevice, result.data(), Vec2{rows, cols});
            auto resultSub = resultFull.getSubView(Vec2{1u, 1u}, Vec2{2u, 3u});
            CHECK(readLogical(resultSub) == sortedCopy(values, std::less<int>{}));
            checkPaddingUntouched(resultSub, result.data(), result.size() * sizeof(int), snapshot);
        }

        // Contiguous 4D view with leading and trailing guard elements.
        {
            constexpr std::size_t n = 2u * 3u * 2u * 5u;
            constexpr std::size_t storageSize = n + 7u;
            std::vector<int> hostStorage(storageSize, Sentinel);
            auto hostView = alpaka::makeView(hostDevice, hostStorage.data() + 3u, Vec4{2u, 3u, 2u, 5u});
            auto const values = makeData<int>(Distribution::AlternatingExtremes, n, 19u);
            writeLogical(hostView, values);
            auto hostBase = alpaka::makeView(hostDevice, hostStorage.data(), Vec1{storageSize});
            auto const snapshot = snapshotBytes(hostBase, storageSize * sizeof(int));

            auto buffer = allocDeviceCount<int>(device, storageSize);
            auto deviceView = alpaka::makeView(device, buffer.data() + 3u, Vec4{2u, 3u, 2u, 5u});
            uploadToDevice(queue, hostDevice, buffer, hostStorage);
            alpaka::sort::onHost::sortAll(queue, exec, deviceView);
            auto result = downloadFromDevice<int>(queue, hostDevice, buffer, storageSize);
            auto resultView = alpaka::makeView(hostDevice, result.data() + 3u, Vec4{2u, 3u, 2u, 5u});
            CHECK(readLogical(resultView) == sortedCopy(values, std::less<int>{}));
            checkPaddingUntouched(resultView, result.data(), result.size() * sizeof(int), snapshot);
        }

        // Singleton dimensions and padded whole-view layout.
        {
            std::vector<int> const singletonValues{9, 2, 7, 4, 8, 3};
            auto buffer = allocDeviceCount<int>(device, singletonValues.size());
            auto hostSingleton
                = alpaka::makeView(hostDevice, const_cast<int*>(singletonValues.data()), Vec3{1u, 2u, 3u});
            auto deviceSingleton = alpaka::makeView(device, buffer.data(), Vec3{1u, 2u, 3u});
            uploadToDevice(queue, hostDevice, buffer, singletonValues);
            alpaka::sort::onHost::sortAll(queue, exec, deviceSingleton);
            auto result = downloadFromDevice<int>(queue, hostDevice, buffer, singletonValues.size());
            auto resultSingleton = alpaka::makeView(hostDevice, result.data(), Vec3{1u, 2u, 3u});
            CHECK(readLogical(resultSingleton) == sortedCopy(readLogical(hostSingleton), std::less<int>{}));

            std::vector<int> hostStorage(3u * 5u, Sentinel);
            auto hostView
                = alpaka::makeView(hostDevice, hostStorage.data(), Vec2{3u, 4u}, Vec2{5u * sizeof(int), sizeof(int)});
            auto const values = makeData<int>(Distribution::RandomSeeded, 12u, 23u);
            writeLogical(hostView, values);
            auto const snapshot = snapshotBytes(hostView, hostStorage.size() * sizeof(int));
            auto paddedBuffer = allocDeviceCount<int>(device, hostStorage.size());
            auto paddedDevice
                = alpaka::makeView(device, paddedBuffer.data(), Vec2{3u, 4u}, Vec2{5u * sizeof(int), sizeof(int)});
            uploadToDevice(queue, hostDevice, paddedBuffer, hostStorage);
            alpaka::sort::onHost::sortAll(queue, exec, paddedDevice);
            auto paddedResult = downloadFromDevice<int>(queue, hostDevice, paddedBuffer, hostStorage.size());
            auto paddedResultView
                = alpaka::makeView(hostDevice, paddedResult.data(), Vec2{3u, 4u}, Vec2{5u * sizeof(int), sizeof(int)});
            CHECK(readLogical(paddedResultView) == sortedCopy(values, std::less<int>{}));
            checkPaddingUntouched(paddedResultView, paddedResult.data(), paddedResult.size() * sizeof(int), snapshot);
        }

        // Every axis of a padded 2D matrix with padding guards.
        {
            constexpr std::size_t rows = 2u;
            constexpr std::size_t cols = 5u;
            constexpr std::size_t rowPitch = 8u;
            constexpr std::size_t storageSize = rows * rowPitch;
            auto const values = makeData<int>(Distribution::DuplicateHeavy, rows * cols, 31u);
            std::vector<int> hostStorage(storageSize, Sentinel);
            auto hostView = alpaka::makeView(
                hostDevice,
                hostStorage.data(),
                Vec2{rows, cols},
                Vec2{rowPitch * sizeof(int), sizeof(int)});
            writeLogical(hostView, values);
            auto const snapshot = snapshotBytes(hostView, storageSize * sizeof(int));

            auto buffer = allocDeviceCount<int>(device, storageSize);
            auto deviceView
                = alpaka::makeView(device, buffer.data(), Vec2{rows, cols}, Vec2{rowPitch * sizeof(int), sizeof(int)});
            {
                uploadToDevice(queue, hostDevice, buffer, hostStorage);
                alpaka::sort::onHost::sortAlong(queue, exec, deviceView, alpaka::sort::Axis<1>{});
                auto result = downloadFromDevice<int>(queue, hostDevice, buffer, storageSize);
                auto resultView = alpaka::makeView(
                    hostDevice,
                    result.data(),
                    Vec2{rows, cols},
                    Vec2{rowPitch * sizeof(int), sizeof(int)});
                checkAxisSortedSlices<1u>(hostView, resultView, std::less<int>{});
                checkPaddingUntouched(resultView, result.data(), result.size() * sizeof(int), snapshot);
            }
            {
                uploadToDevice(queue, hostDevice, buffer, hostStorage);
                alpaka::sort::onHost::sortAlong(queue, exec, deviceView, alpaka::sort::Axis<0>{});
                auto result = downloadFromDevice<int>(queue, hostDevice, buffer, storageSize);
                auto resultView = alpaka::makeView(
                    hostDevice,
                    result.data(),
                    Vec2{rows, cols},
                    Vec2{rowPitch * sizeof(int), sizeof(int)});
                checkAxisSortedSlices<0u>(hostView, resultView, std::less<int>{});
                checkPaddingUntouched(resultView, result.data(), result.size() * sizeof(int), snapshot);
            }
        }

        // Length-one axis and zero-extent no-ops.
        {
            std::vector<int> const rowValues{3, 1, 2, 5};
            auto buffer = allocDeviceCount<int>(device, rowValues.size());
            auto rowView = alpaka::makeView(device, buffer.data(), Vec2{1u, 4u});
            uploadToDevice(queue, hostDevice, buffer, rowValues);
            alpaka::sort::onHost::sortAlong(queue, exec, rowView, alpaka::sort::Axis<0>{});
            CHECK(downloadFromDevice<int>(queue, hostDevice, buffer, rowValues.size()) == rowValues);

            std::vector<int> const emptyStorage(4u, Sentinel);
            auto emptyBuffer = allocDeviceCount<int>(device, emptyStorage.size());
            auto emptyView
                = alpaka::makeView(device, emptyBuffer.data(), Vec2{0u, 3u}, Vec2{3u * sizeof(int), sizeof(int)});
            uploadToDevice(queue, hostDevice, emptyBuffer, emptyStorage);
            REQUIRE_NOTHROW(alpaka::sort::onHost::sortAll(queue, exec, emptyView));
            REQUIRE_NOTHROW(alpaka::sort::onHost::sortAlong(queue, exec, emptyView, alpaka::sort::Axis<0>{}));
            REQUIRE_NOTHROW(alpaka::sort::onHost::sortAlong(queue, exec, emptyView, alpaka::sort::Axis<1>{}));
            alpaka::onHost::wait(queue);
            CHECK(downloadFromDevice<int>(queue, hostDevice, emptyBuffer, emptyStorage.size()) == emptyStorage);
        }
    }
}

TEMPLATE_LIST_TEST_CASE("sort default and anyExecutor resolution", "[unit][sort]", TestBackends)
{
    auto deviceExec = getDeviceExecutorOrSkipTest(TestType::makeDict());
    auto device = getDevice(deviceExec);
    auto queue = device.makeQueue();
    auto defaultExec = alpaka::onHost::defaultExecutor(queue.getDevice());
    using TestExec = std::remove_cvref_t<decltype(getExecutor(deviceExec))>;
    using DefaultExec = std::decay_t<decltype(defaultExec)>;
    if constexpr(!std::same_as<TestExec, DefaultExec>)
    {
        SKIP("The default executor is covered by another TestBackends entry.");
    }
    else
    {
        auto hostDevice = alpaka::onHost::makeHostDevice();
        using Vec1 = alpaka::Vec<std::size_t, 1u>;
        using Vec2 = alpaka::Vec<std::size_t, 2u>;
        if constexpr(isSortBackendEnabledFor(device, defaultExec))
        {
            {
                std::vector<int> const original{5, 2, 4, 1, 3};
                auto buffer = allocDeviceCount<int>(device, original.size());
                auto view = alpaka::makeView(device, buffer.data(), Vec1{original.size()});
                uploadToDevice(queue, hostDevice, buffer, original);
                alpaka::sort::onHost::sort(queue, view);
                CHECK(
                    downloadFromDevice<int>(queue, hostDevice, buffer, original.size())
                    == std::vector<int>{1, 2, 3, 4, 5});

                uploadToDevice(queue, hostDevice, buffer, original);
                alpaka::sort::onHost::sort(queue, alpaka::exec::anyExecutor, view);
                CHECK(
                    downloadFromDevice<int>(queue, hostDevice, buffer, original.size())
                    == std::vector<int>{1, 2, 3, 4, 5});
            }
            {
                std::vector<int> const originalKeys{2, 1, 2, 1};
                std::vector<int> const originalValues{0, 1, 2, 3};
                auto keyBuffer = allocDeviceCount<int>(device, originalKeys.size());
                auto valueBuffer = allocDeviceCount<int>(device, originalValues.size());
                auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{originalKeys.size()});
                auto valueView = alpaka::makeView(device, valueBuffer.data(), Vec1{originalValues.size()});
                uploadToDevice(queue, hostDevice, keyBuffer, originalKeys);
                uploadToDevice(queue, hostDevice, valueBuffer, originalValues);
                alpaka::sort::onHost::stableSortByKey(queue, keyView, valueView);
                CHECK(
                    downloadFromDevice<int>(queue, hostDevice, keyBuffer, originalKeys.size())
                    == std::vector<int>{1, 1, 2, 2});
                CHECK(
                    downloadFromDevice<int>(queue, hostDevice, valueBuffer, originalValues.size())
                    == std::vector<int>{1, 3, 0, 2});

                uploadToDevice(queue, hostDevice, keyBuffer, originalKeys);
                uploadToDevice(queue, hostDevice, valueBuffer, originalValues);
                alpaka::sort::onHost::stableSortByKey(queue, alpaka::exec::anyExecutor, keyView, valueView);
                CHECK(
                    downloadFromDevice<int>(queue, hostDevice, keyBuffer, originalKeys.size())
                    == std::vector<int>{1, 1, 2, 2});
                CHECK(
                    downloadFromDevice<int>(queue, hostDevice, valueBuffer, originalValues.size())
                    == std::vector<int>{1, 3, 0, 2});
            }
            {
                std::vector<int> const originalKeys{40, 10, 30, 10};
                std::vector<std::uint32_t> const originalIndices(4u, 0u);
                auto keyBuffer = allocDeviceCount<int>(device, originalKeys.size());
                auto indexBuffer = allocDeviceCount<std::uint32_t>(device, originalIndices.size());
                auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{originalKeys.size()});
                auto indexView = alpaka::makeView(device, indexBuffer.data(), Vec1{originalIndices.size()});
                uploadToDevice(queue, hostDevice, keyBuffer, originalKeys);
                uploadToDevice(queue, hostDevice, indexBuffer, originalIndices);
                alpaka::sort::onHost::stableArgsort(queue, keyView, indexView);
                CHECK(
                    downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, originalIndices.size())
                    == std::vector<std::uint32_t>{1u, 3u, 2u, 0u});
                CHECK(downloadFromDevice<int>(queue, hostDevice, keyBuffer, originalKeys.size()) == originalKeys);

                uploadToDevice(queue, hostDevice, keyBuffer, originalKeys);
                uploadToDevice(queue, hostDevice, indexBuffer, originalIndices);
                alpaka::sort::onHost::argsort(queue, alpaka::exec::anyExecutor, keyView, indexView);
                CHECK(
                    downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, originalIndices.size())
                    == std::vector<std::uint32_t>{1u, 3u, 2u, 0u});
            }
            {
                std::vector<int> const original{9, 2, 7, 4, 8, 3};
                auto buffer = allocDeviceCount<int>(device, original.size());
                auto view = alpaka::makeView(device, buffer.data(), Vec2{2u, 3u});
                uploadToDevice(queue, hostDevice, buffer, original);
                alpaka::sort::onHost::sortAlong(queue, view, alpaka::sort::Axis<1>{});
                CHECK(
                    downloadFromDevice<int>(queue, hostDevice, buffer, original.size())
                    == std::vector<int>{2, 7, 9, 3, 4, 8});

                uploadToDevice(queue, hostDevice, buffer, original);
                alpaka::sort::onHost::sortAlong(queue, alpaka::exec::anyExecutor, view, alpaka::sort::Axis<1>{});
                CHECK(
                    downloadFromDevice<int>(queue, hostDevice, buffer, original.size())
                    == std::vector<int>{2, 7, 9, 3, 4, 8});
            }
        }
        else
        {
            auto const needle = missingSortBackendNeedle<DefaultExec>();
            std::vector<int> const original{5, 2, 4, 1, 3};
            auto buffer = allocDeviceCount<int>(device, original.size());
            auto view = alpaka::makeView(device, buffer.data(), Vec1{original.size()});
            auto expectUnavailable = [&](auto&& call)
            {
                try
                {
                    call();
                    FAIL("expected the unavailable default sorting backend to throw");
                }
                catch(std::invalid_argument const& error)
                {
                    CHECK_THAT(std::string{error.what()}, Catch::Matchers::ContainsSubstring(needle));
                }
            };
            uploadToDevice(queue, hostDevice, buffer, original);
            expectUnavailable([&]() { alpaka::sort::onHost::sort(queue, view); });
            expectUnavailable([&]() { alpaka::sort::onHost::sort(queue, alpaka::exec::anyExecutor, view); });
            alpaka::onHost::wait(queue);
            CHECK(downloadFromDevice<int>(queue, hostDevice, buffer, original.size()) == original);

            std::vector<int> const originalKeys{2, 1, 2, 1};
            std::vector<int> const originalValues{0, 1, 2, 3};
            auto keyBuffer = allocDeviceCount<int>(device, originalKeys.size());
            auto valueBuffer = allocDeviceCount<int>(device, originalValues.size());
            auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{originalKeys.size()});
            auto valueView = alpaka::makeView(device, valueBuffer.data(), Vec1{originalValues.size()});
            uploadToDevice(queue, hostDevice, keyBuffer, originalKeys);
            uploadToDevice(queue, hostDevice, valueBuffer, originalValues);
            expectUnavailable([&]() { alpaka::sort::onHost::stableSortByKey(queue, keyView, valueView); });
            expectUnavailable(
                [&]()
                { alpaka::sort::onHost::stableSortByKey(queue, alpaka::exec::anyExecutor, keyView, valueView); });
            alpaka::onHost::wait(queue);
            CHECK(downloadFromDevice<int>(queue, hostDevice, keyBuffer, originalKeys.size()) == originalKeys);
            CHECK(downloadFromDevice<int>(queue, hostDevice, valueBuffer, originalValues.size()) == originalValues);

            std::vector<int> const argKeys{40, 10, 30, 10};
            std::vector<std::uint32_t> const argIndices(4u, 0u);
            auto argKeyBuffer = allocDeviceCount<int>(device, argKeys.size());
            auto indexBuffer = allocDeviceCount<std::uint32_t>(device, argIndices.size());
            auto argKeyView = alpaka::makeView(device, argKeyBuffer.data(), Vec1{argKeys.size()});
            auto indexView = alpaka::makeView(device, indexBuffer.data(), Vec1{argIndices.size()});
            uploadToDevice(queue, hostDevice, argKeyBuffer, argKeys);
            uploadToDevice(queue, hostDevice, indexBuffer, argIndices);
            expectUnavailable([&]() { alpaka::sort::onHost::stableArgsort(queue, argKeyView, indexView); });
            expectUnavailable(
                [&]()
                { alpaka::sort::onHost::stableArgsort(queue, alpaka::exec::anyExecutor, argKeyView, indexView); });
            alpaka::onHost::wait(queue);
            CHECK(downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, argIndices.size()) == argIndices);

            std::vector<int> const matrix{9, 2, 7, 4, 8, 3};
            auto matrixBuffer = allocDeviceCount<int>(device, matrix.size());
            auto matrixView = alpaka::makeView(device, matrixBuffer.data(), Vec2{2u, 3u});
            uploadToDevice(queue, hostDevice, matrixBuffer, matrix);
            expectUnavailable([&]() { alpaka::sort::onHost::sortAlong(queue, matrixView, alpaka::sort::Axis<1>{}); });
            expectUnavailable(
                [&]()
                {
                    alpaka::sort::onHost::sortAlong(
                        queue,
                        alpaka::exec::anyExecutor,
                        matrixView,
                        alpaka::sort::Axis<1>{});
                });
            alpaka::onHost::wait(queue);
            CHECK(downloadFromDevice<int>(queue, hostDevice, matrixBuffer, matrix.size()) == matrix);
        }
    }
}
