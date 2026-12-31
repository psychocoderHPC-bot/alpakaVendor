/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <algorithm>
#include <alpakaTest/deviceHelper.hpp>
#include <alpakaTest/sortHelpers.hpp>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <type_traits>
#include <vector>

#include "test.hpp"

using namespace alpakaVendor::test;
using namespace alpakaVendor::test::sort;

namespace
{
    constexpr int Sentinel = static_cast<int>(0xA5A5'A5A5u);
    constexpr std::uint64_t Sentinel64 = 0xA5A5'A5A5'A5A5'A5A5ull;

    template<typename T_Key, typename T_Value, typename T_Device, typename T_Queue, typename T_Exec>
    void runPairSizeMatrix(T_Device const& device, T_Queue& queue, T_Exec const& exec)
    {
        auto hostDevice = alpaka::onHost::makeHostDevice();
        using Vec1 = alpaka::Vec<std::size_t, 1u>;
        for(std::size_t size : SortSizes)
        {
            for(auto distribution : AllDistributions)
            {
                auto keysOriginal = makeData<T_Key>(distribution, size, 0x900du + size);
                std::vector<T_Value> valuesOriginal(size);
                for(std::size_t i = 0u; i < size; ++i)
                    valuesOriginal[i] = static_cast<T_Value>(i);

                auto keyBuffer = allocDeviceCount<T_Key>(device, size);
                auto valueBuffer = allocDeviceCount<T_Value>(device, size);
                auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{size});
                auto valueView = alpaka::makeView(device, valueBuffer.data(), Vec1{size});

                bool const descending
                    = !(distribution == Distribution::Ascending || distribution == Distribution::RandomSeeded);
                uploadToDevice(queue, hostDevice, keyBuffer, keysOriginal);
                uploadToDevice(queue, hostDevice, valueBuffer, valuesOriginal);
                if(descending)
                    alpaka::sort::onHost::sortByKey(queue, exec, keyView, valueView, alpaka::sort::Greater{});
                else
                    alpaka::sort::onHost::sortByKey(queue, exec, keyView, valueView);
                auto keys = downloadFromDevice<T_Key>(queue, hostDevice, keyBuffer, size);
                auto values = downloadFromDevice<T_Value>(queue, hostDevice, valueBuffer, size);

                auto expectedKeys = descending ? sortedCopy(keysOriginal, std::greater<T_Key>{})
                                               : sortedCopy(keysOriginal, std::less<T_Key>{});
                CHECK(keys == expectedKeys);
                std::vector<bool> seen(size, false);
                for(std::size_t i = 0u; i < size; ++i)
                {
                    auto const id = static_cast<std::size_t>(values[i]);
                    REQUIRE(id < size);
                    CHECK(!seen[id]);
                    seen[id] = true;
                    CHECK(keys[i] == keysOriginal[id]);
                }
            }
        }
    }

    template<typename T_Key, typename T_Value, typename T_Device, typename T_Queue, typename T_Exec>
    void checkStablePairs1D(T_Device const& device, T_Queue& queue, T_Exec const& exec, std::size_t size)
    {
        auto hostDevice = alpaka::onHost::makeHostDevice();
        using Vec1 = alpaka::Vec<std::size_t, 1u>;
        auto keysOriginal = makeData<T_Key>(Distribution::DuplicateHeavy, size, 77u);
        std::vector<T_Value> valuesOriginal(size);
        for(std::size_t i = 0u; i < size; ++i)
            valuesOriginal[i] = static_cast<T_Value>(i);
        auto keyBuffer = allocDeviceCount<T_Key>(device, size);
        auto valueBuffer = allocDeviceCount<T_Value>(device, size);
        auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{size});
        auto valueView = alpaka::makeView(device, valueBuffer.data(), Vec1{size});

        uploadToDevice(queue, hostDevice, keyBuffer, keysOriginal);
        uploadToDevice(queue, hostDevice, valueBuffer, valuesOriginal);
        alpaka::sort::onHost::stableSortByKey(queue, exec, keyView, valueView);
        auto keys = downloadFromDevice<T_Key>(queue, hostDevice, keyBuffer, size);
        auto values = downloadFromDevice<T_Value>(queue, hostDevice, valueBuffer, size);
        auto const order = stableOrderOfKeys(keysOriginal, std::less<T_Key>{});
        CHECK(keys == sortedCopy(keysOriginal, std::less<T_Key>{}, true));
        REQUIRE(values.size() == order.size());
        for(std::size_t i = 0u; i < size; ++i)
            CHECK(static_cast<std::size_t>(values[i]) == order[i]);

        // Descending stable ordering.
        uploadToDevice(queue, hostDevice, keyBuffer, keysOriginal);
        uploadToDevice(queue, hostDevice, valueBuffer, valuesOriginal);
        alpaka::sort::onHost::stableSortByKey(queue, exec, keyView, valueView, alpaka::sort::Greater{});
        auto descValues = downloadFromDevice<T_Value>(queue, hostDevice, valueBuffer, size);
        auto const orderDesc = stableOrderOfKeys(keysOriginal, std::greater<T_Key>{});
        for(std::size_t i = 0u; i < size; ++i)
            CHECK(static_cast<std::size_t>(descValues[i]) == orderDesc[i]);
    }

    template<unsigned T_Axis, typename T_KeyView, typename T_ValueView, typename T_Key, typename T_Compare>
    void checkPairAlong(
        T_KeyView const& originalKeyView,
        T_KeyView const& resultKeyView,
        T_ValueView const& resultValueView,
        std::vector<T_Key> const& originalKeys,
        T_Compare compare,
        bool stable)
    {
        auto const originalOffsets = logicalOffsets(originalKeyView);
        auto const originalSlices = logicalSliceOffsets<T_Axis>(originalKeyView);
        auto const keySlices = logicalSliceOffsets<T_Axis>(resultKeyView);
        auto const valueSlices = logicalSliceOffsets<T_Axis>(resultValueView);
        REQUIRE(originalSlices.size() == keySlices.size());
        REQUIRE(originalSlices.size() == valueSlices.size());
        auto const* keyBase = resultKeyView.data();
        auto const* valueBase = resultValueView.data();
        for(std::size_t slice = 0u; slice < keySlices.size(); ++slice)
        {
            REQUIRE(keySlices[slice].size() == valueSlices[slice].size());
            std::size_t const sliceLength = keySlices[slice].size();
            std::vector<T_Key> sliceKeys;
            std::vector<std::size_t> ids;
            sliceKeys.reserve(sliceLength);
            ids.reserve(sliceLength);
            for(std::size_t k = 0u; k < sliceLength; ++k)
            {
                auto const key = keyBase[keySlices[slice][k]];
                auto const id = static_cast<std::size_t>(valueBase[valueSlices[slice][k]]);
                REQUIRE(id < originalKeys.size());
                CHECK(key == originalKeys[id]);
                sliceKeys.push_back(key);
                ids.push_back(id);
            }
            for(std::size_t k = 1u; k < sliceLength; ++k)
                CHECK(!compare(sliceKeys[k], sliceKeys[k - 1u]));
            if(stable)
            {
                std::vector<std::size_t> originalIds;
                originalIds.reserve(sliceLength);
                for(auto offset : originalSlices[slice])
                {
                    auto const it = std::find(originalOffsets.begin(), originalOffsets.end(), offset);
                    REQUIRE(it != originalOffsets.end());
                    originalIds.push_back(static_cast<std::size_t>(it - originalOffsets.begin()));
                }
                std::stable_sort(
                    originalIds.begin(),
                    originalIds.end(),
                    [&](std::size_t a, std::size_t b) { return compare(originalKeys[a], originalKeys[b]); });
                CHECK(ids == originalIds);
            }
        }
    }

    template<unsigned T_Axis, typename T_Device, typename T_Queue, typename T_Exec, typename T_HostDevice>
    void runPaddedPairAxis(
        T_Device const& device,
        T_Queue& queue,
        T_Exec const& exec,
        T_HostDevice const& hostDevice,
        std::vector<std::int32_t> const& keyStorage,
        std::vector<std::uint64_t> const& valueStorage,
        std::vector<std::int32_t> const& keysOriginal,
        std::vector<std::uint8_t> const& keySnapshot,
        std::vector<std::uint8_t> const& valueSnapshot,
        std::size_t keyRowPitch,
        std::size_t valueRowPitch,
        bool stable)
    {
        using Vec2 = alpaka::Vec<std::size_t, 2u>;
        constexpr std::size_t rows = 3u;
        constexpr std::size_t cols = 4u;
        auto hostKeyView = alpaka::makeView(
            hostDevice,
            const_cast<std::int32_t*>(keyStorage.data()),
            Vec2{rows, cols},
            Vec2{keyRowPitch * sizeof(std::int32_t), sizeof(std::int32_t)});
        auto keyBuffer = allocDeviceCount<std::int32_t>(device, keyStorage.size());
        auto valueBuffer = allocDeviceCount<std::uint64_t>(device, valueStorage.size());
        auto deviceKeyView = alpaka::makeView(
            device,
            keyBuffer.data(),
            Vec2{rows, cols},
            Vec2{keyRowPitch * sizeof(std::int32_t), sizeof(std::int32_t)});
        auto deviceValueView = alpaka::makeView(
            device,
            valueBuffer.data(),
            Vec2{rows, cols},
            Vec2{valueRowPitch * sizeof(std::uint64_t), sizeof(std::uint64_t)});
        uploadToDevice(queue, hostDevice, keyBuffer, keyStorage);
        uploadToDevice(queue, hostDevice, valueBuffer, valueStorage);
        if(stable)
            alpaka::sort::onHost::stableSortByKeyAlong(
                queue,
                exec,
                deviceKeyView,
                deviceValueView,
                alpaka::sort::Axis<T_Axis>{});
        else
            alpaka::sort::onHost::sortByKeyAlong(
                queue,
                exec,
                deviceKeyView,
                deviceValueView,
                alpaka::sort::Axis<T_Axis>{});
        auto keyResult = downloadFromDevice<std::int32_t>(queue, hostDevice, keyBuffer, keyStorage.size());
        auto valueResult = downloadFromDevice<std::uint64_t>(queue, hostDevice, valueBuffer, valueStorage.size());
        auto resultKeyView = alpaka::makeView(
            hostDevice,
            keyResult.data(),
            Vec2{rows, cols},
            Vec2{keyRowPitch * sizeof(std::int32_t), sizeof(std::int32_t)});
        auto resultValueView = alpaka::makeView(
            hostDevice,
            valueResult.data(),
            Vec2{rows, cols},
            Vec2{valueRowPitch * sizeof(std::uint64_t), sizeof(std::uint64_t)});
        checkPairAlong<T_Axis>(
            hostKeyView,
            resultKeyView,
            resultValueView,
            keysOriginal,
            std::less<std::int32_t>{},
            stable);
        checkPaddingUntouched(resultKeyView, keyResult.data(), keyResult.size() * sizeof(std::int32_t), keySnapshot);
        checkPaddingUntouched(
            resultValueView,
            valueResult.data(),
            valueResult.size() * sizeof(std::uint64_t),
            valueSnapshot);
    }

} // namespace

TEMPLATE_LIST_TEST_CASE("pairs sortByKey sizes distributions and types", "[unit][sort]", TestBackends)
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
        runPairSizeMatrix<std::int32_t, std::uint64_t>(device, queue, exec);
        runPairSizeMatrix<std::uint32_t, std::int32_t>(device, queue, exec);
        runPairSizeMatrix<std::int64_t, std::uint32_t>(device, queue, exec);
        runPairSizeMatrix<std::uint64_t, std::uint64_t>(device, queue, exec);
        runPairSizeMatrix<float, std::uint32_t>(device, queue, exec);
        if(deviceSupportsDouble(device))
            runPairSizeMatrix<double, std::uint64_t>(device, queue, exec);

        checkStablePairs1D<std::int32_t, std::uint32_t>(device, queue, exec, 257u);
        checkStablePairs1D<std::uint64_t, std::uint64_t>(device, queue, exec, 1025u);
        checkStablePairs1D<float, std::uint32_t>(device, queue, exec, 255u);
    }
}

TEMPLATE_LIST_TEST_CASE("pairs layouts pitches axes padding and empty", "[unit][sort]", TestBackends)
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

        // Keys padded, values contiguous.
        {
            constexpr std::size_t rows = 3u;
            constexpr std::size_t cols = 4u;
            constexpr std::size_t count = rows * cols;
            constexpr std::size_t keyRowPitch = 7u;
            auto const keysOriginal = makeData<std::int32_t>(Distribution::DuplicateHeavy, count, 101u);
            std::vector<std::uint64_t> valuesOriginal(count);
            for(std::size_t i = 0u; i < count; ++i)
                valuesOriginal[i] = i;
            std::vector<std::int32_t> keyStorage(rows * keyRowPitch, Sentinel);
            auto hostKeyView = alpaka::makeView(
                hostDevice,
                keyStorage.data(),
                Vec2{rows, cols},
                Vec2{keyRowPitch * sizeof(std::int32_t), sizeof(std::int32_t)});
            writeLogical(hostKeyView, keysOriginal);
            auto const keySnapshot = snapshotBytes(hostKeyView, keyStorage.size() * sizeof(std::int32_t));

            auto keyBuffer = allocDeviceCount<std::int32_t>(device, keyStorage.size());
            auto valueBuffer = allocDeviceCount<std::uint64_t>(device, count);
            auto deviceKeyView = alpaka::makeView(
                device,
                keyBuffer.data(),
                Vec2{rows, cols},
                Vec2{keyRowPitch * sizeof(std::int32_t), sizeof(std::int32_t)});
            auto deviceValueView = alpaka::makeView(device, valueBuffer.data(), Vec2{rows, cols});
            uploadToDevice(queue, hostDevice, keyBuffer, keyStorage);
            uploadToDevice(queue, hostDevice, valueBuffer, valuesOriginal);
            alpaka::sort::onHost::sortByKeyAll(queue, exec, deviceKeyView, deviceValueView);
            auto keyResult = downloadFromDevice<std::int32_t>(queue, hostDevice, keyBuffer, keyStorage.size());
            auto valueResult = downloadFromDevice<std::uint64_t>(queue, hostDevice, valueBuffer, count);
            auto resultKeyView = alpaka::makeView(
                hostDevice,
                keyResult.data(),
                Vec2{rows, cols},
                Vec2{keyRowPitch * sizeof(std::int32_t), sizeof(std::int32_t)});
            auto keysNow = readLogical(resultKeyView);
            CHECK(keysNow == sortedCopy(keysOriginal, std::less<std::int32_t>{}));
            for(std::size_t i = 0u; i < count; ++i)
                CHECK(keysNow[i] == keysOriginal[static_cast<std::size_t>(valueResult[i])]);
            checkPaddingUntouched(
                resultKeyView,
                keyResult.data(),
                keyResult.size() * sizeof(std::int32_t),
                keySnapshot);
        }

        // Keys contiguous, values padded with a different pitch.
        {
            constexpr std::size_t rows = 3u;
            constexpr std::size_t cols = 4u;
            constexpr std::size_t count = rows * cols;
            constexpr std::size_t valueRowPitch = 6u;
            auto const keysOriginal = makeData<std::int32_t>(Distribution::DuplicateHeavy, count, 107u);
            std::vector<std::uint64_t> valuesOriginal(count);
            for(std::size_t i = 0u; i < count; ++i)
                valuesOriginal[i] = i;
            std::vector<std::uint64_t> valueStorage(rows * valueRowPitch, Sentinel64);
            auto hostValueView = alpaka::makeView(
                hostDevice,
                valueStorage.data(),
                Vec2{rows, cols},
                Vec2{valueRowPitch * sizeof(std::uint64_t), sizeof(std::uint64_t)});
            writeLogical(hostValueView, valuesOriginal);
            auto const valueSnapshot = snapshotBytes(hostValueView, valueStorage.size() * sizeof(std::uint64_t));

            auto keyBuffer = allocDeviceCount<std::int32_t>(device, count);
            auto valueBuffer = allocDeviceCount<std::uint64_t>(device, valueStorage.size());
            auto deviceKeyView = alpaka::makeView(device, keyBuffer.data(), Vec2{rows, cols});
            auto deviceValueView = alpaka::makeView(
                device,
                valueBuffer.data(),
                Vec2{rows, cols},
                Vec2{valueRowPitch * sizeof(std::uint64_t), sizeof(std::uint64_t)});
            uploadToDevice(queue, hostDevice, keyBuffer, keysOriginal);
            uploadToDevice(queue, hostDevice, valueBuffer, valueStorage);
            alpaka::sort::onHost::sortByKeyAll(queue, exec, deviceKeyView, deviceValueView);
            auto keyResult = downloadFromDevice<std::int32_t>(queue, hostDevice, keyBuffer, count);
            auto valueResult = downloadFromDevice<std::uint64_t>(queue, hostDevice, valueBuffer, valueStorage.size());
            auto resultValueView = alpaka::makeView(
                hostDevice,
                valueResult.data(),
                Vec2{rows, cols},
                Vec2{valueRowPitch * sizeof(std::uint64_t), sizeof(std::uint64_t)});
            CHECK(keyResult == sortedCopy(keysOriginal, std::less<std::int32_t>{}));
            auto valuesNow = readLogical(resultValueView);
            for(std::size_t i = 0u; i < count; ++i)
                CHECK(keyResult[i] == keysOriginal[static_cast<std::size_t>(valuesNow[i])]);
            checkPaddingUntouched(
                resultValueView,
                valueResult.data(),
                valueResult.size() * sizeof(std::uint64_t),
                valueSnapshot);
        }

        // Both padded with different pitches and stable pairing.
        {
            constexpr std::size_t rows = 3u;
            constexpr std::size_t cols = 4u;
            constexpr std::size_t count = rows * cols;
            constexpr std::size_t keyRowPitch = 7u;
            constexpr std::size_t valueRowPitch = 5u;
            auto const keysOriginal = makeData<std::int32_t>(Distribution::DuplicateHeavy, count, 109u);
            std::vector<std::uint64_t> valuesOriginal(count);
            for(std::size_t i = 0u; i < count; ++i)
                valuesOriginal[i] = i;
            std::vector<std::int32_t> keyStorage(rows * keyRowPitch, Sentinel);
            std::vector<std::uint64_t> valueStorage(rows * valueRowPitch, Sentinel64);
            auto hostKeyView = alpaka::makeView(
                hostDevice,
                keyStorage.data(),
                Vec2{rows, cols},
                Vec2{keyRowPitch * sizeof(std::int32_t), sizeof(std::int32_t)});
            auto hostValueView = alpaka::makeView(
                hostDevice,
                valueStorage.data(),
                Vec2{rows, cols},
                Vec2{valueRowPitch * sizeof(std::uint64_t), sizeof(std::uint64_t)});
            writeLogical(hostKeyView, keysOriginal);
            writeLogical(hostValueView, valuesOriginal);
            auto const keySnapshot = snapshotBytes(hostKeyView, keyStorage.size() * sizeof(std::int32_t));
            auto const valueSnapshot = snapshotBytes(hostValueView, valueStorage.size() * sizeof(std::uint64_t));

            auto keyBuffer = allocDeviceCount<std::int32_t>(device, keyStorage.size());
            auto valueBuffer = allocDeviceCount<std::uint64_t>(device, valueStorage.size());
            auto deviceKeyView = alpaka::makeView(
                device,
                keyBuffer.data(),
                Vec2{rows, cols},
                Vec2{keyRowPitch * sizeof(std::int32_t), sizeof(std::int32_t)});
            auto deviceValueView = alpaka::makeView(
                device,
                valueBuffer.data(),
                Vec2{rows, cols},
                Vec2{valueRowPitch * sizeof(std::uint64_t), sizeof(std::uint64_t)});
            uploadToDevice(queue, hostDevice, keyBuffer, keyStorage);
            uploadToDevice(queue, hostDevice, valueBuffer, valueStorage);
            alpaka::sort::onHost::stableSortByKeyAll(queue, exec, deviceKeyView, deviceValueView);
            auto keyResult = downloadFromDevice<std::int32_t>(queue, hostDevice, keyBuffer, keyStorage.size());
            auto valueResult = downloadFromDevice<std::uint64_t>(queue, hostDevice, valueBuffer, valueStorage.size());
            auto resultKeyView = alpaka::makeView(
                hostDevice,
                keyResult.data(),
                Vec2{rows, cols},
                Vec2{keyRowPitch * sizeof(std::int32_t), sizeof(std::int32_t)});
            auto resultValueView = alpaka::makeView(
                hostDevice,
                valueResult.data(),
                Vec2{rows, cols},
                Vec2{valueRowPitch * sizeof(std::uint64_t), sizeof(std::uint64_t)});
            auto keysNow = readLogical(resultKeyView);
            auto valuesNow = readLogical(resultValueView);
            auto const order = stableOrderOfKeys(keysOriginal, std::less<std::int32_t>{});
            for(std::size_t i = 0u; i < count; ++i)
            {
                CHECK(keysNow[i] == keysOriginal[order[i]]);
                CHECK(static_cast<std::size_t>(valuesNow[i]) == order[i]);
            }
            checkPaddingUntouched(
                resultKeyView,
                keyResult.data(),
                keyResult.size() * sizeof(std::int32_t),
                keySnapshot);
            checkPaddingUntouched(
                resultValueView,
                valueResult.data(),
                valueResult.size() * sizeof(std::uint64_t),
                valueSnapshot);
        }

        // Axis 0 and axis 1 on padded matrices with different pitches.
        {
            constexpr std::size_t rows = 3u;
            constexpr std::size_t cols = 4u;
            constexpr std::size_t count = rows * cols;
            constexpr std::size_t keyRowPitch = 7u;
            constexpr std::size_t valueRowPitch = 5u;
            auto const keysOriginal = makeData<std::int32_t>(Distribution::DuplicateHeavy, count, 131u);
            std::vector<std::uint64_t> valuesOriginal(count);
            for(std::size_t i = 0u; i < count; ++i)
                valuesOriginal[i] = i;
            std::vector<std::int32_t> keyStorage(rows * keyRowPitch, Sentinel);
            std::vector<std::uint64_t> valueStorage(rows * valueRowPitch, Sentinel64);
            auto hostKeyView = alpaka::makeView(
                hostDevice,
                keyStorage.data(),
                Vec2{rows, cols},
                Vec2{keyRowPitch * sizeof(std::int32_t), sizeof(std::int32_t)});
            auto hostValueView = alpaka::makeView(
                hostDevice,
                valueStorage.data(),
                Vec2{rows, cols},
                Vec2{valueRowPitch * sizeof(std::uint64_t), sizeof(std::uint64_t)});
            writeLogical(hostKeyView, keysOriginal);
            writeLogical(hostValueView, valuesOriginal);
            auto const keySnapshot = snapshotBytes(hostKeyView, keyStorage.size() * sizeof(std::int32_t));
            auto const valueSnapshot = snapshotBytes(hostValueView, valueStorage.size() * sizeof(std::uint64_t));

            runPaddedPairAxis<1u>(
                device,
                queue,
                exec,
                hostDevice,
                keyStorage,
                valueStorage,
                keysOriginal,
                keySnapshot,
                valueSnapshot,
                keyRowPitch,
                valueRowPitch,
                false);
            runPaddedPairAxis<0u>(
                device,
                queue,
                exec,
                hostDevice,
                keyStorage,
                valueStorage,
                keysOriginal,
                keySnapshot,
                valueSnapshot,
                keyRowPitch,
                valueRowPitch,
                true);
        }

        // Empty and length-one inputs are no-ops.
        {
            std::vector<std::int32_t> const emptyKeys(4u, Sentinel);
            std::vector<std::uint64_t> const emptyValues(4u, Sentinel64);
            auto keyBuffer = allocDeviceCount<std::int32_t>(device, emptyKeys.size());
            auto valueBuffer = allocDeviceCount<std::uint64_t>(device, emptyValues.size());
            auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{0u});
            auto valueView = alpaka::makeView(device, valueBuffer.data(), Vec1{0u});
            uploadToDevice(queue, hostDevice, keyBuffer, emptyKeys);
            uploadToDevice(queue, hostDevice, valueBuffer, emptyValues);
            REQUIRE_NOTHROW(alpaka::sort::onHost::sortByKey(queue, exec, keyView, valueView));
            REQUIRE_NOTHROW(alpaka::sort::onHost::stableSortByKey(queue, exec, keyView, valueView));
            alpaka::onHost::wait(queue);
            CHECK(downloadFromDevice<std::int32_t>(queue, hostDevice, keyBuffer, emptyKeys.size()) == emptyKeys);
            CHECK(
                downloadFromDevice<std::uint64_t>(queue, hostDevice, valueBuffer, emptyValues.size()) == emptyValues);

            std::vector<std::int32_t> const singleKey{7};
            std::vector<std::uint64_t> const singleValue{0xCAFEu};
            auto singleKeyBuffer = allocDeviceCount<std::int32_t>(device, 1u);
            auto singleValueBuffer = allocDeviceCount<std::uint64_t>(device, 1u);
            auto singleKeyView = alpaka::makeView(device, singleKeyBuffer.data(), Vec1{1u});
            auto singleValueView = alpaka::makeView(device, singleValueBuffer.data(), Vec1{1u});
            uploadToDevice(queue, hostDevice, singleKeyBuffer, singleKey);
            uploadToDevice(queue, hostDevice, singleValueBuffer, singleValue);
            alpaka::sort::onHost::sortByKey(queue, exec, singleKeyView, singleValueView);
            alpaka::onHost::wait(queue);
            CHECK(downloadFromDevice<std::int32_t>(queue, hostDevice, singleKeyBuffer, 1u) == singleKey);
            CHECK(downloadFromDevice<std::uint64_t>(queue, hostDevice, singleValueBuffer, 1u) == singleValue);
        }

        // Differing value sizes: Key32/Value64 and RecordKey/Value16.
        {
            std::vector<std::int32_t> const keys{4, 1, 3, 1, 2, 4};
            std::vector<std::uint64_t> const values{100, 200, 300, 400, 500, 600};
            auto keyBuffer = allocDeviceCount<std::int32_t>(device, keys.size());
            auto valueBuffer = allocDeviceCount<std::uint64_t>(device, values.size());
            auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{keys.size()});
            auto valueView = alpaka::makeView(device, valueBuffer.data(), Vec1{values.size()});
            uploadToDevice(queue, hostDevice, keyBuffer, keys);
            uploadToDevice(queue, hostDevice, valueBuffer, values);
            alpaka::sort::onHost::stableSortByKey(queue, exec, keyView, valueView);
            CHECK(
                downloadFromDevice<std::int32_t>(queue, hostDevice, keyBuffer, keys.size())
                == std::vector<std::int32_t>{1, 1, 2, 3, 4, 4});
            CHECK(
                downloadFromDevice<std::uint64_t>(queue, hostDevice, valueBuffer, values.size())
                == std::vector<std::uint64_t>{200, 400, 500, 300, 100, 600});
        }
        {
            std::vector<RecordKey> const keys{RecordKey{3u, 1}, RecordKey{1u, 2}, RecordKey{2u, 0}, RecordKey{1u, 1}};
            std::vector<std::uint16_t> const values{10, 20, 30, 40};
            auto keyBuffer = allocDeviceCount<RecordKey>(device, keys.size());
            auto valueBuffer = allocDeviceCount<std::uint16_t>(device, values.size());
            auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{keys.size()});
            auto valueView = alpaka::makeView(device, valueBuffer.data(), Vec1{values.size()});
            uploadToDevice(queue, hostDevice, keyBuffer, keys);
            uploadToDevice(queue, hostDevice, valueBuffer, values);
            alpaka::sort::onHost::stableSortByKey(queue, exec, keyView, valueView, RecordTagLess{});
            auto resultKeys = downloadFromDevice<RecordKey>(queue, hostDevice, keyBuffer, keys.size());
            auto resultValues = downloadFromDevice<std::uint16_t>(queue, hostDevice, valueBuffer, values.size());
            REQUIRE(resultKeys.size() == 4u);
            CHECK(resultKeys[0].tag == 1u);
            CHECK(resultKeys[1].tag == 1u);
            CHECK(resultKeys[2].tag == 2u);
            CHECK(resultKeys[3].tag == 3u);
            CHECK(resultValues[0] == 40u);
            CHECK(resultValues[1] == 20u);
            CHECK(resultValues[2] == 30u);
            CHECK(resultValues[3] == 10u);
        }
    }
}

TEMPLATE_LIST_TEST_CASE("pairs default and anyExecutor resolution", "[unit][sort]", TestBackends)
{
    auto deviceExec = getDeviceExecutorOrSkipTest(TestType::makeDict());
    auto device = getDevice(deviceExec);
    auto exec = getExecutor(deviceExec);
    auto queue = device.makeQueue();
    auto defaultExec = alpaka::onHost::defaultExecutor(queue.getDevice());
    auto const defaultAvailable = isSortBackendEnabledFor(device, defaultExec);
    auto const testAvailable = isSortBackendEnabledFor(device, exec);
    auto hostDevice = alpaka::onHost::makeHostDevice();
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    std::vector<int> const originalKeys{2, 1, 2, 1};
    std::vector<int> const originalValues{0, 1, 2, 3};
    std::vector<int> const expectedKeys{1, 1, 2, 2};
    std::vector<int> const expectedValues{1, 3, 0, 2};
    auto keyBuffer = allocDeviceCount<int>(device, originalKeys.size());
    auto valueBuffer = allocDeviceCount<int>(device, originalValues.size());
    auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{originalKeys.size()});
    auto valueView = alpaka::makeView(device, valueBuffer.data(), Vec1{originalValues.size()});

    auto checkCall
        = [&](auto const& expectationExec, bool available, auto&& call, auto&& verify, auto&& verifyUnchanged)
    {
        using ExpectExec = std::remove_cvref_t<decltype(expectationExec)>;
        if(available)
        {
            call();
            verify();
        }
        else
        {
            expectSortBackendUnavailable<ExpectExec>(call);
            alpaka::onHost::wait(queue);
            verifyUnchanged();
        }
    };

    auto checkStablePairs = [&](auto const& expectationExec, bool available, auto const& invoke)
    {
        auto call = [&]()
        {
            uploadToDevice(queue, hostDevice, keyBuffer, originalKeys);
            uploadToDevice(queue, hostDevice, valueBuffer, originalValues);
            invoke();
        };
        auto verify = [&]()
        {
            CHECK(downloadFromDevice<int>(queue, hostDevice, keyBuffer, originalKeys.size()) == expectedKeys);
            CHECK(downloadFromDevice<int>(queue, hostDevice, valueBuffer, originalValues.size()) == expectedValues);
        };
        auto verifyUnchanged = [&]()
        {
            CHECK(downloadFromDevice<int>(queue, hostDevice, keyBuffer, originalKeys.size()) == originalKeys);
            CHECK(downloadFromDevice<int>(queue, hostDevice, valueBuffer, originalValues.size()) == originalValues);
        };
        checkCall(expectationExec, available, call, verify, verifyUnchanged);
    };

    auto checkUnorderedPairs = [&](auto const& expectationExec, bool available, auto const& invoke)
    {
        auto call = [&]()
        {
            uploadToDevice(queue, hostDevice, keyBuffer, originalKeys);
            uploadToDevice(queue, hostDevice, valueBuffer, originalValues);
            invoke();
        };
        auto verify = [&]()
        {
            auto keys = downloadFromDevice<int>(queue, hostDevice, keyBuffer, originalKeys.size());
            auto values = downloadFromDevice<int>(queue, hostDevice, valueBuffer, originalValues.size());
            CHECK(keys == expectedKeys);
            REQUIRE(values.size() == keys.size());
            std::vector<bool> seen(values.size(), false);
            for(std::size_t i = 0u; i < values.size(); ++i)
            {
                std::size_t const id = static_cast<std::size_t>(values[i]);
                REQUIRE(id < values.size());
                CHECK(!seen[id]);
                seen[id] = true;
                CHECK(keys[i] == originalKeys[id]);
            }
        };
        auto verifyUnchanged = [&]()
        {
            CHECK(downloadFromDevice<int>(queue, hostDevice, keyBuffer, originalKeys.size()) == originalKeys);
            CHECK(downloadFromDevice<int>(queue, hostDevice, valueBuffer, originalValues.size()) == originalValues);
        };
        checkCall(expectationExec, available, call, verify, verifyUnchanged);
    };

    checkStablePairs(
        defaultExec,
        defaultAvailable,
        [&]() { alpaka::sort::onHost::stableSortByKey(queue, keyView, valueView); });
    checkStablePairs(
        defaultExec,
        defaultAvailable,
        [&]() { alpaka::sort::onHost::stableSortByKey(queue, alpaka::exec::anyExecutor, keyView, valueView); });
    checkStablePairs(
        exec,
        testAvailable,
        [&]() { alpaka::sort::onHost::stableSortByKey(queue, exec, keyView, valueView); });
    checkUnorderedPairs(
        defaultExec,
        defaultAvailable,
        [&]() { alpaka::sort::onHost::sortByKey(queue, keyView, valueView); });
    checkUnorderedPairs(
        defaultExec,
        defaultAvailable,
        [&]() { alpaka::sort::onHost::sortByKey(queue, alpaka::exec::anyExecutor, keyView, valueView); });
    checkUnorderedPairs(
        exec,
        testAvailable,
        [&]() { alpaka::sort::onHost::sortByKey(queue, exec, keyView, valueView); });
}
