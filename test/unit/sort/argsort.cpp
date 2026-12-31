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
#include <limits>
#include <type_traits>
#include <vector>

#include "test.hpp"

using namespace alpakaVendor::test;
using namespace alpakaVendor::test::sort;

namespace
{
    constexpr int Sentinel = static_cast<int>(0xA5A5'A5A5u);
    constexpr std::uint32_t IndexSentinel = 0xFFFF'FFFFu;

    template<typename T_Key, typename T_Index, typename T_Compare>
    void checkArgsortResult(
        std::vector<T_Key> const& keys,
        std::vector<T_Index> const& indices,
        std::vector<T_Key> const& originalKeys,
        T_Compare compare,
        bool stable)
    {
        REQUIRE(keys == originalKeys);
        std::size_t const count = keys.size();
        REQUIRE(indices.size() == count);
        std::vector<bool> seen(count, false);
        for(std::size_t i = 0u; i < count; ++i)
        {
            auto const index = static_cast<std::size_t>(indices[i]);
            REQUIRE(index < count);
            CHECK(!seen[index]);
            seen[index] = true;
            if(i > 0u)
                CHECK(!compare(keys[index], keys[static_cast<std::size_t>(indices[i - 1u])]));
        }
        if(stable)
        {
            auto const order = stableOrderOfKeys(originalKeys, compare);
            REQUIRE(order.size() == count);
            for(std::size_t i = 0u; i < count; ++i)
                CHECK(static_cast<std::size_t>(indices[i]) == order[i]);
        }
    }

    template<typename T_Key, typename T_Index, typename T_Device, typename T_Queue, typename T_Exec>
    void runArgsortSizeMatrix(T_Device const& device, T_Queue& queue, T_Exec const& exec, bool stable)
    {
        auto hostDevice = alpaka::onHost::makeHostDevice();
        using Vec1 = alpaka::Vec<std::size_t, 1u>;
        for(std::size_t size : SortSizes)
        {
            for(auto distribution : AllDistributions)
            {
                auto keysOriginal = makeData<T_Key>(distribution, size, 0x55aa'0000u + size);
                std::vector<T_Index> indices(size, static_cast<T_Index>(0));
                auto keyBuffer = allocDeviceCount<T_Key>(device, size);
                auto indexBuffer = allocDeviceCount<T_Index>(device, size);
                auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{size});
                auto indexView = alpaka::makeView(device, indexBuffer.data(), Vec1{size});
                uploadToDevice(queue, hostDevice, keyBuffer, keysOriginal);
                uploadToDevice(queue, hostDevice, indexBuffer, indices);
                if(stable)
                    alpaka::sort::onHost::stableArgsort(queue, exec, keyView, indexView);
                else
                    alpaka::sort::onHost::argsort(queue, exec, keyView, indexView);
                auto keys = downloadFromDevice<T_Key>(queue, hostDevice, keyBuffer, size);
                auto resultIndices = downloadFromDevice<T_Index>(queue, hostDevice, indexBuffer, size);
                auto hostKeyView = alpaka::makeView(hostDevice, keys.data(), Vec1{size});
                auto hostOriginalView
                    = alpaka::makeView(hostDevice, const_cast<T_Key*>(keysOriginal.data()), Vec1{size});
                checkSameBytes(
                    snapshotBytes(hostOriginalView, size * sizeof(T_Key)),
                    snapshotBytes(hostKeyView, size * sizeof(T_Key)));
                checkArgsortResult(keys, resultIndices, keysOriginal, std::less<T_Key>{}, stable);
            }
        }
    }

    template<unsigned T_Axis, typename T_KeyView, typename T_IndexView, typename T_Compare>
    void checkAxisArgsort(
        T_KeyView const& originalKeyView,
        T_KeyView const& resultKeyView,
        T_IndexView const& resultIndexView,
        T_Compare compare,
        bool stable)
    {
        using Key = ViewElement_t<T_KeyView>;
        using Index = ViewElement_t<T_IndexView>;
        auto const originalSlices = logicalSliceOffsets<T_Axis>(originalKeyView);
        auto const keySlices = logicalSliceOffsets<T_Axis>(resultKeyView);
        auto const indexSlices = logicalSliceOffsets<T_Axis>(resultIndexView);
        REQUIRE(originalSlices.size() == keySlices.size());
        REQUIRE(originalSlices.size() == indexSlices.size());
        auto const* originalKeyBase = originalKeyView.data();
        auto const* resultKeyBase = resultKeyView.data();
        auto const* indexBase = resultIndexView.data();
        for(std::size_t slice = 0u; slice < originalSlices.size(); ++slice)
        {
            std::size_t const sliceLength = originalSlices[slice].size();
            REQUIRE(keySlices[slice].size() == sliceLength);
            REQUIRE(indexSlices[slice].size() == sliceLength);
            std::vector<Key> originalKeys;
            std::vector<Index> indices;
            originalKeys.reserve(sliceLength);
            indices.reserve(sliceLength);
            for(std::size_t k = 0u; k < sliceLength; ++k)
            {
                auto const key = originalKeyBase[originalSlices[slice][k]];
                CHECK(resultKeyBase[keySlices[slice][k]] == key);
                originalKeys.push_back(key);
                indices.push_back(indexBase[indexSlices[slice][k]]);
            }
            std::vector<bool> seen(sliceLength, false);
            for(std::size_t k = 0u; k < sliceLength; ++k)
            {
                auto const index = static_cast<std::size_t>(indices[k]);
                REQUIRE(index < sliceLength);
                CHECK(!seen[index]);
                seen[index] = true;
                if(k > 0u)
                    CHECK(!compare(originalKeys[index], originalKeys[static_cast<std::size_t>(indices[k - 1u])]));
            }
            if(stable)
            {
                auto const order = stableOrderOfKeys(originalKeys, compare);
                for(std::size_t k = 0u; k < sliceLength; ++k)
                    CHECK(static_cast<std::size_t>(indices[k]) == order[k]);
            }
        }
    }

    template<unsigned T_Axis, typename T_Device, typename T_Queue, typename T_Exec, typename T_HostDevice>
    void run3DArgsortAxis(
        T_Device const& device,
        T_Queue& queue,
        T_Exec const& exec,
        T_HostDevice const& hostDevice,
        std::vector<std::int32_t> const& keys3,
        std::vector<std::uint32_t> const& indices3)
    {
        using Vec3 = alpaka::Vec<std::size_t, 3u>;
        auto keyBuffer = allocDeviceCount<std::int32_t>(device, keys3.size());
        auto indexBuffer = allocDeviceCount<std::uint32_t>(device, indices3.size());
        auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec3{2u, 3u, 4u});
        auto indexView = alpaka::makeView(device, indexBuffer.data(), Vec3{2u, 3u, 4u});
        auto originalHostKeyView
            = alpaka::makeView(hostDevice, const_cast<std::int32_t*>(keys3.data()), Vec3{2u, 3u, 4u});
        uploadToDevice(queue, hostDevice, keyBuffer, keys3);
        uploadToDevice(queue, hostDevice, indexBuffer, indices3);
        alpaka::sort::onHost::argsortAlong(queue, exec, keyView, indexView, alpaka::sort::Axis<T_Axis>{});
        auto resultKeys = downloadFromDevice<std::int32_t>(queue, hostDevice, keyBuffer, keys3.size());
        auto resultIndices = downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, indices3.size());
        auto resultHostKeyView = alpaka::makeView(hostDevice, resultKeys.data(), Vec3{2u, 3u, 4u});
        auto resultHostIndexView = alpaka::makeView(hostDevice, resultIndices.data(), Vec3{2u, 3u, 4u});
        checkAxisArgsort<T_Axis>(
            originalHostKeyView,
            resultHostKeyView,
            resultHostIndexView,
            std::less<std::int32_t>{},
            false);
    }

} // namespace

TEMPLATE_LIST_TEST_CASE("argsort sizes distributions and types", "[unit][sort]", TestBackends)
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
        runArgsortSizeMatrix<std::int32_t, std::uint32_t>(device, queue, exec, true);
        runArgsortSizeMatrix<std::uint32_t, std::uint64_t>(device, queue, exec, true);
        runArgsortSizeMatrix<std::int64_t, std::uint32_t>(device, queue, exec, true);
        runArgsortSizeMatrix<std::uint64_t, alpaka::sort::DefaultIndex>(device, queue, exec, true);
        runArgsortSizeMatrix<float, std::uint32_t>(device, queue, exec, true);
        if(deviceSupportsDouble(device))
            runArgsortSizeMatrix<double, alpaka::sort::DefaultIndex>(device, queue, exec, true);
        runArgsortSizeMatrix<std::int32_t, std::uint32_t>(device, queue, exec, false);
        runArgsortSizeMatrix<std::uint32_t, alpaka::sort::DefaultIndex>(device, queue, exec, false);
    }
}

TEMPLATE_LIST_TEST_CASE("argsort layouts padding guards and axis local indices", "[unit][sort]", TestBackends)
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
        using Vec2 = alpaka::Vec<std::size_t, 2u>;

        // Axis-local indices for the guide matrix and a 3D view.
        {
            std::vector<std::int32_t> const keysOriginal{9, 2, 7, 4, 8, 3};
            std::vector<std::uint32_t> const indicesOriginal(6u, IndexSentinel);
            auto keyBuffer = allocDeviceCount<std::int32_t>(device, keysOriginal.size());
            auto indexBuffer = allocDeviceCount<std::uint32_t>(device, indicesOriginal.size());
            auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec2{2u, 3u});
            auto indexView = alpaka::makeView(device, indexBuffer.data(), Vec2{2u, 3u});
            auto originalHostKeyView
                = alpaka::makeView(hostDevice, const_cast<std::int32_t*>(keysOriginal.data()), Vec2{2u, 3u});
            uploadToDevice(queue, hostDevice, keyBuffer, keysOriginal);
            uploadToDevice(queue, hostDevice, indexBuffer, indicesOriginal);
            alpaka::sort::onHost::argsortAlong(queue, exec, keyView, indexView, alpaka::sort::Axis<1>{});
            auto keys = downloadFromDevice<std::int32_t>(queue, hostDevice, keyBuffer, keysOriginal.size());
            auto indices = downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, indicesOriginal.size());
            CHECK((indices == std::vector<std::uint32_t>{1u, 2u, 0u, 2u, 0u, 1u}));
            auto hostKeyView = alpaka::makeView(hostDevice, keys.data(), Vec2{2u, 3u});
            auto hostIndexView = alpaka::makeView(hostDevice, indices.data(), Vec2{2u, 3u});
            checkSameBytes(
                snapshotBytes(originalHostKeyView, keysOriginal.size() * sizeof(std::int32_t)),
                snapshotBytes(hostKeyView, keysOriginal.size() * sizeof(std::int32_t)));
            checkAxisArgsort<1u>(originalHostKeyView, hostKeyView, hostIndexView, std::less<std::int32_t>{}, false);

            uploadToDevice(queue, hostDevice, keyBuffer, keysOriginal);
            uploadToDevice(queue, hostDevice, indexBuffer, indicesOriginal);
            alpaka::sort::onHost::argsortAlong(queue, exec, keyView, indexView, alpaka::sort::Axis<0>{});
            auto axis0Indices
                = downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, indicesOriginal.size());
            CHECK((axis0Indices == std::vector<std::uint32_t>{1u, 0u, 1u, 0u, 1u, 0u}));
            for(auto index : axis0Indices)
                CHECK(index < 2u);

            uploadToDevice(queue, hostDevice, keyBuffer, keysOriginal);
            uploadToDevice(queue, hostDevice, indexBuffer, indicesOriginal);
            alpaka::sort::onHost::stableArgsortAlong(queue, exec, keyView, indexView, alpaka::sort::Axis<1>{});
            auto stableIndices
                = downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, indicesOriginal.size());
            CHECK((stableIndices == std::vector<std::uint32_t>{1u, 2u, 0u, 2u, 0u, 1u}));

            uploadToDevice(queue, hostDevice, keyBuffer, keysOriginal);
            uploadToDevice(queue, hostDevice, indexBuffer, indicesOriginal);
            alpaka::sort::onHost::stableArgsortAlong(queue, exec, keyView, indexView, alpaka::sort::Axis<0>{});
            auto stableAxis0Indices
                = downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, indicesOriginal.size());
            CHECK((stableAxis0Indices == std::vector<std::uint32_t>{1u, 0u, 1u, 0u, 1u, 0u}));
            auto stableAxis0Keys = downloadFromDevice<std::int32_t>(queue, hostDevice, keyBuffer, keysOriginal.size());
            auto stableAxis0HostKeyView = alpaka::makeView(hostDevice, stableAxis0Keys.data(), Vec2{2u, 3u});
            auto stableAxis0HostIndexView = alpaka::makeView(hostDevice, stableAxis0Indices.data(), Vec2{2u, 3u});
            checkSameBytes(
                snapshotBytes(originalHostKeyView, keysOriginal.size() * sizeof(std::int32_t)),
                snapshotBytes(stableAxis0HostKeyView, keysOriginal.size() * sizeof(std::int32_t)));
            checkAxisArgsort<0u>(
                originalHostKeyView,
                stableAxis0HostKeyView,
                stableAxis0HostIndexView,
                std::less<std::int32_t>{},
                true);

            // Stable argsortAll directly on a multidimensional view with duplicate keys.
            std::vector<std::int32_t> const stableAllKeys{5, 1, 4, 2, 3, 2};
            std::vector<std::uint32_t> const stableAllIndices(6u, IndexSentinel);
            uploadToDevice(queue, hostDevice, keyBuffer, stableAllKeys);
            uploadToDevice(queue, hostDevice, indexBuffer, stableAllIndices);
            alpaka::sort::onHost::stableArgsortAll(queue, exec, keyView, indexView);
            auto stableAllKeysResult
                = downloadFromDevice<std::int32_t>(queue, hostDevice, keyBuffer, stableAllKeys.size());
            auto stableAllIndexResult
                = downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, stableAllIndices.size());
            checkArgsortResult(
                stableAllKeysResult,
                stableAllIndexResult,
                stableAllKeys,
                std::less<std::int32_t>{},
                true);

            // 3D axis local ranges.
            std::vector<std::int32_t> const keys3 = makeData<std::int32_t>(Distribution::RandomSeeded, 24u, 191u);
            std::vector<std::uint32_t> const indices3(24u, 0u);
            run3DArgsortAxis<0u>(device, queue, exec, hostDevice, keys3, indices3);
            run3DArgsortAxis<1u>(device, queue, exec, hostDevice, keys3, indices3);
            run3DArgsortAxis<2u>(device, queue, exec, hostDevice, keys3, indices3);
        }

        // Padded keys and indices with differing pitches and padding guards.
        {
            constexpr std::size_t rows = 3u;
            constexpr std::size_t cols = 4u;
            constexpr std::size_t keyPitch = 7u;
            constexpr std::size_t indexPitch = 6u;
            constexpr std::size_t keyStorageSize = rows * keyPitch;
            constexpr std::size_t indexStorageSize = rows * indexPitch;
            auto const keysOriginal = makeData<std::int32_t>(Distribution::DuplicateHeavy, rows * cols, 177u);
            std::vector<std::int32_t> keyStorage(keyStorageSize, Sentinel);
            std::vector<std::uint32_t> indexStorage(indexStorageSize, IndexSentinel);
            auto hostKeyView = alpaka::makeView(
                hostDevice,
                keyStorage.data(),
                Vec2{rows, cols},
                Vec2{keyPitch * sizeof(std::int32_t), sizeof(std::int32_t)});
            auto hostIndexView = alpaka::makeView(
                hostDevice,
                indexStorage.data(),
                Vec2{rows, cols},
                Vec2{indexPitch * sizeof(std::uint32_t), sizeof(std::uint32_t)});
            writeLogical(hostKeyView, keysOriginal);
            writeLogical(hostIndexView, std::vector<std::uint32_t>(rows * cols, 0xFFFF'FFFFu));
            auto const keySnapshot = snapshotBytes(hostKeyView, keyStorageSize * sizeof(std::int32_t));
            auto const indexSnapshot = snapshotBytes(hostIndexView, indexStorageSize * sizeof(std::uint32_t));

            auto keyBuffer = allocDeviceCount<std::int32_t>(device, keyStorageSize);
            auto indexBuffer = allocDeviceCount<std::uint32_t>(device, indexStorageSize);
            auto deviceKeyView = alpaka::makeView(
                device,
                keyBuffer.data(),
                Vec2{rows, cols},
                Vec2{keyPitch * sizeof(std::int32_t), sizeof(std::int32_t)});
            auto deviceIndexView = alpaka::makeView(
                device,
                indexBuffer.data(),
                Vec2{rows, cols},
                Vec2{indexPitch * sizeof(std::uint32_t), sizeof(std::uint32_t)});
            uploadToDevice(queue, hostDevice, keyBuffer, keyStorage);
            uploadToDevice(queue, hostDevice, indexBuffer, indexStorage);
            alpaka::sort::onHost::argsortAll(queue, exec, deviceKeyView, deviceIndexView);
            auto resultKeys = downloadFromDevice<std::int32_t>(queue, hostDevice, keyBuffer, keyStorageSize);
            auto resultIndices = downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, indexStorageSize);
            auto resultKeyView = alpaka::makeView(
                hostDevice,
                resultKeys.data(),
                Vec2{rows, cols},
                Vec2{keyPitch * sizeof(std::int32_t), sizeof(std::int32_t)});
            auto resultIndexView = alpaka::makeView(
                hostDevice,
                resultIndices.data(),
                Vec2{rows, cols},
                Vec2{indexPitch * sizeof(std::uint32_t), sizeof(std::uint32_t)});
            CHECK(readLogical(resultKeyView) == keysOriginal);
            checkSameBytes(keySnapshot, snapshotBytes(resultKeyView, keyStorageSize * sizeof(std::int32_t)));
            checkPaddingUntouched(
                resultKeyView,
                resultKeys.data(),
                resultKeys.size() * sizeof(std::int32_t),
                keySnapshot);
            checkPaddingUntouched(
                resultIndexView,
                resultIndices.data(),
                resultIndices.size() * sizeof(std::uint32_t),
                indexSnapshot);
            auto logicalIndices = readLogical(resultIndexView);
            std::vector<bool> seen(rows * cols, false);
            for(auto index : logicalIndices)
            {
                REQUIRE(index < rows * cols);
                CHECK(!seen[index]);
                seen[index] = true;
            }
        }
    }
}

TEMPLATE_LIST_TEST_CASE("argsort length one empty and narrow index types", "[unit][sort]", TestBackends)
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

        // Length-one 1D argsort writes index zero.
        {
            std::vector<std::int32_t> const keys{7};
            std::vector<std::uint32_t> const indices{IndexSentinel};
            auto keyBuffer = allocDeviceCount<std::int32_t>(device, keys.size());
            auto indexBuffer = allocDeviceCount<std::uint32_t>(device, indices.size());
            auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{1u});
            auto indexView = alpaka::makeView(device, indexBuffer.data(), Vec1{1u});
            uploadToDevice(queue, hostDevice, keyBuffer, keys);
            uploadToDevice(queue, hostDevice, indexBuffer, indices);
            alpaka::sort::onHost::argsort(queue, exec, keyView, indexView);
            CHECK(
                downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, 1u)
                == std::vector<std::uint32_t>{0u});
            uploadToDevice(queue, hostDevice, indexBuffer, indices);
            alpaka::sort::onHost::stableArgsort(queue, exec, keyView, indexView);
            CHECK(
                downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, 1u)
                == std::vector<std::uint32_t>{0u});
        }

        // Length-one axis with multiple slices and padded index storage.
        {
            std::vector<std::int32_t> const keyStorage(2u * 3u, 0);
            std::vector<std::uint32_t> const indexStorage(2u * 3u, IndexSentinel);
            auto keyBuffer = allocDeviceCount<std::int32_t>(device, keyStorage.size());
            auto indexBuffer = allocDeviceCount<std::uint32_t>(device, indexStorage.size());
            auto keyView = alpaka::makeView(
                device,
                keyBuffer.data(),
                Vec2{2u, 1u},
                Vec2{3u * sizeof(std::int32_t), sizeof(std::int32_t)});
            auto indexView = alpaka::makeView(
                device,
                indexBuffer.data(),
                Vec2{2u, 1u},
                Vec2{3u * sizeof(std::uint32_t), sizeof(std::uint32_t)});
            uploadToDevice(queue, hostDevice, keyBuffer, keyStorage);
            uploadToDevice(queue, hostDevice, indexBuffer, indexStorage);
            alpaka::sort::onHost::argsortAlong(queue, exec, keyView, indexView, alpaka::sort::Axis<1>{});
            auto resultIndices
                = downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, indexStorage.size());
            CHECK(resultIndices[0] == 0u);
            CHECK(resultIndices[3] == 0u);
            CHECK(resultIndices[1] == IndexSentinel);
            CHECK(resultIndices[2] == IndexSentinel);
            CHECK(resultIndices[4] == IndexSentinel);
            CHECK(resultIndices[5] == IndexSentinel);
        }

        // Empty input is a no-op and leaves index storage untouched.
        {
            std::vector<std::int32_t> const keyStorage(4u, 0);
            std::vector<std::uint32_t> const indexStorage(4u, IndexSentinel);
            auto keyBuffer = allocDeviceCount<std::int32_t>(device, keyStorage.size());
            auto indexBuffer = allocDeviceCount<std::uint32_t>(device, indexStorage.size());
            auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{0u});
            auto indexView = alpaka::makeView(device, indexBuffer.data(), Vec1{0u});
            uploadToDevice(queue, hostDevice, keyBuffer, keyStorage);
            uploadToDevice(queue, hostDevice, indexBuffer, indexStorage);
            REQUIRE_NOTHROW(alpaka::sort::onHost::argsort(queue, exec, keyView, indexView));
            alpaka::onHost::wait(queue);
            CHECK(
                downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, indexStorage.size())
                == indexStorage);
        }

        // DefaultIndex, uint16 and uint8 valid index ranges.
        {
            std::vector<std::int32_t> const keysOriginal
                = makeData<std::int32_t>(Distribution::RandomSeeded, 1025u, 211u);
            std::vector<alpaka::sort::DefaultIndex> indices(1025u, 0u);
            auto keyBuffer = allocDeviceCount<std::int32_t>(device, keysOriginal.size());
            auto indexBuffer = allocDeviceCount<alpaka::sort::DefaultIndex>(device, indices.size());
            auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{keysOriginal.size()});
            auto indexView = alpaka::makeView(device, indexBuffer.data(), Vec1{indices.size()});
            uploadToDevice(queue, hostDevice, keyBuffer, keysOriginal);
            uploadToDevice(queue, hostDevice, indexBuffer, indices);
            alpaka::sort::onHost::argsort(queue, exec, keyView, indexView);
            auto keys = downloadFromDevice<std::int32_t>(queue, hostDevice, keyBuffer, keysOriginal.size());
            auto resultIndices
                = downloadFromDevice<alpaka::sort::DefaultIndex>(queue, hostDevice, indexBuffer, indices.size());
            checkArgsortResult(keys, resultIndices, keysOriginal, std::less<std::int32_t>{}, false);
        }
        {
            std::vector<std::int32_t> const keysOriginal
                = makeData<std::int32_t>(Distribution::RandomSeeded, 256u, 223u);
            std::vector<std::uint8_t> indices(256u, 0u);
            auto keyBuffer = allocDeviceCount<std::int32_t>(device, keysOriginal.size());
            auto indexBuffer = allocDeviceCount<std::uint8_t>(device, indices.size());
            auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{keysOriginal.size()});
            auto indexView = alpaka::makeView(device, indexBuffer.data(), Vec1{indices.size()});
            uploadToDevice(queue, hostDevice, keyBuffer, keysOriginal);
            uploadToDevice(queue, hostDevice, indexBuffer, indices);
            alpaka::sort::onHost::stableArgsort(queue, exec, keyView, indexView);
            auto keys = downloadFromDevice<std::int32_t>(queue, hostDevice, keyBuffer, keysOriginal.size());
            auto resultIndices = downloadFromDevice<std::uint8_t>(queue, hostDevice, indexBuffer, indices.size());
            checkArgsortResult(keys, resultIndices, keysOriginal, std::less<std::int32_t>{}, true);
        }
        {
            std::vector<std::int32_t> const keysOriginal
                = makeData<std::int32_t>(Distribution::RandomSeeded, 1025u, 227u);
            std::vector<std::uint16_t> indices(1025u, 0u);
            auto keyBuffer = allocDeviceCount<std::int32_t>(device, keysOriginal.size());
            auto indexBuffer = allocDeviceCount<std::uint16_t>(device, indices.size());
            auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{keysOriginal.size()});
            auto indexView = alpaka::makeView(device, indexBuffer.data(), Vec1{indices.size()});
            uploadToDevice(queue, hostDevice, keyBuffer, keysOriginal);
            uploadToDevice(queue, hostDevice, indexBuffer, indices);
            alpaka::sort::onHost::argsort(queue, exec, keyView, indexView);
            auto keys = downloadFromDevice<std::int32_t>(queue, hostDevice, keyBuffer, keysOriginal.size());
            auto resultIndices = downloadFromDevice<std::uint16_t>(queue, hostDevice, indexBuffer, indices.size());
            checkArgsortResult(keys, resultIndices, keysOriginal, std::less<std::int32_t>{}, false);
        }
    }
}

TEMPLATE_LIST_TEST_CASE("argsort custom nan last and signed zero stability", "[unit][sort]", TestBackends)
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

        // Custom bucket order comparator.
        {
            std::vector<int> const original{-5, 4, 3, 2, 1, 0, -1, -2, 9, 8};
            std::vector<std::uint32_t> indices(original.size(), 0u);
            auto keyBuffer = allocDeviceCount<int>(device, original.size());
            auto indexBuffer = allocDeviceCount<std::uint32_t>(device, indices.size());
            auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{original.size()});
            auto indexView = alpaka::makeView(device, indexBuffer.data(), Vec1{indices.size()});
            uploadToDevice(queue, hostDevice, keyBuffer, original);
            uploadToDevice(queue, hostDevice, indexBuffer, indices);
            alpaka::sort::onHost::argsort(queue, exec, keyView, indexView, BucketOrderLess{});
            auto keys = downloadFromDevice<int>(queue, hostDevice, keyBuffer, original.size());
            auto resultIndices = downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, indices.size());
            auto const order = stableOrderOfKeys(original, BucketOrderLess{});
            std::vector<std::uint32_t> expected(order.begin(), order.end());
            CHECK(resultIndices == expected);
            CHECK(keys == original);
        }

        // NaN-last argsort leaves NaN keys untouched and orders numbers first, NaNs last.
        {
            float const nan = std::numeric_limits<float>::quiet_NaN();
            float const inf = std::numeric_limits<float>::infinity();
            std::vector<float> const original{nan, 2.0f, -inf, nan, 0.0f, inf, -1.0f, nan, -0.0f};
            std::vector<std::uint32_t> const indices(original.size(), 0u);
            auto keyBuffer = allocDeviceCount<float>(device, original.size());
            auto indexBuffer = allocDeviceCount<std::uint32_t>(device, indices.size());
            auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{original.size()});
            auto indexView = alpaka::makeView(device, indexBuffer.data(), Vec1{indices.size()});
            uploadToDevice(queue, hostDevice, keyBuffer, original);
            uploadToDevice(queue, hostDevice, indexBuffer, indices);
            alpaka::sort::onHost::stableArgsort(queue, exec, keyView, indexView, NaNLastLess{});
            auto keys = downloadFromDevice<float>(queue, hostDevice, keyBuffer, original.size());
            auto resultIndices = downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, indices.size());
            auto const order = stableOrderOfKeys(original, NaNLastLess{});
            std::vector<std::uint32_t> expected(order.begin(), order.end());
            CHECK(resultIndices == expected);
            auto hostKeyView = alpaka::makeView(hostDevice, keys.data(), Vec1{original.size()});
            auto hostOriginalView
                = alpaka::makeView(hostDevice, const_cast<float*>(original.data()), Vec1{original.size()});
            checkSameBytes(
                snapshotBytes(hostOriginalView, original.size() * sizeof(float)),
                snapshotBytes(hostKeyView, original.size() * sizeof(float)));
        }

        // Signed zero stability keeps the original order among equivalent zeros.
        {
            float const negZero = -0.0f;
            float const posZero = 0.0f;
            std::vector<float> const original{posZero, 1.0f, negZero, posZero, -1.0f, negZero};
            std::vector<std::uint32_t> const indices(original.size(), 0u);
            auto keyBuffer = allocDeviceCount<float>(device, original.size());
            auto indexBuffer = allocDeviceCount<std::uint32_t>(device, indices.size());
            auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{original.size()});
            auto indexView = alpaka::makeView(device, indexBuffer.data(), Vec1{indices.size()});
            uploadToDevice(queue, hostDevice, keyBuffer, original);
            uploadToDevice(queue, hostDevice, indexBuffer, indices);
            alpaka::sort::onHost::stableArgsort(queue, exec, keyView, indexView);
            auto resultIndices = downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, indices.size());
            CHECK(resultIndices == std::vector<std::uint32_t>{4u, 0u, 2u, 3u, 5u, 1u});
        }
    }
}

TEMPLATE_LIST_TEST_CASE("argsort default and anyExecutor resolution", "[unit][sort]", TestBackends)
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
    std::vector<std::int32_t> const originalKeys{40, 10, 30, 10};
    std::vector<std::uint32_t> const originalIndices(4u, 0u);
    auto keyBuffer = allocDeviceCount<std::int32_t>(device, originalKeys.size());
    auto indexBuffer = allocDeviceCount<std::uint32_t>(device, originalIndices.size());
    auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{originalKeys.size()});
    auto indexView = alpaka::makeView(device, indexBuffer.data(), Vec1{originalIndices.size()});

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

    auto checkArgsort = [&](auto const& expectationExec, bool available, auto const& invoke, bool stable)
    {
        auto call = [&]()
        {
            uploadToDevice(queue, hostDevice, keyBuffer, originalKeys);
            uploadToDevice(queue, hostDevice, indexBuffer, originalIndices);
            invoke();
        };
        auto verify = [&]()
        {
            auto keys = downloadFromDevice<std::int32_t>(queue, hostDevice, keyBuffer, originalKeys.size());
            auto resultIndices
                = downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, originalIndices.size());
            checkArgsortResult(keys, resultIndices, originalKeys, std::less<std::int32_t>{}, stable);
        };
        auto verifyUnchanged = [&]()
        {
            CHECK(downloadFromDevice<std::int32_t>(queue, hostDevice, keyBuffer, originalKeys.size()) == originalKeys);
            CHECK(
                downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, originalIndices.size())
                == originalIndices);
        };
        checkCall(expectationExec, available, call, verify, verifyUnchanged);
    };

    checkArgsort(
        defaultExec,
        defaultAvailable,
        [&]() { alpaka::sort::onHost::stableArgsort(queue, keyView, indexView); },
        true);
    checkArgsort(
        defaultExec,
        defaultAvailable,
        [&]() { alpaka::sort::onHost::stableArgsort(queue, alpaka::exec::anyExecutor, keyView, indexView); },
        true);
    checkArgsort(
        exec,
        testAvailable,
        [&]() { alpaka::sort::onHost::stableArgsort(queue, exec, keyView, indexView); },
        true);
    checkArgsort(
        defaultExec,
        defaultAvailable,
        [&]() { alpaka::sort::onHost::argsort(queue, keyView, indexView); },
        false);
    checkArgsort(
        defaultExec,
        defaultAvailable,
        [&]() { alpaka::sort::onHost::argsort(queue, alpaka::exec::anyExecutor, keyView, indexView); },
        false);
    checkArgsort(
        exec,
        testAvailable,
        [&]() { alpaka::sort::onHost::argsort(queue, exec, keyView, indexView); },
        false);
}
