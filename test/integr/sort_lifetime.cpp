/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <algorithm>
#include <alpakaTest/deviceHelper.hpp>
#include <alpakaTest/sortHelpers.hpp>
#include <catch2/catch_test_macros.hpp>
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
    constexpr std::uint32_t IndexSentinel = 0xFFFF'FFFFu;

    struct AbsoluteLess
    {
        ALPAKA_FN_HOST_ACC bool operator()(int a, int b) const
        {
            return a < b;
        }
    };

    template<typename T_Device, typename T_Queue, typename T_Exec>
    void runRepeatedPaddedKeyValue(T_Device const& device, T_Queue& queue, T_Exec const& exec)
    {
        auto hostDevice = alpaka::onHost::makeHostDevice();
        using Vec2 = alpaka::Vec<std::size_t, 2u>;
        constexpr std::size_t rows = 4u;
        constexpr std::size_t cols = 5u;
        constexpr std::size_t rowPitch = 8u;
        constexpr std::size_t count = rows * cols;
        constexpr std::size_t storageSize = rows * rowPitch;
        auto const keyOriginal = makeData<int>(Distribution::DuplicateHeavy, count, 501u);
        std::vector<int> valueOriginal(count);
        for(std::size_t i = 0u; i < count; ++i)
            valueOriginal[i] = static_cast<int>(i);

        std::vector<int> keyStorage(storageSize, Sentinel);
        std::vector<int> valueStorage(storageSize, Sentinel);
        auto hostKeyView = alpaka::makeView(
            hostDevice,
            keyStorage.data(),
            Vec2{rows, cols},
            Vec2{rowPitch * sizeof(int), sizeof(int)});
        auto hostValueView = alpaka::makeView(
            hostDevice,
            valueStorage.data(),
            Vec2{rows, cols},
            Vec2{rowPitch * sizeof(int), sizeof(int)});
        writeLogical(hostKeyView, keyOriginal);
        writeLogical(hostValueView, valueOriginal);
        auto const keySnapshot = snapshotBytes(hostKeyView, storageSize * sizeof(int));
        auto const valueSnapshot = snapshotBytes(hostValueView, storageSize * sizeof(int));
        auto const order = stableOrderOfKeys(keyOriginal, std::less<int>{});

        auto keyBuffer = allocDeviceCount<int>(device, storageSize);
        auto valueBuffer = allocDeviceCount<int>(device, storageSize);
        auto deviceKeyView
            = alpaka::makeView(device, keyBuffer.data(), Vec2{rows, cols}, Vec2{rowPitch * sizeof(int), sizeof(int)});
        auto deviceValueView = alpaka::makeView(
            device,
            valueBuffer.data(),
            Vec2{rows, cols},
            Vec2{rowPitch * sizeof(int), sizeof(int)});

        for(std::size_t iteration = 0u; iteration < 32u; ++iteration)
        {
            uploadToDevice(queue, hostDevice, keyBuffer, keyStorage);
            uploadToDevice(queue, hostDevice, valueBuffer, valueStorage);
            alpaka::sort::onHost::stableSortByKeyAll(queue, exec, deviceKeyView, deviceValueView);
            auto keyResult = downloadFromDevice<int>(queue, hostDevice, keyBuffer, storageSize);
            auto valueResult = downloadFromDevice<int>(queue, hostDevice, valueBuffer, storageSize);
            auto resultKeyView = alpaka::makeView(
                hostDevice,
                keyResult.data(),
                Vec2{rows, cols},
                Vec2{rowPitch * sizeof(int), sizeof(int)});
            auto resultValueView = alpaka::makeView(
                hostDevice,
                valueResult.data(),
                Vec2{rows, cols},
                Vec2{rowPitch * sizeof(int), sizeof(int)});
            auto const keysNow = readLogical(resultKeyView);
            auto const valuesNow = readLogical(resultValueView);
            for(std::size_t i = 0u; i < count; ++i)
            {
                CHECK(keysNow[i] == keyOriginal[order[i]]);
                CHECK(valuesNow[i] == static_cast<int>(order[i]));
            }
            checkPaddingUntouched(resultKeyView, keyResult.data(), keyResult.size() * sizeof(int), keySnapshot);
            checkPaddingUntouched(
                resultValueView,
                valueResult.data(),
                valueResult.size() * sizeof(int),
                valueSnapshot);
        }

        // Multiple calls queued without an intermediate wait keep independent workspaces alive until the wait.
        uploadToDevice(queue, hostDevice, keyBuffer, keyStorage);
        uploadToDevice(queue, hostDevice, valueBuffer, valueStorage);
        for(std::size_t call = 0u; call < 8u; ++call)
            alpaka::sort::onHost::stableSortByKeyAll(queue, exec, deviceKeyView, deviceValueView);
        alpaka::onHost::wait(queue);
        auto keyResult = downloadFromDevice<int>(queue, hostDevice, keyBuffer, storageSize);
        auto valueResult = downloadFromDevice<int>(queue, hostDevice, valueBuffer, storageSize);
        auto resultKeyView = alpaka::makeView(
            hostDevice,
            keyResult.data(),
            Vec2{rows, cols},
            Vec2{rowPitch * sizeof(int), sizeof(int)});
        auto resultValueView = alpaka::makeView(
            hostDevice,
            valueResult.data(),
            Vec2{rows, cols},
            Vec2{rowPitch * sizeof(int), sizeof(int)});
        auto const keysNow = readLogical(resultKeyView);
        auto const valuesNow = readLogical(resultValueView);
        for(std::size_t i = 0u; i < count; ++i)
        {
            CHECK(keysNow[i] == keyOriginal[order[i]]);
            CHECK(valuesNow[i] == static_cast<int>(order[i]));
        }
        checkPaddingUntouched(resultKeyView, keyResult.data(), keyResult.size() * sizeof(int), keySnapshot);
        checkPaddingUntouched(resultValueView, valueResult.data(), valueResult.size() * sizeof(int), valueSnapshot);
    }

    template<typename T_Device, typename T_Queue, typename T_Exec>
    void runRepeatedPaddedArgsort(T_Device const& device, T_Queue& queue, T_Exec const& exec)
    {
        auto hostDevice = alpaka::onHost::makeHostDevice();
        using Vec2 = alpaka::Vec<std::size_t, 2u>;
        constexpr std::size_t rows = 4u;
        constexpr std::size_t cols = 5u;
        constexpr std::size_t rowPitch = 8u;
        constexpr std::size_t count = rows * cols;
        constexpr std::size_t storageSize = rows * rowPitch;
        auto const keyOriginal = makeData<int>(Distribution::DuplicateHeavy, count, 503u);

        std::vector<int> keyStorage(storageSize, Sentinel);
        std::vector<std::uint32_t> indexStorage(storageSize, IndexSentinel);
        auto hostKeyView = alpaka::makeView(
            hostDevice,
            keyStorage.data(),
            Vec2{rows, cols},
            Vec2{rowPitch * sizeof(int), sizeof(int)});
        auto hostIndexView = alpaka::makeView(
            hostDevice,
            indexStorage.data(),
            Vec2{rows, cols},
            Vec2{rowPitch * sizeof(std::uint32_t), sizeof(std::uint32_t)});
        writeLogical(hostKeyView, keyOriginal);
        writeLogical(hostIndexView, std::vector<std::uint32_t>(count, 0u));
        auto const keySnapshot = snapshotBytes(hostKeyView, storageSize * sizeof(int));
        auto const indexSnapshot = snapshotBytes(hostIndexView, storageSize * sizeof(std::uint32_t));

        auto keyBuffer = allocDeviceCount<int>(device, storageSize);
        auto indexBuffer = allocDeviceCount<std::uint32_t>(device, storageSize);
        auto deviceKeyView
            = alpaka::makeView(device, keyBuffer.data(), Vec2{rows, cols}, Vec2{rowPitch * sizeof(int), sizeof(int)});
        auto deviceIndexView = alpaka::makeView(
            device,
            indexBuffer.data(),
            Vec2{rows, cols},
            Vec2{rowPitch * sizeof(std::uint32_t), sizeof(std::uint32_t)});

        for(std::size_t iteration = 0u; iteration < 16u; ++iteration)
        {
            uploadToDevice(queue, hostDevice, keyBuffer, keyStorage);
            uploadToDevice(queue, hostDevice, indexBuffer, indexStorage);
            alpaka::sort::onHost::argsortAll(queue, exec, deviceKeyView, deviceIndexView);
            auto keyResult = downloadFromDevice<int>(queue, hostDevice, keyBuffer, storageSize);
            auto indexResult = downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, storageSize);
            auto resultKeyView = alpaka::makeView(
                hostDevice,
                keyResult.data(),
                Vec2{rows, cols},
                Vec2{rowPitch * sizeof(int), sizeof(int)});
            auto resultIndexView = alpaka::makeView(
                hostDevice,
                indexResult.data(),
                Vec2{rows, cols},
                Vec2{rowPitch * sizeof(std::uint32_t), sizeof(std::uint32_t)});
            checkSameBytes(keySnapshot, snapshotBytes(resultKeyView, storageSize * sizeof(int)));
            checkPaddingUntouched(
                resultIndexView,
                indexResult.data(),
                indexResult.size() * sizeof(std::uint32_t),
                indexSnapshot);
            auto const indicesNow = readLogical(resultIndexView);
            std::vector<bool> seen(count, false);
            for(auto index : indicesNow)
            {
                REQUIRE(index < count);
                CHECK(!seen[index]);
                seen[index] = true;
            }
        }
    }
} // namespace

TEMPLATE_LIST_TEST_CASE("sort repeated padded operations preserve results and padding", "[integr][sort]", TestBackends)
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
        runRepeatedPaddedKeyValue(device, queue, exec);
        runRepeatedPaddedArgsort(device, queue, exec);
    }
}

TEMPLATE_LIST_TEST_CASE(
    "sort comparator buffers survive submission until wait",
    "[integr][sort][lifetime]",
    TestBackends)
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
        auto hostDevice = alpaka::onHost::makeHostDevice();
        auto queue = device.makeQueue();
        using Vec1 = alpaka::Vec<std::size_t, 1u>;
        std::vector<int> const keysOriginal{5, 1, 4, 1, 3};
        std::vector<std::uint32_t> const indicesOriginal(keysOriginal.size(), 0u);
        auto keyBuffer = allocDeviceCount<int>(device, keysOriginal.size());
        auto indexBuffer = allocDeviceCount<std::uint32_t>(device, indicesOriginal.size());
        auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{keysOriginal.size()});
        auto indexView = alpaka::makeView(device, indexBuffer.data(), Vec1{indicesOriginal.size()});
        uploadToDevice(queue, hostDevice, keyBuffer, keysOriginal);
        uploadToDevice(queue, hostDevice, indexBuffer, indicesOriginal);
        {
            AbsoluteLess comparator;
            alpaka::sort::onHost::stableArgsort(queue, exec, keyView, indexView, comparator);
        }
        alpaka::onHost::wait(queue);
        CHECK(
            downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, indicesOriginal.size())
            == std::vector<std::uint32_t>{1u, 3u, 4u, 2u, 0u});
        CHECK(downloadFromDevice<int>(queue, hostDevice, keyBuffer, keysOriginal.size()) == keysOriginal);
    }
}

TEMPLATE_LIST_TEST_CASE("sort independent queues and disjoint buffers", "[integr][sort][lifetime]", TestBackends)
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
        auto hostDevice = alpaka::onHost::makeHostDevice();
        auto queueA = device.makeQueue();
        auto queueB = device.makeQueue();
        using Vec1 = alpaka::Vec<std::size_t, 1u>;
        auto const dataA = makeData<int>(Distribution::RandomSeeded, 4096u, 601u);
        auto const dataB = makeData<int>(Distribution::RandomSeeded, 4096u, 607u);
        auto const expectedA = sortedCopy(dataA, std::less<int>{});
        auto const expectedB = sortedCopy(dataB, std::less<int>{});

        auto bufferA = allocDeviceCount<int>(device, dataA.size());
        auto bufferB = allocDeviceCount<int>(device, dataB.size());
        auto viewA = alpaka::makeView(device, bufferA.data(), Vec1{dataA.size()});
        auto viewB = alpaka::makeView(device, bufferB.data(), Vec1{dataB.size()});
        uploadToDevice(queueA, hostDevice, bufferA, dataA);
        uploadToDevice(queueB, hostDevice, bufferB, dataB);

        alpaka::sort::onHost::sort(queueA, exec, viewA);
        alpaka::sort::onHost::sort(queueB, exec, viewB);
        alpaka::sort::onHost::sort(queueA, exec, viewA);
        alpaka::onHost::wait(queueA);
        alpaka::onHost::wait(queueB);
        CHECK(downloadFromDevice<int>(queueA, hostDevice, bufferA, dataA.size()) == expectedA);
        CHECK(downloadFromDevice<int>(queueB, hostDevice, bufferB, dataB.size()) == expectedB);
    }
}
