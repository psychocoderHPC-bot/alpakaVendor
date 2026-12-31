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
#include <stdexcept>
#include <vector>

#include "test.hpp"

using namespace alpakaVendor::test;
using namespace alpakaVendor::test::sort;

namespace
{
    template<typename T_Device, typename T_Queue, typename T_Exec>
    void runQueuedOrdering(T_Device const& device, T_Queue& queue, T_Exec const& exec)
    {
        auto hostDevice = alpaka::onHost::makeHostDevice();
        using Vec1 = alpaka::Vec<std::size_t, 1u>;
        constexpr std::size_t count = 64u;

        // Queued producer fill/copy -> sort -> queued consumer copy-back -> single wait.
        {
            std::vector<std::int32_t> source(count);
            for(std::size_t i = 0u; i < count; ++i)
                source[i] = static_cast<std::int32_t>((i * 37u) % 101u);
            auto keyBuffer = allocDeviceCount<std::int32_t>(device, count);
            auto outBuffer = allocDeviceCount<std::int32_t>(device, count);
            auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{count});
            auto outView = alpaka::makeView(device, outBuffer.data(), Vec1{count});
            auto sourceView = alpaka::makeView(hostDevice, source.data(), Vec1{count});

            alpaka::onHost::fill(queue, keyView, std::int32_t{0});
            alpaka::onHost::memcpy(queue, keyView, sourceView);
            alpaka::sort::onHost::sort(queue, exec, keyView);
            alpaka::onHost::memcpy(queue, outView, keyView);
            alpaka::onHost::wait(queue);

            auto const expected = sortedCopy(source, std::less<std::int32_t>{});
            CHECK(downloadFromDevice<std::int32_t>(queue, hostDevice, outBuffer, count) == expected);
            CHECK(downloadFromDevice<std::int32_t>(queue, hostDevice, keyBuffer, count) == expected);
        }

        // Queued key/value copy -> stable sort -> copy-back -> wait.
        {
            std::vector<std::int32_t> duplicateKeys(count);
            std::vector<std::uint32_t> ids(count);
            for(std::size_t i = 0u; i < count; ++i)
            {
                duplicateKeys[i] = static_cast<std::int32_t>(i % 7u);
                ids[i] = static_cast<std::uint32_t>(i);
            }
            auto keyBuffer = allocDeviceCount<std::int32_t>(device, count);
            auto valueBuffer = allocDeviceCount<std::uint32_t>(device, count);
            auto outBuffer = allocDeviceCount<std::int32_t>(device, count);
            auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{count});
            auto valueView = alpaka::makeView(device, valueBuffer.data(), Vec1{count});
            auto outView = alpaka::makeView(device, outBuffer.data(), Vec1{count});
            auto duplicateKeyView = alpaka::makeView(hostDevice, duplicateKeys.data(), Vec1{count});
            auto idView = alpaka::makeView(hostDevice, ids.data(), Vec1{count});

            alpaka::onHost::fill(queue, keyView, std::int32_t{0});
            alpaka::onHost::fill(queue, valueView, std::uint32_t{0});
            alpaka::onHost::memcpy(queue, keyView, duplicateKeyView);
            alpaka::onHost::memcpy(queue, valueView, idView);
            alpaka::sort::onHost::stableSortByKey(queue, exec, keyView, valueView);
            alpaka::onHost::memcpy(queue, outView, keyView);
            alpaka::onHost::wait(queue);

            auto const keysNow = downloadFromDevice<std::int32_t>(queue, hostDevice, keyBuffer, count);
            auto const outNow = downloadFromDevice<std::int32_t>(queue, hostDevice, outBuffer, count);
            auto const valuesNow = downloadFromDevice<std::uint32_t>(queue, hostDevice, valueBuffer, count);
            CHECK(keysNow == sortedCopy(duplicateKeys, std::less<std::int32_t>{}));
            CHECK(outNow == keysNow);
            for(std::size_t i = 0u; i < count; ++i)
            {
                std::uint32_t const id = valuesNow[i];
                REQUIRE(id < count);
                CHECK(keysNow[i] == static_cast<std::int32_t>(id % 7u));
                if(i > 0u && keysNow[i - 1u] == keysNow[i])
                    CHECK(valuesNow[i - 1u] < valuesNow[i]);
            }
        }

        // Queued argsort ordering and keys unchanged.
        {
            std::vector<std::int32_t> source(count);
            for(std::size_t i = 0u; i < count; ++i)
                source[i] = static_cast<std::int32_t>((i * 53u) % 89u);
            auto keyBuffer = allocDeviceCount<std::int32_t>(device, count);
            auto indexBuffer = allocDeviceCount<std::uint32_t>(device, count);
            auto outBuffer = allocDeviceCount<std::int32_t>(device, count);
            auto outIndexBuffer = allocDeviceCount<std::uint32_t>(device, count);
            auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{count});
            auto indexView = alpaka::makeView(device, indexBuffer.data(), Vec1{count});
            auto outView = alpaka::makeView(device, outBuffer.data(), Vec1{count});
            auto outIndexView = alpaka::makeView(device, outIndexBuffer.data(), Vec1{count});
            auto sourceView = alpaka::makeView(hostDevice, source.data(), Vec1{count});

            alpaka::onHost::fill(queue, keyView, std::int32_t{0});
            alpaka::onHost::fill(queue, indexView, std::uint32_t{0});
            alpaka::onHost::memcpy(queue, keyView, sourceView);
            alpaka::sort::onHost::stableArgsort(queue, exec, keyView, indexView);
            alpaka::onHost::memcpy(queue, outView, keyView);
            alpaka::onHost::memcpy(queue, outIndexView, indexView);
            alpaka::onHost::wait(queue);

            auto const keysNow = downloadFromDevice<std::int32_t>(queue, hostDevice, keyBuffer, count);
            auto const outNow = downloadFromDevice<std::int32_t>(queue, hostDevice, outBuffer, count);
            auto const indicesNow = downloadFromDevice<std::uint32_t>(queue, hostDevice, indexBuffer, count);
            auto const outIndicesNow = downloadFromDevice<std::uint32_t>(queue, hostDevice, outIndexBuffer, count);
            CHECK(keysNow == source);
            CHECK(outNow == source);
            auto const order = stableOrderOfKeys(source, std::less<std::int32_t>{});
            REQUIRE(indicesNow.size() == order.size());
            for(std::size_t i = 0u; i < count; ++i)
                CHECK(static_cast<std::size_t>(indicesNow[i]) == order[i]);
            CHECK(outIndicesNow == indicesNow);
        }
    }
} // namespace

TEMPLATE_LIST_TEST_CASE("sort queued fill copy sort consumer ordering", "[integr][sort]", TestBackends)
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
        auto nonBlocking = device.makeQueue();
        runQueuedOrdering(device, nonBlocking, exec);
        auto blocking = device.makeQueue(alpaka::queueKind::blocking);
        runQueuedOrdering(device, blocking, exec);
    }
}

TEMPLATE_LIST_TEST_CASE(
    "sort queued metadata failures are synchronous and leave data untouched",
    "[integr][sort]",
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
        auto queue = device.makeQueue();
        auto hostDevice = alpaka::onHost::makeHostDevice();
        using Vec2 = alpaka::Vec<std::size_t, 2u>;
        std::vector<int> const storage(16u, 12345);
        auto buffer = allocDeviceCount<int>(device, storage.size());
        uploadToDevice(queue, hostDevice, buffer, storage);
        auto keys = alpaka::makeView(device, buffer.data(), Vec2{2u, 4u});
        auto values = alpaka::makeView(device, buffer.data() + 4u, Vec2{2u, 4u});
        // Overlapping keys/values metadata failure must throw synchronously before any enqueue.
        CHECK_THROWS_AS(alpaka::sort::onHost::sortByKeyAll(queue, exec, keys, values), std::invalid_argument);
        // The queued queue must not change the guarded data either.
        alpaka::onHost::wait(queue);
        CHECK(downloadFromDevice<int>(queue, hostDevice, buffer, storage.size()) == storage);
    }
}
