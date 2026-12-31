/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>
#include <alpaka/sort.hpp>

#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#if defined(ALPAKA_LANG_ONEAPI) && ALPAKA_LANG_ONEAPI && ALPAKAV_HAS_SORT_ONEDPL
#    include <sycl/sycl.hpp>

TEST_CASE("sort oneApi backend rejects an out-of-order SYCL queue", "[unit][sort][validation]")
{
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    auto selector = alpaka::onHost::makeDeviceSelector(alpaka::api::oneApi, alpaka::deviceKind::cpu);
    if(!selector.isAvailable())
    {
        SKIP("No OneApi CPU device available");
    }
    auto device = selector.makeDevice(0);
    auto queue = device.makeQueue();
    auto nativeDevice = device.getNativeHandle();
    sycl::queue outOfOrderQueue{std::get<1>(nativeDevice), std::get<0>(nativeDevice)};
    REQUIRE(!outOfOrderQueue.has_property<sycl::property::queue::in_order>());

    using Queue = std::remove_cvref_t<decltype(queue)>;

    struct OutOfOrderAlpakaQueue : Queue
    {
        sycl::queue outOfOrder;

        OutOfOrderAlpakaQueue(Queue const& base, sycl::queue native) : Queue{base}, outOfOrder{std::move(native)}
        {
        }

        [[nodiscard]] sycl::queue getNativeHandle() const noexcept
        {
            return outOfOrder;
        }
    };

    OutOfOrderAlpakaQueue wrapped{queue, outOfOrderQueue};
    char const* const expectedMessage
        = "alpaka::sort: OneApi backend requires an in-order sycl::queue; an out-of-order queue needs explicit event "
          "dependencies, which are not implemented.";
    auto expectRejected = [&](auto&& call)
    {
        try
        {
            call();
            FAIL("expected the out-of-order SYCL queue to be rejected");
        }
        catch(std::invalid_argument const& error)
        {
            CHECK(std::string{error.what()} == expectedMessage);
        }
    };

    auto keyBuffer = alpaka::onHost::alloc<int>(device, Vec1{3u});
    auto valueBuffer = alpaka::onHost::alloc<int>(device, Vec1{3u});
    auto indexBuffer = alpaka::onHost::alloc<std::uint32_t>(device, Vec1{3u});
    auto keyView = alpaka::makeView(device, keyBuffer.data(), Vec1{3u});
    auto valueView = alpaka::makeView(device, valueBuffer.data(), Vec1{3u});
    auto indexView = alpaka::makeView(device, indexBuffer.data(), Vec1{3u});

    expectRejected([&]() { alpaka::sort::onHost::sort(wrapped, alpaka::exec::oneApi, keyView); });
    expectRejected([&]() { alpaka::sort::onHost::sortByKeyAll(wrapped, alpaka::exec::oneApi, keyView, valueView); });
    expectRejected([&]() { alpaka::sort::onHost::argsortAll(wrapped, alpaka::exec::oneApi, keyView, indexView); });
}
#endif
