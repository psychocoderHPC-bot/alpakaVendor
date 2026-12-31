/*
 * SPDX-FileCopyrightText: Rene Widera
 * SPDX-License-Identifier: ISC
 *
 * Tutorial: sorting examples.
 */

#include <alpaka/alpaka.hpp>
#include <alpaka/sort.hpp>

#include <alpakaTest/deviceHelper.hpp>
#include <alpakaTest/sortHelpers.hpp>
#include <array>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <limits>

#include "test.hpp"

using namespace alpakaVendor::test;

namespace
{
    //! [sort-tutorial-nan-last-comparator]
    // Custom comparator: all NaNs compare equivalent and sort after every number.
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

    //! [sort-tutorial-nan-last-comparator]
} // namespace

TEMPLATE_LIST_TEST_CASE("Tutorial: sorting example", "[doc][tutorial][sort]", TestBackends)
{
    auto deviceExec = getDeviceExecutorOrSkipTest(TestType::makeDict());
    auto device = getDevice(deviceExec);
    alpaka::concepts::Executor auto exec = getExecutor(deviceExec);
    if constexpr(!isSortBackendEnabledFor(device, exec))
    {
        SKIP("No sorting backend enabled for this executor and alpaka API.");
    }
    else
    {
        //! [sort-tutorial-example]
        auto queue = device.makeQueue();

        auto keys = alpaka::onHost::allocUnified<int>(device, 6u);
        std::array<int, 6> const keyInput{9, 2, 7, 4, 8, 3};
        for(size_t i = 0; i < keyInput.size(); ++i)
            keys.data()[i] = keyInput[i];

        alpaka::sort::onHost::sort(queue, exec, keys);
        alpaka::onHost::wait(queue);

        float const nan = std::numeric_limits<float>::quiet_NaN();
        auto values = alpaka::onHost::allocUnified<float>(device, 5u);
        std::array<float, 5> const floatInput{nan, 2.0f, -1.0f, nan, 0.0f};
        for(size_t i = 0; i < floatInput.size(); ++i)
            values.data()[i] = floatInput[i];

        alpaka::sort::onHost::sort(queue, exec, values, NaNLastLess{});
        alpaka::onHost::wait(queue);
        //! [sort-tutorial-example]

        std::array<int, 6> const keyExpected{2, 3, 4, 7, 8, 9};
        for(size_t i = 0; i < keyExpected.size(); ++i)
            CHECK(keys.data()[i] == keyExpected[i]);

        CHECK(values.data()[0] == -1.0f);
        CHECK(values.data()[1] == 0.0f);
        CHECK(values.data()[2] == 2.0f);
        CHECK(values.data()[3] != values.data()[3]);
        CHECK(values.data()[4] != values.data()[4]);
    }
}
