/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

// Negative compile-time contract: the 1D short alias sort rejects a multidimensional view.
// Only compiled with ALPAKAV_SORT_TEST_NEGATIVE by the WILL_FAIL CTest target.

#include <alpaka/alpaka.hpp>
#include <alpaka/sort.hpp>

#include <array>
#include <cstddef>

#if defined(ALPAKAV_SORT_TEST_NEGATIVE)

int main()
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec2 = alpaka::Vec<std::size_t, 2u>;

    std::array<int, 4> values{4, 3, 2, 1};
    auto view2 = alpaka::makeView(device, values.data(), Vec2{2u, 2u});
    alpaka::sort::onHost::sort(queue, alpaka::exec::cpuSerial, view2);
    return 0;
}

#endif
