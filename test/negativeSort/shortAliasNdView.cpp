/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

// Negative compile-time contract: the 1D short alias sort rejects a multidimensional view.
// Compiled by the WILL_FAIL CTest negative target.

#include <alpaka/alpaka.hpp>

#include <array>
#include <cstddef>

#include "alpaka/sort.hpp"

int main()
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec2 = alpaka::Vec<size_t, 2u>;

    std::array<int, 4> values{4, 3, 2, 1};
    auto view2 = alpaka::makeView(device, values.data(), Vec2{2u, 2u});
    alpaka::sort::onHost::sort(queue, alpaka::exec::cpuSerial, view2);
    return 0;
}
