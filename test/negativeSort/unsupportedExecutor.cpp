/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

// Negative compile-time contract: sortAll rejects an executor that is not supported for the queue API/device kind.
// Compiled by the WILL_FAIL CTest negative target.

#include <alpaka/alpaka.hpp>

#include <array>
#include <cstddef>

#include "alpaka/sort.hpp"

int main()
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec1 = alpaka::Vec<size_t, 1u>;

    std::array<int, 2> values{0, 1};
    auto valueView1 = alpaka::makeView(device, values.data(), Vec1{2u});
    alpaka::sort::onHost::sortAll(queue, alpaka::exec::gpuCuda, valueView1);
    return 0;
}
