/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

// Negative compile-time contract: sortAll rejects an executor that is not supported for the queue API/device kind.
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
    using Vec1 = alpaka::Vec<std::size_t, 1u>;

    std::array<int, 2> values{0, 1};
    auto valueView1 = alpaka::makeView(device, values.data(), Vec1{2u});
    alpaka::sort::onHost::sortAll(queue, alpaka::exec::gpuCuda, valueView1);
    return 0;
}

#endif
