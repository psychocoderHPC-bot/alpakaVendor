/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

// Negative compile-time contract: sortAll rejects a view whose element type is const.
// Only compiled with ALPAKAV_SORT_TEST_NEGATIVE by the WILL_FAIL CTest target.

#include <alpaka/alpaka.hpp>
#include <alpaka/sort.hpp>

#include <cstddef>

#if defined(ALPAKAV_SORT_TEST_NEGATIVE)

int main()
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec1 = alpaka::Vec<std::size_t, 1u>;

    int const* constOutputPtr = nullptr;
    auto constOutputView = alpaka::makeView(device, constOutputPtr, Vec1{2u});
    alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, constOutputView);
    return 0;
}

#endif
