/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

// Negative compile-time contract: sortByKeyAll rejects a rank mismatch between keys and values.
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
    using Vec2 = alpaka::Vec<std::size_t, 2u>;

    std::array<int, 4> keys4{4, 3, 2, 1};
    std::array<int, 4> values4{0, 1, 2, 3};
    auto keyView4 = alpaka::makeView(device, keys4.data(), Vec1{4u});
    auto valueView4x2 = alpaka::makeView(device, values4.data(), Vec2{2u, 2u});
    alpaka::sort::onHost::sortByKeyAll(queue, alpaka::exec::cpuSerial, keyView4, valueView4x2);
    return 0;
}

#endif
