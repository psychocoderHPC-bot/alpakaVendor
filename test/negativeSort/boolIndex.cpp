/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

// Negative compile-time contract: argsortAll rejects bool as an index element type.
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

    std::array<int, 2> keys{2, 1};
    std::array<bool, 2> boolIndices{false, false};
    auto keyView1 = alpaka::makeView(device, keys.data(), Vec1{2u});
    auto boolIndexView = alpaka::makeView(device, boolIndices.data(), Vec1{2u});
    alpaka::sort::onHost::argsortAll(queue, alpaka::exec::cpuSerial, keyView1, boolIndexView);
    return 0;
}

#endif
