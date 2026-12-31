/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

// Negative compile-time contract: argsortAll rejects bool as an index element type.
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

    std::array<int, 2> keys{2, 1};
    std::array<bool, 2> boolIndices{false, false};
    auto keyView1 = alpaka::makeView(device, keys.data(), Vec1{2u});
    auto boolIndexView = alpaka::makeView(device, boolIndices.data(), Vec1{2u});
    alpaka::sort::onHost::argsortAll(queue, alpaka::exec::cpuSerial, keyView1, boolIndexView);
    return 0;
}
