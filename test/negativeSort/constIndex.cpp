/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

// Negative compile-time contract: argsortAll rejects a const indices view.
// Compiled by the WILL_FAIL CTest negative target.

#include <alpaka/alpaka.hpp>

#include <array>
#include <cstddef>
#include <cstdint>

#include "alpaka/sort.hpp"

int main()
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec1 = alpaka::Vec<size_t, 1u>;

    std::array<int, 2> keys{2, 1};
    std::array<uint32_t, 2> const constIndices{0u, 1u};
    auto keyView1 = alpaka::makeView(device, keys.data(), Vec1{2u});
    auto constIndexView = alpaka::makeView(device, constIndices.data(), Vec1{2u});
    alpaka::sort::onHost::argsortAll(queue, alpaka::exec::cpuSerial, keyView1, constIndexView);
    return 0;
}
