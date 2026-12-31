/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

// Negative compile-time contract: sortByKeyAll rejects a const values view.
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
    std::array<int, 2> const constValues{0, 1};
    auto keyView1 = alpaka::makeView(device, keys.data(), Vec1{2u});
    auto constValueView = alpaka::makeView(device, constValues.data(), Vec1{2u});
    alpaka::sort::onHost::sortByKeyAll(queue, alpaka::exec::cpuSerial, keyView1, constValueView);
    return 0;
}
