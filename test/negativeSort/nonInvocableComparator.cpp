/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

// Negative compile-time contract: sortAll rejects a comparator that is not invocable with the element type.
// Compiled by the WILL_FAIL CTest negative target.

#include <alpaka/alpaka.hpp>

#include <array>
#include <cstddef>

#include "alpaka/sort.hpp"

struct NonInvocableComparator
{
    bool operator()(int, int, int) const
    {
        return false;
    }
};

int main()
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec1 = alpaka::Vec<size_t, 1u>;

    std::array<int, 2> keys{2, 1};
    auto keyView1 = alpaka::makeView(device, keys.data(), Vec1{2u});
    alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, keyView1, NonInvocableComparator{});
    return 0;
}
