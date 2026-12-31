/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

// Negative compile-time contract: sortAll rejects a comparator that is not copyable.
// Compiled by the WILL_FAIL CTest negative target.

#include <alpaka/alpaka.hpp>

#include <array>
#include <cstddef>

#include "alpaka/sort.hpp"

struct NonCopyableComparator
{
    NonCopyableComparator() = default;
    NonCopyableComparator(NonCopyableComparator const&) = delete;
    NonCopyableComparator& operator=(NonCopyableComparator const&) = delete;

    bool operator()(int const& a, int const& b) const
    {
        return a < b;
    }
};

int main()
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec1 = alpaka::Vec<size_t, 1u>;

    std::array<int, 2> keys{2, 1};
    auto keyView1 = alpaka::makeView(device, keys.data(), Vec1{2u});
    alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, keyView1, NonCopyableComparator{});
    return 0;
}
