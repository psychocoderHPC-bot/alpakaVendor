/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

// Negative compile-time contract: sortAll rejects a comparator that is not copyable.
// Only compiled with ALPAKAV_SORT_TEST_NEGATIVE by the WILL_FAIL CTest target.

#include <alpaka/alpaka.hpp>
#include <alpaka/sort.hpp>

#include <array>
#include <cstddef>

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

#if defined(ALPAKAV_SORT_TEST_NEGATIVE)

int main()
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec1 = alpaka::Vec<std::size_t, 1u>;

    std::array<int, 2> keys{2, 1};
    auto keyView1 = alpaka::makeView(device, keys.data(), Vec1{2u});
    alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, keyView1, NonCopyableComparator{});
    return 0;
}

#endif
