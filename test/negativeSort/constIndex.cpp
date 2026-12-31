/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

// Negative compile-time contract: argsortAll rejects a const indices view.
// Only compiled with ALPAKAV_SORT_TEST_NEGATIVE by the WILL_FAIL CTest target.

#include <alpaka/alpaka.hpp>
#include <alpaka/sort.hpp>

#include <array>
#include <cstddef>
#include <cstdint>

#if defined(ALPAKAV_SORT_TEST_NEGATIVE)

int main()
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec1 = alpaka::Vec<std::size_t, 1u>;

    std::array<int, 2> keys{2, 1};
    std::array<std::uint32_t, 2> const constIndices{0u, 1u};
    auto keyView1 = alpaka::makeView(device, keys.data(), Vec1{2u});
    auto constIndexView = alpaka::makeView(device, constIndices.data(), Vec1{2u});
    alpaka::sort::onHost::argsortAll(queue, alpaka::exec::cpuSerial, keyView1, constIndexView);
    return 0;
}

#endif
