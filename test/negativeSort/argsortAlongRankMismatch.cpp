/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

// Negative compile-time contract: argsortAlong rejects a rank mismatch between keys and indices.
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
    using Vec2 = alpaka::Vec<std::size_t, 2u>;

    std::array<int, 2> keys{2, 1};
    std::array<std::uint32_t, 2> indices{0u, 0u};
    auto keyView1 = alpaka::makeView(device, keys.data(), Vec1{2u});
    auto indexView2 = alpaka::makeView(device, indices.data(), Vec2{2u, 1u});
    alpaka::sort::onHost::argsortAlong(queue, alpaka::exec::cpuSerial, keyView1, indexView2, alpaka::sort::Axis<0>{});
    return 0;
}

#endif
