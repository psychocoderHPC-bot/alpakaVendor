/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

// Negative compile-time contract: argsortAlong rejects a rank mismatch between keys and indices.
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
    using Vec2 = alpaka::Vec<size_t, 2u>;

    std::array<int, 2> keys{2, 1};
    std::array<uint32_t, 2> indices{0u, 0u};
    auto keyView1 = alpaka::makeView(device, keys.data(), Vec1{2u});
    auto indexView2 = alpaka::makeView(device, indices.data(), Vec2{2u, 1u});
    alpaka::sort::onHost::argsortAlong(queue, alpaka::exec::cpuSerial, keyView1, indexView2, alpaka::sort::Axis<0>{});
    return 0;
}
