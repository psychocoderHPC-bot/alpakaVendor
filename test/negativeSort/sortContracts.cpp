/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>
#include <alpaka/sort.hpp>

#include <array>
#include <cstdint>

int main()
{
#if defined(ALPAKAV_SORT_TEST_NEGATIVE)
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    using Vec2 = alpaka::Vec<std::size_t, 2u>;
    std::array<int, 2> keys{2, 1};
    std::array<std::uint32_t, 2> indices{0u, 0u};
    std::array<float, 2> nonIntegralIndices{0.0f, 0.0f};
    auto keyView1 = alpaka::makeView(device, keys.data(), Vec1{2u});
    auto indexView2 = alpaka::makeView(device, indices.data(), Vec2{2u, 1u});
    auto nonIntegralView = alpaka::makeView(device, nonIntegralIndices.data(), Vec1{2u});

    // Wrong rank between keys and indices for argsortAll.
    alpaka::sort::onHost::argsortAll(queue, alpaka::exec::cpuSerial, keyView1, indexView2);
    // Non-integral index type.
    alpaka::sort::onHost::argsortAll(queue, alpaka::exec::cpuSerial, keyView1, nonIntegralView);
    // Rank mismatch between keys and indices for argsortAlong.
    alpaka::sort::onHost::argsortAlong(queue, alpaka::exec::cpuSerial, keyView1, indexView2, alpaka::sort::Axis<0>{});
#endif
    return 0;
}
