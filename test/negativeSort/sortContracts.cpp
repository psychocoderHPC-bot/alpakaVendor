/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>
#include <alpaka/sort.hpp>

#include <array>
#include <cstdint>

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

struct NonInvocableComparator
{
    bool operator()(int, int, int) const
    {
        return false;
    }
};

struct NonTrivialElement
{
    int value = 0;

    NonTrivialElement() = default;

    NonTrivialElement(NonTrivialElement const& other) : value{other.value}
    {
    }

    NonTrivialElement& operator=(NonTrivialElement const& other)
    {
        value = other.value;
        return *this;
    }

    ~NonTrivialElement()
    {
    }
};

int main()
{
#if defined(ALPAKAV_SORT_TEST_NEGATIVE)
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    using Vec2 = alpaka::Vec<std::size_t, 2u>;
    std::array<int, 2> keys{2, 1};
    std::array<int, 2> values{0, 1};
    std::array<int, 2> const constValues{0, 1};
    std::array<std::uint32_t, 2> indices{0u, 0u};
    std::array<std::uint32_t, 2> const constIndices{0u, 1u};
    std::array<float, 2> nonIntegralIndices{0.0f, 0.0f};
    std::array<bool, 2> boolIndices{false, false};
    std::array<int, 4> keys4{4, 3, 2, 1};
    std::array<int, 4> values4{0, 1, 2, 3};
    int const* constOutputPtr = nullptr;
    std::array<NonTrivialElement, 2> nonTrivialValues{};

    auto keyView1 = alpaka::makeView(device, keys.data(), Vec1{2u});
    auto valueView1 = alpaka::makeView(device, values.data(), Vec1{2u});
    auto constValueView = alpaka::makeView(device, constValues.data(), Vec1{2u});
    auto indexView2 = alpaka::makeView(device, indices.data(), Vec2{2u, 1u});
    auto constIndexView = alpaka::makeView(device, constIndices.data(), Vec1{2u});
    auto nonIntegralView = alpaka::makeView(device, nonIntegralIndices.data(), Vec1{2u});
    auto boolIndexView = alpaka::makeView(device, boolIndices.data(), Vec1{2u});
    auto constOutputView = alpaka::makeView(device, constOutputPtr, Vec1{2u});
    auto keyView4 = alpaka::makeView(device, keys4.data(), Vec1{4u});
    auto valueView4x2 = alpaka::makeView(device, values4.data(), Vec2{2u, 2u});
    auto view2 = alpaka::makeView(device, keys4.data(), Vec2{2u, 2u});
    auto nonTrivialView = alpaka::makeView(device, nonTrivialValues.data(), Vec1{2u});

    // Const output view for sortAll.
    alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, constOutputView);
    // Const values view for sortByKeyAll.
    alpaka::sort::onHost::sortByKeyAll(queue, alpaka::exec::cpuSerial, keyView1, constValueView);
    // Wrong rank between keys and indices for argsortAll.
    alpaka::sort::onHost::argsortAll(queue, alpaka::exec::cpuSerial, keyView1, indexView2);
    // Non-integral index type.
    alpaka::sort::onHost::argsortAll(queue, alpaka::exec::cpuSerial, keyView1, nonIntegralView);
    // Bool index type.
    alpaka::sort::onHost::argsortAll(queue, alpaka::exec::cpuSerial, keyView1, boolIndexView);
    // Const index view.
    alpaka::sort::onHost::argsortAll(queue, alpaka::exec::cpuSerial, keyView1, constIndexView);
    // Non-trivially-copyable element type.
    alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, nonTrivialView);
    // Comparator that is not copyable.
    alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, keyView1, NonCopyableComparator{});
    // Comparator that is not invocable for the element type.
    alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, keyView1, NonInvocableComparator{});
    // Unsupported executor/API combination.
    alpaka::sort::onHost::sortAll(queue, alpaka::exec::gpuCuda, valueView1);
    // Rank mismatch between keys and indices for argsortAlong.
    alpaka::sort::onHost::argsortAlong(queue, alpaka::exec::cpuSerial, keyView1, indexView2, alpaka::sort::Axis<0>{});
    // Rank mismatch between keys and values for sortByKeyAll.
    alpaka::sort::onHost::sortByKeyAll(queue, alpaka::exec::cpuSerial, keyView4, valueView4x2);
    // 1D short alias with a multidimensional view.
    alpaka::sort::onHost::sort(queue, alpaka::exec::cpuSerial, view2);
#endif
    return 0;
}
