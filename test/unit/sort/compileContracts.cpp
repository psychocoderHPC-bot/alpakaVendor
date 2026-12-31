/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>
#include <alpaka/sort.hpp>

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace
{
    struct HostComparator
    {
        ALPAKA_FN_HOST_ACC bool operator()(int const& a, int const& b) const
        {
            return a < b;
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

        ALPAKA_FN_HOST_ACC bool operator<(NonTrivialElement const& other) const
        {
            return value < other.value;
        }
    };

    static_assert(!std::is_trivially_copyable_v<NonTrivialElement>);
    static_assert(!alpaka::sort::detail::SortElement<NonTrivialElement>);
    static_assert(alpaka::sort::detail::SortCompare<alpaka::sort::Less, NonTrivialElement>);
    static_assert(alpaka::sort::detail::SortElement<int>);
    static_assert(alpaka::sort::detail::SortIndex<std::uint32_t>);
    static_assert(alpaka::sort::detail::SortIndex<alpaka::sort::DefaultIndex>);
    static_assert(alpaka::sort::detail::SortCompare<HostComparator, int>);
    static_assert(alpaka::sort::detail::SortCompare<alpaka::sort::Less, int>);
    static_assert(alpaka::sort::detail::SortCompare<alpaka::sort::Greater, int>);
} // namespace

TEST_CASE("sort compile contracts accept valid public calls", "[unit][sort][compile-contracts]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec1 = alpaka::Vec<std::size_t, 1u>;

    std::array<int, 4> keys{4, 1, 3, 2};
    auto keyView = alpaka::makeView(device, keys.data(), Vec1{keys.size()});

    alpaka::sort::onHost::sort(queue, alpaka::exec::cpuSerial, keyView);
    alpaka::onHost::wait(queue);
    CHECK((keys == std::array<int, 4>{1, 2, 3, 4}));

    keys = {4, 1, 3, 2};
    alpaka::sort::onHost::stableSort(queue, alpaka::exec::cpuSerial, keyView, HostComparator{});
    alpaka::onHost::wait(queue);
    CHECK((keys == std::array<int, 4>{1, 2, 3, 4}));

    std::array<int, 4> values{0, 1, 2, 3};
    auto valueView = alpaka::makeView(device, values.data(), Vec1{values.size()});
    keys = {4, 1, 3, 2};
    alpaka::sort::onHost::sortByKey(queue, alpaka::exec::cpuSerial, keyView, valueView, alpaka::sort::Greater{});
    alpaka::onHost::wait(queue);
    CHECK((keys == std::array<int, 4>{4, 3, 2, 1}));
    CHECK((values == std::array<int, 4>{0, 2, 3, 1}));

    keys = {4, 1, 3, 2};
    values = {0, 1, 2, 3};
    alpaka::sort::onHost::stableSortByKey(queue, alpaka::exec::cpuSerial, keyView, valueView);
    alpaka::onHost::wait(queue);
    CHECK((keys == std::array<int, 4>{1, 2, 3, 4}));

    std::array<std::uint32_t, 4> indices{};
    auto indexView = alpaka::makeView(device, indices.data(), Vec1{indices.size()});
    alpaka::sort::onHost::argsort(queue, alpaka::exec::cpuSerial, keyView, indexView);
    alpaka::onHost::wait(queue);
    CHECK((indices == std::array<std::uint32_t, 4>{0u, 1u, 2u, 3u}));

    std::array<alpaka::sort::DefaultIndex, 4> defaultIndices{};
    auto defaultIndexView = alpaka::makeView(device, defaultIndices.data(), Vec1{defaultIndices.size()});
    alpaka::sort::onHost::stableArgsort(queue, alpaka::exec::cpuSerial, keyView, defaultIndexView);
    alpaka::onHost::wait(queue);
    CHECK((defaultIndices == std::array<alpaka::sort::DefaultIndex, 4>{0u, 1u, 2u, 3u}));
}
