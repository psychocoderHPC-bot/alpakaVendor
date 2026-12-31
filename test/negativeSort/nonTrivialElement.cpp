/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

// Negative compile-time contract: sortAll rejects a non-trivially-copyable element type.
// The element provides a valid operator< so the default Less comparator satisfies SortCompare and the
// detail::SortElement static_assert in runSortAll is the only rejection reason.
// Only compiled with ALPAKAV_SORT_TEST_NEGATIVE by the WILL_FAIL CTest target.

#include <alpaka/alpaka.hpp>
#include <alpaka/sort.hpp>

#include <array>
#include <cstddef>
#include <type_traits>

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

#if defined(ALPAKAV_SORT_TEST_NEGATIVE)

static_assert(!std::is_trivially_copyable_v<NonTrivialElement>);
static_assert(!alpaka::sort::detail::SortElement<NonTrivialElement>);
static_assert(alpaka::sort::detail::SortCompare<alpaka::sort::Less, NonTrivialElement>);

int main()
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec1 = alpaka::Vec<std::size_t, 1u>;

    std::array<NonTrivialElement, 2> nonTrivialValues{};
    auto nonTrivialView = alpaka::makeView(device, nonTrivialValues.data(), Vec1{2u});
    alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, nonTrivialView);
    return 0;
}

#endif
