/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/sort.hpp>

#include <alpakaTest/sortHelpers.hpp>
#include <array>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using namespace alpakaVendor::test::sort;

#if defined(__NVCC__)
// nvcc reports helper members of the metadata mocks as #177-D (declared but never referenced) even when marked
// [[maybe_unused]]; the mocks only exist to exercise the host validation layer.
#    pragma nv_diag_suppress 177
#endif

namespace
{
    /** Minimal zero-dimensional mdspan-like view used to exercise the runtime rank guard. */
    struct ZeroDimView
    {
        using value_type = int;
        using index_type = std::size_t;
        using reference = int&;
        using const_reference = int const&;
        using pointer = int*;
        using const_pointer = int const*;

        int* ptr = nullptr;

        static constexpr uint32_t dim()
        {
            return 0u;
        }

        [[maybe_unused]] static constexpr alpaka::api::Host getApi()
        {
            return {};
        }

        [[maybe_unused]] reference operator[](alpaka::Vec<index_type, 0u> const&)
        {
            return *ptr;
        }

        [[maybe_unused]] const_reference operator[](alpaka::Vec<index_type, 0u> const&) const
        {
            return *ptr;
        }

        [[maybe_unused]] reference operator*()
        {
            return *ptr;
        }

        [[maybe_unused]] const_reference operator*() const
        {
            return *ptr;
        }

        [[maybe_unused]] pointer data()
        {
            return ptr;
        }

        [[maybe_unused]] const_pointer data() const
        {
            return ptr;
        }

        [[maybe_unused]] explicit operator bool() const
        {
            return true;
        }

        [[maybe_unused]] auto getExtents() const
        {
            return alpaka::Vec<index_type, 0u>{};
        }

        [[maybe_unused]] auto getPitches() const
        {
            return alpaka::Vec<index_type, 0u>{};
        }

        [[maybe_unused]] auto getAlignment() const
        {
            return alpaka::Alignment<>{};
        }
    };

    /** Minimal mdspan-like view with configurable extent, pitch and API metadata for validation tests. */
    template<
        typename T_Value,
        std::size_t T_Rank,
        typename T_Extent = std::size_t,
        typename T_Pitch = std::size_t,
        typename T_Api = alpaka::api::Host>
    struct MockView
    {
        using value_type = T_Value;
        using index_type = T_Extent;
        using reference = T_Value&;
        using const_reference = T_Value const&;
        using pointer = T_Value*;
        using const_pointer = T_Value const*;

        T_Value* ptr = nullptr;
        alpaka::Vec<T_Extent, T_Rank> extents{};
        alpaka::Vec<T_Pitch, T_Rank> pitches{};

        static constexpr uint32_t dim()
        {
            return static_cast<uint32_t>(T_Rank);
        }

        reference operator[](alpaka::Vec<index_type, T_Rank> const&)
        {
            return *ptr;
        }

        const_reference operator[](alpaka::Vec<index_type, T_Rank> const&) const
        {
            return *ptr;
        }

        reference operator[](std::integral auto const&)
        {
            return *ptr;
        }

        const_reference operator[](std::integral auto const&) const
        {
            return *ptr;
        }

        reference operator*()
        {
            return *ptr;
        }

        const_reference operator*() const
        {
            return *ptr;
        }

        pointer data()
        {
            return ptr;
        }

        const_pointer data() const
        {
            return ptr;
        }

        explicit operator bool() const
        {
            return true;
        }

        auto getExtents() const
        {
            return extents;
        }

        auto getPitches() const
        {
            return pitches;
        }

        auto getAlignment() const
        {
            return alpaka::Alignment<>{};
        }

        static constexpr T_Api getApi()
        {
            return T_Api{};
        }
    };

    /** Minimal queue-like metadata object used to exercise API mismatch and missing-backend validation. */
    template<typename T_Api, typename T_DeviceKind>
    struct MockQueue
    {
        static constexpr T_Api getApi()
        {
            return {};
        }

        static constexpr T_DeviceKind getDeviceKind()
        {
            return {};
        }
    };
} // namespace

static_assert(alpaka::concepts::IMdSpan<ZeroDimView>);
static_assert(alpaka::concepts::IMdSpan<MockView<int, 2u>>);

TEST_CASE("sort validation rejects zero dimensional and out of range axis", "[unit][sort][validation]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();

    ZeroDimView zeroDim;
    CHECK_THROWS_AS(alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, zeroDim), std::invalid_argument);
    CHECK_THROWS_AS(
        alpaka::sort::onHost::sortAlong(queue, alpaka::exec::cpuSerial, zeroDim, alpaka::sort::Axis<0>{}),
        std::invalid_argument);

    using Vec2 = alpaka::Vec<std::size_t, 2u>;
    std::vector<int> storage(2u * 3u, 0);
    auto view = alpaka::makeView(device, storage.data(), Vec2{2u, 3u});
    CHECK_THROWS_AS(
        alpaka::sort::onHost::sortAlong(queue, alpaka::exec::cpuSerial, view, alpaka::sort::Axis<2>{}),
        std::invalid_argument);
    CHECK_THROWS_AS(
        alpaka::sort::onHost::stableSortAlong(queue, alpaka::exec::cpuSerial, view, alpaka::sort::Axis<9>{}),
        std::invalid_argument);

    std::vector<int> keysStorage(4u, 0);
    std::vector<std::uint32_t> indexStorage(4u, 0);
    auto keys = alpaka::makeView(device, keysStorage.data(), alpaka::Vec<std::size_t, 1u>{4u});
    auto indices = alpaka::makeView(device, indexStorage.data(), alpaka::Vec<std::size_t, 1u>{4u});
    CHECK_THROWS_AS(
        alpaka::sort::onHost::argsortAlong(queue, alpaka::exec::cpuSerial, keys, indices, alpaka::sort::Axis<1>{}),
        std::invalid_argument);
    CHECK_THROWS_AS(alpaka::sort::internal::validateAxis(2u, 2u, "test"), std::invalid_argument);
    REQUIRE_NOTHROW(alpaka::sort::internal::validateAxis(1u, 2u, "test"));
}

TEST_CASE("sort validation rejects mismatched shapes", "[unit][sort][validation]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec2 = alpaka::Vec<std::size_t, 2u>;

    std::vector<int> keyStorage(2u * 4u, 0);
    std::vector<int> valueStorage(2u * 4u, 0);
    std::vector<std::uint32_t> indexStorage(2u * 4u, 0);
    auto keys = alpaka::makeView(device, keyStorage.data(), Vec2{2u, 3u});
    auto values = alpaka::makeView(device, valueStorage.data(), Vec2{2u, 4u});
    auto indices = alpaka::makeView(device, indexStorage.data(), Vec2{2u, 4u});

    CHECK_THROWS_AS(
        alpaka::sort::onHost::sortByKeyAll(queue, alpaka::exec::cpuSerial, keys, values),
        std::invalid_argument);
    CHECK_THROWS_AS(
        alpaka::sort::onHost::sortByKeyAlong(queue, alpaka::exec::cpuSerial, keys, values, alpaka::sort::Axis<1>{}),
        std::invalid_argument);
    CHECK_THROWS_AS(
        alpaka::sort::onHost::argsortAll(queue, alpaka::exec::cpuSerial, keys, indices),
        std::invalid_argument);

    // Empty views must also match exactly in shape.
    auto emptyKeys = alpaka::makeView(device, keyStorage.data(), Vec2{0u, 3u}, Vec2{3u * sizeof(int), sizeof(int)});
    auto emptyValues
        = alpaka::makeView(device, valueStorage.data(), Vec2{0u, 4u}, Vec2{4u * sizeof(int), sizeof(int)});
    CHECK_THROWS_AS(
        alpaka::sort::onHost::sortByKeyAll(queue, alpaka::exec::cpuSerial, emptyKeys, emptyValues),
        std::invalid_argument);
}

TEST_CASE("sort validation rejects invalid pitches", "[unit][sort][validation]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    std::vector<int> storage(32u, 0);

    // Non-multiple pitch on the inner axis.
    using BadPitch = MockView<int, 2u, std::size_t, std::int64_t>;
    BadPitch nonMultiple{
        storage.data(),
        alpaka::Vec<std::size_t, 2u>{2u, 3u},
        alpaka::Vec<std::int64_t, 2u>{3 * sizeof(int), 3}};
    CHECK_THROWS_AS(alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, nonMultiple), std::invalid_argument);

    // Negative pitch is rejected even for a singleton axis.
    BadPitch negative{
        storage.data(),
        alpaka::Vec<std::size_t, 2u>{1u, 3u},
        alpaka::Vec<std::int64_t, 2u>{-static_cast<std::int64_t>(sizeof(int)), sizeof(int)}};
    CHECK_THROWS_AS(alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, negative), std::invalid_argument);

    // Zero pitch for an axis with extent > 1 is a broadcast layout.
    BadPitch broadcast{
        storage.data(),
        alpaka::Vec<std::size_t, 2u>{2u, 3u},
        alpaka::Vec<std::int64_t, 2u>{0, sizeof(int)}};
    CHECK_THROWS_AS(alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, broadcast), std::invalid_argument);

    // Zero pitch on a singleton axis is accepted and canonicalized.
    std::vector<int> singletonStorage{3, 1, 2};
    MockView<int, 2u, std::size_t, std::int64_t> singletonZeroPitch{
        singletonStorage.data(),
        alpaka::Vec<std::size_t, 2u>{1u, 3u},
        alpaka::Vec<std::int64_t, 2u>{0, sizeof(int)}};
    REQUIRE_NOTHROW(alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, singletonZeroPitch));
    alpaka::onHost::wait(queue);
    CHECK((singletonStorage == std::vector<int>{1, 2, 3}));

    // A non-element-multiple pitch is accepted on a singleton axis because its stride is canonicalized to zero.
    std::vector<int> singletonOddPitchStorage{3, 1, 2};
    MockView<int, 2u, std::size_t, std::int64_t> singletonOddPitch{
        singletonOddPitchStorage.data(),
        alpaka::Vec<std::size_t, 2u>{1u, 3u},
        alpaka::Vec<std::int64_t, 2u>{5, sizeof(int)}};
    REQUIRE_NOTHROW(alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, singletonOddPitch));
    alpaka::onHost::wait(queue);
    CHECK((singletonOddPitchStorage == std::vector<int>{1, 2, 3}));

    // A non-element-multiple pitch on a non-singleton outer axis is still rejected.
    MockView<int, 2u, std::size_t, std::int64_t> nonMultipleOuterPitch{
        storage.data(),
        alpaka::Vec<std::size_t, 2u>{2u, 3u},
        alpaka::Vec<std::int64_t, 2u>{5, sizeof(int)}};
    CHECK_THROWS_AS(
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, nonMultipleOuterPitch),
        std::invalid_argument);

    // Misaligned data pointer for a nonempty view.
    std::vector<std::uint8_t> bytes(64u, 0u);
    MockView<int, 1u> misaligned{
        reinterpret_cast<int*>(bytes.data() + 1u),
        alpaka::Vec<std::size_t, 1u>{3u},
        alpaka::Vec<std::size_t, 1u>{sizeof(int)}};
    CHECK_THROWS_AS(alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, misaligned), std::invalid_argument);
}

TEST_CASE("sort validation rejects overlapping and broadcast layouts", "[unit][sort][validation]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    std::vector<int> storage(64u, 0);

    // Row pitch smaller than the row span: rows overlap.
    MockView<int, 2u> overlapping{
        storage.data(),
        alpaka::Vec<std::size_t, 2u>{2u, 3u},
        alpaka::Vec<std::size_t, 2u>{2u * sizeof(int), sizeof(int)}};
    CHECK_THROWS_AS(alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, overlapping), std::invalid_argument);

    // A valid padded matrix is accepted.
    MockView<int, 2u> padded{
        storage.data(),
        alpaka::Vec<std::size_t, 2u>{2u, 3u},
        alpaka::Vec<std::size_t, 2u>{5u * sizeof(int), sizeof(int)}};
    REQUIRE_NOTHROW(alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, padded));
    alpaka::onHost::wait(queue);

    // Non-row-major permuted layout: outer stride smaller than inner stride requirement.
    MockView<int, 2u> permuted{
        storage.data(),
        alpaka::Vec<std::size_t, 2u>{2u, 3u},
        alpaka::Vec<std::size_t, 2u>{2u * sizeof(int), 2u * sizeof(int)}};
    CHECK_THROWS_AS(alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, permuted), std::invalid_argument);
}

TEST_CASE("sort validation rejects overlap between operands", "[unit][sort][validation]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec1 = alpaka::Vec<std::size_t, 1u>;

    std::vector<int> storage(16u, 0);
    auto keys = alpaka::makeView(device, storage.data(), Vec1{8u});
    auto sameValues = alpaka::makeView(device, storage.data(), Vec1{8u});
    CHECK_THROWS_AS(
        alpaka::sort::onHost::sortByKeyAll(queue, alpaka::exec::cpuSerial, keys, sameValues),
        std::invalid_argument);

    // Intersecting bounding intervals are rejected even for offset subviews.
    auto valuesTail = alpaka::makeView(device, storage.data() + 4u, Vec1{8u});
    CHECK_THROWS_AS(
        alpaka::sort::onHost::sortByKeyAll(queue, alpaka::exec::cpuSerial, keys, valuesTail),
        std::invalid_argument);

    // Disjoint subviews of the same allocation are accepted.
    auto keysFirst = alpaka::makeView(device, storage.data(), Vec1{4u});
    auto valuesSecond = alpaka::makeView(device, storage.data() + 8u, Vec1{4u});
    REQUIRE_NOTHROW(alpaka::sort::onHost::sortByKeyAll(queue, alpaka::exec::cpuSerial, keysFirst, valuesSecond));
    alpaka::onHost::wait(queue);

    // Keys and indices overlap.
    std::vector<std::uint32_t> indexStorage(16u, 0u);
    auto keysInt = alpaka::makeView(device, reinterpret_cast<int*>(indexStorage.data()), Vec1{8u});
    auto indices = alpaka::makeView(device, indexStorage.data(), Vec1{8u});
    CHECK_THROWS_AS(
        alpaka::sort::onHost::argsortAll(queue, alpaka::exec::cpuSerial, keysInt, indices),
        std::invalid_argument);
}

TEST_CASE("sort validation rejects API-less views and API mismatches", "[unit][sort][validation]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec1 = alpaka::Vec<std::size_t, 1u>;

    // alpaka::MdSpan carries no API metadata; it must be rejected instead of skipping API validation.
    std::array<int, 3> mdspanStorage{3, 1, 2};
    auto mdspanView = alpaka::makeMdSpan(mdspanStorage.data(), Vec1{mdspanStorage.size()});
    CHECK_THROWS_AS(alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, mdspanView), std::invalid_argument);
    CHECK((mdspanStorage == std::array<int, 3>{3, 1, 2}));

    // A Host view advertised with CUDA API metadata is rejected on a Host queue.
    std::vector<int> hostStorage{3, 1, 2};
    MockView<int, 1u, std::size_t, std::size_t, alpaka::api::Cuda> cudaMetadataView{
        hostStorage.data(),
        Vec1{hostStorage.size()},
        Vec1{sizeof(int)}};
    CHECK_THROWS_AS(
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, cudaMetadataView),
        std::invalid_argument);
    CHECK((hostStorage == std::vector<int>{3, 1, 2}));

#if ALPAKAV_HAS_SORT_THRUST_CUDA == 0
    // A host-backed view passed with a CUDA executor/queue must throw before launching. The CUDA backend is
    // compiled out here, so the mock queue only reaches the synchronous stub after the API check.
    std::vector<int> values{3, 1, 2};
    MockView<int, 1u> hostView{values.data(), Vec1{values.size()}, Vec1{sizeof(int)}};
    MockQueue<alpaka::api::Cuda, alpaka::deviceKind::NvidiaGpu> cudaQueue;
    CHECK_THROWS_AS(alpaka::sort::onHost::sortAll(cudaQueue, alpaka::exec::gpuCuda, hostView), std::invalid_argument);
    CHECK((values == std::vector<int>{3, 1, 2}));
#endif
}

TEST_CASE("sort validation rejects arithmetic overflow", "[unit][sort][validation]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    std::vector<int> storage(16u, 0);

    // Element count overflow.
    MockView<int, 2u> hugeCount{
        storage.data(),
        alpaka::Vec<std::size_t, 2u>{std::size_t{1u} << 32u, std::size_t{1u} << 32u},
        alpaka::Vec<std::size_t, 2u>{sizeof(int), sizeof(int)}};
    CHECK_THROWS_AS(alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, hugeCount), std::invalid_argument);

    // Pitch arithmetic / byte span overflow.
    std::size_t const hugePitch = (std::numeric_limits<std::size_t>::max() / sizeof(int)) * sizeof(int);
    MockView<int, 2u> hugePitchView{
        storage.data(),
        alpaka::Vec<std::size_t, 2u>{3u, 3u},
        alpaka::Vec<std::size_t, 2u>{hugePitch, sizeof(int)}};
    CHECK_THROWS_AS(
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, hugePitchView),
        std::invalid_argument);

    // Count that fits size_t but exceeds ptrdiff_t range.
    // Product 2^63 fits size_t but exceeds ptrdiff_t range.
    MockView<int, 2u> ptrdiffOverflow{
        storage.data(),
        alpaka::Vec<std::size_t, 2u>{std::size_t{1u} << 40u, std::size_t{1u} << 23u},
        alpaka::Vec<std::size_t, 2u>{(std::size_t{1u} << 23u) * sizeof(int), sizeof(int)}};
    CHECK_THROWS_AS(
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, ptrdiffOverflow),
        std::invalid_argument);

    // Small element count with a huge pitch/stride that exceeds ptrdiff_t must be rejected (uint8 extents {3,1}).
    std::vector<std::uint8_t> byteStorage(16u, 0u);
    MockView<std::uint8_t, 2u> hugeStrideSmallCount{
        byteStorage.data(),
        alpaka::Vec<std::size_t, 2u>{3u, 1u},
        alpaka::Vec<std::size_t, 2u>{(std::size_t{1u} << 62u) + 2u, 1u}};
    CHECK_THROWS_AS(
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, hugeStrideSmallCount),
        std::invalid_argument);
    CHECK_THROWS_AS(
        alpaka::sort::onHost::sortAlong(queue, alpaka::exec::cpuSerial, hugeStrideSmallCount, alpaka::sort::Axis<0>{}),
        std::invalid_argument);

    // A stride that fits ptrdiff_t but whose farthest element offset (2 * 2^62) does not.
    MockView<std::uint8_t, 2u> hugeOffsetSmallCount{
        byteStorage.data(),
        alpaka::Vec<std::size_t, 2u>{3u, 1u},
        alpaka::Vec<std::size_t, 2u>{std::size_t{1u} << 62u, 1u}};
    CHECK_THROWS_AS(
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, hugeOffsetSmallCount),
        std::invalid_argument);

    // Slice count overflow is rejected for the overflowing axis instead of wrapping to zero.
    MockView<int, 3u> hugeSliceCount{
        storage.data(),
        alpaka::Vec<std::size_t, 3u>{0u, std::size_t{1u} << 32u, std::size_t{1u} << 32u},
        alpaka::Vec<std::size_t, 3u>{sizeof(int), sizeof(int), sizeof(int)}};
    CHECK_THROWS_AS(
        alpaka::sort::onHost::sortAlong(queue, alpaka::exec::cpuSerial, hugeSliceCount, alpaka::sort::Axis<0>{}),
        std::invalid_argument);
}

TEST_CASE("sort validation rejects insufficient index types and accepts sufficient ones", "[unit][sort][validation]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();

    auto makeKeys = [&](std::size_t count, std::vector<std::int32_t>& storage)
    { return alpaka::makeView(device, storage.data(), alpaka::Vec<std::size_t, 1u>{count}); };

    // uint8 can represent 0..255; 256 elements are valid, 257 elements overflow.
    {
        std::vector<std::int32_t> keyStorage(257u, 0);
        std::vector<std::uint8_t> indexStorage(257u, 0u);
        auto keys256 = makeKeys(256u, keyStorage);
        auto idx256 = alpaka::makeView(device, indexStorage.data(), alpaka::Vec<std::size_t, 1u>{256u});
        REQUIRE_NOTHROW(alpaka::sort::onHost::argsortAll(queue, alpaka::exec::cpuSerial, keys256, idx256));
        alpaka::onHost::wait(queue);

        auto keys257 = makeKeys(257u, keyStorage);
        auto idx257 = alpaka::makeView(device, indexStorage.data(), alpaka::Vec<std::size_t, 1u>{257u});
        CHECK_THROWS_AS(
            alpaka::sort::onHost::argsortAll(queue, alpaka::exec::cpuSerial, keys257, idx257),
            std::invalid_argument);
    }

    // int8 can represent 0..127; 128 elements are valid, 129 elements overflow.
    {
        std::vector<std::int32_t> keyStorage(129u, 0);
        std::vector<std::int8_t> indexStorage(129u, 0);
        auto keys128 = makeKeys(128u, keyStorage);
        auto idx128 = alpaka::makeView(device, indexStorage.data(), alpaka::Vec<std::size_t, 1u>{128u});
        REQUIRE_NOTHROW(alpaka::sort::onHost::argsortAll(queue, alpaka::exec::cpuSerial, keys128, idx128));
        alpaka::onHost::wait(queue);

        auto keys129 = makeKeys(129u, keyStorage);
        auto idx129 = alpaka::makeView(device, indexStorage.data(), alpaka::Vec<std::size_t, 1u>{129u});
        CHECK_THROWS_AS(
            alpaka::sort::onHost::argsortAll(queue, alpaka::exec::cpuSerial, keys129, idx129),
            std::invalid_argument);
    }

    // uint16 fits 1025 elements, int16 fits 1025 elements.
    {
        std::vector<std::int32_t> keyStorage(1025u, 0);
        std::vector<std::uint16_t> indexStorage(1025u, 0u);
        auto keys = makeKeys(1025u, keyStorage);
        auto idx = alpaka::makeView(device, indexStorage.data(), alpaka::Vec<std::size_t, 1u>{1025u});
        REQUIRE_NOTHROW(alpaka::sort::onHost::argsortAll(queue, alpaka::exec::cpuSerial, keys, idx));
        alpaka::onHost::wait(queue);
    }

    // Along-axis index range uses the slice length, not the total element count.
    {
        using Vec2 = alpaka::Vec<std::size_t, 2u>;
        std::vector<std::int32_t> keyStorage(2u * 300u, 0);
        std::vector<std::uint8_t> indexStorage(2u * 300u, 0u);
        auto keys = alpaka::makeView(device, keyStorage.data(), Vec2{2u, 300u});
        auto idx = alpaka::makeView(device, indexStorage.data(), Vec2{2u, 300u});
        CHECK_THROWS_AS(
            alpaka::sort::onHost::argsortAlong(queue, alpaka::exec::cpuSerial, keys, idx, alpaka::sort::Axis<1>{}),
            std::invalid_argument);
        REQUIRE_NOTHROW(
            alpaka::sort::onHost::argsortAlong(queue, alpaka::exec::cpuSerial, keys, idx, alpaka::sort::Axis<0>{}));
        alpaka::onHost::wait(queue);
        // Every slice along axis 0 has length two; indices must be 0/1.
        for(std::size_t r = 0u; r < 2u; ++r)
            for(std::size_t c = 0u; c < 300u; ++c)
                CHECK(indexStorage[r * 300u + c] <= 1u);
    }
}

TEST_CASE("sort validation rejects null nonempty storage and accepts null empty storage", "[unit][sort][validation]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();

    MockView<int, 1u> nullNonEmpty{
        nullptr,
        alpaka::Vec<std::size_t, 1u>{3u},
        alpaka::Vec<std::size_t, 1u>{sizeof(int)}};
    CHECK_THROWS_AS(
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, nullNonEmpty),
        std::invalid_argument);

    MockView<int, 1u> nullEmpty{nullptr, alpaka::Vec<std::size_t, 1u>{0u}, alpaka::Vec<std::size_t, 1u>{sizeof(int)}};
    REQUIRE_NOTHROW(alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, nullEmpty));
}

TEST_CASE("sort validation failures leave data untouched", "[unit][sort][validation]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();

    std::vector<int> storage(16u, 0x1122'3344);
    auto fullView = alpaka::makeView(device, storage.data(), alpaka::Vec<std::size_t, 1u>{16u});
    auto const before = snapshotBytes(fullView, storage.size() * sizeof(int));

    MockView<int, 2u> invalid{
        storage.data(),
        alpaka::Vec<std::size_t, 2u>{2u, 3u},
        alpaka::Vec<std::size_t, 2u>{2u * sizeof(int), sizeof(int)}};
    CHECK_THROWS_AS(alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, invalid), std::invalid_argument);
    CHECK_THROWS_AS(alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuOmpBlocks, invalid), std::invalid_argument);
    alpaka::onHost::wait(queue);
    checkSameBytes(before, snapshotBytes(fullView, storage.size() * sizeof(int)));

    // Valid empty input is accepted and leaves the surrounding storage untouched.
    MockView<int, 1u> empty{nullptr, alpaka::Vec<std::size_t, 1u>{0u}, alpaka::Vec<std::size_t, 1u>{sizeof(int)}};
    REQUIRE_NOTHROW(alpaka::sort::onHost::sortAll(queue, alpaka::exec::cpuSerial, empty));
    alpaka::onHost::wait(queue);
    checkSameBytes(before, snapshotBytes(fullView, storage.size() * sizeof(int)));
}

#if ALPAKAV_HAS_SORT_THRUST_OMP == 0
TEST_CASE("sort validation reports the missing Thrust OpenMP backend", "[unit][sort][validation]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
#    if defined(ALPAKAV_SORT_HOST_OMP_MIXED_CUDA_TU) && ALPAKAV_SORT_HOST_OMP_MIXED_CUDA_TU
    char const* const needle = "mixed CUDA+OpenMP";
#    else
    char const* const needle = "alpaka_DEP_OMP=ON and alpakaV_DEP_THRUST=ON";
#    endif
    std::vector<int> values{3, 1, 2};
    auto const original = values;
    auto view = alpaka::makeView(device, values.data(), Vec1{values.size()});
    try
    {
        alpaka::sort::onHost::sort(queue, alpaka::exec::cpuOmpBlocks, view);
        FAIL("expected the Thrust/OpenMP sorting backend to be unavailable");
    }
    catch(std::invalid_argument const& error)
    {
        CHECK_THAT(std::string{error.what()}, Catch::Matchers::ContainsSubstring(needle));
    }
    CHECK(values == original);

    std::vector<int> keys{2, 1};
    std::vector<int> vals{0, 1};
    auto keyView = alpaka::makeView(device, keys.data(), Vec1{2u});
    auto valView = alpaka::makeView(device, vals.data(), Vec1{2u});
    try
    {
        alpaka::sort::onHost::sortByKey(queue, alpaka::exec::cpuOmpBlocks, keyView, valView);
        FAIL("expected sortByKey backend to be unavailable");
    }
    catch(std::invalid_argument const& error)
    {
        CHECK_THAT(std::string{error.what()}, Catch::Matchers::ContainsSubstring(needle));
    }
    CHECK((keys == std::vector<int>{2, 1}));
    CHECK((vals == std::vector<int>{0, 1}));

    std::vector<std::uint32_t> indices(2u, 0u);
    auto indexView = alpaka::makeView(device, indices.data(), Vec1{2u});
    try
    {
        alpaka::sort::onHost::argsort(queue, alpaka::exec::cpuOmpBlocks, keyView, indexView);
        FAIL("expected argsort backend to be unavailable");
    }
    catch(std::invalid_argument const& error)
    {
        CHECK_THAT(std::string{error.what()}, Catch::Matchers::ContainsSubstring(needle));
    }
    CHECK((indices == std::vector<std::uint32_t>{0u, 0u}));
}
#endif

#if ALPAKAV_HAS_SORT_THRUST_TBB == 0
TEST_CASE("sort validation reports the missing Thrust TBB backend", "[unit][sort][validation]")
{
    auto device = alpaka::onHost::makeHostDevice();
    auto queue = device.makeQueue();
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    char const* const needle = "alpaka_DEP_TBB=ON and alpakaV_DEP_THRUST=ON";
    std::vector<int> values{3, 1, 2};
    auto const original = values;
    auto view = alpaka::makeView(device, values.data(), Vec1{values.size()});
    try
    {
        alpaka::sort::onHost::sort(queue, alpaka::exec::cpuTbbBlocks, view);
        FAIL("expected the Thrust/TBB sorting backend to be unavailable");
    }
    catch(std::invalid_argument const& error)
    {
        CHECK_THAT(std::string{error.what()}, Catch::Matchers::ContainsSubstring(needle));
    }
    CHECK(values == original);
}
#endif

#if ALPAKAV_HAS_SORT_THRUST_CUDA == 0
TEST_CASE("sort validation reports the missing CUDA Thrust backend", "[unit][sort][validation]")
{
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    char const* const needle = "alpaka_DEP_CUDA=ON and alpakaV_DEP_THRUST=ON";
    std::vector<int> storage(8u, 0);
    std::vector<int> valueStorage(8u, 0);
    MockQueue<alpaka::api::Cuda, alpaka::deviceKind::NvidiaGpu> queue;
    MockView<int, 1u, std::size_t, std::size_t, alpaka::api::Cuda> view{storage.data(), Vec1{3u}, Vec1{sizeof(int)}};
    MockView<int, 1u, std::size_t, std::size_t, alpaka::api::Cuda> values{
        valueStorage.data(),
        Vec1{3u},
        Vec1{sizeof(int)}};
    std::vector<std::uint32_t> indexStorage(8u, 0u);
    MockView<std::uint32_t, 1u, std::size_t, std::size_t, alpaka::api::Cuda> indices{
        indexStorage.data(),
        Vec1{3u},
        Vec1{sizeof(std::uint32_t)}};

    auto expectMessage = [&](auto&& call)
    {
        try
        {
            call();
            FAIL("expected the CUDA Thrust sorting backend to be unavailable");
        }
        catch(std::invalid_argument const& error)
        {
            CHECK_THAT(std::string{error.what()}, Catch::Matchers::ContainsSubstring(needle));
        }
    };
    expectMessage([&]() { alpaka::sort::onHost::sortAll(queue, alpaka::exec::gpuCuda, view); });
    expectMessage([&]() { alpaka::sort::onHost::sortByKeyAll(queue, alpaka::exec::gpuCuda, view, values); });
    expectMessage([&]() { alpaka::sort::onHost::argsortAll(queue, alpaka::exec::gpuCuda, view, indices); });
    CHECK((storage == std::vector<int>(8u, 0)));
    CHECK((valueStorage == std::vector<int>(8u, 0)));
    CHECK((indexStorage == std::vector<std::uint32_t>(8u, 0u)));
}
#endif

#if ALPAKAV_HAS_SORT_ROCTHRUST == 0
TEST_CASE("sort validation reports the missing rocThrust backend", "[unit][sort][validation]")
{
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    char const* const needle = "alpaka_DEP_HIP=ON and alpakaV_DEP_ROCTHRUST=ON";
    std::vector<int> storage(8u, 0);
    MockQueue<alpaka::api::Hip, alpaka::deviceKind::AmdGpu> queue;
    MockView<int, 1u, std::size_t, std::size_t, alpaka::api::Hip> view{storage.data(), Vec1{3u}, Vec1{sizeof(int)}};
    try
    {
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::gpuHip, view);
        FAIL("expected the rocThrust sorting backend to be unavailable");
    }
    catch(std::invalid_argument const& error)
    {
        CHECK_THAT(std::string{error.what()}, Catch::Matchers::ContainsSubstring(needle));
    }
    CHECK((storage == std::vector<int>(8u, 0)));
}
#endif

#if ALPAKAV_HAS_SORT_ONEDPL == 0
TEST_CASE("sort validation reports the missing oneDPL backend", "[unit][sort][validation]")
{
    using Vec1 = alpaka::Vec<std::size_t, 1u>;
    char const* const needle = "alpaka_DEP_ONEAPI=ON and alpakaV_DEP_ONEDPL=ON";
    std::vector<int> storage(8u, 0);
    MockQueue<alpaka::api::OneApi, alpaka::deviceKind::Cpu> queue;
    MockView<int, 1u, std::size_t, std::size_t, alpaka::api::OneApi> view{storage.data(), Vec1{3u}, Vec1{sizeof(int)}};
    try
    {
        alpaka::sort::onHost::sortAll(queue, alpaka::exec::oneApi, view);
        FAIL("expected the oneDPL sorting backend to be unavailable");
    }
    catch(std::invalid_argument const& error)
    {
        CHECK_THAT(std::string{error.what()}, Catch::Matchers::ContainsSubstring(needle));
    }
    CHECK((storage == std::vector<int>(8u, 0)));
}
#endif
