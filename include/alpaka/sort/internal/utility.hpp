/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "alpaka/sort/common.hpp"
#include "alpaka/sort/internal/traits.hpp"

namespace alpaka::sort::internal
{
    /** Runtime execution path selected per call (contiguous pointer, adapter, packed, slice loop, argsort). */
    enum class Path : uint8_t
    {
        contiguousPointer,
        adapter,
        packed,
        sliceLoopContiguous,
        sliceLoopAdapter,
        sliceLoopPacked,
        argsortDirect,
        argsortIndirect,
        argsortPacked
    };

    /** Whether the operation must preserve the relative order of equivalent keys. */
    enum class Stability : bool
    {
        unstable = false,
        stable = true
    };

    /** Access mode of an operand descriptor. */
    enum class Access
    {
        readOnly,
        writable
    };

    /** Comparator stored by value and forwarded into the queued sorting task. */
    template<typename T_Compare>
    struct ComparatorWrapper
    {
        T_Compare compare;

        ALPAKA_FN_HOST_ACC constexpr bool operator()(auto const& a, auto const& b) const
        {
            return compare(a, b);
        }
    };

    /** Explicit comparison functors for vendor backends that must not dispatch to a radix fast path.
     *
     * Translating the default Less/Greater to thrust::less/thrust::greater lets Thrust select a floating-point
     * radix fast path on some backends; signed zeros are then ordered by bit pattern instead of being equivalent
     * under operator<. Using an opaque comparer keeps the comparator semantics required by the public contract.
     */
    template<typename T_Key>
    struct NativeLess
    {
        ALPAKA_FN_HOST_ACC constexpr bool operator()(T_Key const& a, T_Key const& b) const
        {
            return a < b;
        }
    };

    template<typename T_Key>
    struct NativeGreater
    {
        ALPAKA_FN_HOST_ACC constexpr bool operator()(T_Key const& a, T_Key const& b) const
        {
            return a > b;
        }
    };

    /** Backend capability traits; specialized per backend tag in the backend header that implements it.
     *
     * New vendor backends declare their own tag type and a ``BackendTraits<Tag>`` specialization with the
     * ``supportsCustomIterators`` and ``supportsZipIterators`` members without modifying the serial backend or the
     * shared validation layer.
     */
    template<typename T_BackendTag>
    struct BackendTraits;

    /** Compile-time scope tags passed to the backend dispatch. */
    struct ScopeAll
    {
        static constexpr bool isAlong = false;
    };

    template<unsigned T_Axis>
    struct ScopeAlong
    {
        static constexpr bool isAlong = true;
        static constexpr unsigned axis = T_Axis;
    };

    /** Prefix shared by all validation error messages. */
    [[nodiscard]] inline std::string errorPrefix(char const* opName)
    {
        return std::string{"alpaka::sort: "} + opName + ": ";
    }

    /** Throw ``std::invalid_argument`` with the canonical sort error prefix. */
    [[noreturn]] inline void fail(char const* opName, std::string const& message)
    {
        throw std::invalid_argument(errorPrefix(opName) + message);
    }

    /** Convert an integral value to text for diagnostics. */
    template<typename T>
    [[nodiscard]] inline std::string toText(T const& value)
    {
        std::ostringstream stream;
        stream << value;
        return stream.str();
    }

    /** Overflow-checked addition in the 64-bit metadata arithmetic domain. */
    [[nodiscard]] constexpr uint64_t checkedAdd(uint64_t a, uint64_t b, char const* opName, char const* what)
    {
        if(a > std::numeric_limits<uint64_t>::max() - b)
            throw std::invalid_argument(
                std::string{"alpaka::sort: "} + opName + ": " + what + " overflows 64-bit arithmetic.");
        return a + b;
    }

    /** Overflow-checked multiplication in the 64-bit metadata arithmetic domain. */
    [[nodiscard]] constexpr uint64_t checkedMul(uint64_t a, uint64_t b, char const* opName, char const* what)
    {
        if(a != 0u && b > std::numeric_limits<uint64_t>::max() / a)
            throw std::invalid_argument(
                std::string{"alpaka::sort: "} + opName + ": " + what + " overflows 64-bit arithmetic.");
        return a * b;
    }

    /** Checked conversion of a count/offset to ``ptrdiff_t``. */
    [[nodiscard]] inline ptrdiff_t checkedToDifference(uint64_t value, char const* opName, char const* what)
    {
        if(value > static_cast<uint64_t>(std::numeric_limits<ptrdiff_t>::max()))
            throw std::invalid_argument(
                std::string{"alpaka::sort: "} + opName + ": " + what + " (" + toText(value)
                + ") exceeds ptrdiff_t range.");
        return static_cast<ptrdiff_t>(value);
    }

    /** Known alpaka executor tags supported by the sorting module. */
    template<typename T>
    inline constexpr bool isKnownSortExecutor = std::same_as<std::remove_cvref_t<T>, alpaka::exec::CpuSerial>
                                                || std::same_as<std::remove_cvref_t<T>, alpaka::exec::CpuOmpBlocks>
                                                || std::same_as<std::remove_cvref_t<T>, alpaka::exec::CpuTbbBlocks>
                                                || std::same_as<std::remove_cvref_t<T>, alpaka::exec::GpuCuda>
                                                || std::same_as<std::remove_cvref_t<T>, alpaka::exec::GpuHip>
                                                || std::same_as<std::remove_cvref_t<T>, alpaka::exec::OneApi>;

    /** Whether an executor tag is valid for a given queue API and device kind. */
    template<typename T_Exec, typename T_Api, typename T_DeviceKind>
    inline constexpr bool isSupportedExecutorFor = []() consteval
    {
        using Exec = std::remove_cvref_t<T_Exec>;
        using Api = std::remove_cvref_t<T_Api>;
        using Kind = std::remove_cvref_t<T_DeviceKind>;
        if constexpr(std::same_as<Api, alpaka::api::Host>)
            return (std::same_as<Kind, alpaka::deviceKind::Cpu> || std::same_as<Kind, alpaka::deviceKind::NumaCpu>)
                   && (std::same_as<Exec, alpaka::exec::CpuSerial> || std::same_as<Exec, alpaka::exec::CpuOmpBlocks>
                       || std::same_as<Exec, alpaka::exec::CpuTbbBlocks>);
        else if constexpr(std::same_as<Api, alpaka::api::Cuda>)
            return std::same_as<Kind, alpaka::deviceKind::NvidiaGpu> && std::same_as<Exec, alpaka::exec::GpuCuda>;
        else if constexpr(std::same_as<Api, alpaka::api::Hip>)
            return std::same_as<Kind, alpaka::deviceKind::AmdGpu> && std::same_as<Exec, alpaka::exec::GpuHip>;
        else if constexpr(std::same_as<Api, alpaka::api::OneApi>)
            return (std::same_as<Kind, alpaka::deviceKind::Cpu> || std::same_as<Kind, alpaka::deviceKind::IntelGpu>)
                   && std::same_as<Exec, alpaka::exec::OneApi>;
        else
            return false;
    }();

    /** Text name of an alpaka API tag for diagnostics. */
    template<typename T_Api>
    [[nodiscard]] inline std::string apiName()
    {
        using Api = std::remove_cvref_t<T_Api>;
        if constexpr(std::same_as<Api, alpaka::api::Host>)
            return "Host";
        else if constexpr(std::same_as<Api, alpaka::api::Cuda>)
            return "Cuda";
        else if constexpr(std::same_as<Api, alpaka::api::Hip>)
            return "Hip";
        else if constexpr(std::same_as<Api, alpaka::api::OneApi>)
            return "OneApi";
        else
            return "Unknown";
    }

    template<typename T_View>
    inline constexpr bool viewHasApi_v = requires(T_View const& view) {
        { view.getApi() } -> alpaka::concepts::Api;
    };

    template<typename T_Queue, typename T_View>
    inline void validateViewApi(T_Queue const& queue, T_View const& view, char const* opName, char const* operandName)
    {
        using View = std::remove_cvref_t<T_View>;
        if constexpr(viewHasApi_v<View>)
        {
            auto const viewApi = alpaka::getApi(view);
            auto const queueApi = alpaka::getApi(queue);
            using ViewApi = std::remove_cvref_t<decltype(viewApi)>;
            using QueueApi = std::remove_cvref_t<decltype(queueApi)>;
            if constexpr(!std::same_as<ViewApi, QueueApi>)
            {
                fail(
                    opName,
                    std::string{operandName} + " belongs to API '" + apiName<ViewApi>() + "' but the queue uses API '"
                        + apiName<QueueApi>() + "'; allocate operands on the queue's device.");
            }
        }
        else
        {
            fail(
                opName,
                std::string{operandName} + " is a view without API metadata (for example alpaka::MdSpan); create it "
                    + "with alpaka::makeView on the queue's device so operand accessibility can be validated.");
        }
    }

    template<typename T_Exec, typename T_Queue>
    constexpr void validateExecutorForQueue()
    {
        using Exec = std::remove_cvref_t<T_Exec>;
        using Queue = std::remove_cvref_t<T_Queue>;
        using Api = std::remove_cvref_t<decltype(alpaka::getApi(std::declval<Queue const&>()))>;
        using Kind = std::remove_cvref_t<decltype(alpaka::getDeviceKind(std::declval<Queue const&>()))>;
        static_assert(
            isKnownSortExecutor<Exec>,
            "alpaka::sort: unknown executor tag; only the alpaka standard executors cpuSerial, cpuOmpBlocks, "
            "cpuTbbBlocks, gpuCuda, gpuHip and oneApi are supported.");
        static_assert(
            isSupportedExecutorFor<Exec, Api, Kind>,
            "alpaka::sort: executor is not supported on this queue API/device kind; use a native Host queue for "
            "cpuSerial/cpuOmpBlocks/cpuTbbBlocks, a Cuda queue for gpuCuda, a Hip queue for gpuHip and an OneApi "
            "queue for oneApi.");
    }

    template<typename T_Queue, typename T_Exec, typename T_Fn>
    inline void withResolvedExecutor(T_Queue& queue, T_Exec const exec, T_Fn&& fn)
    {
        using Exec = std::remove_cvref_t<T_Exec>;
        if constexpr(std::same_as<Exec, alpaka::exec::AnyExecutor>)
        {
            withResolvedExecutor(queue, alpaka::onHost::defaultExecutor(queue.getDevice()), std::forward<T_Fn>(fn));
        }
        else
        {
            validateExecutorForQueue<Exec, T_Queue>();
            fn(exec);
        }
    }
} // namespace alpaka::sort::internal
