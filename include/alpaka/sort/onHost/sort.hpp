/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>

#include "alpaka/sort/common.hpp"
#include "alpaka/sort/internal/api/sort.hpp"
#include "alpaka/sort/internal/layout.hpp"
#include "alpaka/sort/internal/utility.hpp"

namespace alpaka::sort::internal
{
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

    template<Stability T_Stability, typename T_Queue, typename T_Exec, typename T_View, typename T_Compare>
    inline void runSortAll(
        T_Queue& queue,
        T_Exec const exec,
        T_View& view,
        T_Compare const& compare,
        char const* opName)
    {
        static_assert(
            SortElement<Element_t<T_View>>,
            "alpaka::sort: sorting requires trivially copyable element types; non-trivial host-only types are not "
            "supported.");
        static_assert(
            !std::is_const_v<Value_t<T_View>>,
            "alpaka::sort: sortAll requires a writable view (element type must not be const).");
        static_assert(!SortView<T_Compare>, "alpaka::sort: comparator must not be a view.");

        constexpr size_t rank = rank_v<T_View>;
        if constexpr(rank == 0u)
        {
            fail(opName, "zero-dimensional views are not supported.");
        }
        else
        {
            auto keyDescriptor = makeViewDescriptor<Access::writable>(view, opName, "data");
            validateViewApi(queue, view, opName, "data");
            SortFn::call(
                queue,
                exec,
                keyDescriptor,
                ScopeAll{},
                T_Stability,
                ComparatorWrapper<std::decay_t<T_Compare>>{compare});
        }
    }

    template<
        unsigned T_Axis,
        Stability T_Stability,
        typename T_Queue,
        typename T_Exec,
        typename T_View,
        typename T_Compare>
    inline void runSortAlong(
        T_Queue& queue,
        T_Exec const exec,
        T_View& view,
        T_Compare const& compare,
        char const* opName)
    {
        static_assert(
            SortElement<Element_t<T_View>>,
            "alpaka::sort: sorting requires trivially copyable element types; non-trivial host-only types are not "
            "supported.");
        static_assert(
            !std::is_const_v<Value_t<T_View>>,
            "alpaka::sort: sortAlong requires a writable view (element type must not be const).");
        static_assert(!SortView<T_Compare>, "alpaka::sort: comparator must not be a view.");

        constexpr size_t rank = rank_v<T_View>;
        if constexpr(rank == 0u)
        {
            fail(opName, "zero-dimensional views are not supported.");
        }
        else if constexpr(T_Axis >= rank)
        {
            fail(opName, "Axis<" + toText(T_Axis) + "> is out of range for a " + toText(rank) + "-dimensional view.");
        }
        else
        {
            auto keyDescriptor = makeViewDescriptor<Access::writable>(view, opName, "data");
            (void) checkedSliceCount<T_Axis>(keyDescriptor, opName, "data");
            validateViewApi(queue, view, opName, "data");
            SortFn::call(
                queue,
                exec,
                keyDescriptor,
                ScopeAlong<T_Axis>{},
                T_Stability,
                ComparatorWrapper<std::decay_t<T_Compare>>{compare});
        }
    }

    template<
        Stability T_Stability,
        typename T_Queue,
        typename T_Exec,
        typename T_Keys,
        typename T_Values,
        typename T_Compare>
    inline void runSortByKeyAll(
        T_Queue& queue,
        T_Exec const exec,
        T_Keys& keys,
        T_Values& values,
        T_Compare const& compare,
        char const* opName)
    {
        static_assert(
            rank_v<T_Keys> == rank_v<T_Values>,
            "alpaka::sort: keys and values views must have the same rank.");
        static_assert(
            SortElement<Element_t<T_Keys>> && SortElement<Element_t<T_Values>>,
            "alpaka::sort: sortByKey requires trivially copyable key and value element types.");
        static_assert(
            !std::is_const_v<Value_t<T_Keys>> && !std::is_const_v<Value_t<T_Values>>,
            "alpaka::sort: sortByKey requires writable keys and values views (element types must not be const).");
        static_assert(!SortView<T_Compare>, "alpaka::sort: comparator must not be a view.");

        constexpr size_t rank = rank_v<T_Keys>;
        if constexpr(rank == 0u)
        {
            fail(opName, "zero-dimensional views are not supported.");
        }
        else
        {
            auto keyDescriptor = makeViewDescriptor<Access::writable>(keys, opName, "keys");
            auto valueDescriptor = makeViewDescriptor<Access::writable>(values, opName, "values");
            validateSameShape(keyDescriptor, "keys", valueDescriptor, "values", opName);
            validateNoOperandOverlap(
                keyDescriptor,
                valueDescriptor,
                opName,
                "keys and values overlap in memory; in-place key/value sorting requires disjoint storage.");
            validateViewApi(queue, keys, opName, "keys");
            validateViewApi(queue, values, opName, "values");
            using KeyDesc = decltype(keyDescriptor);
            using ValueDesc = decltype(valueDescriptor);
            SortByKeyFn::call(
                queue,
                exec,
                KeyValueDescriptor<KeyDesc, ValueDesc>{keyDescriptor, valueDescriptor},
                ScopeAll{},
                T_Stability,
                ComparatorWrapper<std::decay_t<T_Compare>>{compare});
        }
    }

    template<
        unsigned T_Axis,
        Stability T_Stability,
        typename T_Queue,
        typename T_Exec,
        typename T_Keys,
        typename T_Values,
        typename T_Compare>
    inline void runSortByKeyAlong(
        T_Queue& queue,
        T_Exec const exec,
        T_Keys& keys,
        T_Values& values,
        T_Compare const& compare,
        char const* opName)
    {
        static_assert(
            rank_v<T_Keys> == rank_v<T_Values>,
            "alpaka::sort: keys and values views must have the same rank.");
        static_assert(
            SortElement<Element_t<T_Keys>> && SortElement<Element_t<T_Values>>,
            "alpaka::sort: sortByKey requires trivially copyable key and value element types.");
        static_assert(
            !std::is_const_v<Value_t<T_Keys>> && !std::is_const_v<Value_t<T_Values>>,
            "alpaka::sort: sortByKey requires writable keys and values views (element types must not be const).");
        static_assert(!SortView<T_Compare>, "alpaka::sort: comparator must not be a view.");

        constexpr size_t rank = rank_v<T_Keys>;
        if constexpr(rank == 0u)
        {
            fail(opName, "zero-dimensional views are not supported.");
        }
        else if constexpr(T_Axis >= rank)
        {
            fail(opName, "Axis<" + toText(T_Axis) + "> is out of range for a " + toText(rank) + "-dimensional view.");
        }
        else
        {
            auto keyDescriptor = makeViewDescriptor<Access::writable>(keys, opName, "keys");
            auto valueDescriptor = makeViewDescriptor<Access::writable>(values, opName, "values");
            validateSameShape(keyDescriptor, "keys", valueDescriptor, "values", opName);
            (void) checkedSliceCount<T_Axis>(keyDescriptor, opName, "keys");
            validateNoOperandOverlap(
                keyDescriptor,
                valueDescriptor,
                opName,
                "keys and values overlap in memory; in-place key/value sorting requires disjoint storage.");
            validateViewApi(queue, keys, opName, "keys");
            validateViewApi(queue, values, opName, "values");
            using KeyDesc = decltype(keyDescriptor);
            using ValueDesc = decltype(valueDescriptor);
            SortByKeyFn::call(
                queue,
                exec,
                KeyValueDescriptor<KeyDesc, ValueDesc>{keyDescriptor, valueDescriptor},
                ScopeAlong<T_Axis>{},
                T_Stability,
                ComparatorWrapper<std::decay_t<T_Compare>>{compare});
        }
    }

    template<
        Stability T_Stability,
        typename T_Queue,
        typename T_Exec,
        typename T_Keys,
        typename T_Indices,
        typename T_Compare>
    inline void runArgsortAll(
        T_Queue& queue,
        T_Exec const exec,
        T_Keys const& keys,
        T_Indices& indices,
        T_Compare const& compare,
        char const* opName)
    {
        static_assert(
            rank_v<T_Keys> == rank_v<T_Indices>,
            "alpaka::sort: keys and indices views must have the same rank.");
        static_assert(
            SortElement<Element_t<T_Keys>>,
            "alpaka::sort: argsort requires trivially copyable key element types.");
        static_assert(
            SortIndex<Element_t<T_Indices>>,
            "alpaka::sort: argsort requires indices with a non-bool integral element type.");
        static_assert(
            !std::is_const_v<Value_t<T_Indices>>,
            "alpaka::sort: argsort requires writable indices (element type must not be const).");
        static_assert(
            sizeof(Element_t<T_Indices>) <= sizeof(uint64_t),
            "alpaka::sort: index types wider than 64 bits are not supported.");
        static_assert(!SortView<T_Compare>, "alpaka::sort: comparator must not be a view.");

        constexpr size_t rank = rank_v<T_Keys>;
        if constexpr(rank == 0u)
        {
            fail(opName, "zero-dimensional views are not supported.");
        }
        else
        {
            auto keyDescriptor = makeViewDescriptor<Access::readOnly>(keys, opName, "keys");
            auto indexDescriptor = makeViewDescriptor<Access::writable>(indices, opName, "indices");
            validateSameShape(keyDescriptor, "keys", indexDescriptor, "indices", opName);
            if(keyDescriptor.count > 0u)
                validateIndexRange<Element_t<T_Indices>>(static_cast<uint64_t>(keyDescriptor.count - 1u), opName);
            validateNoOperandOverlap(
                keyDescriptor,
                indexDescriptor,
                opName,
                "keys and indices overlap in memory; argsort requires the keys to remain unchanged.");
            validateViewApi(queue, keys, opName, "keys");
            validateViewApi(queue, indices, opName, "indices");
            using KeyDesc = decltype(keyDescriptor);
            using IndexDesc = decltype(indexDescriptor);
            ArgsortFn::call(
                queue,
                exec,
                ArgsortDescriptor<KeyDesc, IndexDesc>{keyDescriptor, indexDescriptor},
                ScopeAll{},
                T_Stability,
                ComparatorWrapper<std::decay_t<T_Compare>>{compare});
        }
    }

    template<
        unsigned T_Axis,
        Stability T_Stability,
        typename T_Queue,
        typename T_Exec,
        typename T_Keys,
        typename T_Indices,
        typename T_Compare>
    inline void runArgsortAlong(
        T_Queue& queue,
        T_Exec const exec,
        T_Keys const& keys,
        T_Indices& indices,
        T_Compare const& compare,
        char const* opName)
    {
        static_assert(
            rank_v<T_Keys> == rank_v<T_Indices>,
            "alpaka::sort: keys and indices views must have the same rank.");
        static_assert(
            SortElement<Element_t<T_Keys>>,
            "alpaka::sort: argsort requires trivially copyable key element types.");
        static_assert(
            SortIndex<Element_t<T_Indices>>,
            "alpaka::sort: argsort requires indices with a non-bool integral element type.");
        static_assert(
            !std::is_const_v<Value_t<T_Indices>>,
            "alpaka::sort: argsort requires writable indices (element type must not be const).");
        static_assert(
            sizeof(Element_t<T_Indices>) <= sizeof(uint64_t),
            "alpaka::sort: index types wider than 64 bits are not supported.");
        static_assert(!SortView<T_Compare>, "alpaka::sort: comparator must not be a view.");

        constexpr size_t rank = rank_v<T_Keys>;
        if constexpr(rank == 0u)
        {
            fail(opName, "zero-dimensional views are not supported.");
        }
        else if constexpr(T_Axis >= rank)
        {
            fail(opName, "Axis<" + toText(T_Axis) + "> is out of range for a " + toText(rank) + "-dimensional view.");
        }
        else
        {
            auto keyDescriptor = makeViewDescriptor<Access::readOnly>(keys, opName, "keys");
            auto indexDescriptor = makeViewDescriptor<Access::writable>(indices, opName, "indices");
            validateSameShape(keyDescriptor, "keys", indexDescriptor, "indices", opName);
            (void) checkedSliceCount<T_Axis>(keyDescriptor, opName, "keys");
            if(keyDescriptor.count > 0u)
            {
                auto const geometry = sliceGeometry<T_Axis>(keyDescriptor);
                validateIndexRange<Element_t<T_Indices>>(static_cast<uint64_t>(geometry.sliceLength - 1u), opName);
            }
            validateNoOperandOverlap(
                keyDescriptor,
                indexDescriptor,
                opName,
                "keys and indices overlap in memory; argsort requires the keys to remain unchanged.");
            validateViewApi(queue, keys, opName, "keys");
            validateViewApi(queue, indices, opName, "indices");
            using KeyDesc = decltype(keyDescriptor);
            using IndexDesc = decltype(indexDescriptor);
            ArgsortFn::call(
                queue,
                exec,
                ArgsortDescriptor<KeyDesc, IndexDesc>{keyDescriptor, indexDescriptor},
                ScopeAlong<T_Axis>{},
                T_Stability,
                ComparatorWrapper<std::decay_t<T_Compare>>{compare});
        }
    }
} // namespace alpaka::sort::internal

namespace alpaka::sort::onHost
{
    // ------------------------------------------------------------------------
    // sort / stableSort
    // ------------------------------------------------------------------------

    /**
     * @brief Unstable in-place sort of all elements of a view.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param data view to sort in place.
     * @param compare comparator used to order elements; defaults to ``Less``.
     * @throws std::invalid_argument on invalid views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sortAll(auto& queue, internal::SortView auto& data, auto compare)
        requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(data)>>
    {
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            { internal::runSortAll<internal::Stability::unstable>(queue, resolvedExec, data, compare, "sortAll"); });
    }

    /**
     * @brief Unstable in-place sort of all elements of a view.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param data view to sort in place.
     * @throws std::invalid_argument on invalid views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sortAll(auto& queue, internal::SortView auto& data)
        requires internal::SortCompare<Less, internal::Element_t<decltype(data)>>
    {
        sortAll(queue, data, Less{});
    }

    /**
     * @brief Unstable in-place sort of all elements of a view.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param data view to sort in place.
     * @param compare comparator used to order elements; defaults to ``Less``.
     * @throws std::invalid_argument on invalid views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sortAll(auto& queue, alpaka::concepts::Executor auto const exec, internal::SortView auto& data, auto compare)
        requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(data)>>
    {
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            { internal::runSortAll<internal::Stability::unstable>(queue, resolvedExec, data, compare, "sortAll"); });
    }

    /**
     * @brief Unstable in-place sort of all elements of a view.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param data view to sort in place.
     * @throws std::invalid_argument on invalid views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sortAll(auto& queue, alpaka::concepts::Executor auto const exec, internal::SortView auto& data)
        requires internal::SortCompare<Less, internal::Element_t<decltype(data)>>
    {
        sortAll(queue, exec, data, Less{});
    }

    /**
     * @brief Unstable in-place sort of every slice along @p axis.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param data view to sort in place.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @param compare comparator used to order elements; defaults to ``Less``.
     * @throws std::invalid_argument on invalid views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sortAlong(auto& queue, internal::SortView auto& data, internal::SortAxis auto axis, auto compare)
        requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(data)>>
    {
        constexpr unsigned axisIndex = internal::AxisIndex<std::remove_cvref_t<decltype(axis)>>::value;
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            {
                internal::runSortAlong<axisIndex, internal::Stability::unstable>(
                    queue,
                    resolvedExec,
                    data,
                    compare,
                    "sortAlong");
            });
    }

    /**
     * @brief Unstable in-place sort of every slice along @p axis.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param data view to sort in place.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @throws std::invalid_argument on invalid views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sortAlong(auto& queue, internal::SortView auto& data, internal::SortAxis auto axis)
        requires internal::SortCompare<Less, internal::Element_t<decltype(data)>>
    {
        sortAlong(queue, data, axis, Less{});
    }

    /**
     * @brief Unstable in-place sort of every slice along @p axis.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param data view to sort in place.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @param compare comparator used to order elements; defaults to ``Less``.
     * @throws std::invalid_argument on invalid views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sortAlong(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto& data,
        internal::SortAxis auto axis,
        auto compare) requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(data)>>
    {
        constexpr unsigned axisIndex = internal::AxisIndex<std::remove_cvref_t<decltype(axis)>>::value;
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            {
                internal::runSortAlong<axisIndex, internal::Stability::unstable>(
                    queue,
                    resolvedExec,
                    data,
                    compare,
                    "sortAlong");
            });
    }

    /**
     * @brief Unstable in-place sort of every slice along @p axis.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param data view to sort in place.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @throws std::invalid_argument on invalid views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sortAlong(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto& data,
        internal::SortAxis auto axis) requires internal::SortCompare<Less, internal::Element_t<decltype(data)>>
    {
        sortAlong(queue, exec, data, axis, Less{});
    }

    /**
     * @brief Unstable in-place sort of a one-dimensional view.
     *
     * Requires rank 1 and delegates to ``sortAll``.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param data one-dimensional view to sort in place.
     * @param compare comparator used to order elements; defaults to ``Less``.
     * @throws std::invalid_argument on invalid views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sort(auto& queue, internal::SortView auto& data, auto compare)
        requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(data)>>
    {
        static_assert(
            internal::rank_v<decltype(data)> == 1u,
            "alpaka::sort::onHost::sort requires a one-dimensional view; use sortAll or sortAlong for "
            "multidimensional views.");
        sortAll(queue, data, compare);
    }

    /**
     * @brief Unstable in-place sort of a one-dimensional view.
     *
     * Requires rank 1 and delegates to ``sortAll``.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param data one-dimensional view to sort in place.
     * @throws std::invalid_argument on invalid views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sort(auto& queue, internal::SortView auto& data)
        requires internal::SortCompare<Less, internal::Element_t<decltype(data)>>
    {
        sort(queue, data, Less{});
    }

    /**
     * @brief Unstable in-place sort of a one-dimensional view.
     *
     * Requires rank 1 and delegates to ``sortAll``.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param data one-dimensional view to sort in place.
     * @param compare comparator used to order elements; defaults to ``Less``.
     * @throws std::invalid_argument on invalid views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sort(auto& queue, alpaka::concepts::Executor auto const exec, internal::SortView auto& data, auto compare)
        requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(data)>>
    {
        static_assert(
            internal::rank_v<decltype(data)> == 1u,
            "alpaka::sort::onHost::sort requires a one-dimensional view; use sortAll or sortAlong for "
            "multidimensional views.");
        sortAll(queue, exec, data, compare);
    }

    /**
     * @brief Unstable in-place sort of a one-dimensional view.
     *
     * Requires rank 1 and delegates to ``sortAll``.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param data one-dimensional view to sort in place.
     * @throws std::invalid_argument on invalid views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sort(auto& queue, alpaka::concepts::Executor auto const exec, internal::SortView auto& data)
        requires internal::SortCompare<Less, internal::Element_t<decltype(data)>>
    {
        sort(queue, exec, data, Less{});
    }

    /**
     * @brief Stable in-place sort of all elements of a view, preserving the relative order of equivalent keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param data view to sort in place.
     * @param compare comparator used to order elements; defaults to ``Less``.
     * @throws std::invalid_argument on invalid views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSortAll(auto& queue, internal::SortView auto& data, auto compare)
        requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(data)>>
    {
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            {
                internal::runSortAll<internal::Stability::stable>(queue, resolvedExec, data, compare, "stableSortAll");
            });
    }

    /**
     * @brief Stable in-place sort of all elements of a view, preserving the relative order of equivalent keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param data view to sort in place.
     * @throws std::invalid_argument on invalid views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSortAll(auto& queue, internal::SortView auto& data)
        requires internal::SortCompare<Less, internal::Element_t<decltype(data)>>
    {
        stableSortAll(queue, data, Less{});
    }

    /**
     * @brief Stable in-place sort of all elements of a view, preserving the relative order of equivalent keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param data view to sort in place.
     * @param compare comparator used to order elements; defaults to ``Less``.
     * @throws std::invalid_argument on invalid views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSortAll(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto& data,
        auto compare) requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(data)>>
    {
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            {
                internal::runSortAll<internal::Stability::stable>(queue, resolvedExec, data, compare, "stableSortAll");
            });
    }

    /**
     * @brief Stable in-place sort of all elements of a view, preserving the relative order of equivalent keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param data view to sort in place.
     * @throws std::invalid_argument on invalid views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSortAll(auto& queue, alpaka::concepts::Executor auto const exec, internal::SortView auto& data)
        requires internal::SortCompare<Less, internal::Element_t<decltype(data)>>
    {
        stableSortAll(queue, exec, data, Less{});
    }

    /**
     * @brief Stable in-place sort of every slice along @p axis, preserving the relative order of equivalent keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param data view to sort in place.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @param compare comparator used to order elements; defaults to ``Less``.
     * @throws std::invalid_argument on invalid views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSortAlong(auto& queue, internal::SortView auto& data, internal::SortAxis auto axis, auto compare)
        requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(data)>>
    {
        constexpr unsigned axisIndex = internal::AxisIndex<std::remove_cvref_t<decltype(axis)>>::value;
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            {
                internal::runSortAlong<axisIndex, internal::Stability::stable>(
                    queue,
                    resolvedExec,
                    data,
                    compare,
                    "stableSortAlong");
            });
    }

    /**
     * @brief Stable in-place sort of every slice along @p axis, preserving the relative order of equivalent keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param data view to sort in place.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @throws std::invalid_argument on invalid views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSortAlong(auto& queue, internal::SortView auto& data, internal::SortAxis auto axis)
        requires internal::SortCompare<Less, internal::Element_t<decltype(data)>>
    {
        stableSortAlong(queue, data, axis, Less{});
    }

    /**
     * @brief Stable in-place sort of every slice along @p axis, preserving the relative order of equivalent keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param data view to sort in place.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @param compare comparator used to order elements; defaults to ``Less``.
     * @throws std::invalid_argument on invalid views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSortAlong(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto& data,
        internal::SortAxis auto axis,
        auto compare) requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(data)>>
    {
        constexpr unsigned axisIndex = internal::AxisIndex<std::remove_cvref_t<decltype(axis)>>::value;
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            {
                internal::runSortAlong<axisIndex, internal::Stability::stable>(
                    queue,
                    resolvedExec,
                    data,
                    compare,
                    "stableSortAlong");
            });
    }

    /**
     * @brief Stable in-place sort of every slice along @p axis, preserving the relative order of equivalent keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param data view to sort in place.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @throws std::invalid_argument on invalid views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSortAlong(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto& data,
        internal::SortAxis auto axis) requires internal::SortCompare<Less, internal::Element_t<decltype(data)>>
    {
        stableSortAlong(queue, exec, data, axis, Less{});
    }

    /**
     * @brief Stable in-place sort of a one-dimensional view, preserving the relative order of equivalent keys.
     *
     * Requires rank 1 and delegates to ``stableSortAll``.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param data one-dimensional view to sort in place.
     * @param compare comparator used to order elements; defaults to ``Less``.
     * @throws std::invalid_argument on invalid views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSort(auto& queue, internal::SortView auto& data, auto compare)
        requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(data)>>
    {
        static_assert(
            internal::rank_v<decltype(data)> == 1u,
            "alpaka::sort::onHost::stableSort requires a one-dimensional view; use stableSortAll or "
            "stableSortAlong for multidimensional views.");
        stableSortAll(queue, data, compare);
    }

    /**
     * @brief Stable in-place sort of a one-dimensional view, preserving the relative order of equivalent keys.
     *
     * Requires rank 1 and delegates to ``stableSortAll``.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param data one-dimensional view to sort in place.
     * @throws std::invalid_argument on invalid views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSort(auto& queue, internal::SortView auto& data)
        requires internal::SortCompare<Less, internal::Element_t<decltype(data)>>
    {
        stableSort(queue, data, Less{});
    }

    /**
     * @brief Stable in-place sort of a one-dimensional view, preserving the relative order of equivalent keys.
     *
     * Requires rank 1 and delegates to ``stableSortAll``.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param data one-dimensional view to sort in place.
     * @param compare comparator used to order elements; defaults to ``Less``.
     * @throws std::invalid_argument on invalid views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSort(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto& data,
        auto compare) requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(data)>>
    {
        static_assert(
            internal::rank_v<decltype(data)> == 1u,
            "alpaka::sort::onHost::stableSort requires a one-dimensional view; use stableSortAll or "
            "stableSortAlong for multidimensional views.");
        stableSortAll(queue, exec, data, compare);
    }

    /**
     * @brief Stable in-place sort of a one-dimensional view, preserving the relative order of equivalent keys.
     *
     * Requires rank 1 and delegates to ``stableSortAll``.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param data one-dimensional view to sort in place.
     * @throws std::invalid_argument on invalid views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSort(auto& queue, alpaka::concepts::Executor auto const exec, internal::SortView auto& data)
        requires internal::SortCompare<Less, internal::Element_t<decltype(data)>>
    {
        stableSort(queue, exec, data, Less{});
    }

    // ------------------------------------------------------------------------
    // sortByKey / stableSortByKey
    // ------------------------------------------------------------------------

    /**
     * @brief Unstable sort of @p keys while permuting @p values in lockstep.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys key view that is sorted in place.
     * @param values value view permuted with @p keys.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sortByKeyAll(auto& queue, internal::SortView auto& keys, internal::SortView auto& values, auto compare)
        requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            {
                internal::runSortByKeyAll<internal::Stability::unstable>(
                    queue,
                    resolvedExec,
                    keys,
                    values,
                    compare,
                    "sortByKeyAll");
            });
    }

    /**
     * @brief Unstable sort of @p keys while permuting @p values in lockstep.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys key view that is sorted in place.
     * @param values value view permuted with @p keys.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sortByKeyAll(auto& queue, internal::SortView auto& keys, internal::SortView auto& values)
        requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        sortByKeyAll(queue, keys, values, Less{});
    }

    /**
     * @brief Unstable sort of @p keys while permuting @p values in lockstep.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys key view that is sorted in place.
     * @param values value view permuted with @p keys.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sortByKeyAll(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto& keys,
        internal::SortView auto& values,
        auto compare) requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            {
                internal::runSortByKeyAll<internal::Stability::unstable>(
                    queue,
                    resolvedExec,
                    keys,
                    values,
                    compare,
                    "sortByKeyAll");
            });
    }

    /**
     * @brief Unstable sort of @p keys while permuting @p values in lockstep.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys key view that is sorted in place.
     * @param values value view permuted with @p keys.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sortByKeyAll(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto& keys,
        internal::SortView auto& values) requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        sortByKeyAll(queue, exec, keys, values, Less{});
    }

    /**
     * @brief Unstable sort of @p keys while permuting @p values in lockstep, for every slice along @p axis.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys key view that is sorted in place.
     * @param values value view permuted with @p keys.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sortByKeyAlong(
        auto& queue,
        internal::SortView auto& keys,
        internal::SortView auto& values,
        internal::SortAxis auto axis,
        auto compare) requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        constexpr unsigned axisIndex = internal::AxisIndex<std::remove_cvref_t<decltype(axis)>>::value;
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            {
                internal::runSortByKeyAlong<axisIndex, internal::Stability::unstable>(
                    queue,
                    resolvedExec,
                    keys,
                    values,
                    compare,
                    "sortByKeyAlong");
            });
    }

    /**
     * @brief Unstable sort of @p keys while permuting @p values in lockstep, for every slice along @p axis.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys key view that is sorted in place.
     * @param values value view permuted with @p keys.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @throws std::invalid_argument on invalid or overlapping views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sortByKeyAlong(
        auto& queue,
        internal::SortView auto& keys,
        internal::SortView auto& values,
        internal::SortAxis auto axis) requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        sortByKeyAlong(queue, keys, values, axis, Less{});
    }

    /**
     * @brief Unstable sort of @p keys while permuting @p values in lockstep, for every slice along @p axis.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys key view that is sorted in place.
     * @param values value view permuted with @p keys.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sortByKeyAlong(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto& keys,
        internal::SortView auto& values,
        internal::SortAxis auto axis,
        auto compare) requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        constexpr unsigned axisIndex = internal::AxisIndex<std::remove_cvref_t<decltype(axis)>>::value;
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            {
                internal::runSortByKeyAlong<axisIndex, internal::Stability::unstable>(
                    queue,
                    resolvedExec,
                    keys,
                    values,
                    compare,
                    "sortByKeyAlong");
            });
    }

    /**
     * @brief Unstable sort of @p keys while permuting @p values in lockstep, for every slice along @p axis.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys key view that is sorted in place.
     * @param values value view permuted with @p keys.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @throws std::invalid_argument on invalid or overlapping views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sortByKeyAlong(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto& keys,
        internal::SortView auto& values,
        internal::SortAxis auto axis) requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        sortByKeyAlong(queue, exec, keys, values, axis, Less{});
    }

    /**
     * @brief Unstable sort of @p keys while permuting @p values in lockstep, for a one-dimensional view.
     *
     * Requires rank 1 and delegates to ``sortByKeyAll``.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys one-dimensional key view that is sorted in place.
     * @param values one-dimensional value view permuted with @p keys.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sortByKey(auto& queue, internal::SortView auto& keys, internal::SortView auto& values, auto compare)
        requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        static_assert(
            internal::rank_v<decltype(keys)> == 1u && internal::rank_v<decltype(values)> == 1u,
            "alpaka::sort::onHost::sortByKey requires one-dimensional views; use sortByKeyAll or sortByKeyAlong "
            "for multidimensional views.");
        sortByKeyAll(queue, keys, values, compare);
    }

    /**
     * @brief Unstable sort of @p keys while permuting @p values in lockstep, for a one-dimensional view.
     *
     * Requires rank 1 and delegates to ``sortByKeyAll``.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys one-dimensional key view that is sorted in place.
     * @param values one-dimensional value view permuted with @p keys.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sortByKey(auto& queue, internal::SortView auto& keys, internal::SortView auto& values)
        requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        sortByKey(queue, keys, values, Less{});
    }

    /**
     * @brief Unstable sort of @p keys while permuting @p values in lockstep, for a one-dimensional view.
     *
     * Requires rank 1 and delegates to ``sortByKeyAll``.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys one-dimensional key view that is sorted in place.
     * @param values one-dimensional value view permuted with @p keys.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sortByKey(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto& keys,
        internal::SortView auto& values,
        auto compare) requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        static_assert(
            internal::rank_v<decltype(keys)> == 1u && internal::rank_v<decltype(values)> == 1u,
            "alpaka::sort::onHost::sortByKey requires one-dimensional views; use sortByKeyAll or sortByKeyAlong "
            "for multidimensional views.");
        sortByKeyAll(queue, exec, keys, values, compare);
    }

    /**
     * @brief Unstable sort of @p keys while permuting @p values in lockstep, for a one-dimensional view.
     *
     * Requires rank 1 and delegates to ``sortByKeyAll``.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys one-dimensional key view that is sorted in place.
     * @param values one-dimensional value view permuted with @p keys.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void sortByKey(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto& keys,
        internal::SortView auto& values) requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        sortByKey(queue, exec, keys, values, Less{});
    }

    /**
     * @brief Stable sort of @p keys while permuting @p values in lockstep, preserving the relative order of
     * equivalent keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys key view that is sorted in place.
     * @param values value view permuted with @p keys.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSortByKeyAll(auto& queue, internal::SortView auto& keys, internal::SortView auto& values, auto compare)
        requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            {
                internal::runSortByKeyAll<internal::Stability::stable>(
                    queue,
                    resolvedExec,
                    keys,
                    values,
                    compare,
                    "stableSortByKeyAll");
            });
    }

    /**
     * @brief Stable sort of @p keys while permuting @p values in lockstep, preserving the relative order of
     * equivalent keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys key view that is sorted in place.
     * @param values value view permuted with @p keys.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSortByKeyAll(auto& queue, internal::SortView auto& keys, internal::SortView auto& values)
        requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        stableSortByKeyAll(queue, keys, values, Less{});
    }

    /**
     * @brief Stable sort of @p keys while permuting @p values in lockstep, preserving the relative order of
     * equivalent keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys key view that is sorted in place.
     * @param values value view permuted with @p keys.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSortByKeyAll(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto& keys,
        internal::SortView auto& values,
        auto compare) requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            {
                internal::runSortByKeyAll<internal::Stability::stable>(
                    queue,
                    resolvedExec,
                    keys,
                    values,
                    compare,
                    "stableSortByKeyAll");
            });
    }

    /**
     * @brief Stable sort of @p keys while permuting @p values in lockstep, preserving the relative order of
     * equivalent keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys key view that is sorted in place.
     * @param values value view permuted with @p keys.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSortByKeyAll(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto& keys,
        internal::SortView auto& values) requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        stableSortByKeyAll(queue, exec, keys, values, Less{});
    }

    /**
     * @brief Stable sort of @p keys while permuting @p values in lockstep, for every slice along @p axis, preserving
     * the relative order of equivalent keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys key view that is sorted in place.
     * @param values value view permuted with @p keys.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSortByKeyAlong(
        auto& queue,
        internal::SortView auto& keys,
        internal::SortView auto& values,
        internal::SortAxis auto axis,
        auto compare) requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        constexpr unsigned axisIndex = internal::AxisIndex<std::remove_cvref_t<decltype(axis)>>::value;
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            {
                internal::runSortByKeyAlong<axisIndex, internal::Stability::stable>(
                    queue,
                    resolvedExec,
                    keys,
                    values,
                    compare,
                    "stableSortByKeyAlong");
            });
    }

    /**
     * @brief Stable sort of @p keys while permuting @p values in lockstep, for every slice along @p axis, preserving
     * the relative order of equivalent keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys key view that is sorted in place.
     * @param values value view permuted with @p keys.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @throws std::invalid_argument on invalid or overlapping views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSortByKeyAlong(
        auto& queue,
        internal::SortView auto& keys,
        internal::SortView auto& values,
        internal::SortAxis auto axis) requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        stableSortByKeyAlong(queue, keys, values, axis, Less{});
    }

    /**
     * @brief Stable sort of @p keys while permuting @p values in lockstep, for every slice along @p axis, preserving
     * the relative order of equivalent keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys key view that is sorted in place.
     * @param values value view permuted with @p keys.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSortByKeyAlong(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto& keys,
        internal::SortView auto& values,
        internal::SortAxis auto axis,
        auto compare) requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        constexpr unsigned axisIndex = internal::AxisIndex<std::remove_cvref_t<decltype(axis)>>::value;
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            {
                internal::runSortByKeyAlong<axisIndex, internal::Stability::stable>(
                    queue,
                    resolvedExec,
                    keys,
                    values,
                    compare,
                    "stableSortByKeyAlong");
            });
    }

    /**
     * @brief Stable sort of @p keys while permuting @p values in lockstep, for every slice along @p axis, preserving
     * the relative order of equivalent keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys key view that is sorted in place.
     * @param values value view permuted with @p keys.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @throws std::invalid_argument on invalid or overlapping views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSortByKeyAlong(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto& keys,
        internal::SortView auto& values,
        internal::SortAxis auto axis) requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        stableSortByKeyAlong(queue, exec, keys, values, axis, Less{});
    }

    /**
     * @brief Stable sort of @p keys while permuting @p values in lockstep, for a one-dimensional view.
     *
     * Requires rank 1 and delegates to ``stableSortByKeyAll``. Preserves the relative order of equivalent keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys one-dimensional key view that is sorted in place.
     * @param values one-dimensional value view permuted with @p keys.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSortByKey(auto& queue, internal::SortView auto& keys, internal::SortView auto& values, auto compare)
        requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        static_assert(
            internal::rank_v<decltype(keys)> == 1u && internal::rank_v<decltype(values)> == 1u,
            "alpaka::sort::onHost::stableSortByKey requires one-dimensional views; use stableSortByKeyAll or "
            "stableSortByKeyAlong for multidimensional views.");
        stableSortByKeyAll(queue, keys, values, compare);
    }

    /**
     * @brief Stable sort of @p keys while permuting @p values in lockstep, for a one-dimensional view.
     *
     * Requires rank 1 and delegates to ``stableSortByKeyAll``. Preserves the relative order of equivalent keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys one-dimensional key view that is sorted in place.
     * @param values one-dimensional value view permuted with @p keys.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSortByKey(auto& queue, internal::SortView auto& keys, internal::SortView auto& values)
        requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        stableSortByKey(queue, keys, values, Less{});
    }

    /**
     * @brief Stable sort of @p keys while permuting @p values in lockstep, for a one-dimensional view.
     *
     * Requires rank 1 and delegates to ``stableSortByKeyAll``. Preserves the relative order of equivalent keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys one-dimensional key view that is sorted in place.
     * @param values one-dimensional value view permuted with @p keys.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSortByKey(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto& keys,
        internal::SortView auto& values,
        auto compare) requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        static_assert(
            internal::rank_v<decltype(keys)> == 1u && internal::rank_v<decltype(values)> == 1u,
            "alpaka::sort::onHost::stableSortByKey requires one-dimensional views; use stableSortByKeyAll or "
            "stableSortByKeyAlong for multidimensional views.");
        stableSortByKeyAll(queue, exec, keys, values, compare);
    }

    /**
     * @brief Stable sort of @p keys while permuting @p values in lockstep, for a one-dimensional view.
     *
     * Requires rank 1 and delegates to ``stableSortByKeyAll``. Preserves the relative order of equivalent keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys one-dimensional key view that is sorted in place.
     * @param values one-dimensional value view permuted with @p keys.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableSortByKey(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto& keys,
        internal::SortView auto& values) requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        stableSortByKey(queue, exec, keys, values, Less{});
    }

    // ------------------------------------------------------------------------
    // argsort / stableArgsort
    // ------------------------------------------------------------------------

    /**
     * @brief Write the permutation that sorts @p keys into @p indices without modifying @p keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys read-only key view.
     * @param indices writable index view receiving the permutation.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void argsortAll(auto& queue, internal::SortView auto const& keys, internal::SortView auto& indices, auto compare)
        requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            {
                internal::runArgsortAll<internal::Stability::unstable>(
                    queue,
                    resolvedExec,
                    keys,
                    indices,
                    compare,
                    "argsortAll");
            });
    }

    /**
     * @brief Write the permutation that sorts @p keys into @p indices without modifying @p keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys read-only key view.
     * @param indices writable index view receiving the permutation.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void argsortAll(auto& queue, internal::SortView auto const& keys, internal::SortView auto& indices)
        requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        argsortAll(queue, keys, indices, Less{});
    }

    /**
     * @brief Write the permutation that sorts @p keys into @p indices without modifying @p keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys read-only key view.
     * @param indices writable index view receiving the permutation.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void argsortAll(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto const& keys,
        internal::SortView auto& indices,
        auto compare) requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            {
                internal::runArgsortAll<internal::Stability::unstable>(
                    queue,
                    resolvedExec,
                    keys,
                    indices,
                    compare,
                    "argsortAll");
            });
    }

    /**
     * @brief Write the permutation that sorts @p keys into @p indices without modifying @p keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys read-only key view.
     * @param indices writable index view receiving the permutation.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void argsortAll(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto const& keys,
        internal::SortView auto& indices) requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        argsortAll(queue, exec, keys, indices, Less{});
    }

    /**
     * @brief Write the permutation that sorts @p keys into @p indices without modifying @p keys, for every slice
     * along @p axis.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys read-only key view.
     * @param indices writable index view receiving the permutation.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void argsortAlong(
        auto& queue,
        internal::SortView auto const& keys,
        internal::SortView auto& indices,
        internal::SortAxis auto axis,
        auto compare) requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        constexpr unsigned axisIndex = internal::AxisIndex<std::remove_cvref_t<decltype(axis)>>::value;
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            {
                internal::runArgsortAlong<axisIndex, internal::Stability::unstable>(
                    queue,
                    resolvedExec,
                    keys,
                    indices,
                    compare,
                    "argsortAlong");
            });
    }

    /**
     * @brief Write the permutation that sorts @p keys into @p indices without modifying @p keys, for every slice
     * along @p axis.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys read-only key view.
     * @param indices writable index view receiving the permutation.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @throws std::invalid_argument on invalid or overlapping views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void argsortAlong(
        auto& queue,
        internal::SortView auto const& keys,
        internal::SortView auto& indices,
        internal::SortAxis auto axis) requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        argsortAlong(queue, keys, indices, axis, Less{});
    }

    /**
     * @brief Write the permutation that sorts @p keys into @p indices without modifying @p keys, for every slice
     * along @p axis.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys read-only key view.
     * @param indices writable index view receiving the permutation.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void argsortAlong(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto const& keys,
        internal::SortView auto& indices,
        internal::SortAxis auto axis,
        auto compare) requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        constexpr unsigned axisIndex = internal::AxisIndex<std::remove_cvref_t<decltype(axis)>>::value;
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            {
                internal::runArgsortAlong<axisIndex, internal::Stability::unstable>(
                    queue,
                    resolvedExec,
                    keys,
                    indices,
                    compare,
                    "argsortAlong");
            });
    }

    /**
     * @brief Write the permutation that sorts @p keys into @p indices without modifying @p keys, for every slice
     * along @p axis.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys read-only key view.
     * @param indices writable index view receiving the permutation.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @throws std::invalid_argument on invalid or overlapping views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void argsortAlong(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto const& keys,
        internal::SortView auto& indices,
        internal::SortAxis auto axis) requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        argsortAlong(queue, exec, keys, indices, axis, Less{});
    }

    /**
     * @brief Write the permutation that sorts @p keys into @p indices without modifying @p keys, for a
     * one-dimensional view.
     *
     * Requires rank 1 and delegates to ``argsortAll``.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys one-dimensional read-only key view.
     * @param indices one-dimensional writable index view receiving the permutation.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void argsort(auto& queue, internal::SortView auto const& keys, internal::SortView auto& indices, auto compare)
        requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        static_assert(
            internal::rank_v<decltype(keys)> == 1u && internal::rank_v<decltype(indices)> == 1u,
            "alpaka::sort::onHost::argsort requires one-dimensional views; use argsortAll or argsortAlong for "
            "multidimensional views.");
        argsortAll(queue, keys, indices, compare);
    }

    /**
     * @brief Write the permutation that sorts @p keys into @p indices without modifying @p keys, for a
     * one-dimensional view.
     *
     * Requires rank 1 and delegates to ``argsortAll``.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys one-dimensional read-only key view.
     * @param indices one-dimensional writable index view receiving the permutation.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void argsort(auto& queue, internal::SortView auto const& keys, internal::SortView auto& indices)
        requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        argsort(queue, keys, indices, Less{});
    }

    /**
     * @brief Write the permutation that sorts @p keys into @p indices without modifying @p keys, for a
     * one-dimensional view.
     *
     * Requires rank 1 and delegates to ``argsortAll``.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys one-dimensional read-only key view.
     * @param indices one-dimensional writable index view receiving the permutation.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void argsort(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto const& keys,
        internal::SortView auto& indices,
        auto compare) requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        static_assert(
            internal::rank_v<decltype(keys)> == 1u && internal::rank_v<decltype(indices)> == 1u,
            "alpaka::sort::onHost::argsort requires one-dimensional views; use argsortAll or argsortAlong for "
            "multidimensional views.");
        argsortAll(queue, exec, keys, indices, compare);
    }

    /**
     * @brief Write the permutation that sorts @p keys into @p indices without modifying @p keys, for a
     * one-dimensional view.
     *
     * Requires rank 1 and delegates to ``argsortAll``.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys one-dimensional read-only key view.
     * @param indices one-dimensional writable index view receiving the permutation.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void argsort(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto const& keys,
        internal::SortView auto& indices) requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        argsort(queue, exec, keys, indices, Less{});
    }

    /**
     * @brief Stable argsort: write the permutation that sorts @p keys into @p indices without modifying @p keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys read-only key view.
     * @param indices writable index view receiving the permutation.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableArgsortAll(
        auto& queue,
        internal::SortView auto const& keys,
        internal::SortView auto& indices,
        auto compare) requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            {
                internal::runArgsortAll<internal::Stability::stable>(
                    queue,
                    resolvedExec,
                    keys,
                    indices,
                    compare,
                    "stableArgsortAll");
            });
    }

    /**
     * @brief Stable argsort: write the permutation that sorts @p keys into @p indices without modifying @p keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys read-only key view.
     * @param indices writable index view receiving the permutation.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableArgsortAll(auto& queue, internal::SortView auto const& keys, internal::SortView auto& indices)
        requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        stableArgsortAll(queue, keys, indices, Less{});
    }

    /**
     * @brief Stable argsort: write the permutation that sorts @p keys into @p indices without modifying @p keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys read-only key view.
     * @param indices writable index view receiving the permutation.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableArgsortAll(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto const& keys,
        internal::SortView auto& indices,
        auto compare) requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            {
                internal::runArgsortAll<internal::Stability::stable>(
                    queue,
                    resolvedExec,
                    keys,
                    indices,
                    compare,
                    "stableArgsortAll");
            });
    }

    /**
     * @brief Stable argsort: write the permutation that sorts @p keys into @p indices without modifying @p keys.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys read-only key view.
     * @param indices writable index view receiving the permutation.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableArgsortAll(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto const& keys,
        internal::SortView auto& indices) requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        stableArgsortAll(queue, exec, keys, indices, Less{});
    }

    /**
     * @brief Stable argsort: write the permutation that sorts @p keys into @p indices without modifying @p keys,
     * for every slice along @p axis.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys read-only key view.
     * @param indices writable index view receiving the permutation.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableArgsortAlong(
        auto& queue,
        internal::SortView auto const& keys,
        internal::SortView auto& indices,
        internal::SortAxis auto axis,
        auto compare) requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        constexpr unsigned axisIndex = internal::AxisIndex<std::remove_cvref_t<decltype(axis)>>::value;
        internal::withResolvedExecutor(
            queue,
            alpaka::onHost::defaultExecutor(queue.getDevice()),
            [&](auto const resolvedExec)
            {
                internal::runArgsortAlong<axisIndex, internal::Stability::stable>(
                    queue,
                    resolvedExec,
                    keys,
                    indices,
                    compare,
                    "stableArgsortAlong");
            });
    }

    /**
     * @brief Stable argsort: write the permutation that sorts @p keys into @p indices without modifying @p keys,
     * for every slice along @p axis.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys read-only key view.
     * @param indices writable index view receiving the permutation.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @throws std::invalid_argument on invalid or overlapping views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableArgsortAlong(
        auto& queue,
        internal::SortView auto const& keys,
        internal::SortView auto& indices,
        internal::SortAxis auto axis) requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        stableArgsortAlong(queue, keys, indices, axis, Less{});
    }

    /**
     * @brief Stable argsort: write the permutation that sorts @p keys into @p indices without modifying @p keys,
     * for every slice along @p axis.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys read-only key view.
     * @param indices writable index view receiving the permutation.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableArgsortAlong(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto const& keys,
        internal::SortView auto& indices,
        internal::SortAxis auto axis,
        auto compare) requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        constexpr unsigned axisIndex = internal::AxisIndex<std::remove_cvref_t<decltype(axis)>>::value;
        internal::withResolvedExecutor(
            queue,
            exec,
            [&](auto const resolvedExec)
            {
                internal::runArgsortAlong<axisIndex, internal::Stability::stable>(
                    queue,
                    resolvedExec,
                    keys,
                    indices,
                    compare,
                    "stableArgsortAlong");
            });
    }

    /**
     * @brief Stable argsort: write the permutation that sorts @p keys into @p indices without modifying @p keys,
     * for every slice along @p axis.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys read-only key view.
     * @param indices writable index view receiving the permutation.
     * @param axis compile-time ``alpaka::sort::Axis<I>`` selecting the slice axis.
     * @throws std::invalid_argument on invalid or overlapping views, out-of-range @p axis, or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableArgsortAlong(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto const& keys,
        internal::SortView auto& indices,
        internal::SortAxis auto axis) requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        stableArgsortAlong(queue, exec, keys, indices, axis, Less{});
    }

    /**
     * @brief Stable argsort: write the permutation that sorts @p keys into @p indices without modifying @p keys,
     * for a one-dimensional view.
     *
     * Requires rank 1 and delegates to ``stableArgsortAll``.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys one-dimensional read-only key view.
     * @param indices one-dimensional writable index view receiving the permutation.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableArgsort(
        auto& queue,
        internal::SortView auto const& keys,
        internal::SortView auto& indices,
        auto compare) requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        static_assert(
            internal::rank_v<decltype(keys)> == 1u && internal::rank_v<decltype(indices)> == 1u,
            "alpaka::sort::onHost::stableArgsort requires one-dimensional views; use stableArgsortAll or "
            "stableArgsortAlong for multidimensional views.");
        stableArgsortAll(queue, keys, indices, compare);
    }

    /**
     * @brief Stable argsort: write the permutation that sorts @p keys into @p indices without modifying @p keys,
     * for a one-dimensional view.
     *
     * Requires rank 1 and delegates to ``stableArgsortAll``.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param keys one-dimensional read-only key view.
     * @param indices one-dimensional writable index view receiving the permutation.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableArgsort(auto& queue, internal::SortView auto const& keys, internal::SortView auto& indices)
        requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        stableArgsort(queue, keys, indices, Less{});
    }

    /**
     * @brief Stable argsort: write the permutation that sorts @p keys into @p indices without modifying @p keys,
     * for a one-dimensional view.
     *
     * Requires rank 1 and delegates to ``stableArgsortAll``.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys one-dimensional read-only key view.
     * @param indices one-dimensional writable index view receiving the permutation.
     * @param compare comparator used to order keys; defaults to ``Less``.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableArgsort(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto const& keys,
        internal::SortView auto& indices,
        auto compare) requires internal::SortCompare<decltype(compare), internal::Element_t<decltype(keys)>>
    {
        static_assert(
            internal::rank_v<decltype(keys)> == 1u && internal::rank_v<decltype(indices)> == 1u,
            "alpaka::sort::onHost::stableArgsort requires one-dimensional views; use stableArgsortAll or "
            "stableArgsortAlong for multidimensional views.");
        stableArgsortAll(queue, exec, keys, indices, compare);
    }

    /**
     * @brief Stable argsort: write the permutation that sorts @p keys into @p indices without modifying @p keys,
     * for a one-dimensional view.
     *
     * Requires rank 1 and delegates to ``stableArgsortAll``.
     *
     * @param queue alpaka queue that defines when the operation executes.
     * @param exec executor tag that selects the sorting backend.
     * @param keys one-dimensional read-only key view.
     * @param indices one-dimensional writable index view receiving the permutation.
     * @throws std::invalid_argument on invalid or overlapping views or unsupported backends.
     * @note Enqueued on @p queue; call ``alpaka::onHost::wait(queue)`` before reading results.
     */
    void stableArgsort(
        auto& queue,
        alpaka::concepts::Executor auto const exec,
        internal::SortView auto const& keys,
        internal::SortView auto& indices) requires internal::SortCompare<Less, internal::Element_t<decltype(keys)>>
    {
        stableArgsort(queue, exec, keys, indices, Less{});
    }
} // namespace alpaka::sort::onHost
