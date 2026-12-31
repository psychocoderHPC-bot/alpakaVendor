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
        static_assert(!concepts::SortView<T_Compare>, "alpaka::sort: comparator must not be a view.");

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
        static_assert(!concepts::SortView<T_Compare>, "alpaka::sort: comparator must not be a view.");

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
        static_assert(!concepts::SortView<T_Compare>, "alpaka::sort: comparator must not be a view.");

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
        static_assert(!concepts::SortView<T_Compare>, "alpaka::sort: comparator must not be a view.");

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
        static_assert(!concepts::SortView<T_Compare>, "alpaka::sort: comparator must not be a view.");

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
        static_assert(!concepts::SortView<T_Compare>, "alpaka::sort: comparator must not be a view.");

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
