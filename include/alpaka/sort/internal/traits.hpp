/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <alpaka/alpaka.hpp>

#include <concepts>
#include <cstddef>
#include <type_traits>

#include "alpaka/sort/common.hpp"

namespace alpaka::sort::internal
{
    /** Element type of a view, preserving cv-qualifiers. */
    template<typename T_View>
    using Value_t = alpaka::GetValueType_t<std::remove_cvref_t<T_View>>;

    /** Element type of a view without cv-qualifiers. */
    template<typename T_View>
    using Element_t = std::remove_cv_t<Value_t<T_View>>;

    /** Compile-time rank of a view. */
    template<typename T_View>
    inline constexpr size_t rank_v = std::remove_cvref_t<T_View>::dim();

    /** Trivially copyable, non-void, destructible value type. */
    template<typename T>
    concept SortElement = !std::is_void_v<T> && std::is_trivially_copyable_v<std::remove_cv_t<T>>;

    /** Writable non-bool integral index type. */
    template<typename T>
    concept SortIndex = std::integral<std::remove_cv_t<T>> && !std::same_as<std::remove_cv_t<T>, bool>
                        && SortElement<std::remove_cv_t<T>>;

    /** Comparator that can be copied and invoked on two const key references. */
    template<typename T, typename T_Key>
    concept SortCompare = std::copy_constructible<std::remove_cvref_t<T>>
                          && std::invocable<std::remove_cvref_t<T> const&, T_Key const&, T_Key const&>;

    /** Compile-time axis index carried by an ``alpaka::sort::Axis`` tag. */
    template<typename T>
    struct AxisIndex;

    template<unsigned T_Axis>
    struct AxisIndex<alpaka::sort::Axis<T_Axis>>
    {
        static constexpr unsigned value = T_Axis;
    };

    /** Whether the type is an ``alpaka::sort::Axis`` selector tag. */
    template<typename T>
    inline constexpr bool isSortAxis_v = false;

    template<unsigned T_Axis>
    inline constexpr bool isSortAxis_v<alpaka::sort::Axis<T_Axis>> = true;
} // namespace alpaka::sort::internal
