/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <alpaka/alpaka.hpp>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace alpaka::sort
{
    /** Compile-time axis selector for the along-axis sorting variants.
     *
     * Axis indices are zero based and follow the alpaka vector layout: the last axis is the fastest (row-major)
     * dimension.
     */
    template<unsigned AxisIndex>
    struct Axis
    {
        static constexpr unsigned value = AxisIndex;
    };

    /** Transparent ascending comparator that compares values with ``operator<``.
     *
     * Precondition: the input contains no NaN values for floating-point element types. IEEE NaN compares false
     * against every value, so a strict weak ordering is violated and sorting results are unspecified. Use a
     * NaN-aware comparator such as the NaN-last example in the sorting documentation when NaNs may be present.
     */
    struct Less
    {
        using is_transparent = void;

        template<typename T, typename U>
        ALPAKA_FN_HOST_ACC constexpr bool operator()(T const& a, U const& b) const noexcept(noexcept(a < b))
        {
            return a < b;
        }
    };

    /** Transparent descending comparator that compares values with ``operator>``.
     *
     * Precondition: the input contains no NaN values for floating-point element types. Use a NaN-aware comparator
     * such as the NaN-last example in the sorting documentation when NaNs may be present.
     */
    struct Greater
    {
        using is_transparent = void;

        template<typename T, typename U>
        ALPAKA_FN_HOST_ACC constexpr bool operator()(T const& a, U const& b) const noexcept(noexcept(a > b))
        {
            return a > b;
        }
    };

    /** Recommended default index type for argsort examples and helper allocations. */
    using DefaultIndex = uint64_t;
} // namespace alpaka::sort

namespace alpaka::sort::concepts
{
    /** Any alpaka mdspan-like view usable as a sorting operand. */
    template<typename T>
    concept SortView = alpaka::concepts::IMdSpan<std::remove_cvref_t<T>>;

    /** Comparator that can be copied and invoked with two const key references. */
    template<typename T_Compare, typename T_Key>
    concept ComparatorFor = std::copy_constructible<std::remove_cvref_t<T_Compare>>
                            && std::invocable<std::remove_cvref_t<T_Compare> const&, T_Key const&, T_Key const&>;

    /** View whose element type can be ordered by the given comparator. */
    template<typename T_Compare, typename T_View>
    concept ComparatorForView = requires {
        // Keep the conjunction inside a requires-expression; a top-level conjunction of concept-ids used in
        // a trailing requires-clause with decltype arguments crashes GCC 12 in iterative_hash_template_arg.
        requires SortView<T_View>;
        requires ComparatorFor<T_Compare, std::remove_cv_t<alpaka::GetValueType_t<std::remove_cvref_t<T_View>>>>;
    };

    // This named concept splits the comparator-free overload constraint from the trailing requires-clause used by
    // the comparator-taking overloads. GCC 12 crashes in iterative_hash_template_arg when an abbreviated function
    // template hashes a trailing requires-clause using decltype of a deduced parameter (commit 806411ae); applying
    // the named concept as a constrained placeholder avoids that ICE.
    /** View whose element type can be ordered by the default ``Less`` comparator. */
    template<typename T_View>
    concept SortViewWithLess = ComparatorForView<Less, T_View>;

    /** Axis selector tag accepted by the along-axis sorting entry points. */
    template<typename T>
    concept SortAxis
        = requires { requires std::same_as<std::remove_cvref_t<T>, Axis<std::remove_cvref_t<T>::value>>; };
} // namespace alpaka::sort::concepts
