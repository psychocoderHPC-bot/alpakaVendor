/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "alpaka/sort/internal/api/config.hpp"
#include "alpaka/sort/internal/iterator.hpp"
#include "alpaka/sort/internal/layout.hpp"
#include "alpaka/sort/internal/utility.hpp"
#include "alpaka/sort/internal/workspace.hpp"

namespace alpaka::sort::internal
{
    /** Backend tag for the oneDPL device backend. */
    struct OneDplBackendTag
    {
    };

    template<>
    struct BackendTraits<OneDplBackendTag>
    {
        // Without the ADL friend is_onedpl_indirectly_device_accessible, oneDPL silently corrupts data or crashes
        // on custom iterators, so custom iterators are disabled in v1 and automatic path selection packs.
        static constexpr bool supportsCustomIterators = false;
        static constexpr bool supportsZipIterators = false;
        static constexpr bool supportsDeviceAccessibleZip = true;
        static constexpr bool supportsArgsortPermutationIterator = true;
        static constexpr bool supportsStableSort = true;
        static constexpr Fp64Support fp64Support = Fp64Support::deviceQuery;
    };

    struct OneDplWorkspaces
    {
        Workspace keys;
        Workspace values;
        Workspace permutation;

        void keepAlive() const
        {
            keys.keepAlive();
            values.keepAlive();
            permutation.keepAlive();
        }
    };
} // namespace alpaka::sort::internal

#if ALPAKA_LANG_ONEAPI && ALPAKAV_HAS_SORT_ONEDPL
#    include <oneapi/dpl/algorithm>
#    include <oneapi/dpl/execution>
#    include <oneapi/dpl/iterator>
#    include <sycl/sycl.hpp>

namespace alpaka::sort::internal::oneapi_device
{
    /** Enqueue an alpaka kernel over a one-dimensional frame specification. */
    template<typename T_Queue, typename T_Kernel, typename... T_Args>
    inline void enqueueKernel(T_Queue& queue, std::size_t count, T_Kernel kernel, T_Args&&... args)
    {
        auto const frameSpec = alpaka::onHost::getFrameSpec(
            queue.getDevice(),
            alpaka::exec::OneApi{},
            alpaka::Vec<std::size_t, 1u>{count});
        queue.enqueue(frameSpec, alpaka::KernelBundle{kernel, ALPAKA_FORWARD(args)...});
    }

    /** Enqueue an empty marker that the alpaka queue tracks as its last completion event. */
    template<typename T_Queue>
    inline void enqueueCompletionMarker(T_Queue& queue)
    {
        auto event = queue.getDevice().makeEvent();
        queue.enqueue(event);
    }

    template<typename T_Key, typename T_Compare>
    [[nodiscard]] constexpr auto makeNativeComparator(T_Compare const& compare)
    {
        // Less/Greater and user-defined comparators are ALPAKA_FN_HOST_ACC device-callable functors. Floating-point
        // defaults use an opaque comparer so a vendor floating radix path cannot order signed zeros by bit pattern.
        using Compare = std::remove_cv_t<T_Compare>;
        if constexpr(std::same_as<Compare, alpaka::sort::Less> && std::is_floating_point_v<T_Key>)
            return NativeLess<T_Key>{};
        else if constexpr(std::same_as<Compare, alpaka::sort::Greater> && std::is_floating_point_v<T_Key>)
            return NativeGreater<T_Key>{};
        else
            return compare;
    }

    template<typename T_Policy, typename T_Key, typename T_Compare>
    inline void oneapiSortRange(
        T_Policy& policy,
        T_Key* first,
        std::ptrdiff_t count,
        Stability stability,
        T_Compare const& compare)
    {
        if(stability == Stability::stable)
            oneapi::dpl::stable_sort(policy, first, first + count, compare);
        else
            oneapi::dpl::sort(policy, first, first + count, compare);
    }

    template<typename T_Policy, typename T_Key, typename T_Value, typename T_Compare>
    inline void oneapiSortByKeyRange(
        T_Policy& policy,
        T_Key* keys,
        T_Value* values,
        std::ptrdiff_t count,
        Stability stability,
        T_Compare const& compare)
    {
        if(stability == Stability::stable)
            oneapi::dpl::stable_sort_by_key(policy, keys, keys + count, values, compare);
        else
            oneapi::dpl::sort_by_key(policy, keys, keys + count, values, compare);
    }

    /** Copy the row-major logical elements of a descriptor into a packed buffer. */
    template<typename T_Descriptor, typename T_Destination>
    struct GatherLogicalKernel
    {
        ALPAKA_FN_ACC void operator()(
            alpaka::onAcc::concepts::Acc auto const& acc,
            T_Descriptor descriptor,
            std::size_t count,
            T_Destination* destination) const
        {
            for(auto const [flat] :
                alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::threadsInGrid, alpaka::IdxRange{count}))
                destination[flat] = descriptor.data[descriptor.offset(flat)];
        }
    };

    /** Scatter a packed buffer back into the row-major logical elements of a descriptor. */
    template<typename T_Source, typename T_Descriptor>
    struct ScatterLogicalKernel
    {
        ALPAKA_FN_ACC void operator()(
            alpaka::onAcc::concepts::Acc auto const& acc,
            T_Source const* source,
            std::size_t count,
            T_Descriptor descriptor) const
        {
            for(auto const [flat] :
                alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::threadsInGrid, alpaka::IdxRange{count}))
                descriptor.data[descriptor.offset(flat)] = source[flat];
        }
    };

    /** Copy count elements with a constant element stride into a packed buffer. */
    template<typename T_Value, typename T_Destination>
    struct GatherStridedKernel
    {
        ALPAKA_FN_ACC void operator()(
            alpaka::onAcc::concepts::Acc auto const& acc,
            T_Value* base,
            std::size_t stride,
            std::size_t count,
            T_Destination* destination) const
        {
            for(auto const [k] :
                alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::threadsInGrid, alpaka::IdxRange{count}))
                destination[k] = base[k * stride];
        }
    };

    /** Scatter a packed buffer with a constant element stride. */
    template<typename T_Source, typename T_Value>
    struct ScatterStridedKernel
    {
        ALPAKA_FN_ACC void operator()(
            alpaka::onAcc::concepts::Acc auto const& acc,
            T_Source const* source,
            std::size_t count,
            T_Value* base,
            std::size_t stride) const
        {
            for(auto const [k] :
                alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::threadsInGrid, alpaka::IdxRange{count}))
                base[k * stride] = source[k];
        }
    };

    /** Write the identity permutation 0..count-1 into an index buffer. */
    template<typename T_Index>
    struct IndexIotaKernel
    {
        ALPAKA_FN_ACC void operator()(
            alpaka::onAcc::concepts::Acc auto const& acc,
            std::size_t count,
            T_Index* destination) const
        {
            for(auto const [flat] :
                alpaka::onAcc::makeIdxMap(acc, alpaka::onAcc::worker::threadsInGrid, alpaka::IdxRange{count}))
                destination[flat] = static_cast<T_Index>(flat);
        }
    };

    /** Write index zero into the single output position of a length-one all-argsort or every axis-slice base. */
    template<typename T_Scope, typename T_IndexDesc>
    struct TrivialIndexZeroKernel
    {
        ALPAKA_FN_ACC void operator()(alpaka::onAcc::concepts::Acc auto const& acc, T_IndexDesc indices) const
        {
            using Index = typename T_IndexDesc::element_type;
            if constexpr(T_Scope::isAlong)
            {
                auto const geometry = sliceGeometry<T_Scope::axis>(indices);
                for(auto const [slice] : alpaka::onAcc::makeIdxMap(
                        acc,
                        alpaka::onAcc::worker::threadsInGrid,
                        alpaka::IdxRange{geometry.sliceCount}))
                    *indices.sliceBase(slice, T_Scope::axis) = Index{0};
            }
            else
            {
                for([[maybe_unused]] auto const [flat] : alpaka::onAcc::makeIdxMap(
                        acc,
                        alpaka::onAcc::worker::threadsInGrid,
                        alpaka::IdxRange{std::size_t{1u}}))
                    indices.data[indices.offset(0u)] = Index{0};
            }
        }
    };

    template<typename T_Queue, typename T_Descriptor, typename T_Destination>
    inline void enqueueGatherLogical(
        T_Queue& queue,
        T_Descriptor const& descriptor,
        std::size_t count,
        T_Destination* destination)
    {
        enqueueKernel(
            queue,
            count,
            GatherLogicalKernel<T_Descriptor, T_Destination>{},
            descriptor,
            count,
            destination);
    }

    template<typename T_Queue, typename T_Source, typename T_Descriptor>
    inline void enqueueScatterLogical(
        T_Queue& queue,
        T_Source const* source,
        std::size_t count,
        T_Descriptor const& descriptor)
    {
        enqueueKernel(queue, count, ScatterLogicalKernel<T_Source, T_Descriptor>{}, source, count, descriptor);
    }

    template<typename T_Queue, typename T_Value, typename T_Destination>
    inline void enqueueGatherStrided(
        T_Queue& queue,
        T_Value* base,
        std::size_t stride,
        std::size_t count,
        T_Destination* destination)
    {
        enqueueKernel(queue, count, GatherStridedKernel<T_Value, T_Destination>{}, base, stride, count, destination);
    }

    template<typename T_Queue, typename T_Source, typename T_Value>
    inline void enqueueScatterStrided(
        T_Queue& queue,
        T_Source const* source,
        std::size_t count,
        T_Value* base,
        std::size_t stride)
    {
        enqueueKernel(queue, count, ScatterStridedKernel<T_Source, T_Value>{}, source, count, base, stride);
    }

    template<typename T_Queue, typename T_Index>
    inline void enqueueIndexIota(T_Queue& queue, std::size_t count, T_Index* destination)
    {
        enqueueKernel(queue, count, IndexIotaKernel<T_Index>{}, count, destination);
    }

    template<typename T_Scope, typename T_Queue, typename T_IndexDesc>
    inline void enqueueTrivialIndexZero(T_Queue& queue, T_IndexDesc const& indices)
    {
        if constexpr(T_Scope::isAlong)
        {
            auto const geometry = sliceGeometry<T_Scope::axis>(indices);
            enqueueKernel(queue, geometry.sliceCount, TrivialIndexZeroKernel<T_Scope, T_IndexDesc>{}, indices);
        }
        else
            enqueueKernel(queue, std::size_t{1u}, TrivialIndexZeroKernel<T_Scope, T_IndexDesc>{}, indices);
    }

    template<typename T_Policy, typename T_Queue, typename T_Descriptor, typename T_Compare>
    inline void executeSortAll(
        T_Policy& policy,
        T_Queue& queue,
        T_Descriptor const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        Path path,
        OneDplWorkspaces const& workspaces)
    {
        using Key = typename T_Descriptor::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const count = static_cast<std::ptrdiff_t>(descriptor.count);

        if(path == Path::contiguousPointer)
        {
            oneapiSortRange(policy, descriptor.data, count, stability, nativeCompare);
        }
        else
        {
            Key* buffer = workspaces.keys.typed<Key>();
            enqueueGatherLogical(queue, descriptor, descriptor.count, buffer);
            oneapiSortRange(policy, buffer, count, stability, nativeCompare);
            enqueueScatterLogical(queue, buffer, descriptor.count, descriptor);
        }
    }

    template<unsigned T_Axis, typename T_Policy, typename T_Queue, typename T_Descriptor, typename T_Compare>
    inline void executeSortAlong(
        T_Policy& policy,
        T_Queue& queue,
        T_Descriptor const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        Path path,
        OneDplWorkspaces const& workspaces)
    {
        using Key = typename T_Descriptor::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const geometry = sliceGeometry<T_Axis>(descriptor);
        auto const sliceLength = static_cast<std::ptrdiff_t>(geometry.sliceLength);

        if(path == Path::sliceLoopContiguous)
        {
            for(std::size_t slice = 0u; slice < geometry.sliceCount; ++slice)
                oneapiSortRange(policy, sliceBase<T_Axis>(descriptor, slice), sliceLength, stability, nativeCompare);
        }
        else
        {
            Key* buffer = workspaces.keys.typed<Key>();
            for(std::size_t slice = 0u; slice < geometry.sliceCount; ++slice)
            {
                auto* base = sliceBase<T_Axis>(descriptor, slice);
                enqueueGatherStrided(queue, base, geometry.sliceStride, geometry.sliceLength, buffer);
                oneapiSortRange(policy, buffer, sliceLength, stability, nativeCompare);
                enqueueScatterStrided(queue, buffer, geometry.sliceLength, base, geometry.sliceStride);
            }
        }
    }

    template<typename T_Policy, typename T_Queue, typename T_KeyDesc, typename T_ValueDesc, typename T_Compare>
    inline void executeSortByKeyAll(
        T_Policy& policy,
        T_Queue& queue,
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc> const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        Path path,
        OneDplWorkspaces const& workspaces)
    {
        using Key = typename T_KeyDesc::element_type;
        using Value = typename T_ValueDesc::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const count = static_cast<std::ptrdiff_t>(descriptor.keys.count);

        if(path == Path::contiguousPointer)
        {
            oneapiSortByKeyRange(
                policy,
                descriptor.keys.data,
                descriptor.values.data,
                count,
                stability,
                nativeCompare);
        }
        else
        {
            Key* keyBuffer = workspaces.keys.typed<Key>();
            Value* valueBuffer = workspaces.values.typed<Value>();
            enqueueGatherLogical(queue, descriptor.keys, descriptor.keys.count, keyBuffer);
            enqueueGatherLogical(queue, descriptor.values, descriptor.values.count, valueBuffer);
            oneapiSortByKeyRange(policy, keyBuffer, valueBuffer, count, stability, nativeCompare);
            enqueueScatterLogical(queue, keyBuffer, descriptor.keys.count, descriptor.keys);
            enqueueScatterLogical(queue, valueBuffer, descriptor.values.count, descriptor.values);
        }
    }

    template<
        unsigned T_Axis,
        typename T_Policy,
        typename T_Queue,
        typename T_KeyDesc,
        typename T_ValueDesc,
        typename T_Compare>
    inline void executeSortByKeyAlong(
        T_Policy& policy,
        T_Queue& queue,
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc> const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        Path path,
        OneDplWorkspaces const& workspaces)
    {
        using Key = typename T_KeyDesc::element_type;
        using Value = typename T_ValueDesc::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const keyGeometry = sliceGeometry<T_Axis>(descriptor.keys);
        auto const valueGeometry = sliceGeometry<T_Axis>(descriptor.values);
        auto const sliceLength = static_cast<std::ptrdiff_t>(keyGeometry.sliceLength);

        if(path == Path::sliceLoopContiguous)
        {
            for(std::size_t slice = 0u; slice < keyGeometry.sliceCount; ++slice)
            {
                oneapiSortByKeyRange(
                    policy,
                    sliceBase<T_Axis>(descriptor.keys, slice),
                    sliceBase<T_Axis>(descriptor.values, slice),
                    sliceLength,
                    stability,
                    nativeCompare);
            }
        }
        else
        {
            Key* keyBuffer = workspaces.keys.typed<Key>();
            Value* valueBuffer = workspaces.values.typed<Value>();
            for(std::size_t slice = 0u; slice < keyGeometry.sliceCount; ++slice)
            {
                auto* keyBase = sliceBase<T_Axis>(descriptor.keys, slice);
                auto* valueBase = sliceBase<T_Axis>(descriptor.values, slice);
                enqueueGatherStrided(queue, keyBase, keyGeometry.sliceStride, keyGeometry.sliceLength, keyBuffer);
                enqueueGatherStrided(
                    queue,
                    valueBase,
                    valueGeometry.sliceStride,
                    valueGeometry.sliceLength,
                    valueBuffer);
                oneapiSortByKeyRange(policy, keyBuffer, valueBuffer, sliceLength, stability, nativeCompare);
                enqueueScatterStrided(queue, keyBuffer, keyGeometry.sliceLength, keyBase, keyGeometry.sliceStride);
                enqueueScatterStrided(
                    queue,
                    valueBuffer,
                    valueGeometry.sliceLength,
                    valueBase,
                    valueGeometry.sliceStride);
            }
        }
    }

    template<typename T_Policy, typename T_Queue, typename T_KeyDesc, typename T_IndexDesc, typename T_Compare>
    inline void executeArgsortAll(
        T_Policy& policy,
        T_Queue& queue,
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc> const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        Path path,
        OneDplWorkspaces const& workspaces)
    {
        using Key = typename T_KeyDesc::element_type;
        using Index = typename T_IndexDesc::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const count = static_cast<std::ptrdiff_t>(descriptor.keys.count);

        if(path == Path::argsortDirect)
        {
            Index* indexBase = descriptor.indices.data;
            enqueueIndexIota(queue, descriptor.keys.count, indexBase);
            IndirectCompare<decltype(descriptor.keys.data), std::decay_t<decltype(nativeCompare)>> indirect{
                descriptor.keys.data,
                nativeCompare};
            oneapiSortRange(policy, indexBase, count, stability, indirect);
        }
        else
        {
            Key* keyBuffer = workspaces.keys.typed<Key>();
            Index* permutation = workspaces.permutation.typed<Index>();
            enqueueGatherLogical(queue, descriptor.keys, descriptor.keys.count, keyBuffer);
            enqueueIndexIota(queue, descriptor.keys.count, permutation);
            IndirectCompare<Key const*, std::decay_t<decltype(nativeCompare)>> indirect{keyBuffer, nativeCompare};
            oneapiSortRange(policy, permutation, count, stability, indirect);
            enqueueScatterLogical(queue, permutation, descriptor.keys.count, descriptor.indices);
        }
    }

    template<
        unsigned T_Axis,
        typename T_Policy,
        typename T_Queue,
        typename T_KeyDesc,
        typename T_IndexDesc,
        typename T_Compare>
    inline void executeArgsortAlong(
        T_Policy& policy,
        T_Queue& queue,
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc> const& descriptor,
        Stability stability,
        ComparatorWrapper<T_Compare> const& compare,
        Path path,
        OneDplWorkspaces const& workspaces)
    {
        using Key = typename T_KeyDesc::element_type;
        using Index = typename T_IndexDesc::element_type;
        auto const nativeCompare = makeNativeComparator<Key>(compare.compare);
        auto const keyGeometry = sliceGeometry<T_Axis>(descriptor.keys);
        auto const sliceLength = static_cast<std::ptrdiff_t>(keyGeometry.sliceLength);

        if(path == Path::argsortDirect)
        {
            for(std::size_t slice = 0u; slice < keyGeometry.sliceCount; ++slice)
            {
                auto* keyBase = sliceBase<T_Axis>(descriptor.keys, slice);
                auto* indexBase = sliceBase<T_Axis>(descriptor.indices, slice);
                enqueueIndexIota(queue, keyGeometry.sliceLength, indexBase);
                IndirectCompare<decltype(keyBase), std::decay_t<decltype(nativeCompare)>> indirect{
                    keyBase,
                    nativeCompare};
                oneapiSortRange(policy, indexBase, sliceLength, stability, indirect);
            }
        }
        else
        {
            Key* keyBuffer = workspaces.keys.typed<Key>();
            Index* permutation = workspaces.permutation.typed<Index>();
            for(std::size_t slice = 0u; slice < keyGeometry.sliceCount; ++slice)
            {
                auto* keyBase = sliceBase<T_Axis>(descriptor.keys, slice);
                auto* indexBase = sliceBase<T_Axis>(descriptor.indices, slice);
                enqueueGatherStrided(queue, keyBase, keyGeometry.sliceStride, keyGeometry.sliceLength, keyBuffer);
                enqueueIndexIota(queue, keyGeometry.sliceLength, permutation);
                IndirectCompare<Key const*, std::decay_t<decltype(nativeCompare)>> indirect{keyBuffer, nativeCompare};
                oneapiSortRange(policy, permutation, sliceLength, stability, indirect);
                enqueueScatterStrided(
                    queue,
                    permutation,
                    keyGeometry.sliceLength,
                    indexBase,
                    sliceGeometry<T_Axis>(descriptor.indices).sliceStride);
            }
        }
    }

} // namespace alpaka::sort::internal::oneapi_device

namespace alpaka::sort::internal
{
    template<typename T_DeviceKind, typename T_Queue, typename T_Descriptor, typename T_Scope, typename T_Compare>
    void oneapiDispatchSort(
        T_Queue&& queue,
        T_Descriptor descriptor,
        [[maybe_unused]] T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        using Traits = BackendTraits<OneDplBackendTag>;
        Path path{};
        if constexpr(T_Scope::isAlong)
        {
            auto const geometry = sliceGeometry<T_Scope::axis>(descriptor);
            if(descriptor.count == 0u || geometry.sliceCount == 0u || geometry.sliceLength <= 1u)
                return;
            if(geometry.sliceContiguous)
                path = Path::sliceLoopContiguous;
            else if constexpr(Traits::supportsCustomIterators)
                path = Path::sliceLoopAdapter;
            else
                path = Path::sliceLoopPacked;
        }
        else
        {
            if(descriptor.count <= 1u)
                return;
            if(descriptor.contiguous)
                path = Path::contiguousPointer;
            else if constexpr(Traits::supportsCustomIterators)
                path = Path::adapter;
            else
                path = Path::packed;
        }


        using Key = typename T_Descriptor::element_type;
        char const* const opName = stability == Stability::stable ? "stableSort" : "sort";
        OneDplWorkspaces workspaces{};
        if(path == Path::packed)
            workspaces.keys = Workspace::allocate<Key>(queue, descriptor.count, opName, "sort packing");
        else if constexpr(T_Scope::isAlong)
        {
            if(path == Path::sliceLoopPacked)
                workspaces.keys = Workspace::allocate<Key>(
                    queue,
                    sliceGeometry<T_Scope::axis>(descriptor).sliceLength,
                    opName,
                    "sort slice packing");
        }

        auto nativeQueue = queue.getNativeHandle();
        auto policy = oneapi::dpl::execution::make_device_policy(nativeQueue);
        if constexpr(T_Scope::isAlong)
            oneapi_device::executeSortAlong<T_Scope::axis>(
                policy,
                queue,
                descriptor,
                stability,
                compare,
                path,
                workspaces);
        else
            oneapi_device::executeSortAll(policy, queue, descriptor, stability, compare, path, workspaces);
        oneapi_device::enqueueCompletionMarker(queue);
        workspaces.keepAlive();
    }

    template<
        typename T_DeviceKind,
        typename T_Queue,
        typename T_KeyDesc,
        typename T_ValueDesc,
        typename T_Scope,
        typename T_Compare>
    void oneapiDispatchSortByKey(
        T_Queue&& queue,
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc> descriptor,
        [[maybe_unused]] T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        using Traits = BackendTraits<OneDplBackendTag>;
        Path path{};
        if constexpr(T_Scope::isAlong)
        {
            auto const keyGeometry = sliceGeometry<T_Scope::axis>(descriptor.keys);
            if(descriptor.keys.count == 0u || keyGeometry.sliceCount == 0u || keyGeometry.sliceLength <= 1u)
                return;
            auto const valueGeometry = sliceGeometry<T_Scope::axis>(descriptor.values);
            if(keyGeometry.sliceStride == 1u && valueGeometry.sliceStride == 1u)
                path = Path::sliceLoopContiguous;
            else if constexpr(Traits::supportsZipIterators)
                path = Path::sliceLoopAdapter;
            else
                path = Path::sliceLoopPacked;
        }
        else
        {
            if(descriptor.keys.count <= 1u)
                return;
            if(descriptor.keys.contiguous && descriptor.values.contiguous)
                path = Path::contiguousPointer;
            else if constexpr(Traits::supportsZipIterators)
                path = Path::adapter;
            else
                path = Path::packed;
        }


        using Key = typename T_KeyDesc::element_type;
        using Value = typename T_ValueDesc::element_type;
        char const* const opName = stability == Stability::stable ? "stableSortByKey" : "sortByKey";
        OneDplWorkspaces workspaces{};
        if(path == Path::packed)
        {
            workspaces.keys = Workspace::allocate<Key>(queue, descriptor.keys.count, opName, "sortByKey key packing");
            workspaces.values
                = Workspace::allocate<Value>(queue, descriptor.values.count, opName, "sortByKey value packing");
        }
        else if constexpr(T_Scope::isAlong)
        {
            if(path == Path::sliceLoopPacked)
            {
                auto const keyGeometry = sliceGeometry<T_Scope::axis>(descriptor.keys);
                auto const valueGeometry = sliceGeometry<T_Scope::axis>(descriptor.values);
                workspaces.keys
                    = Workspace::allocate<Key>(queue, keyGeometry.sliceLength, opName, "sortByKey key slice packing");
                workspaces.values = Workspace::allocate<Value>(
                    queue,
                    valueGeometry.sliceLength,
                    opName,
                    "sortByKey value slice packing");
            }
        }

        auto nativeQueue = queue.getNativeHandle();
        auto policy = oneapi::dpl::execution::make_device_policy(nativeQueue);
        if constexpr(T_Scope::isAlong)
            oneapi_device::executeSortByKeyAlong<T_Scope::axis>(
                policy,
                queue,
                descriptor,
                stability,
                compare,
                path,
                workspaces);
        else
            oneapi_device::executeSortByKeyAll(policy, queue, descriptor, stability, compare, path, workspaces);
        oneapi_device::enqueueCompletionMarker(queue);
        workspaces.keepAlive();
    }

    template<
        typename T_DeviceKind,
        typename T_Queue,
        typename T_KeyDesc,
        typename T_IndexDesc,
        typename T_Scope,
        typename T_Compare>
    void oneapiDispatchArgsort(
        T_Queue&& queue,
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc> descriptor,
        [[maybe_unused]] T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        using Traits = BackendTraits<OneDplBackendTag>;
        Path path{};
        if constexpr(T_Scope::isAlong)
        {
            auto const keyGeometry = sliceGeometry<T_Scope::axis>(descriptor.keys);
            if(descriptor.keys.count == 0u)
                return;
            if(keyGeometry.sliceLength <= 1u)
            {
                oneapi_device::enqueueTrivialIndexZero<T_Scope>(queue, descriptor.indices);
                oneapi_device::enqueueCompletionMarker(queue);
                return;
            }
            auto const indexGeometry = sliceGeometry<T_Scope::axis>(descriptor.indices);
            if(keyGeometry.sliceStride == 1u && indexGeometry.sliceStride == 1u)
                path = Path::argsortDirect;
            else if constexpr(Traits::supportsCustomIterators)
                path = Path::argsortIndirect;
            else
                path = Path::argsortPacked;
        }
        else
        {
            if(descriptor.keys.count == 0u)
                return;
            if(descriptor.keys.count == 1u)
            {
                oneapi_device::enqueueTrivialIndexZero<T_Scope>(queue, descriptor.indices);
                oneapi_device::enqueueCompletionMarker(queue);
                return;
            }
            if(descriptor.keys.contiguous && descriptor.indices.contiguous)
                path = Path::argsortDirect;
            else if constexpr(Traits::supportsCustomIterators)
                path = Path::argsortIndirect;
            else
                path = Path::argsortPacked;
        }


        using Key = typename T_KeyDesc::element_type;
        using Index = typename T_IndexDesc::element_type;
        char const* const opName = stability == Stability::stable ? "stableArgsort" : "argsort";
        OneDplWorkspaces workspaces{};
        if(path == Path::argsortIndirect)
        {
            if constexpr(T_Scope::isAlong)
            {
                auto const indexGeometry = sliceGeometry<T_Scope::axis>(descriptor.indices);
                if(indexGeometry.sliceStride != 1u)
                    workspaces.permutation = Workspace::allocate<Index>(
                        queue,
                        sliceGeometry<T_Scope::axis>(descriptor.keys).sliceLength,
                        opName,
                        "argsort permutation");
            }
            else if(!descriptor.indices.contiguous)
            {
                workspaces.permutation
                    = Workspace::allocate<Index>(queue, descriptor.keys.count, opName, "argsort permutation");
            }
        }
        else if(path == Path::argsortPacked)
        {
            if constexpr(T_Scope::isAlong)
            {
                auto const geometry = sliceGeometry<T_Scope::axis>(descriptor.keys);
                workspaces.keys
                    = Workspace::allocate<Key>(queue, geometry.sliceLength, opName, "argsort key slice packing");
                workspaces.permutation
                    = Workspace::allocate<Index>(queue, geometry.sliceLength, opName, "argsort permutation");
            }
            else
            {
                workspaces.keys
                    = Workspace::allocate<Key>(queue, descriptor.keys.count, opName, "argsort key packing");
                workspaces.permutation
                    = Workspace::allocate<Index>(queue, descriptor.keys.count, opName, "argsort permutation");
            }
        }

        auto nativeQueue = queue.getNativeHandle();
        auto policy = oneapi::dpl::execution::make_device_policy(nativeQueue);
        if constexpr(T_Scope::isAlong)
            oneapi_device::executeArgsortAlong<T_Scope::axis>(
                policy,
                queue,
                descriptor,
                stability,
                compare,
                path,
                workspaces);
        else
            oneapi_device::executeArgsortAll(policy, queue, descriptor, stability, compare, path, workspaces);
        oneapi_device::enqueueCompletionMarker(queue);
        workspaces.keepAlive();
    }

    template<typename T_DeviceKind, typename T_Descriptor, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        SortFn::Spec<alpaka::api::OneApi, T_DeviceKind>,
        auto&& queue,
        alpaka::exec::OneApi,
        T_Descriptor descriptor,
        T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        static_assert(T_Descriptor::writable, "alpaka::sort: sort requires a writable view descriptor.");
        oneapiDispatchSort<T_DeviceKind>(queue, descriptor, scope, stability, compare);
    }

    template<typename T_DeviceKind, typename T_KeyDesc, typename T_ValueDesc, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        SortByKeyFn::Spec<alpaka::api::OneApi, T_DeviceKind>,
        auto&& queue,
        alpaka::exec::OneApi,
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc> descriptor,
        T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        static_assert(
            T_KeyDesc::writable && T_ValueDesc::writable,
            "alpaka::sort: sortByKey requires writable keys and values.");
        oneapiDispatchSortByKey<T_DeviceKind>(queue, descriptor, scope, stability, compare);
    }

    template<typename T_DeviceKind, typename T_KeyDesc, typename T_IndexDesc, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        ArgsortFn::Spec<alpaka::api::OneApi, T_DeviceKind>,
        auto&& queue,
        alpaka::exec::OneApi,
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc> descriptor,
        T_Scope scope,
        Stability stability,
        ComparatorWrapper<T_Compare> compare)
    {
        static_assert(T_IndexDesc::writable, "alpaka::sort: argsort requires writable indices.");
        oneapiDispatchArgsort<T_DeviceKind>(queue, descriptor, scope, stability, compare);
    }
} // namespace alpaka::sort::internal
#else
namespace alpaka::sort::internal
{
#    if ALPAKA_LANG_ONEAPI
#        define ALPAKAV_SORT_ONEAPI_STUB_MESSAGE                                                                      \
            "alpaka::sort: executor 'OneApi' requires the oneDPL sorting backend, but alpakaVendor was "              \
            "configured without it. Enable alpaka_DEP_ONEAPI=ON and alpakaV_DEP_ONEDPL=ON with a DPC++ compiler and " \
            "compile the call in a DPC++ translation unit."
#    else
#        define ALPAKAV_SORT_ONEAPI_STUB_MESSAGE                                                                      \
            "alpaka::sort: executor 'OneApi' requires the oneDPL sorting backend and must be called from a DPC++ "    \
            "translation unit. Enable alpaka_DEP_ONEAPI=ON and alpakaV_DEP_ONEDPL=ON with a DPC++ compiler and "      \
            "compile the call in a DPC++ translation unit."
#    endif

    template<typename T_DeviceKind, typename T_Descriptor, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        SortFn::Spec<alpaka::api::OneApi, T_DeviceKind>,
        auto&&,
        alpaka::exec::OneApi,
        T_Descriptor,
        T_Scope,
        Stability,
        ComparatorWrapper<T_Compare>)
    {
        throw std::invalid_argument(ALPAKAV_SORT_ONEAPI_STUB_MESSAGE);
    }

    template<typename T_DeviceKind, typename T_KeyDesc, typename T_ValueDesc, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        SortByKeyFn::Spec<alpaka::api::OneApi, T_DeviceKind>,
        auto&&,
        alpaka::exec::OneApi,
        KeyValueDescriptor<T_KeyDesc, T_ValueDesc>,
        T_Scope,
        Stability,
        ComparatorWrapper<T_Compare>)
    {
        throw std::invalid_argument(ALPAKAV_SORT_ONEAPI_STUB_MESSAGE);
    }

    template<typename T_DeviceKind, typename T_KeyDesc, typename T_IndexDesc, typename T_Scope, typename T_Compare>
    void alpakaFnDispatch(
        ArgsortFn::Spec<alpaka::api::OneApi, T_DeviceKind>,
        auto&&,
        alpaka::exec::OneApi,
        ArgsortDescriptor<T_KeyDesc, T_IndexDesc>,
        T_Scope,
        Stability,
        ComparatorWrapper<T_Compare>)
    {
        throw std::invalid_argument(ALPAKAV_SORT_ONEAPI_STUB_MESSAGE);
    }

#    undef ALPAKAV_SORT_ONEAPI_STUB_MESSAGE
} // namespace alpaka::sort::internal
#endif
