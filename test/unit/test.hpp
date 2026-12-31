/*
 * SPDX-FileCopyrightText: René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include <alpaka/alpaka.hpp>
#include <alpaka/sort/internal/api/config.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <concepts>
#include <type_traits>

namespace alpakaVendor::test
{
    using TestBackends = std::decay_t<
        decltype(alpaka::onHost::allBackends(alpaka::onHost::enabledDeviceSpecs, alpaka::exec::enabledExecutors))>;

    template<typename T_Api>
    consteval bool isFftBackendEnabledForApi()
    {
        using Api = std::remove_cvref_t<T_Api>;
        if constexpr(std::same_as<Api, alpaka::api::Host>)
            return ALPAKAV_DEP_FFTW;
        else if constexpr(std::same_as<Api, alpaka::api::Cuda>)
            return ALPAKAV_DEP_CUFFT;
        else if constexpr(std::same_as<Api, alpaka::api::Hip>)
            return ALPAKAV_DEP_ROCFFT;
        else if constexpr(std::same_as<Api, alpaka::api::OneApi>)
            return ALPAKAV_DEP_ONEMKL;
        else
            return false;
    }

    template<typename T_Api>
    consteval bool isBlasBackendEnabledForApi()
    {
        using Api = std::remove_cvref_t<T_Api>;
        if constexpr(std::same_as<Api, alpaka::api::Host>)
            return ALPAKAV_DEP_OPENBLAS;
        else if constexpr(std::same_as<Api, alpaka::api::Cuda>)
            return ALPAKAV_DEP_CUBLAS;
        else if constexpr(std::same_as<Api, alpaka::api::Hip>)
            return ALPAKAV_DEP_ROCBLAS;
        else if constexpr(std::same_as<Api, alpaka::api::OneApi>)
            return ALPAKAV_DEP_ONEMKL;
        else
            return false;
    }

    template<alpaka::concepts::Api T_Api, alpaka::concepts::DeviceKind T_DeviceKind>
    consteval bool isFftBackendEnabledForDevice(alpaka::onHost::Device<T_Api, T_DeviceKind> const&)
    {
        return isFftBackendEnabledForApi<T_Api>();
    }

    template<alpaka::concepts::Api T_Api, alpaka::concepts::DeviceKind T_DeviceKind>
    consteval bool isBlasBackendEnabledForDevice(alpaka::onHost::Device<T_Api, T_DeviceKind> const&)
    {
        return isBlasBackendEnabledForApi<T_Api>();
    }

    template<typename T_Api>
    consteval bool isSortBackendEnabledForApi()
    {
        using Api = std::remove_cvref_t<T_Api>;
        if constexpr(std::same_as<Api, alpaka::api::Host>)
            return true; // the standard-library serial backend is always available
        else if constexpr(std::same_as<Api, alpaka::api::Cuda>)
            return ALPAKAV_HAS_SORT_THRUST_CUDA != 0;
        else if constexpr(std::same_as<Api, alpaka::api::Hip>)
            return ALPAKAV_HAS_SORT_ROCTHRUST != 0;
        else if constexpr(std::same_as<Api, alpaka::api::OneApi>)
            return ALPAKAV_HAS_SORT_ONEDPL != 0;
        else
            return false;
    }

    template<alpaka::concepts::Api T_Api, alpaka::concepts::DeviceKind T_DeviceKind>
    consteval bool isSortBackendEnabledForDevice(alpaka::onHost::Device<T_Api, T_DeviceKind> const&)
    {
        return isSortBackendEnabledForApi<T_Api>();
    }

    /** Whether the sorting module has a backend for the given device API and executor.
     *
     * Host devices always provide the serial backend. The OpenMP and TBB executors depend on the corresponding
     * Thrust host backend, while device APIs depend on their vendor sorting backend. ``AnyExecutor`` is not
     * resolved here because the default executor is resolved from the queue device by the API before dispatch;
     * callers resolve the default executor first and pass it to this helper.
     */
    template<alpaka::concepts::Api T_Api, alpaka::concepts::DeviceKind T_DeviceKind, alpaka::concepts::Executor T_Exec>
    consteval bool isSortBackendEnabledFor(alpaka::onHost::Device<T_Api, T_DeviceKind> const&, T_Exec const&)
    {
        using Api = std::remove_cvref_t<T_Api>;
        using Exec = std::remove_cvref_t<T_Exec>;
        if constexpr(std::same_as<Api, alpaka::api::Host>)
        {
            if constexpr(std::same_as<Exec, alpaka::exec::CpuSerial>)
                return true;
            else if constexpr(std::same_as<Exec, alpaka::exec::CpuOmpBlocks>)
                return ALPAKAV_HAS_SORT_THRUST_OMP != 0;
            else if constexpr(std::same_as<Exec, alpaka::exec::CpuTbbBlocks>)
                return ALPAKAV_HAS_SORT_THRUST_TBB != 0;
            else
                return true; // AnyExecutor is resolved by the library before dispatch
        }
        else
            return isSortBackendEnabledForApi<Api>();
    }

    template<typename T_Type>
    inline void checkValue(T_Type actual, T_Type expected, double epsilon = 1.0e-5, double margin = 1.0e-6)
    {
        if constexpr(std::floating_point<T_Type>)
            CHECK(actual == Catch::Approx(expected).epsilon(epsilon).margin(margin));
        else
            CHECK(actual == expected);
    }
} // namespace alpakaVendor::test
