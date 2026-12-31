Sorting
=======

The sorting module lives under ``alpaka::sort`` with execution entry points in ``alpaka::sort::onHost``.
It provides stable and unstable sorting for whole views, axis slices, key/value pairs and index permutations
on top of alpaka queues and views. The module is header-only and always available.

.. code-block:: cpp

   #include <alpaka/sort.hpp>

Operation families
------------------

.. list-table:: Operation families
   :header-rows: 1
   :widths: 26 74

   * - Entry points
     - Semantics
   * - ``sort``, ``sortAll``, ``sortAlong``
     - Unstable in-place sorting of one operand.
   * - ``stableSort``, ``stableSortAll``, ``stableSortAlong``
     - Stable in-place sorting of one operand.
   * - ``sortByKey``, ``sortByKeyAll``, ``sortByKeyAlong``
     - Unstable sorting of a key view while permuting a parallel value view.
   * - ``stableSortByKey``, ``stableSortByKeyAll``, ``stableSortByKeyAlong``
     - Stable key/value sorting.
   * - ``argsort``, ``argsortAll``, ``argsortAlong``
     - Unstable sorting of a key view into caller-provided indices. Keys stay unchanged.
   * - ``stableArgsort``, ``stableArgsortAll``, ``stableArgsortAlong``
     - Stable argsort.

Every family has an explicit executor overload and an overload that resolves ``alpaka::onHost::defaultExecutor`` for
the queue device. The short names take a one-dimensional view. The ``*All`` names sort the logical row-major element
sequence of any rank greater than zero. The ``*Along`` names take ``alpaka::sort::Axis<AxisIndex>`` and sort every
independent slice along that axis; axis indices are zero based and the last axis is the fastest row-major dimension.
``alpaka::sort::DefaultIndex`` is the recommended index type alias.

Comparators are ``alpaka::sort::Less`` (default), ``alpaka::sort::Greater`` and custom copy-constructible
comparators invocable as ``compare(key_a, key_b) const`` and marked ``ALPAKA_FN_HOST_ACC`` for device backends.

Backend and executor support
----------------------------

The backend is selected from the executor tag and the queue API. Availability is resolved at compile time from the
CMake options and the vendor headers of the enabled libraries.

.. list-table:: Queue, executor and backend
   :header-rows: 1
   :widths: 20 22 26 32

   * - Queue API and device
     - Executor
     - Backend
     - Build options
   * - Host
     - ``alpaka::exec::cpuSerial``
     - C++ standard library
     - none
   * - Host
     - ``alpaka::exec::cpuOmpBlocks``
     - Thrust OpenMP policy
     - ``alpaka_DEP_OMP=ON``, ``alpakaV_DEP_THRUST=ON``
   * - Host
     - ``alpaka::exec::cpuTbbBlocks``
     - Thrust TBB policy
     - ``alpaka_DEP_TBB=ON``, ``alpakaV_DEP_THRUST=ON``
   * - Cuda, ``NvidiaGpu``
     - ``alpaka::exec::gpuCuda``
     - CUDA Thrust on the queue stream
     - ``alpaka_DEP_CUDA=ON``, ``alpakaV_DEP_THRUST=ON``
   * - Hip, ``AmdGpu``
     - ``alpaka::exec::gpuHip``
     - rocThrust on the queue stream
     - ``alpaka_DEP_HIP=ON``, ``alpakaV_DEP_ROCTHRUST=ON``
   * - OneApi, ``Cpu`` or ``IntelGpu``
     - ``alpaka::exec::oneApi``
     - oneDPL device policy from the alpaka queue's native handle
     - ``alpaka_DEP_ONEAPI=ON``, ``alpakaV_DEP_ONEDPL=ON``

``alpakaV_DEP_THRUST`` defaults to ``ON``, ``alpakaV_DEP_ROCTHRUST`` and ``alpakaV_DEP_ONEDPL`` default to ``OFF``.
The serial host backend needs no vendor library. Thrust provides the host OpenMP/TBB and CUDA backends; the Thrust
CMake package is optional, and the CUDA Toolkit ships the Thrust headers. On the host, a TBB Thrust target is
selected when ``alpaka_DEP_TBB=ON`` without CUDA; otherwise OpenMP is used when ``alpaka_DEP_OMP=ON``. A mixed CUDA
and OpenMP build configures one Thrust target with the CUDA device system, so host OpenMP sorting calls must be
compiled in a CUDA translation unit.

When the executor's backend is compiled out, the call throws ``std::invalid_argument`` naming the options to enable
before any work is enqueued. The module never falls back to serial execution.

Validation and errors
---------------------

Validation runs on the caller thread before any allocation or enqueue. Errors are ``std::invalid_argument`` messages
prefixed with ``alpaka::sort: <operation>:``. The checks cover:

- zero-dimensional views and out-of-range ``Axis<Index>``;
- paired rank and shape mismatches on every axis, including empty shapes;
- negative, non-element-multiple, zero and broadcast pitches, and overlapping or self-overlapping layouts;
- element count, slice count, pitch arithmetic, byte span and address wrap overflow;
- null storage for a non-empty view, misaligned data pointers and insufficient index type width, computed from the
  whole count or from the slice length for ``*Along``;
- memory overlap between keys and values or between keys and indices;
- views whose API metadata does not match the queue API, or views without API metadata such as a raw
  ``alpaka::MdSpan`` that was not created with ``alpaka::makeView``.

Compile-time contracts reject const output views and const indices, bool or non-integral indices,
non-trivially-copyable element types, non-copyable or non-invocable comparators, unsupported executor and queue API
combinations, and multidimensional views passed to the one-dimensional short names.

A valid empty input, and a length-one sort or key/value sort, is a no-op. A length-one argsort writes index zero
into every logical output position. Both still run the backend availability check. ``argsort`` never modifies keys.

NaN precondition
----------------

``alpaka::sort::Less`` and ``alpaka::sort::Greater`` require inputs without NaN values for floating-point element
types. IEEE NaN compares false against every value, which breaks the strict weak ordering required by every vendor
sort. Use a NaN-aware custom comparator when NaNs can occur. Signed zeros compare equivalent under the default
comparators, and stable operations keep their original order on every backend. The tutorial defines a device-callable
NaN-last comparator that treats all NaNs as equivalent and sorts them after every numeric value:

.. literalinclude:: ../../../doc/code/tutorial_sort.cpp
   :language: C++
   :start-after: //! [sort-tutorial-nan-last-comparator]
   :end-before: //! [sort-tutorial-nan-last-comparator]

.. code-block:: cpp

   alpaka::sort::onHost::sort(queue, exec, keys, NaNLastLess{});

Layout and padding
------------------

Views follow alpaka's row-major layout, so the last axis has the element pitch. Row, plane and batch pitches may
carry padding and may differ between the keys and values of a pair. Padding bytes and storage outside the logical
extents are never written by sorting operations. Singleton and zero-extent axes impose no pitch requirement and are
canonicalized to zero stride. Padded or strided operands are gathered into workspace storage, sorted, and scattered
back when the backend does not operate on view iterators directly.

Workspace and queue ordering
----------------------------

Every call owns its temporary workspace and there is no global scratch buffer. Workspaces are allocated with
``alpaka::onHost::allocDeferred`` on host, CUDA and oneAPI queues and with the synchronous device allocator on HIP,
then released by a deferred ``keepAlive`` marker queued after the sorting work on the same queue.

Operands and workspaces must stay alive until the queue operation completes. The wrapper captures descriptors, the
comparator by value and the workspace copies into the enqueued task. Do not pass a comparator with dangling
references.

Operations enqueued on the same alpaka queue are ordered. A typical sequence enqueues a fill or memcpy, the sort
call, a consumer copy or kernel, and one ``alpaka::onHost::wait(queue)``. Do not read the result buffer before the
wait on a nonblocking queue. CUDA and HIP use the queue's native stream. The oneAPI backend relies on alpaka's
in-order queue semantics; out-of-order queues are not supported.

On OneApi, the gather, scatter and index initialization kernels are regular alpaka kernels launched on the alpaka
queue. The only vendor interop is the oneDPL device policy built from the alpaka queue's native handle. OneDPL
algorithms and the alpaka packing kernels run on the same in-order queue.

Known limitations
-----------------

- The HIP workspace allocator uses synchronous device allocation because ``hipMallocAsync`` and managed memory were
  unavailable on the validated ROCm 7.2.0 gfx1100 platform. Release is still deferred through ``keepAlive`` after
  the sorting work.
- oneDPL custom iterators are disabled. Padded and strided oneDPL operations pack automatically.
- A single binary cannot combine NVIDIA Thrust and rocThrust because the vendor headers and device systems conflict.
  Build CUDA and HIP in separate configurations.
- Paired-operand overlap validation compares bounding byte intervals. Disjoint interleaved key/value or key/index
  views, for example elements alternating between two arrays, are conservatively rejected.
- Double-precision (``double``) sorting requires device fp64 support; on SYCL this is ``sycl::aspect::fp64``. Intel
  Arc GPUs need fp64 emulation via the environment variables ``IGC_EnableDPEmulation=1 OverrideDefaultFP64Settings=1``
  (or ``NEO_FP64_EMULATION=1``). With IGC 2.43.9, emulated double comparisons can be miscompiled unless device code
  is built at ``-O0``.

Example
-------

.. literalinclude:: ../../../doc/code/tutorial_sort.cpp
   :language: C++
   :start-after: //! [sort-tutorial-example]
   :end-before: //! [sort-tutorial-example]
