/*
 * MIT License
 *
 * Copyright (c) 2024 CSCS, ETH Zurich
 *               2024 University of Basel
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

/*! @file
 * @brief Stable partition and per-leaf layout of SPH particle types on the GPU
 */

#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "cstone/primitives/math.hpp"
#include "cstone/primitives/primitives_gpu.h"

#include "sph/ptypes_gpu.hpp"

namespace sph
{

using cstone::DeviceVector;
using cstone::LocalIndex;
using cstone::TreeNodeIndex;

__global__ void nonFluidFlagsKernel(const uint8_t* ptype, LocalIndex n, unsigned* flags)
{
    LocalIndex tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) { flags[tid] = (ptype[tid] != 0); }
}

__global__ void stablePartitionKernel(const uint8_t* ptype,
                                      LocalIndex n,
                                      LocalIndex nFluid,
                                      const unsigned* nonFluidScan,
                                      LocalIndex* ordering,
                                      LocalIndex* orderingInv)
{
    LocalIndex tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n)
    {
        LocalIndex dest = (ptype[tid] == 0) ? tid - nonFluidScan[tid] : nFluid + nonFluidScan[tid];
        // nFluid is only checked for nFluid <= n on the host (the exact count is debug-only). Dropping an
        // out-of-range destination prevents memory corruption, but it cannot yield a valid permutation:
        // in-range destinations can still be duplicated and some ordering slots stay unset. Callers must
        // pass the exact fluid count for a valid permutation.
        if (dest < n)
        {
            ordering[dest]   = tid;
            orderingInv[tid] = dest;
        }
    }
}

void stablePartition(cstone::execution::Gpu exec,
                     const uint8_t* ptype,
                     LocalIndex n,
                     LocalIndex nFluid,
                     LocalIndex* ordering,
                     LocalIndex* orderingInv,
                     unsigned* workspace)
{
    // LocalIndex is unsigned, therefore a negative nFluid arrives as a huge value and is caught here as well.
    // This host-side check only rejects nFluid > n; without a device-to-host reduction it cannot verify that
    // nFluid matches the number of fluid elements in ptype, which is what the debug-only check below does.
    // Callers must therefore pass the exact fluid count, as produced by computeFluidLayout from the same ptype.
    // The kernel additionally drops out-of-range destinations, so an inconsistent nFluid cannot corrupt memory
    // in release builds, but it cannot produce a valid partition either.
    if (nFluid > n) { throw std::runtime_error("stablePartition: nFluid not in [0, n]\n"); }

    //! @brief n == 0 is a well-defined no-op: there is nothing to partition and callers legitimately pass null
    //! buffers here (e.g. the raw pointers of empty device vectors)
    if (n == 0) { return; }

    if (ptype == nullptr || ordering == nullptr || orderingInv == nullptr || workspace == nullptr)
    {
        throw std::runtime_error("stablePartition: null buffer argument\n");
    }

    int numThreads = 256;
    int numBlocks  = cstone::iceil(n, numThreads);

    nonFluidFlagsKernel<<<numBlocks, numThreads, 0, exec>>>(ptype, n, workspace);
    cstone::exclusiveScan(exec, workspace, workspace + n, workspace, unsigned(0));

#ifndef NDEBUG
    /* Debug-only check of nFluid against the true non-fluid count in [0:n). With an exclusive scan,
     * workspace[n-1] counts the non-fluid elements before the last element, so
     * nonFluidTotal = workspace[n-1] + (ptype[n-1] != 0). The two small device-to-host copies (4 bytes + 1 byte)
     * plus the stream sync needed to read them back drain the pipeline, which is why this is not in release.
     */
    {
        unsigned lastNonFluidScan;
        uint8_t  lastPtype;
        cstone::memcpyD2HAsync(exec, workspace + n - 1, 1, &lastNonFluidScan);
        cstone::memcpyD2HAsync(exec, ptype + n - 1, 1, &lastPtype);
        cstone::syncGpu(exec);

        LocalIndex nonFluidTotal = LocalIndex(lastNonFluidScan) + (lastPtype != 0);
        if (nFluid != n - nonFluidTotal)
        {
            throw std::runtime_error("stablePartition: nFluid inconsistent with ptype\n");
        }
    }
#endif

    stablePartitionKernel<<<numBlocks, numThreads, 0, exec>>>(ptype, n, nFluid, workspace, ordering, orderingInv);
}

__global__ void
fluidLeafCountsKernel(const LocalIndex* layout, TreeNodeIndex numLeafNodes, const uint8_t* ptype, unsigned* counts)
{
    TreeNodeIndex tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < numLeafNodes)
    {
        unsigned count = 0;
        for (LocalIndex i = layout[tid]; i < layout[tid + 1]; ++i)
        {
            if (ptype[i] == 0) { ++count; }
        }
        counts[tid] = count;
    }
    else if (tid == numLeafNodes) { counts[numLeafNodes] = 0; }
}

//! @brief computeFluidLayout for GPU buffers, see the CPU version in ptypes.hpp for the contract
template<class AccVector, class HostVector>
void computeFluidLayout(cstone::execution::Gpu exec,
                        std::span<const LocalIndex> layout,
                        const uint8_t* ptype,
                        AccVector& fluidLayoutAcc,
                        HostVector& fluidLayoutHost,
                        double growthRate)
{
    TreeNodeIndex numLeafNodes = TreeNodeIndex(layout.size()) - 1;
    //! release-active guard, see the CPU variant: an empty layout would launch a zero-block kernel
    //! (cudaErrorInvalidConfiguration) and index fluidLayoutHost[-1]
    if (layout.empty()) { throw std::runtime_error("computeFluidLayout: empty layout\n"); }

    reallocate(fluidLayoutHost, numLeafNodes + 1, growthRate);
    reallocate(fluidLayoutAcc, numLeafNodes + 1, growthRate);

    int numThreads = 256;
    int numBlocks  = cstone::iceil(size_t(numLeafNodes) + 1, numThreads);
    fluidLeafCountsKernel<<<numBlocks, numThreads, 0, exec>>>(layout.data(), numLeafNodes, ptype,
                                                              cstone::rawPtr(fluidLayoutAcc));
    cstone::exclusiveScan(exec, cstone::rawPtr(fluidLayoutAcc), cstone::rawPtr(fluidLayoutAcc) + numLeafNodes + 1,
                          cstone::rawPtr(fluidLayoutAcc), unsigned(0));
    cstone::memcpyD2HAsync(exec, cstone::rawPtr(fluidLayoutAcc), numLeafNodes + 1, fluidLayoutHost.data());
    cstone::syncGpu(exec);
}

template void computeFluidLayout(cstone::execution::Gpu,
                                 std::span<const LocalIndex>,
                                 const uint8_t*,
                                 DeviceVector<LocalIndex>&,
                                 std::vector<LocalIndex>&,
                                 double);

} // namespace sph
