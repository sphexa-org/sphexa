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

__global__ void stablePartitionKernel(const uint8_t* ptype, LocalIndex n, LocalIndex nFluid,
                                      const unsigned* nonFluidScan, LocalIndex* ordering, LocalIndex* orderingInv)
{
    LocalIndex tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n)
    {
        LocalIndex dest = (ptype[tid] == 0) ? tid - nonFluidScan[tid] : nFluid + nonFluidScan[tid];
        if (dest < n)
        {
            ordering[dest]   = tid;
            orderingInv[tid] = dest;
        }
    }
}

void stablePartition(cstone::execution::Gpu exec, const uint8_t* ptype, LocalIndex n, LocalIndex nFluid,
                     LocalIndex* ordering, LocalIndex* orderingInv, unsigned* workspace)
{
    if (nFluid > n) { throw std::runtime_error("stablePartition: nFluid not in [0, n]\n"); }
    if (n == 0) { return; }

    assert(ptype && ordering && orderingInv && workspace);

    int numThreads = 256;
    int numBlocks  = cstone::iceil(n, numThreads);

    nonFluidFlagsKernel<<<numBlocks, numThreads, 0, exec>>>(ptype, n, workspace);
    cstone::exclusiveScan(exec, workspace, workspace + n, workspace, unsigned(0));

    stablePartitionKernel<<<numBlocks, numThreads, 0, exec>>>(ptype, n, nFluid, workspace, ordering, orderingInv);
}

__global__ void fluidLeafCountsKernel(const LocalIndex* layout, TreeNodeIndex numLeafNodes, const uint8_t* ptype,
                                      unsigned* counts)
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

template<class AccVector, class HostVector>
void computeFluidLayout(cstone::execution::Gpu exec, std::span<const LocalIndex> layout, const uint8_t* ptype,
                        AccVector& fluidLayoutAcc, HostVector& fluidLayoutHost, double growthRate)
{
    TreeNodeIndex numLeafNodes = TreeNodeIndex(layout.size()) - 1;
    assert(!layout.empty());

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

template void computeFluidLayout(cstone::execution::Gpu, std::span<const LocalIndex>, const uint8_t*,
                                 DeviceVector<LocalIndex>&, std::vector<LocalIndex>&, double);

} // namespace sph
