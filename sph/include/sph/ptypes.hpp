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
 * @brief Stable partition and per-leaf layout of SPH particle types
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>

#include "cstone/execution.hpp"
#include "cstone/tree/definitions.h"
#include "cstone/util/reallocate.hpp"

#include "sph/ptypes_gpu.hpp"

namespace sph
{

using cstone::LocalIndex;
using cstone::TreeNodeIndex;

/*! @brief stable partition of [0:n) into fluid (ptype == 0) and non-fluid (ptype != 0) elements
 *
 * Writes both permutations of the partition in a single pass:
 *   - @p ordering[j] is the source index of the j-th element in the partitioned order
 *     (fluid elements compacted to [0:nFluid) in their original order, non-fluid elements
 *     appended at [nFluid:n) in their original order)
 *   - @p orderingInv[i] is the destination of element i, i.e. orderingInv[ordering[j]] == j
 *
 * @param[in]  ptype        element type flags, 0 = fluid, non-zero = non-fluid
 * @param[in]  n            number of elements, including halos
 * @param[in]  nFluid       number of fluid elements, i.e. the number of ptype == 0 elements in [0:n)
 * @param[out] ordering     destination ordering, length n
 * @param[out] orderingInv  inverse of @p ordering, length n
 * @param[-]   workspace    scratch of length >= n, only used by the GPU path
 */
inline void stablePartition(cstone::execution::Cpu,
                            const uint8_t* ptype,
                            LocalIndex n,
                            LocalIndex nFluid,
                            LocalIndex* ordering,
                            LocalIndex* orderingInv,
                            unsigned* /*workspace*/)
{
    // LocalIndex is unsigned, so a negative nFluid arrives as a huge value and is rejected here as well.
    // The cheap host-side checks (range, pointers) are release-active on both CPU and GPU; the exact
    // nFluid-vs-ptype count is debug-only on both (the GPU needs a device-to-host reduction for it).
    if (nFluid > n) { throw std::runtime_error("stablePartition: nFluid not in [0, n]\n"); }

    // n == 0 is a well-defined no-op: callers legitimately pass null buffers for empty device vectors
    if (n == 0) { return; }

    if (ptype == nullptr || ordering == nullptr || orderingInv == nullptr)
    {
        throw std::runtime_error("stablePartition: null buffer argument\n");
    }

#ifndef NDEBUG
    if (nFluid != LocalIndex(std::count(ptype, ptype + n, uint8_t(0))))
    {
        throw std::runtime_error("stablePartition: nFluid inconsistent with ptype\n");
    }
#endif

    LocalIndex fluidCount = 0, nonFluidCount = 0;
    for (LocalIndex i = 0; i < n; ++i)
    {
        LocalIndex dest = (ptype[i] == 0) ? fluidCount++ : nFluid + nonFluidCount++;
        // Mirror the GPU kernel: with an inconsistent nFluid in a release build, dropping out-of-range
        // destinations keeps the write from corrupting memory, but it cannot yield a valid permutation:
        // in-range destinations can still be duplicated and ordering_ slots can stay unset, and the
        // subsequent gathers would use them as source indices. Callers must pass the exact fluid count.
        if (dest < n)
        {
            ordering[dest]   = i;
            orderingInv[i]   = dest;
        }
    }
}

/*! @brief compute the fluid particle offset of each focus-tree leaf
 *
 * Per-leaf count of elements with ptype == 0 over the leaf ranges [layout[i]:layout[i+1]) followed by
 * an exclusive scan, such that fluidLayout[i] is the number of fluid particles in all leaves before leaf i
 * and fluidLayout.back() is the total number of fluid particles in the buffer.
 *
 * @param[in]    exec             execution policy
 * @param[in]    layout           particle offsets per leaf cell, length numLeafNodes + 1
 * @param[in]    ptype            element type flags over the full particle buffer, 0 = fluid
 * @param[out]   fluidLayoutAcc   leaf fluid offsets in the memory space of @p exec, reallocated to
 *                                numLeafNodes + 1 on every call
 * @param[out]   fluidLayoutHost  host copy of @p fluidLayoutAcc, reallocated to numLeafNodes + 1 on every call
 * @param[in]    growthRate       buffer growth rate used for (re)allocation
 */
template<class AccVector, class HostVector>
void computeFluidLayout(cstone::execution::Cpu,
                        std::span<const LocalIndex> layout,
                        const uint8_t* ptype,
                        AccVector& fluidLayoutAcc,
                        HostVector& fluidLayoutHost,
                        double growthRate)
{
    TreeNodeIndex numLeafNodes = TreeNodeIndex(layout.size()) - 1;
    //! release-active guard: an empty layout has no leaf nodes, and the loop below would write
    //! fluidLayoutHost[-1]. The GPU variant would otherwise launch a zero-block kernel
    //! (cudaErrorInvalidConfiguration), i.e. the two backends would fail differently.
    //! layout.size() == 1 (zero leaves) stays valid and yields a single fluid offset 0.
    if (layout.empty()) { throw std::runtime_error("computeFluidLayout: empty layout\n"); }

    reallocate(fluidLayoutHost, numLeafNodes + 1, growthRate);
    reallocate(fluidLayoutAcc, numLeafNodes + 1, growthRate);

    LocalIndex fluidCount = 0;
    for (TreeNodeIndex i = 0; i < numLeafNodes; ++i)
    {
        fluidLayoutHost[i] = fluidCount;
        for (LocalIndex j = layout[i]; j < layout[i + 1]; ++j)
        {
            if (ptype[j] == 0) { ++fluidCount; }
        }
    }
    fluidLayoutHost[numLeafNodes] = fluidCount;

    std::copy(fluidLayoutHost.begin(), fluidLayoutHost.end(), fluidLayoutAcc.begin());
}

} // namespace sph
