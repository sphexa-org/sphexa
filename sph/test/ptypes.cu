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

/*! @file @brief GPU tests for the fused stable partition and the fluid leaf layout helper
 */

#include <random>
#include <stdexcept>
#include <vector>

#include "gtest/gtest.h"

#include "cstone/cuda/stream_holder.cuh"
#include "cstone/primitives/primitives_gpu.h"
#include "sph/ptypes.hpp"
#include "sph/ptypes_gpu.hpp"

#include "ptypes_checks.hpp"

using namespace cstone;
using namespace sph;

namespace
{

//! @brief gathering with the ordering (resident on device) must place the fluid elements at [0:nFluid)
//!        in original order
void checkGpuGather(execution::Gpu exec, const std::vector<uint8_t>& ptype, const std::vector<LocalIndex>& ordering,
                    LocalIndex nFluid)
{
    LocalIndex          n = LocalIndex(ptype.size());
    std::vector<double> src(n);
    for (LocalIndex i = 0; i < n; ++i)
    {
        src[i] = 0.5 * i;
    }

    DeviceVector<double>     d_src      = src;
    DeviceVector<double>     d_dst      = std::vector<double>(n, 0.0);
    DeviceVector<LocalIndex> d_ordering = ordering;
    gather(exec, std::span<const LocalIndex>(rawPtr(d_ordering), n), rawPtr(d_src), rawPtr(d_dst));
    syncGpu(exec);

    checkGatherResult(ptype, src, toHost(d_dst), ordering, nFluid);
}

void checkGpuPartition(const std::vector<uint8_t>& ptype, LocalIndex nFluid)
{
    StreamHolder stream;
    auto         exec = stream.exec();

    LocalIndex               n           = LocalIndex(ptype.size());
    DeviceVector<uint8_t>    d_ptype     = ptype;
    DeviceVector<LocalIndex> d_ordering  = std::vector<LocalIndex>(n, LocalIndex(-1));
    DeviceVector<LocalIndex> d_orderInv  = std::vector<LocalIndex>(n, LocalIndex(-1));
    DeviceVector<unsigned>   d_workspace = std::vector<unsigned>(n, 0u);

    stablePartition(exec, rawPtr(d_ptype), n, nFluid, rawPtr(d_ordering), rawPtr(d_orderInv), rawPtr(d_workspace));
    syncGpu(exec);

    std::vector<LocalIndex> ordering    = toHost(d_ordering);
    std::vector<LocalIndex> orderingInv = toHost(d_orderInv);

    checkPermutations(ptype, ordering, orderingInv, nFluid);
    checkStability(ptype, ordering, nFluid);
    checkGpuGather(exec, ptype, ordering, nFluid);
}

//! @brief an invalid nFluid (out of [0, n]) must throw instead of writing out of bounds
void expectGpuPartitionThrows(const std::vector<uint8_t>& ptype, LocalIndex nFluid)
{
    StreamHolder stream;
    auto         exec = stream.exec();

    LocalIndex               n           = LocalIndex(ptype.size());
    DeviceVector<uint8_t>    d_ptype     = ptype;
    DeviceVector<LocalIndex> d_ordering  = std::vector<LocalIndex>(n, LocalIndex(-1));
    DeviceVector<LocalIndex> d_orderInv  = std::vector<LocalIndex>(n, LocalIndex(-1));
    DeviceVector<unsigned>   d_workspace = std::vector<unsigned>(n, 0u);

    EXPECT_THROW(
        stablePartition(exec, rawPtr(d_ptype), n, nFluid, rawPtr(d_ordering), rawPtr(d_orderInv), rawPtr(d_workspace)),
        std::runtime_error);
    syncGpu(exec); // make sure no failed launch is left pending for the test teardown
}

} // namespace

TEST(StablePartitionGpu, edgeCases)
{
    checkGpuPartition({0, 0, 0}, 3);          // all fluid
    checkGpuPartition({1, 2, 3}, 0);          // all non-fluid
    checkGpuPartition({1, 1, 0, 1}, 1);       // single fluid
    checkGpuPartition({0, 1, 0, 1, 0, 1}, 3); // alternating
}

TEST(StablePartitionGpu, randomized)
{
    std::mt19937 gen(42);

    // n grows up to 1024, i.e. up to four 256-thread blocks: exercises the multi-block launch path
    for (int rep = 0; rep < 32; ++rep)
    {
        LocalIndex           n = LocalIndex(1 + rep * 33);
        std::vector<uint8_t> ptype;
        LocalIndex           nFluid = randomFlags(gen, n, ptype);
        checkGpuPartition(ptype, nFluid);
    }
}

//! @brief sizes around the 256-thread block size: the last (possibly partial) block must neither be
//!        skipped nor write past n, for split points on either side of the block boundary
TEST(StablePartitionGpu, blockBoundaries)
{
    for (LocalIndex n : {255, 256, 257, 1024})
    {
        unsigned             seed = unsigned(n); // deterministic seed per size
        std::mt19937         gen(seed);
        std::vector<uint8_t> ptype;
        LocalIndex           nFluid = randomFlags(gen, n, ptype);
        checkGpuPartition(ptype, nFluid);

        checkGpuPartition(std::vector<uint8_t>(n, 0), n); // all fluid

        std::vector<uint8_t> lastFluid(n, 1); // single fluid element in the final block
        lastFluid.back() = 0;
        checkGpuPartition(lastFluid, 1);
    }
}

TEST(StablePartitionGpu, invalidFluidCountThrows)
{
    expectGpuPartitionThrows({0, 1}, LocalIndex(-1)); // negative nFluid, wraps to a value > n
    expectGpuPartitionThrows({0, 1}, 3);              // nFluid > n
    expectGpuPartitionThrows({}, 1);                  // n == 0, nFluid > n
}

#ifndef NDEBUG
//! @brief the nFluid-vs-ptype consistency check is only compiled in debug builds
TEST(StablePartitionGpu, inconsistentFluidCountThrows)
{
    expectGpuPartitionThrows({0, 1, 0, 1}, 1); // nFluid too small, true fluid count is 2
    expectGpuPartitionThrows({0, 1, 0, 1}, 3); // nFluid too large, would write beyond n
    expectGpuPartitionThrows({1, 2, 3}, 1);    // all non-fluid, nFluid too large
    expectGpuPartitionThrows({0, 0, 0}, 2);    // all fluid, nFluid too small
}
#endif

//! @brief n == 0 is a no-op and accepts null buffers: empty DeviceVectors hand out null pointers, so an
//!        empty rank must not throw in the per-step partition
TEST(StablePartitionGpu, zeroLengthIsNoOp)
{
    StreamHolder stream;
    auto         exec = stream.exec();

    EXPECT_NO_THROW(stablePartition(exec, nullptr, 0, 0, nullptr, nullptr, nullptr));
}

TEST(FluidLayoutGpu, bruteForce)
{
    StreamHolder stream;
    auto         exec = stream.exec();

    std::vector<LocalIndex> layout{0, 4, 4, 7, 12, 15};
    std::vector<uint8_t>    ptype{0, 2, 0, 0, 1, 0, 0, 3, 0, 0, 0, 1, 0, 0, 5};

    DeviceVector<LocalIndex> d_layout = layout;
    DeviceVector<uint8_t>    d_ptype  = ptype;

    DeviceVector<LocalIndex> fluidLayoutAcc;
    std::vector<LocalIndex>  fluidLayoutHost;
    computeFluidLayout(exec, std::span<const LocalIndex>(rawPtr(d_layout), d_layout.size()), rawPtr(d_ptype),
                       fluidLayoutAcc, fluidLayoutHost, 1.0);

    std::vector<LocalIndex> ref{0, 3, 3, 5, 8, 10};
    EXPECT_EQ(fluidLayoutHost, ref);
    EXPECT_EQ(toHost(fluidLayoutAcc), ref);
    EXPECT_EQ(fluidLayoutHost.back(), 10); // nFluid < bufSize padding case
    EXPECT_EQ(fluidLayoutHost[1], fluidLayoutHost[2]);
}

TEST(FluidLayoutGpu, allFluidEqualsLayout)
{
    StreamHolder stream;
    auto         exec = stream.exec();

    std::vector<LocalIndex> layout{0, 2, 5, 5, 9};
    std::vector<uint8_t>    ptype(9, 0);

    DeviceVector<LocalIndex> d_layout = layout;
    DeviceVector<uint8_t>    d_ptype  = ptype;

    DeviceVector<LocalIndex> fluidLayoutAcc;
    std::vector<LocalIndex>  fluidLayoutHost;
    computeFluidLayout(exec, std::span<const LocalIndex>(rawPtr(d_layout), d_layout.size()), rawPtr(d_ptype),
                       fluidLayoutAcc, fluidLayoutHost, 1.0);

    EXPECT_EQ(fluidLayoutHost, layout);
    EXPECT_EQ(toHost(fluidLayoutAcc), layout);
}
