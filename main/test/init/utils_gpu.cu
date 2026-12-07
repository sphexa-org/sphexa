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
 * @brief GPU versions of the non-fluid fraction marking tests
 *
 * The CPU variants live in utils.cpp. On the GPU dataset, markNonFluidFraction and hasNonFluidParticles
 * take the D2H/H2D copy path instead of std::copy, which is what these tests exercise.
 */

#include <stdexcept>
#include <vector>

#include "gtest/gtest.h"

#include "cstone/cuda/cuda_utils.cuh"
#include "sph/particles_data.hpp"

#include "init/utils.hpp"

using namespace sphexa;

namespace
{

using GpuDataset = ParticlesData<cstone::execution::Gpu>;

template<class Dataset>
void setupIdsAndHs(Dataset& d, size_t numParticles)
{
    std::vector<uint64_t>                  ids(numParticles);
    std::vector<typename Dataset::HydroType> hs(numParticles, 0.1);
    for (size_t i = 0; i < numParticles; ++i)
    {
        ids[i] = i;
    }
    d.id = ids;
    d.h  = hs;
}

} // namespace

TEST(NonFluidFractionGpu, throwsWithoutPtype)
{
    //! @brief ptype is not allocated for propagators other than ve-pt, marking must not read/write out of bounds
    GpuDataset d;
    d.setConserved("x", "y", "z", "h", "m", "id");
    d.setDependent("keys");
    d.resize(10);
    setupIdsAndHs(d, 10);

    EXPECT_TRUE(d.ptype.empty());
    EXPECT_THROW(markNonFluidFraction(d, 0.2), std::runtime_error);
}

TEST(NonFluidFractionGpu, marksEveryStride)
{
    GpuDataset d;
    d.setConserved("x", "y", "z", "h", "m", "id", "ptype");
    d.setDependent("keys");
    d.resize(16);
    //! @brief DeviceVector does not zero freshly allocated memory (noinit allocator); an IC zero-fills
    //! ptype before marking, so mirror that here instead of asserting on uninitialized device memory
    d.ptype = std::vector<uint8_t>(16, 0);
    setupIdsAndHs(d, 16);

    //! @brief frac = 0.25 -> stride 4, i.e. every 4th id is marked non-fluid
    markNonFluidFraction(d, 0.25);

    auto ptype = cstone::toHost(d.ptype);
    EXPECT_EQ(ptype.size(), 16);
    for (size_t i = 0; i < ptype.size(); ++i)
    {
        EXPECT_EQ(ptype[i], (i % 4 == 0) ? 1 : 0) << "particle " << i;
    }
}

TEST(NonFluidFractionGpu, emptyRankWithPtype)
{
    //! @brief an allocated but zero-length ptype (rank without particles) must not be mistaken for unallocated
    GpuDataset d;
    d.setConserved("x", "y", "z", "h", "m", "id", "ptype");
    d.setDependent("keys");
    d.resize(0);

    EXPECT_TRUE(d.isAllocated("ptype"));
    EXPECT_TRUE(d.ptype.empty());
    EXPECT_NO_THROW(markNonFluidFraction(d, 0.25));
}

TEST(HasNonFluidParticlesGpu, unallocatedPtype)
{
    GpuDataset d;
    d.setConserved("x", "y", "z", "h", "m", "id");
    d.setDependent("keys");
    d.resize(8);

    EXPECT_FALSE(d.isAllocated("ptype"));
    EXPECT_FALSE(hasNonFluidParticles(d));
}

TEST(HasNonFluidParticlesGpu, allFluid)
{
    GpuDataset d;
    d.setConserved("x", "y", "z", "h", "m", "id", "ptype");
    d.setDependent("keys");
    d.resize(8);
    d.ptype = std::vector<uint8_t>(8, 0);

    EXPECT_TRUE(d.isAllocated("ptype"));
    EXPECT_FALSE(hasNonFluidParticles(d));
}

TEST(HasNonFluidParticlesGpu, nonFluidPresent)
{
    GpuDataset d;
    d.setConserved("x", "y", "z", "h", "m", "id", "ptype");
    d.setDependent("keys");
    d.resize(8);

    std::vector<uint8_t> ptype(8, 0);
    ptype[5] = 1;
    d.ptype  = ptype;

    //! @brief a single marked particle indicates ptype restored from a dump
    EXPECT_TRUE(hasNonFluidParticles(d));
}

TEST(HasNonFluidParticlesGpu, emptyRank)
{
    GpuDataset d;
    d.setConserved("x", "y", "z", "h", "m", "id", "ptype");
    d.setDependent("keys");
    d.resize(0);

    EXPECT_TRUE(d.isAllocated("ptype"));
    EXPECT_FALSE(hasNonFluidParticles(d));
}
