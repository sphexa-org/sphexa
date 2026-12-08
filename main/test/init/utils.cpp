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
 * @brief Unit tests for the non-fluid fraction marking of initial conditions
 *
 * @author Sebastian Keller <sebastian.f.keller@gmail.com>
 */

#include <cmath>
#include <limits>
#include <stdexcept>

#include "gtest/gtest.h"

#include "sph/particles_data.hpp"

#include "init/utils.hpp"

using namespace sphexa;

namespace
{

template<class Dataset>
void setupIdsAndHs(Dataset& d, size_t numParticles)
{
    for (size_t i = 0; i < numParticles; ++i)
    {
        d.id[i] = i;
        d.h[i]  = 0.1;
    }
}

} // namespace

TEST(NonFluidFraction, throwsWithoutPtype)
{
    using Dataset = ParticlesData<cstone::execution::Cpu>;

    //! @brief ptype is not allocated for propagators other than ve-pt, marking must not write out of bounds
    Dataset d;
    d.setConserved("x", "y", "z", "h", "m", "id");
    d.setDependent("keys");
    d.resize(10);
    setupIdsAndHs(d, 10);

    EXPECT_TRUE(d.ptype.empty());
    EXPECT_THROW(markNonFluidFraction(d, 0.2), std::runtime_error);
}

TEST(NonFluidFraction, marksEveryStride)
{
    using Dataset = ParticlesData<cstone::execution::Cpu>;

    Dataset d;
    d.setConserved("x", "y", "z", "h", "m", "id", "ptype");
    d.setDependent("keys");
    d.resize(16);
    setupIdsAndHs(d, 16);

    //! @brief the check in sphexa.cpp rejects --nonfluid-frac unless the propagator allocates ptype
    EXPECT_TRUE(d.isAllocated("ptype"));

    //! @brief frac = 0.25 -> stride 4, i.e. every 4th id is marked non-fluid
    markNonFluidFraction(d, 0.25);

    EXPECT_EQ(d.ptype.size(), 16);
    for (size_t i = 0; i < 16; ++i)
    {
        EXPECT_EQ(d.ptype[i], (i % 4 == 0) ? 1 : 0) << "particle " << i;
    }
}

TEST(NonFluidFraction, throwsOnPartialPtype)
{
    using Dataset = ParticlesData<cstone::execution::Cpu>;

    //! @brief a partly resized ptype (fewer entries than particles) must be rejected: the host copies below
    //! would otherwise run off the end of the ptype allocation
    Dataset d;
    d.setConserved("x", "y", "z", "h", "m", "id", "ptype");
    d.setDependent("keys");
    d.resize(10);
    setupIdsAndHs(d, 10);

    ASSERT_EQ(d.ptype.size(), d.id.size());
    d.ptype.resize(5);
    EXPECT_THROW(markNonFluidFraction(d, 0.2), std::runtime_error);
}

//! @brief NaN fails the `frac < 0 || frac > 1` comparisons and would reach 1.0/frac -> uint64
TEST(NonFluidFraction, rejectsNaNFraction)
{
    using Dataset = ParticlesData<cstone::execution::Cpu>;

    Dataset d;
    d.setConserved("x", "y", "z", "h", "m", "id", "ptype");
    d.setDependent("keys");
    d.resize(4);
    setupIdsAndHs(d, 4);

    const auto nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(markNonFluidFraction(d, nan), std::runtime_error);
}

TEST(NonFluidFraction, emptyRankWithPtype)
{
    using Dataset = ParticlesData<cstone::execution::Cpu>;

    //! @brief a valid ve-pt rank can own zero particles (e.g. after removal); its ptype is allocated but
    //! zero-length, which must not be mistaken for an unallocated field
    Dataset d;
    d.setConserved("x", "y", "z", "h", "m", "id", "ptype");
    d.setDependent("keys");
    d.resize(0);

    EXPECT_TRUE(d.isAllocated("ptype"));
    EXPECT_TRUE(d.ptype.empty());
    EXPECT_NO_THROW(markNonFluidFraction(d, 0.25));
}

