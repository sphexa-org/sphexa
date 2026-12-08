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
 * @brief MPI tests for the collective parts of the non-fluid fraction marking
 */

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <mpi.h>

#include "gtest/gtest.h"

#include "sph/particles_data.hpp"

#include "init/isim_init.hpp"
#include "init/utils.hpp"
#include "sphexa/simulation_data.hpp"

using namespace sphexa;

namespace
{

using CpuDataset = ParticlesData<cstone::execution::Cpu>;
using SimData    = SimulationData<cstone::execution::Cpu>;

//! @brief ISimInitializer with a controllable persisted fraction and restored flag, for the dispatch tests
class FractionTestInit : public ISimInitializer<SimData>
{
public:
    FractionTestInit(double persistedFrac, bool restored)
        : ISimInitializer<SimData>("")
        , restored_(restored)
    {
        if (persistedFrac >= 0) { settings_[nonFluidFracKey] = persistedFrac; }
    }

    const InitSettings& constants() const override { return settings_; }

protected:
    cstone::Box<SimData::RealType> initImpl(int rank, int, size_t, SimData& d, IFileReader*) const override
    {
        auto& h = d.hydro;
        h.setConserved("x", "y", "z", "h", "m", "id", "ptype");
        h.setDependent("keys");
        h.resize(4);
        for (size_t i = 0; i < 4; ++i)
        {
            h.id[i] = uint64_t(rank) * 4 + i;
            h.h[i]  = 0.1;
        }
        std::fill(h.ptype.begin(), h.ptype.end(), uint8_t(0));
        h.ptypeRestoredFromFile = restored_;
        return cstone::Box<SimData::RealType>(0, 1);
    }

private:
    bool        restored_;
    InitSettings settings_;
};

//! @brief a rank-local, all-fluid dataset with numbered ids and unit smoothing length (filled in place)
void setupDataset(CpuDataset& d, size_t localCount, int rank)
{
    d.setConserved("x", "y", "z", "h", "m", "id", "ptype");
    d.setDependent("keys");
    d.resize(localCount);
    for (size_t i = 0; i < localCount; ++i)
    {
        d.id[i] = uint64_t(rank) * localCount + i;
        d.h[i]  = 0.1;
    }
    std::fill(d.ptype.begin(), d.ptype.end(), uint8_t(0));
}

} // namespace

//! @brief the per-rank restored flags are combined with a collective so every rank takes the same branch
TEST(InitUtilsMpi, globalRestoredFlag)
{
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    // only rank 0 reports a restored ptype; every rank must nevertheless see the combined true
    EXPECT_TRUE(globalNonFluidRestored(rank == 0, MPI_COMM_WORLD));

    // all ranks report false -> combined false
    EXPECT_FALSE(globalNonFluidRestored(false, MPI_COMM_WORLD));
}

//! @brief the contiguous path uses the passed communicator and agrees on the global cutoff across ranks
TEST(InitUtilsMpi, contiguousMarking)
{
    int rank = 0, numRanks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);

    const size_t localCount = 4;
    CpuDataset   d;
    setupDataset(d, localCount, rank);

    const double frac = 0.5;
    markNonFluidFraction(d, frac, true, MPI_COMM_WORLD);

    // markCount = round(frac * Ntotal): ids below it are non-fluid, regardless of the owning rank
    const uint64_t total     = uint64_t(localCount) * numRanks;
    const uint64_t markCount = uint64_t(frac * double(total) + 0.5);
    for (size_t i = 0; i < localCount; ++i)
    {
        EXPECT_EQ(d.ptype[i], (d.id[i] < markCount) ? 1 : 0) << "particle " << d.id[i];
    }

    // the number of marked particles is the same global cutoff seen by every rank
    uint64_t localMarked = 0;
    for (auto p : d.ptype)
    {
        localMarked += (p != 0) ? 1 : 0;
    }
    uint64_t globalMarked = 0;
    MPI_Allreduce(&localMarked, &globalMarked, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    EXPECT_EQ(globalMarked, markCount);
}

//! @brief NaN must be rejected before it can reach the stride/integer conversion
TEST(InitUtilsMpi, nanFractionThrows)
{
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    CpuDataset d;
    setupDataset(d, 4, rank);
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(markNonFluidFraction(d, nan, false, MPI_COMM_WORLD), std::runtime_error);
}

//! @brief a non-positive or non-finite smoothing length on a single rank must make *every* rank throw: the
//! invalid-h check is reduced collectively, so the rank owning the bad h cannot throw alone and leave the other
//! ranks behind in a subsequent collective
TEST(InitUtilsMpi, invalidSmoothingLengthThrowsOnAllRanks)
{
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    CpuDataset d;
    setupDataset(d, 4, rank);

    // only rank 0 owns an invalid h, but the reduction turns it into a global failure
    if (rank == 0) { d.h[0] = 0.0; }
    EXPECT_THROW(markNonFluidFraction(d, 0.5, false, MPI_COMM_WORLD), std::runtime_error);

    // same for a non-finite h (catches a signature-blind isfinite/hMin <= 0 check)
    if (rank == 0) { d.h[0] = std::numeric_limits<double>::infinity(); }
    EXPECT_THROW(markNonFluidFraction(d, 0.5, false, MPI_COMM_WORLD), std::runtime_error);
}

//! @brief a fresh IC (no restored ptype) is marked with the CLI fraction, which is what gets persisted
TEST(InitUtilsMpi, applyNonFluidFractionMarks)
{
    int rank = 0, numRanks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);

    SimData simData;
    simData.comm = MPI_COMM_WORLD;

    FractionTestInit init(-1.0, false); // no persisted fraction, not restored
    init.setNonFluidFraction(0.5, false);
    init.init(rank, numRanks, 0, simData, nullptr);

    for (size_t i = 0; i < 4; ++i)
    {
        EXPECT_EQ(simData.hydro.ptype[i], (simData.hydro.id[i] % 2 == 0) ? 1 : 0);
    }
    EXPECT_DOUBLE_EQ(init.nonFluidFractionToPersist(), 0.5);
}

//! @brief a restored dump whose ptype is all-fluid is kept (not re-marked) when the CLI fraction matches
TEST(InitUtilsMpi, applyNonFluidFractionKeepsRestoredAllFluid)
{
    int rank = 0, numRanks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);

    SimData simData;
    simData.comm = MPI_COMM_WORLD;

    FractionTestInit init(0.5, true); // persisted 0.5, ptype restored from the file
    init.setNonFluidFraction(0.5, false);
    init.init(rank, numRanks, 0, simData, nullptr);

    // content heuristic would have re-marked an all-fluid restored ptype; the file-based flag does not
    for (auto p : simData.hydro.ptype)
    {
        EXPECT_EQ(p, 0);
    }
    EXPECT_DOUBLE_EQ(init.nonFluidFractionToPersist(), 0.5);
}

//! @brief a restart whose restored ptype already encodes a fraction > 0.5 must not be rejected just because
//! --nonfluid-contiguous is absent: no classes are marked, so the spread rule's plausibility does not apply
TEST(InitUtilsMpi, applyNonFluidFractionAboveHalfKeepsRestored)
{
    int rank = 0, numRanks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);

    SimData simData;
    simData.comm = MPI_COMM_WORLD;

    FractionTestInit init(0.6, true);        // persisted 0.6, ptype restored from the file
    init.setNonFluidFraction(0.6, false);    // matching CLI fraction, non-contiguous
    EXPECT_NO_THROW(init.init(rank, numRanks, 0, simData, nullptr));

    for (auto p : simData.hydro.ptype)
    {
        EXPECT_EQ(p, 0);
    }
    EXPECT_DOUBLE_EQ(init.nonFluidFractionToPersist(), 0.6);
}

//! @brief changing the fraction on a restored dump is a conflict on every rank
TEST(InitUtilsMpi, applyNonFluidFractionConflict)
{
    int rank = 0, numRanks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);

    SimData simData;
    simData.comm = MPI_COMM_WORLD;

    FractionTestInit init(0.5, true);
    init.setNonFluidFraction(0.2, false);
    EXPECT_THROW(init.init(rank, numRanks, 0, simData, nullptr), std::runtime_error);
}

//! @brief a restored dump with no persisted fraction keeps its classes and persists no fraction
TEST(InitUtilsMpi, applyNonFluidFractionKeepRestoredWithoutPersisted)
{
    int rank = 0, numRanks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);

    SimData simData;
    simData.comm = MPI_COMM_WORLD;

    FractionTestInit init(-1.0, true);
    init.setNonFluidFraction(0.2, false);
    init.init(rank, numRanks, 0, simData, nullptr);

    for (auto p : simData.hydro.ptype)
    {
        EXPECT_EQ(p, 0);
    }
    EXPECT_DOUBLE_EQ(init.nonFluidFractionToPersist(), 0.0);
}
