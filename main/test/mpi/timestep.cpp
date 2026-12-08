/*
 * MIT License
 *
 * Copyright (c) 2024 CSCS, ETH Zurich
 *               2024 University of Basel
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: MIT License
 */

/*! @file
 * @brief MPI tests for the collective error path of computeTimestep
 *
 * computeTimestep combines the rank-local timestep limits with an MPI_MIN. Before the scan of the operands,
 * std::min silently dropped a NaN limit, so one broken rank kept a finite timestep and never reported the
 * problem. A rank-local throw would equally be wrong: the peers would stay in the next collective. These
 * tests check that a NaN limit on a single rank turns into a negative timestep, which makes every rank throw
 * together.
 */

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <mpi.h>

#include "gtest/gtest.h"

#include "sph/particles_data.hpp"
#include "sph/ts_global.hpp"

using namespace sphexa;

namespace
{

using CpuDataset = ParticlesData<cstone::execution::Cpu>;

//! @brief one local particle, no gravity, and finite limits whose minimum is minDtRho = 0.2
void initFiniteDataset(CpuDataset& d)
{
    d.setConserved("x", "y", "z", "h", "ax", "ay", "az");
    d.resize(1);
    d.x[0] = 0.5;
    d.y[0] = 0.5;
    d.z[0] = 0.5;
    d.h[0] = 0.1;

    d.minDt        = 1.0; // maxDtIncrease * minDt = 1.1
    d.minDtCourant = 0.5;
    d.minDtRho     = 0.2;
}

} // namespace

TEST(GlobalTimestep, FiniteLimitsAreReduced)
{
    CpuDataset d;
    initFiniteDataset(d);

    sph::computeTimestep(0, 1, d);

    EXPECT_DOUBLE_EQ(d.minDt, 0.2);
    EXPECT_DOUBLE_EQ(d.minDt_m1, 1.0);
}

//! @brief a NaN limit on rank 0 alone must make all ranks throw, not just the one that produced it
TEST(GlobalTimestep, NaNOnOneRankThrowsOnAllRanks)
{
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    CpuDataset d;
    initFiniteDataset(d);
    if (rank == 0) { d.minDtRho = std::numeric_limits<double>::quiet_NaN(); }

    EXPECT_THROW(sph::computeTimestep(0, 1, d), std::runtime_error);
}

//! @brief a NaN acceleration on rank 0 alone must propagate out of accelerationTimestep and throw on all ranks
TEST(GlobalTimestep, NaNAccelerationThrowsOnAllRanks)
{
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    CpuDataset d;
    initFiniteDataset(d);
    d.g  = 1.0;
    d.ax = std::vector<float>{1.0};
    d.ay = std::vector<float>{1.0};
    d.az = std::vector<float>{1.0};
    if (rank == 0) { d.ay[0] = std::numeric_limits<float>::quiet_NaN(); }

    EXPECT_THROW(sph::computeTimestep(0, 1, d), std::runtime_error);
}

//! @brief a zero acceleration is legitimate: it yields no acceleration constraint and must not throw
TEST(GlobalTimestep, ZeroAccelerationIsNoConstraint)
{
    CpuDataset d;
    initFiniteDataset(d);
    d.g  = 1.0;
    d.ax = std::vector<float>{0.0};
    d.ay = std::vector<float>{0.0};
    d.az = std::vector<float>{0.0};

    EXPECT_NO_THROW(sph::computeTimestep(0, 1, d));
    EXPECT_DOUBLE_EQ(d.minDt, 0.2);
}
