/*
 * Cornerstone octree
 *
 * Copyright (c) 2024 CSCS, ETH Zurich
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: MIT License
 */

/*! @brief shared assertions for the ve-pt fluid halo integration tests (fluid_halos.cpp,
 *         zero_fluid_rank.cpp)
 */

#pragma once

#include <gtest/gtest.h>

#include <mpi.h>
#include <vector>

//! @brief peer-consistency: the number of fluid halos sent to each peer matches the number received
template<class HalosType>
void checkPeerConsistency(const HalosType& fluidHalos, int rank, int numRanks)
{
    // use the communicator the halos were constructed with, not a hardcoded MPI_COMM_WORLD
    const int count = numRanks * numRanks;
    std::vector<int> sendCounts(size_t(count), 0);
    for (int peer = 0; peer < numRanks; ++peer)
    {
        sendCounts[size_t(rank) * numRanks + peer] = int(fluidHalos.outgoing()[peer].totalCount());
    }
    MPI_Allreduce(MPI_IN_PLACE, sendCounts.data(), count, MPI_INT, MPI_SUM, fluidHalos.comm());
    for (int peer = 0; peer < numRanks; ++peer)
    {
        ASSERT_EQ(sendCounts[size_t(peer) * numRanks + rank], int(fluidHalos.incoming()[peer].count()));
    }
}
