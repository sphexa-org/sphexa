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
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

/*! @brief reduce a local condition across ranks so that every rank takes the same branch
 *
 * A rank-local ASSERT_ that fires before a later collective makes only the failing rank return to the
 * test body, while its peers stay blocked in the collective. Gate such checks with this helper: the
 * condition is MPI_MIN-reduced, so a failure is reported by all ranks before any rank enters the
 * collective, instead of turning a test failure into a hang.
 */
inline bool allRanksTrue(bool local, MPI_Comm comm = MPI_COMM_WORLD)
{
    int l = local ? 1 : 0, g = 0;
    int err = MPI_Allreduce(&l, &g, 1, MPI_INT, MPI_MIN, comm);
    // a failed reduction leaves g at its initialized value, which would silently pass on one rank and fail
    // on another depending on the local condition, so report the error instead of returning a made-up result
    if (err != MPI_SUCCESS)
    {
        throw std::runtime_error("allRanksTrue: MPI_Allreduce failed with error " + std::to_string(err));
    }
    return g != 0;
}

/*! @brief remember the first failing per-slot check of a loop that must not return early
 *
 * Such loops cannot ASSERT_/EXPECT_ per slot, because a rank-local return before a later collective hangs
 * the peers. Collapsing the whole loop to a single bool loses the slot index and the offending values, so
 * record the first mismatch here and print it together with the reduced result:
 *
 *     FirstMismatch mismatch;
 *     for (...) mismatch(keys[j] == keys0[j], "compacted slot ", j, ": ", keys[j], " != ", keys0[j]);
 *     ASSERT_TRUE(allRanksTrue(mismatch.ok())) << mismatch.str();
 */
class FirstMismatch
{
public:
    //! @brief true if all recorded checks passed; deliberately not an implicit/explicit bool conversion, so a
    //!        call site cannot read a "no mismatch" object as if the mismatch flag itself were true
    [[nodiscard]] bool ok() const { return msg_.empty(); }

    //! @brief record the details of the first failing check, later failures are ignored
    template<class... Args>
    void operator()(bool condition, const Args&... details)
    {
        if (condition || !msg_.empty()) { return; }
        std::ostringstream os;
        (os << ... << details);
        msg_ = os.str();
    }

    [[nodiscard]] const std::string& str() const { return msg_; }

private:
    std::string msg_;
};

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
