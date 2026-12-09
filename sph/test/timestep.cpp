/*! @file
 * @brief Tests for the CPU empty-range timestep guard
 *
 * @author Felix Thaler <thaler@cscs.ch>
 */

#include "gtest/gtest.h"

#include <limits>

#include "sph/particles_data.hpp"
#include "sph/ts_global.hpp"

namespace sphexa
{

TEST(TimestepCpu, RhoTimestepEmptyRange)
{
    ParticlesData<cstone::execution::Cpu> d;
    ASSERT_TRUE(d.divv.empty());

    auto dt = sph::rhoTimestep(3, 3, d);
    EXPECT_EQ(dt, std::numeric_limits<double>::infinity());

    // the guard must precede the divv.empty() throw: an empty range never throws
    EXPECT_NO_THROW(sph::rhoTimestep(0, 0, d));
}

} // namespace sphexa
