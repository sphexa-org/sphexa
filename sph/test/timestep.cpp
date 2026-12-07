/*! @file
 * @brief Tests for the CPU empty-range timestep guards
 *
 * @author Felix Thaler <thaler@cscs.ch>
 */

#include "gtest/gtest.h"

#include <cmath>
#include <limits>
#include <vector>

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

TEST(TimestepCpu, RhoTimestepFinite)
{
    ParticlesData<cstone::execution::Cpu> d;
    d.divv = std::vector<sph::SphTypes::HydroType>{100, 119, 101};

    auto dt = sph::rhoTimestep(0, d.divv.size(), d);
    EXPECT_FALSE(std::isinf(dt));
    EXPECT_NEAR(dt, d.Krho / 119, 1e-10);
}

//! @brief mixed signs: the negative magnitude dominates -> max|divv| = 119, not max(divv) = 101
TEST(TimestepCpu, RhoTimestepMixedSign)
{
    ParticlesData<cstone::execution::Cpu> d;
    d.divv = std::vector<sph::SphTypes::HydroType>{100, -119, 101};

    auto dt = sph::rhoTimestep(0, d.divv.size(), d);
    EXPECT_NEAR(dt, d.Krho / 119, 1e-10);
}

//! @brief all-negative: must use the largest magnitude 119, not the signed maximum -100
TEST(TimestepCpu, RhoTimestepAllNegative)
{
    ParticlesData<cstone::execution::Cpu> d;
    d.divv = std::vector<sph::SphTypes::HydroType>{-100, -119, -101};

    auto dt = sph::rhoTimestep(0, d.divv.size(), d);
    EXPECT_NEAR(dt, d.Krho / 119, 1e-10);
}

//! @brief identically-zero divergence imposes no rho constraint -> +inf
TEST(TimestepCpu, RhoTimestepZeroDivv)
{
    ParticlesData<cstone::execution::Cpu> d;
    d.divv = std::vector<sph::SphTypes::HydroType>{0, 0, 0};

    auto dt = sph::rhoTimestep(0, d.divv.size(), d);
    EXPECT_EQ(dt, std::numeric_limits<double>::infinity());
}

//! @brief a NaN divergence must propagate (as on the GPU) instead of being silently dropped by std::max
TEST(TimestepCpu, RhoTimestepNaNPropagates)
{
    ParticlesData<cstone::execution::Cpu> d;
    const auto nan = std::numeric_limits<sph::SphTypes::HydroType>::quiet_NaN();
    d.divv         = std::vector<sph::SphTypes::HydroType>{100, nan, 101};

    auto dt = sph::rhoTimestep(0, d.divv.size(), d);
    EXPECT_TRUE(std::isnan(dt));
}

TEST(TimestepCpu, RhoTimestepThrowsWithoutDivv)
{
    ParticlesData<cstone::execution::Cpu> d;
    EXPECT_THROW(sph::rhoTimestep(0, 5, d), std::runtime_error);
}

} // namespace sphexa
