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
    const auto                            nan = std::numeric_limits<sph::SphTypes::HydroType>::quiet_NaN();
    d.divv                                    = std::vector<sph::SphTypes::HydroType>{100, nan, 101};

    auto dt = sph::rhoTimestep(0, d.divv.size(), d);
    EXPECT_TRUE(std::isnan(dt));
}

//! @brief a non-finite divergence is broken input: both the CPU scan and the GPU maxAbsNaN report it as NaN,
//! rather than as a vanishing (infinite) timestep
TEST(TimestepCpu, RhoTimestepInfPropagates)
{
    ParticlesData<cstone::execution::Cpu> d;
    const auto                            inf = std::numeric_limits<sph::SphTypes::HydroType>::infinity();
    d.divv                                    = std::vector<sph::SphTypes::HydroType>{100, inf, 101};

    auto dt = sph::rhoTimestep(0, d.divv.size(), d);
    EXPECT_TRUE(std::isnan(dt));
}

//! @brief a zero acceleration is the legitimate +inf identity, a finite one gives etaAcc * min(h^2/|a|^2)^(1/4)
TEST(TimestepCpu, AccelerationTimestepFinite)
{
    ParticlesData<cstone::execution::Cpu> d;
    d.ax = std::vector<sph::SphTypes::HydroType>{3, 4, 0};
    d.ay = std::vector<sph::SphTypes::HydroType>{0, 0, 0};
    d.az = std::vector<sph::SphTypes::HydroType>{0, 0, 0};
    d.h  = std::vector<sph::SphTypes::HydroType>{2, 2, 2};

    auto dt = sph::accelerationTimestep(0, d.ax.size(), d);
    // min h^2/|a|^2 = 4/16 from |a| = 4; the zero acceleration in the last slot must not matter
    EXPECT_NEAR(dt, d.etaAcc * std::pow(4.0 / 16.0, 0.25), 1e-12);
}

//! @brief a NaN acceleration must propagate instead of being dropped by the min-reduction, which would turn it
//! into the unconstrained +inf timestep and hide the broken input from computeTimestep
TEST(TimestepCpu, AccelerationTimestepNaNPropagates)
{
    ParticlesData<cstone::execution::Cpu> d;
    using Hyd = sph::SphTypes::HydroType;
    d.ax      = std::vector<Hyd>{0, 0, 1};
    d.ay      = std::vector<Hyd>{0, 0, 0};
    d.az      = std::vector<Hyd>{0, 0, 0};
    d.h       = std::vector<Hyd>{0.1f, 0.1f, 0.1f};

    // slot 0 (zero acceleration -> +inf) must not mask the NaN in slot 1
    d.ax[1] = std::numeric_limits<Hyd>::quiet_NaN();
    EXPECT_TRUE(std::isnan(sph::accelerationTimestep(0, d.ax.size(), d)));

    d.ax[1] = std::numeric_limits<Hyd>::infinity();
    EXPECT_TRUE(std::isnan(sph::accelerationTimestep(0, d.ax.size(), d)));
}

TEST(TimestepCpu, RhoTimestepThrowsWithoutDivv)
{
    ParticlesData<cstone::execution::Cpu> d;
    EXPECT_THROW(sph::rhoTimestep(0, 5, d), std::runtime_error);
}

} // namespace sphexa
