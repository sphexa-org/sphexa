/*! @file
 * @brief  Tests for block time-steps related GPU device kernels
 *
 * @author Sebastian Keller <sebastian.f.keller@gmail.com>
 */

#include <iostream>

#include "gtest/gtest.h"

#include <cmath>
#include <limits>
#include <vector>

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/sequence.h>

#include "cstone/cuda/cuda_utils.cuh"
#include "cstone/cuda/errorcheck.cuh"
#include "cstone/cuda/thrust_util.cuh"
#include "cstone/primitives/primitives_gpu.h"
#include "sph/particles_data.hpp"
#include "sph/sph_gpu.hpp"
#include "sph/ts_global.hpp"

using namespace cstone;
using namespace sph;

TEST(TimestepGpu, Divv)
{
    using T = double;
    // two consecutive groups of GroupView::groupSize particles: [0,64) and [64,128)
    sph::GroupView grpView{.firstBody = 0, .lastBody = 128};

    thrust::device_vector<T> divv(128);
    thrust::sequence(divv.begin(), divv.end(), 100);
    thrust::device_vector<float> groupDt(grpView.numGroups(), 1e10f);

    float Krho = 0.2;
    groupDivvTimestepGpu(Krho, grpView, rawPtr(divv), rawPtr(groupDt));

    thrust::host_vector<float> probe = groupDt;

    EXPECT_NEAR(probe[0], Krho / 163, 1e-10);
    EXPECT_NEAR(probe[1], Krho / 227, 1e-10);
}

//! @brief per-group kernel must reduce max|divv| within each group; a signed max underestimates the bound
TEST(TimestepGpu, DivvMixedSign)
{
    using T = double;
    // two fixed groups of GroupView::groupSize particles: [0,64) and [64,128)
    sph::GroupView grpView{.firstBody = 0, .lastBody = 2 * sph::GroupView::groupSize};

    thrust::device_vector<T> divv(2 * sph::GroupView::groupSize, T{0});
    divv[0]  = 100;
    divv[1]  = -119;
    divv[64] = -100;
    divv[65] = -101;
    thrust::device_vector<float> groupDt(grpView.numGroups(), 1e10f);

    float Krho = 0.2;
    groupDivvTimestepGpu(Krho, grpView, rawPtr(divv), rawPtr(groupDt));

    thrust::host_vector<float> probe = groupDt;

    EXPECT_NEAR(probe[0], Krho / 119, 1e-10);
    EXPECT_NEAR(probe[1], Krho / 101, 1e-10);
}

//! @brief a group with zero divergence imposes no rho constraint and leaves groupDt unchanged
TEST(TimestepGpu, DivvZeroGroup)
{
    using T = double;
    // one fixed group [0,64) with identically zero divergence
    sph::GroupView grpView{.firstBody = 0, .lastBody = sph::GroupView::groupSize};

    thrust::device_vector<T>     divv(sph::GroupView::groupSize, T{0});
    thrust::device_vector<float> groupDt(grpView.numGroups(), 1e10f);

    float Krho = 0.2;
    groupDivvTimestepGpu(Krho, grpView, rawPtr(divv), rawPtr(groupDt));

    thrust::host_vector<float> probe = groupDt;

    EXPECT_EQ(probe[0], 1e10f);
}

TEST(TimestepGpu, Acc)
{
    using T = double;
    // two consecutive groups of GroupView::groupSize particles: [0,64) and [64,128)
    sph::GroupView grpView{.firstBody = 0, .lastBody = 128};

    thrust::device_vector<T> ax(128), ay(128), az(128), h(128);

    thrust::sequence(ax.begin(), ax.end(), 100);
    thrust::sequence(ay.begin(), ay.end(), 200);
    thrust::sequence(az.begin(), az.end(), 300);
    thrust::fill(h.begin(), h.begin() + 64, 1.0);
    thrust::fill(h.begin() + 64, h.end(), 2.0);

    thrust::device_vector<float> groupDt(grpView.numGroups(), 1e10f);

    float etaAcc = 0.2;
    groupAccTimestepGpu(etaAcc, grpView, rawPtr(ax), rawPtr(ay), rawPtr(az), rawPtr(h), rawPtr(groupDt));

    thrust::host_vector<float> probe = groupDt;

    EXPECT_NEAR(probe[0], etaAcc * std::sqrt((1.0) / std::sqrt(norm2(Vec3<T>{163, 263, 363}))), 1e-8);
    EXPECT_NEAR(probe[1], etaAcc * std::sqrt((2.0) / std::sqrt(norm2(Vec3<T>{227, 327, 427}))), 1e-8);
}

//! @brief M2b guard: rhoTimestep on an empty local range returns +inf before the divv availability
//! check — a zero-fluid rank has neither owned particles nor an allocated divv buffer
TEST(TimestepGpu, RhoTimestepEmptyRange)
{
    sphexa::ParticlesData<cstone::execution::Gpu> d;
    ASSERT_TRUE(d.divv.empty());

    auto dt = rhoTimestep(3, 3, d);
    EXPECT_EQ(dt, std::numeric_limits<float>::infinity());

    // the guard must precede the divv.empty() throw: an empty range never throws
    EXPECT_NO_THROW(rhoTimestep(0, 0, d));
}

//! @brief control: a non-empty range still yields the finite Krho / max|divv| timestep
TEST(TimestepGpu, RhoTimestepFinite)
{
    sphexa::ParticlesData<cstone::execution::Gpu> d;
    d.divv = std::vector<float>{100, 119, 101};

    auto dt = rhoTimestep(0, d.divv.size(), d);
    EXPECT_FALSE(std::isinf(dt));
    EXPECT_NEAR(dt, d.Krho / 119, 1e-10);
}

//! @brief mixed signs: the negative magnitude dominates -> max|divv| = 119, not max(divv) = 101
TEST(TimestepGpu, RhoTimestepMixedSign)
{
    sphexa::ParticlesData<cstone::execution::Gpu> d;
    d.divv = std::vector<float>{100, -119, 101};

    auto dt = rhoTimestep(0, d.divv.size(), d);
    EXPECT_NEAR(dt, d.Krho / 119, 1e-10);
}

//! @brief all-negative: must use the largest magnitude 119, not the signed maximum -100
TEST(TimestepGpu, RhoTimestepAllNegative)
{
    sphexa::ParticlesData<cstone::execution::Gpu> d;
    d.divv = std::vector<float>{-100, -119, -101};

    auto dt = rhoTimestep(0, d.divv.size(), d);
    EXPECT_NEAR(dt, d.Krho / 119, 1e-10);
}

//! @brief identically-zero divergence imposes no rho constraint -> +inf
TEST(TimestepGpu, RhoTimestepZeroDivv)
{
    sphexa::ParticlesData<cstone::execution::Gpu> d;
    d.divv = std::vector<float>{0, 0, 0};

    auto dt = rhoTimestep(0, d.divv.size(), d);
    EXPECT_EQ(dt, std::numeric_limits<float>::infinity());
}

//! @brief a NaN divergence propagates on both CPU and GPU (the CPU path must not drop it via std::max)
TEST(TimestepGpu, RhoTimestepNaNPropagates)
{
    sphexa::ParticlesData<cstone::execution::Gpu> d;
    const auto                                    nan = std::numeric_limits<float>::quiet_NaN();
    d.divv                                            = std::vector<float>{100, nan, 101};

    auto dt = rhoTimestep(0, d.divv.size(), d);
    EXPECT_TRUE(std::isnan(dt));
}

//! @brief M2b guard: gpu::computeMomentumEnergy with numGroups == 0 must skip the reduceDt launch
//! entirely (a zero-block launch leaves a pending non-sticky cudaErrorInvalidConfiguration that
//! surfaces at the next unrelated call) and must leave dtCourant untouched
TEST(TimestepGpu, MomentumEnergyZeroGroups)
{
    sphexa::ParticlesData<cstone::execution::Gpu> d;
    d.dtCourant = std::vector<float>{1, 2, 3, 4, 5};

    sph::GroupView grp{0, 0};
    gpu::computeMomentumEnergy<false>(grp, nullptr, d, Box<double>{0, 1});

    // the skipped reduce leaves dtCourant intact and minDtCourant at the +inf seed
    EXPECT_EQ(toHost(d.dtCourant), (std::vector<float>{1, 2, 3, 4, 5}));
    EXPECT_TRUE(std::isinf(d.minDtCourant));

    // no pending CUDA error may survive the call. Deliberately not checkGpuErrors(): it calls
    // exit(EXIT_FAILURE), which would make the assertions below unreachable.
    cudaError_t syncErr = cudaDeviceSynchronize();
    ASSERT_EQ(syncErr, cudaSuccess) << cudaGetErrorString(syncErr);
    cudaError_t err = cudaGetLastError();
    ASSERT_EQ(err, cudaSuccess) << cudaGetErrorString(err);
}

//! @brief M2b guard: minMax on an empty device range returns {max, lowest} without touching memory
TEST(TimestepGpu, MinMaxEmptyRange)
{
    DeviceVector<double> empty;
    auto [emptyMin, emptyMax] = minMax(execution::gpuDefaultStream, rawPtr(empty), rawPtr(empty) + empty.size());
    EXPECT_EQ(emptyMin, std::numeric_limits<double>::max());
    EXPECT_EQ(emptyMax, std::numeric_limits<double>::lowest());

    DeviceVector<double> v = std::vector<double>{3.0, -1.0, 2.0};
    auto [minV, maxV]      = minMax(execution::gpuDefaultStream, rawPtr(v), rawPtr(v) + v.size());
    EXPECT_EQ(minV, -1.0);
    EXPECT_EQ(maxV, 3.0);
}

//! @brief a non-finite divergence is broken input: the fused maxAbsNaN reduction reports it as NaN instead of
//! letting the infinite value pass as a vanishing timestep
TEST(TimestepGpu, RhoTimestepInfPropagates)
{
    sphexa::ParticlesData<cstone::execution::Gpu> d;
    const auto                                    inf = std::numeric_limits<float>::infinity();
    d.divv                                            = std::vector<float>{100, inf, 101};

    auto dt = rhoTimestep(0, d.divv.size(), d);
    EXPECT_TRUE(std::isnan(dt));
}

//! @brief a NaN acceleration must propagate out of the reduction; thrust::minimum drops NaN, which would turn
//! the broken input into the unconstrained +inf timestep
TEST(TimestepGpu, AccelerationTimestepNaNPropagates)
{
    using T                     = double;
    thrust::device_vector<T> ax = std::vector<T>{0.0, 0.0, 1.0};
    thrust::device_vector<T> ay(3, T{0});
    thrust::device_vector<T> az(3, T{0});
    thrust::device_vector<T> h(3, T{0.1});

    // slot 0 is the legitimate zero-acceleration +inf identity and must not mask the NaN in slot 1
    ax[1] = std::numeric_limits<T>::quiet_NaN();
    EXPECT_TRUE(std::isnan(accelerationTimestepGPU(0, 3, rawPtr(ax), rawPtr(ay), rawPtr(az), rawPtr(h))));

    ax[1] = std::numeric_limits<T>::infinity();
    EXPECT_TRUE(std::isnan(accelerationTimestepGPU(0, 3, rawPtr(ax), rawPtr(ay), rawPtr(az), rawPtr(h))));
}
