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
 * @brief GPU tests for the non-fluid EOS sanitization kernel
 */

#include <cstdint>
#include <limits>
#include <vector>

#include "gtest/gtest.h"

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include "cstone/cuda/cuda_utils.cuh"
#include "cstone/cuda/thrust_util.cuh"
#include "sph/sph_gpu.hpp"

using namespace cstone;
using namespace sph;

TEST(EosGpu, ZeroNonFluidEOS)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();

    thrust::device_vector<uint8_t> ptype = std::vector<uint8_t>{0, 1, 0, 2, 0};
    thrust::device_vector<double>  rho   = std::vector<double>{1.0, nan, 2.0, nan, 3.0};
    thrust::device_vector<double>  p     = std::vector<double>{10.0, nan, 20.0, nan, 30.0};
    thrust::device_vector<double>  prho  = std::vector<double>{1.0, nan, 2.0, nan, 3.0};
    thrust::device_vector<double>  c     = std::vector<double>{0.1, nan, 0.2, nan, 0.3};

    gpu::zeroNonFluidEOS(0, ptype.size(), rawPtr(ptype), rawPtr(rho), rawPtr(p), rawPtr(prho), rawPtr(c));

    thrust::host_vector<double> rhoProbe  = rho;
    thrust::host_vector<double> pProbe    = p;
    thrust::host_vector<double> prhoProbe = prho;
    thrust::host_vector<double> cProbe    = c;

    EXPECT_DOUBLE_EQ(rhoProbe[0], 1.0);
    EXPECT_DOUBLE_EQ(rhoProbe[2], 2.0);
    EXPECT_DOUBLE_EQ(rhoProbe[4], 3.0);
    EXPECT_DOUBLE_EQ(pProbe[0], 10.0);
    EXPECT_DOUBLE_EQ(pProbe[2], 20.0);
    EXPECT_DOUBLE_EQ(pProbe[4], 30.0);
    EXPECT_DOUBLE_EQ(prhoProbe[4], 3.0);
    EXPECT_DOUBLE_EQ(cProbe[0], 0.1);

    // non-fluid: finite placeholder instead of the EOS NaN
    EXPECT_DOUBLE_EQ(rhoProbe[1], 0.0);
    EXPECT_DOUBLE_EQ(rhoProbe[3], 0.0);
    EXPECT_DOUBLE_EQ(pProbe[1], 0.0);
    EXPECT_DOUBLE_EQ(pProbe[3], 0.0);
    EXPECT_DOUBLE_EQ(prhoProbe[1], 0.0);
    EXPECT_DOUBLE_EQ(prhoProbe[3], 0.0);
    EXPECT_DOUBLE_EQ(cProbe[1], 0.0);
    EXPECT_DOUBLE_EQ(cProbe[3], 0.0);
}

//! @brief only [first:last) is touched, the GPU kernel has to honor both bounds
TEST(EosGpu, ZeroNonFluidEOSRange)
{
    thrust::device_vector<uint8_t> ptype = std::vector<uint8_t>{0, 1, 0, 1, 0};
    thrust::device_vector<double>  rho(5, 5.0);
    thrust::device_vector<double>  p(5, 5.0);
    thrust::device_vector<double>  prho(5, 5.0);
    thrust::device_vector<double>  c(5, 5.0);

    gpu::zeroNonFluidEOS(1, 4, rawPtr(ptype), rawPtr(rho), rawPtr(p), rawPtr(prho), rawPtr(c));

    thrust::host_vector<double> rhoProbe  = rho;
    thrust::host_vector<double> cProbe    = c;
    thrust::host_vector<double> prhoProbe = prho;

    EXPECT_DOUBLE_EQ(rhoProbe[0], 5.0);
    EXPECT_DOUBLE_EQ(rhoProbe[1], 0.0);
    EXPECT_DOUBLE_EQ(rhoProbe[3], 0.0);
    EXPECT_DOUBLE_EQ(rhoProbe[4], 5.0);
    EXPECT_DOUBLE_EQ(prhoProbe[1], 0.0);
    EXPECT_DOUBLE_EQ(prhoProbe[2], 5.0);
    EXPECT_DOUBLE_EQ(cProbe[3], 0.0);
}

//! @brief an empty range must be a no-op
TEST(EosGpu, ZeroNonFluidEOSEmpty)
{
    thrust::device_vector<uint8_t> ptype = std::vector<uint8_t>{1, 1};
    thrust::device_vector<double>  rho(2, 1.0);
    thrust::device_vector<double>  p(2, 1.0);
    thrust::device_vector<double>  prho(2, 1.0);
    thrust::device_vector<double>  c(2, 1.0);

    gpu::zeroNonFluidEOS(1, 1, rawPtr(ptype), rawPtr(rho), rawPtr(p), rawPtr(prho), rawPtr(c));

    thrust::host_vector<double> rhoProbe = rho;
    EXPECT_DOUBLE_EQ(rhoProbe[0], 1.0);
    EXPECT_DOUBLE_EQ(rhoProbe[1], 1.0);
}
