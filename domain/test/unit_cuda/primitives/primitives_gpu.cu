/*
 * Cornerstone octree
 *
 * Copyright (c) 2024 CSCS, ETH Zurich
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: MIT License
 */

/*! @file
 * @brief Cornerstone octree GPU testing
 *
 * @author Sebastian Keller <sebastian.f.keller@gmail.com>
 *
 */

#include <limits>
#include <numeric>
#include <vector>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/sequence.h>

#include "gtest/gtest.h"

#include "cstone/cuda/stream_holder.cuh"
#include "cstone/cuda/thrust_util.cuh"
#include "cstone/primitives/primitives_gpu.h"

using namespace cstone;

TEST(PrimitivesGpu, MinMax)
{
    using thrust::raw_pointer_cast;

    thrust::device_vector<double> v = std::vector<double>{1., 2., 3., 4., 5., 6., 7., 8., 9., 10.};

    StreamHolder stream;
    auto [min, max] = minMax(stream.exec(), raw_pointer_cast(v.data()), raw_pointer_cast(v.data()) + v.size());

    EXPECT_EQ(min, 1.);
    EXPECT_EQ(max, 10.);
}

//! @brief a non-empty all-inf range must report the actual infinity, not the clamping (max, lowest) sentinels:
//! the CPU variant seeds its reduction with the same (+inf, -inf) identity, so both backends agree here
TEST(PrimitivesGpu, MinMaxDegenerateInfiniteRange)
{
    using thrust::raw_pointer_cast;

    const double inf = std::numeric_limits<double>::infinity();

    StreamHolder stream;

    thrust::device_vector<double> onlyPlusInf(3, inf);
    auto [plusMin, plusMax] = minMax(stream.exec(), raw_pointer_cast(onlyPlusInf.data()),
                                     raw_pointer_cast(onlyPlusInf.data()) + onlyPlusInf.size());
    EXPECT_EQ(plusMin, inf);
    EXPECT_EQ(plusMax, inf);

    thrust::device_vector<double> onlyMinusInf(3, -inf);
    auto [minusMin, minusMax] = minMax(stream.exec(), raw_pointer_cast(onlyMinusInf.data()),
                                       raw_pointer_cast(onlyMinusInf.data()) + onlyMinusInf.size());
    EXPECT_EQ(minusMin, -inf);
    EXPECT_EQ(minusMax, -inf);
}
