/*
 * Cornerstone octree
 *
 * Copyright (c) 2024 CSCS, ETH Zurich
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: MIT License
 */

/*! @file
 * @brief minMax primitive tests
 */

#include <limits>
#include <vector>

#include "gtest/gtest.h"

#include "cstone/primitives/primitives_acc.hpp"

using namespace cstone;

TEST(Primitives, minMaxEmptyRangeCpu)
{
    std::vector<double> empty;
    auto [emptyMin, emptyMax] = minMax(execution::cpu, empty.data(), empty.data());
    EXPECT_EQ(emptyMin, std::numeric_limits<double>::max());
    EXPECT_EQ(emptyMax, std::numeric_limits<double>::lowest());

    std::vector<float> emptyF;
    auto [minF, maxF] = minMax(execution::cpu, emptyF.data(), emptyF.data());
    EXPECT_EQ(minF, std::numeric_limits<float>::max());
    EXPECT_EQ(maxF, std::numeric_limits<float>::lowest());
}

TEST(Primitives, minMaxDegenerateInfiniteRangeCpu)
{
    const auto inf = std::numeric_limits<double>::infinity();

    std::vector<double> onlyPlusInf{inf, inf, inf};
    auto [plusMin, plusMax] = minMax(execution::cpu, onlyPlusInf.data(), onlyPlusInf.data() + onlyPlusInf.size());
    EXPECT_EQ(plusMin, inf);
    EXPECT_EQ(plusMax, inf);

    std::vector<double> onlyMinusInf{-inf, -inf, -inf};
    auto [minusMin, minusMax] =
        minMax(execution::cpu, onlyMinusInf.data(), onlyMinusInf.data() + onlyMinusInf.size());
    EXPECT_EQ(minusMin, -inf);
    EXPECT_EQ(minusMax, -inf);

    // a mixed range keeps the standard result
    std::vector<double> mixed{inf, 1.0, -inf};
    auto [mixMin, mixMax] = minMax(execution::cpu, mixed.data(), mixed.data() + mixed.size());
    EXPECT_EQ(mixMin, -inf);
    EXPECT_EQ(mixMax, inf);
}
