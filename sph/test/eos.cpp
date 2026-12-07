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
 * @brief EOS driver tests
 */

#include <cstdint>
#include <limits>
#include <vector>

#include "gtest/gtest.h"

#include "sph/hydro_ve/eos.hpp"

using namespace sph;

namespace
{

//! @brief minimal stand-in for the hydro dataset, only what zeroNonFluidEOS touches
struct MockEosData
{
    static constexpr bool useGpu = false;

    std::vector<uint8_t> ptype;
    std::vector<double>  rho, p, prho, c;
};

} // namespace

TEST(Eos, ZeroNonFluidEOS)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();

    MockEosData d;
    d.ptype = {0, 1, 0, 2, 0};
    d.rho   = {1.0, nan, 2.0, nan, 3.0};
    d.p     = {10.0, nan, 20.0, nan, 30.0};
    d.prho  = {1.0, nan, 2.0, nan, 3.0};
    d.c     = {0.1, nan, 0.2, nan, 0.3};

    zeroNonFluidEOS(0, d.rho.size(), d);

    EXPECT_DOUBLE_EQ(d.rho[0], 1.0);
    EXPECT_DOUBLE_EQ(d.rho[2], 2.0);
    EXPECT_DOUBLE_EQ(d.rho[4], 3.0);
    EXPECT_DOUBLE_EQ(d.p[0], 10.0);
    EXPECT_DOUBLE_EQ(d.p[2], 20.0);
    EXPECT_DOUBLE_EQ(d.p[4], 30.0);
    EXPECT_DOUBLE_EQ(d.prho[0], 1.0);
    EXPECT_DOUBLE_EQ(d.prho[2], 2.0);
    EXPECT_DOUBLE_EQ(d.c[0], 0.1);
    EXPECT_DOUBLE_EQ(d.c[4], 0.3);

    // non-fluid: finite placeholder instead of the EOS NaN
    EXPECT_DOUBLE_EQ(d.rho[1], 0.0);
    EXPECT_DOUBLE_EQ(d.rho[3], 0.0);
    EXPECT_DOUBLE_EQ(d.p[1], 0.0);
    EXPECT_DOUBLE_EQ(d.p[3], 0.0);
    EXPECT_DOUBLE_EQ(d.prho[1], 0.0);
    EXPECT_DOUBLE_EQ(d.prho[3], 0.0);
    EXPECT_DOUBLE_EQ(d.c[1], 0.0);
    EXPECT_DOUBLE_EQ(d.c[3], 0.0);
}

TEST(Eos, ZeroNonFluidEOSRange)
{
    MockEosData d;
    d.ptype = {0, 1, 0, 1, 0};
    d.rho   = {1.0, 2.0, 3.0, 4.0, 5.0};
    d.p     = {1.0, 2.0, 3.0, 4.0, 5.0};
    d.prho  = {1.0, 2.0, 3.0, 4.0, 5.0};
    d.c     = {1.0, 2.0, 3.0, 4.0, 5.0};

    // only the owned range [1:4) is touched
    zeroNonFluidEOS(1, 4, d);

    EXPECT_DOUBLE_EQ(d.rho[1], 0.0);
    EXPECT_DOUBLE_EQ(d.rho[3], 0.0);
    EXPECT_DOUBLE_EQ(d.rho[0], 1.0);
    EXPECT_DOUBLE_EQ(d.rho[2], 3.0);
    EXPECT_DOUBLE_EQ(d.rho[4], 5.0);
    EXPECT_DOUBLE_EQ(d.p[2], 3.0);
    EXPECT_DOUBLE_EQ(d.prho[1], 0.0);
    EXPECT_DOUBLE_EQ(d.prho[3], 0.0);
    EXPECT_DOUBLE_EQ(d.prho[4], 5.0);
    EXPECT_DOUBLE_EQ(d.c[1], 0.0);
    EXPECT_DOUBLE_EQ(d.c[3], 0.0);
    EXPECT_DOUBLE_EQ(d.c[2], 3.0);
}

TEST(Eos, ZeroNonFluidEOSEmpty)
{
    MockEosData empty;
    zeroNonFluidEOS(0, 0, empty);

    // empty range is a no-op, even with allocated buffers
    MockEosData d;
    d.ptype = {1, 1};
    d.rho   = {1.0, 2.0};
    d.p     = {1.0, 2.0};
    d.prho  = {1.0, 2.0};
    d.c     = {1.0, 2.0};
    zeroNonFluidEOS(1, 1, d);
    EXPECT_DOUBLE_EQ(d.rho[0], 1.0);

    // missing ptype/rho/p buffers are guarded
    MockEosData noPtype;
    noPtype.rho  = {1.0, 2.0};
    noPtype.p    = {1.0, 2.0};
    noPtype.prho = {1.0, 2.0};
    noPtype.c    = {1.0, 2.0};
    zeroNonFluidEOS(0, 2, noPtype);
    EXPECT_DOUBLE_EQ(noPtype.rho[1], 2.0);

    // ... and so are missing prho/c buffers
    MockEosData noPrhoC;
    noPrhoC.ptype = {1, 1};
    noPrhoC.rho   = {1.0, 2.0};
    noPrhoC.p     = {1.0, 2.0};
    zeroNonFluidEOS(0, 2, noPrhoC);
    EXPECT_DOUBLE_EQ(noPrhoC.rho[1], 2.0);
    EXPECT_DOUBLE_EQ(noPrhoC.p[1], 2.0);

    MockEosData noOutput;
    noOutput.ptype = {1, 1};
    zeroNonFluidEOS(0, 2, noOutput);
}
