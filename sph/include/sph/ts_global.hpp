/*
 * MIT License
 *
 * Copyright (c) 2021 CSCS, ETH Zurich
 *               2021 University of Basel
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
 * @brief Min-reduction to determine global timestep
 *
 * @author Sebastian Keller <sebastian.f.keller@gmail.com>
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <mpi.h>

#include "cstone/primitives/mpi_wrappers.hpp"
#include "sph/sph_gpu.hpp"
#include "cstone/tree/definitions.h"
#include "cstone/util/array.hpp"

namespace sph
{

//! @brief limit time-step based on accelerations when gravity is enabled
//! Computes etaAcc * min(sqrt(h[i] / norm(a[i])))
template<class Dataset>
auto accelerationTimestep(size_t first, size_t last, const Dataset& d)
{
    using T = typename Dataset::RealType;
    if (last <= first) return std::numeric_limits<T>::infinity();

    //! @brief minimum value of all {h_i^2 / a_i^2}
    T minH2_A2 = std::numeric_limits<T>::infinity();
    if constexpr (d.useGpu)
    {
        minH2_A2 = accelerationTimestepGPU(first, last, rawPtr(d.ax), rawPtr(d.ay), rawPtr(d.az), rawPtr(d.h));
    }
    else
    {
#pragma omp parallel for reduction(min : minH2_A2)
        for (size_t i = first; i < last; ++i)
        {
            cstone::Vec3<T> A{d.ax[i], d.ay[i], d.az[i]};
            minH2_A2 = std::min(minH2_A2, d.h[i] * d.h[i] / norm2(A));
        }
    }

    return d.etaAcc * std::pow(minH2_A2, 0.25);
}

//! @brief limit time-step based on divergence of velocity, this is called in the propagator when Divv is available
//! Computes Krho / max|divv| over [first, last); a zero maximum imposes no constraint (+inf).
template<class Dataset>
auto rhoTimestep(size_t first, size_t last, const Dataset& d)
{
    // zero-fluid rank: +inf is the identity for the caller's min-reduce
    if (last <= first) return std::numeric_limits<typename Dataset::RealType>::infinity();

    using T = std::decay_t<decltype(*d.divv.data())>;

    T maxAbsDivv = 0;
    if constexpr (d.useGpu)
    {
        if (d.divv.empty()) { throw std::runtime_error("Divv needs to be available in rhoTimestep\n"); }
        auto [minDivv, maxDivv] =
            cstone::minMax(cstone::execution::gpuDefaultStream, rawPtr(d.divv) + first, rawPtr(d.divv) + last);
        // Propagate a NaN divergence explicitly instead of relying on std::max(NaN, x) == x.
        // A NaN that is not an extremum is invisible to the min/max reduction (all comparisons with
        // NaN are false), so the full range has to be scanned, like the CPU path below does.
        if (std::isnan(minDivv) || std::isnan(maxDivv) ||
            cstone::hasNaN(cstone::execution::gpuDefaultStream, rawPtr(d.divv) + first, rawPtr(d.divv) + last))
        {
            maxAbsDivv = std::numeric_limits<T>::quiet_NaN();
        }
        else { maxAbsDivv = std::max(std::abs(minDivv), std::abs(maxDivv)); }
    }
    else
    {
        if (d.divv.empty()) { throw std::runtime_error("Divv needs to be available in rhoTimestep\n"); }

        // Propagate a NaN divergence instead of relying on std::max alone (std::max drops NaN, which
        // would silently hide a broken divv). Matches the explicit full-range NaN scan of the GPU path.
        bool anyNonFinite = false;
#pragma omp parallel for reduction(max : maxAbsDivv) reduction(|| : anyNonFinite)
        for (size_t i = first; i < last; ++i)
        {
            maxAbsDivv = std::max(maxAbsDivv, std::abs(d.divv[i]));
            anyNonFinite = anyNonFinite || std::isnan(d.divv[i]);
        }
        if (anyNonFinite) { maxAbsDivv = std::numeric_limits<T>::quiet_NaN(); }
    }

    // no divergence constraint if divv is identically zero over the range
    if (maxAbsDivv == 0) return std::numeric_limits<typename Dataset::RealType>::infinity();
    return d.Krho / maxAbsDivv;
}

template<class Dataset, class... Ts>
void computeTimestep(size_t first, size_t last, Dataset& d, Ts... extraTimesteps)
{
    using T = typename Dataset::RealType;

    T minDtAcc = (d.g != 0.0) ? accelerationTimestep(first, last, d) : INFINITY;

    T minDtLoc = std::min({minDtAcc, d.minDtCourant, d.minDtRho, d.maxDtIncrease * d.minDt, extraTimesteps...});

    util::array<T, 3> varsIn{minDtLoc, 0, -T(d.size() - last + first)}, varsOut;
    if constexpr (d.useGpu) { varsIn[1] = -int(d.stackUsedGravity); }
    MPI_Allreduce(varsIn.data(), varsOut.data(), varsIn.size(), MpiType<T>{}, MPI_MIN, MPI_COMM_WORLD);
    T minDtGlobal = varsOut[0];
    if constexpr (d.useGpu) { d.stackUsedGravity = int(-varsOut[1]); }
    d.maxHalos = int(-varsOut[2]);

    d.ttot += minDtGlobal;

    d.minDt_m1 = d.minDt;
    d.minDt    = minDtGlobal;
}

} // namespace sph
