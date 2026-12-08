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
 * @brief Stable partition and per-leaf layout of SPH particle types on the GPU
 */

#pragma once

#include <cstdint>
#include <span>

#include "cstone/execution.hpp"
#include "cstone/tree/definitions.h"

namespace sph
{

using cstone::LocalIndex;

/*! @brief stable partition of [0:n) into fluid (ptype == 0) and non-fluid (ptype != 0) elements
 *
 * Writes both permutations in one pass, see the CPU version in ptypes.hpp for the contract.
 *
 * Throws std::runtime_error if nFluid is out of [0, n] or if any buffer is null. In debug builds it
 * additionally verifies nFluid against the number of fluid elements in [0:n) (read back from the
 * device-side non-fluid scan) and throws if they disagree. Release builds cannot afford that readback,
 * so an inconsistent in-range nFluid is not diagnosed there; the kernel then drops out-of-range
 * destinations instead of writing out of bounds, but cannot produce a valid partition either. For n == 0
 * the call is a no-op and all buffers may be null (empty vectors).
 *
 * @param workspace  scratch of length >= n, holds the exclusive scan of the non-fluid flags in between
 */
extern void stablePartition(cstone::execution::Gpu exec,
                            const uint8_t* ptype,
                            LocalIndex n,
                            LocalIndex nFluid,
                            LocalIndex* ordering,
                            LocalIndex* orderingInv,
                            unsigned* workspace);

//! @brief computeFluidLayout for GPU buffers, see the CPU version in ptypes.hpp for the contract
//!
//! Instantiated in ptypes_gpu.cu for DeviceVector + std::vector output buffers.
template<class AccVector, class HostVector>
extern void computeFluidLayout(cstone::execution::Gpu exec,
                               std::span<const LocalIndex> layout,
                               const uint8_t* ptype,
                               AccVector& fluidLayoutAcc,
                               HostVector& fluidLayoutHost,
                               double growthRate);

} // namespace sph
