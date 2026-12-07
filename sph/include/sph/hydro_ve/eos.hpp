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
 * @brief Density i-loop OpenMP driver
 *
 * @author Ruben Cabezon <ruben.cabezon@unibas.ch>
 * @author Sebastian Keller <sebastian.f.keller@gmail.com>
 */

#pragma once

#include "sph/sph_gpu.hpp"
#include "sph/eos.hpp"

namespace sph
{

/*! @brief ideal gas EOS interface w/o temperature for SPH where rho is computed on-the-fly
 *
 * @tparam Dataset
 * @param startIndex  index of first locally owned particle
 * @param endIndex    index of last locally owned particle
 * @param d           the dataset with the particle buffers
 *
 * In this simple version of equation of state, we calculate all dependent quantities
 * also for halos, not just assigned particles in [startIndex:endIndex], so that
 * we could potentially avoid halo exchange of p and c in return for exchanging halos of u.
 */
template<typename Dataset>
void computeIdealGasEOS_Impl(size_t startIndex, size_t endIndex, Dataset& d)
{
    const auto* u     = d.u.data();
    const auto* temp  = d.temp.data();
    const auto* m     = d.m.data();
    const auto* kx    = d.kx.data();
    const auto* xm    = d.xm.data();
    const auto* gradh = d.gradh.data();

    auto* prho = d.prho.data();
    auto* c    = d.c.data();

    bool storeRho = (d.rho.size() == d.m.size());
    bool storeP   = (d.p.size() == d.m.size());

    if (d.u.empty())
    {
#pragma omp parallel for schedule(static)
        for (size_t i = startIndex; i < endIndex; ++i)
        {
            auto rho      = kx[i] * m[i] / xm[i];
            auto [pi, ci] = idealGasEOS(temp[i], rho, d.muiConst, d.gamma);
            prho[i]       = pi / (kx[i] * m[i] * m[i] * gradh[i]);
            c[i]          = ci;
            if (storeRho) { d.rho[i] = rho; }
            if (storeP) { d.p[i] = pi; }
        }
    }
    else
    {
#pragma omp parallel for schedule(static)
        for (size_t i = startIndex; i < endIndex; ++i)
        {
            auto rho      = kx[i] * m[i] / xm[i];
            auto [pi, ci] = idealGasEOS_u(u[i], rho, d.gamma);
            prho[i]       = pi / (kx[i] * m[i] * m[i] * gradh[i]);
            c[i]          = ci;
            if (storeRho) { d.rho[i] = rho; }
            if (storeP) { d.p[i] = pi; }
        }
    }
}

template<typename Dataset>
void computeIsothermalEOS_Impl(size_t startIndex, size_t endIndex, Dataset& d)
{
    const auto* m     = d.m.data();
    const auto* kx    = d.kx.data();
    const auto* xm    = d.xm.data();
    const auto* gradh = d.gradh.data();

    auto  cConst = d.soundSpeedConst;
    auto* c      = d.c.data();
    auto* prho   = d.prho.data();
    auto* temp   = d.temp.data();

    bool storeRho = (d.rho.size() == d.m.size());
    bool storeP   = (d.p.size() == d.m.size());

#pragma omp parallel for schedule(static)
    for (size_t i = startIndex; i < endIndex; ++i)
    {
        auto rho = kx[i] * m[i] / xm[i];
        auto pi  = isothermalEOS(cConst, rho);
        prho[i]  = pi / (kx[i] * m[i] * m[i] * gradh[i]);
        c[i]     = cConst; // c is used in AV-switches and momentum energy, need to set correct constant value
        if (storeRho) { d.rho[i] = rho; }
        if (storeP) { d.p[i] = pi; }
        if (temp) { temp[i] = 0; }
    }
}

template<typename Dataset>
void computePolytropicEOS_Impl(size_t startIndex, size_t endIndex, Dataset& d)
{
    const auto* m     = d.m.data();
    const auto* kx    = d.kx.data();
    const auto* xm    = d.xm.data();
    const auto* gradh = d.gradh.data();

    auto* prho = d.prho.data();
    auto* temp = d.temp.data();
    auto* c    = d.c.data();

    bool storeRho = (d.rho.size() == d.m.size());
    bool storeP   = (d.p.size() == d.m.size());

#pragma omp parallel for schedule(static)
    for (size_t i = startIndex; i < endIndex; ++i)
    {
        auto rho      = kx[i] * m[i] / xm[i];
        auto [pi, ci] = polytropicEOS(d.polytropic_const, d.polytropic_index, rho);
        prho[i]       = pi / (kx[i] * m[i] * m[i] * gradh[i]);
        c[i]          = ci;
        if (storeRho) { d.rho[i] = rho; }
        if (storeP) { d.p[i] = pi; }
        if (temp) { temp[i] = 0; }
    }
}

template<class Dataset>
void computeIdealGasEOS(size_t startIndex, size_t endIndex, Dataset& d)
{
    if constexpr (d.useGpu)
    {
        gpu::computeIdealGasEOS(startIndex, endIndex, d.muiConst, d.gamma, rawPtr(d.temp), rawPtr(d.u), rawPtr(d.m),
                                rawPtr(d.kx), rawPtr(d.xm), rawPtr(d.gradh), rawPtr(d.prho), rawPtr(d.c), rawPtr(d.rho),
                                rawPtr(d.p));
    }
    else { computeIdealGasEOS_Impl(startIndex, endIndex, d); }
}

template<class Dataset>
void computeIsothermalEOS(size_t startIndex, size_t endIndex, Dataset& d)
{
    if constexpr (d.useGpu)
    {
        gpu::computeIsothermalEOS(startIndex, endIndex, d.soundSpeedConst, rawPtr(d.c), rawPtr(d.rho), rawPtr(d.p),
                                  rawPtr(d.m), rawPtr(d.kx), rawPtr(d.xm), rawPtr(d.gradh), rawPtr(d.prho),
                                  rawPtr(d.temp));
    }
    else { computeIsothermalEOS_Impl(startIndex, endIndex, d); }
}

template<class Dataset>
void computePolytropicEOS(size_t startIndex, size_t endIndex, Dataset& d)
{
    if constexpr (d.useGpu)
    {
        gpu::computePolytropicEOS(startIndex, endIndex, d.polytropic_const, d.polytropic_index, rawPtr(d.rho),
                                  rawPtr(d.p), rawPtr(d.m), rawPtr(d.kx), rawPtr(d.xm), rawPtr(d.gradh), rawPtr(d.prho),
                                  rawPtr(d.temp), rawPtr(d.c));
    }
    else { computePolytropicEOS_Impl(startIndex, endIndex, d); }
}

template<class Dataset>
void computeEOS(size_t startIndex, size_t endIndex, Dataset& d)
{
    if (d.eosChoice == EosType::idealGas) { computeIdealGasEOS(startIndex, endIndex, d); }
    else if (d.eosChoice == EosType::isothermal) { computeIsothermalEOS(startIndex, endIndex, d); }
    else if (d.eosChoice == EosType::polytropic) { computePolytropicEOS(startIndex, endIndex, d); }
}

/*! @brief overwrite the non-fluid EOS outputs rho, p, prho and c with a finite placeholder
 *
 * kx and xm are only computed for fluid particles (ptype == 0), so for non-fluid particles the EOS
 * evaluates rho = kx*m/xm = 0/0, p inherits the NaN/Inf, prho = p/(kx*m^2*gradh) divides by zero as
 * well and c = sqrt(gamma*p/rho) inherits the NaN. Non-fluid particles have no thermodynamic state:
 * rho, p, prho and c are set to 0 as a documented placeholder before output, such that a requested
 * dump of any of them stays finite.
 *
 * temp is deliberately not touched: the ideal-gas EOS only reads it, and the isothermal/polytropic
 * variants zero it for every particle they process themselves.
 */
template<class Dataset>
void zeroNonFluidEOS(size_t startIndex, size_t endIndex, Dataset& d)
{
    // the EOS outputs can be unallocated or shorter than the particle buffers
    if (startIndex >= endIndex || d.ptype.size() < endIndex || d.rho.size() < endIndex || d.p.size() < endIndex ||
        d.prho.size() < endIndex || d.c.size() < endIndex)
    {
        return;
    }

    if constexpr (d.useGpu)
    {
        gpu::zeroNonFluidEOS(startIndex, endIndex, rawPtr(d.ptype), rawPtr(d.rho), rawPtr(d.p), rawPtr(d.prho),
                             rawPtr(d.c));
    }
    else
    {
        const auto* ptype = d.ptype.data();
        auto*       rho   = d.rho.data();
        auto*       p     = d.p.data();
        auto*       prho  = d.prho.data();
        auto*       c     = d.c.data();

#pragma omp parallel for schedule(static)
        for (size_t i = startIndex; i < endIndex; ++i)
        {
            if (ptype[i] != 0)
            {
                rho[i]  = 0;
                p[i]    = 0;
                prho[i] = 0;
                c[i]    = 0;
            }
        }
    }
}

} // namespace sph
