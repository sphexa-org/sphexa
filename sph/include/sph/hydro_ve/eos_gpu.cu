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
 * @brief Density i-loop GPU driver
 *
 * @author Sebastian Keller <sebastian.f.keller@gmail.com>
 */

#include "cstone/cuda/cuda_utils.cuh"
#include "cstone/primitives/math.hpp"
#include "cstone/util/tuple.hpp"

#include "sph/sph_gpu.hpp"
#include "sph/eos.hpp"

namespace sph
{
namespace gpu
{

template<class Tt, class Tm, class Thydro>
__global__ void cudaComputeIdealGasEOS(size_t firstParticle, size_t lastParticle, Tm mui, Tt gamma, const Tt* temp,
                                       const Tt* u, const Tm* m, const Thydro* kx, const Thydro* xm,
                                       const Thydro* gradh, Thydro* prho, Thydro* c, Thydro* rho, Thydro* p)
{
    unsigned i = firstParticle + blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= lastParticle) return;

    Thydro p_i;
    Thydro rho_i = kx[i] * m[i] / xm[i];

    if (u == nullptr) { util::tie(p_i, c[i]) = idealGasEOS(temp[i], rho_i, mui, gamma); }
    else { util::tie(p_i, c[i]) = idealGasEOS_u(u[i], rho_i, gamma); }

    prho[i] = p_i / (kx[i] * m[i] * m[i] * gradh[i]);
    if (rho) { rho[i] = rho_i; }
    if (p) { p[i] = p_i; }
}

template<class Tt, class Tm, class Thydro>
void computeIdealGasEOS(size_t firstParticle, size_t lastParticle, Tm mui, Tt gamma, const Tt* temp, const Tt* u,
                        const Tm* m, const Thydro* kx, const Thydro* xm, const Thydro* gradh, Thydro* prho, Thydro* c,
                        Thydro* rho, Thydro* p)
{
    if (firstParticle == lastParticle) { return; }
    unsigned numThreads = 256;
    unsigned numBlocks  = cstone::iceil(lastParticle - firstParticle, numThreads);
    cudaComputeIdealGasEOS<<<numBlocks, numThreads>>>(firstParticle, lastParticle, mui, gamma, temp, u, m, kx, xm,
                                                      gradh, prho, c, rho, p);

    checkGpuErrors(cudaDeviceSynchronize());
}

#define COMPUTE_EOS(Ttemp, Tm, Thydro)                                                                                 \
    template void computeIdealGasEOS(size_t firstParticle, size_t lastParticle, Tm mui, Ttemp gamma,                   \
                                     const Ttemp* temp, const Ttemp* u, const Tm* m, const Thydro* kx,                 \
                                     const Thydro* xm, const Thydro* gradh, Thydro* prho, Thydro* c, Thydro* rho,      \
                                     Thydro* p)

COMPUTE_EOS(double, double, double);
COMPUTE_EOS(double, float, double);
COMPUTE_EOS(double, float, float);
COMPUTE_EOS(float, float, float);

template<typename Th, typename Tu>
__global__ void cudaComputeIsothermalEOS(size_t first, size_t last, Th cConst, Th* c, Th* rho, Th* p, const Th* m,
                                         const Th* kx, const Th* xm, const Th* gradh, Th* prho, Tu* temp)
{
    unsigned i = first + blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= last) return;

    Th rho_i = kx[i] * m[i] / xm[i];
    Th p_i   = isothermalEOS(cConst, rho_i);
    prho[i]  = p_i / (kx[i] * m[i] * m[i] * gradh[i]);
    c[i]     = cConst; // c is used in AV-switches and momentum energy, need to set correct constant value
    if (rho) { rho[i] = rho_i; }
    if (p) { p[i] = p_i; }
    if (temp) { temp[i] = 0; }
}

template<typename Th, typename Tu>
void computeIsothermalEOS(size_t first, size_t last, Th cConst, Th* c, Th* rho, Th* p, const Th* m, const Th* kx,
                          const Th* xm, const Th* gradh, Th* prho, Tu* temp)
{
    if (first == last) { return; }
    unsigned numThreads = 256;
    unsigned numBlocks  = cstone::iceil(last - first, numThreads);
    cudaComputeIsothermalEOS<<<numBlocks, numThreads>>>(first, last, cConst, c, rho, p, m, kx, xm, gradh, prho, temp);
    checkGpuErrors(cudaDeviceSynchronize());
}

#define COMPUTE_ISOTHERM_EOS(Th, Tu)                                                                                   \
    template void computeIsothermalEOS(size_t first, size_t last, Th cConst, Th* c, Th* rho, Th* p, const Th* m,       \
                                       const Th* kx, const Th* xm, const Th* gradh, Th* prho, Tu* temp)

COMPUTE_ISOTHERM_EOS(double, double);
COMPUTE_ISOTHERM_EOS(float, double);
COMPUTE_ISOTHERM_EOS(float, float);

template<typename Th, typename Tt>
__global__ void cudaComputePolytropicEOS(size_t first, size_t last, Tt polytropic_const, Tt polytropic_index, Th* rho,
                                         Th* p, const Th* m, const Th* kx, const Th* xm, const Th* gradh, Th* prho,
                                         Tt* temp, Th* c)
{
    unsigned i = first + blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= last) return;

    Th rho_i        = kx[i] * m[i] / xm[i];
    auto [p_i, c_i] = polytropicEOS(polytropic_const, polytropic_index, rho_i);
    prho[i]         = p_i / (kx[i] * m[i] * m[i] * gradh[i]);
    c[i]            = c[i];
    if (rho) { rho[i] = rho_i; }
    if (p) { p[i] = p_i; }
    if (temp) { temp[i] = 0; }
}

template<typename Th, typename Tt>
void computePolytropicEOS(size_t first, size_t last, Tt polytropic_const, Tt polytropic_index, Th* rho, Th* p,
                          const Th* m, const Th* kx, const Th* xm, const Th* gradh, Th* prho, Tt* temp, Th* c)
{
    if (first == last) { return; }
    unsigned numThreads = 256;
    unsigned numBlocks  = cstone::iceil(last - first, numThreads);
    cudaComputePolytropicEOS<<<numBlocks, numThreads>>>(first, last, polytropic_const, polytropic_index, rho, p, m, kx,
                                                        xm, gradh, prho, temp, c);
    checkGpuErrors(cudaDeviceSynchronize());
}

#define COMPUTE_POLYTROPIC_EOS(Th, Tt)                                                                                 \
    template void computePolytropicEOS(size_t first, size_t last, Tt polytropic_const, Tt polytropic_index, Th* rho,   \
                                       Th* p, const Th* m, const Th* kx, const Th* xm, const Th* gradh, Th* prho,      \
                                       Tt* temp, Th* c)

COMPUTE_POLYTROPIC_EOS(double, double);
COMPUTE_POLYTROPIC_EOS(float, double);
COMPUTE_POLYTROPIC_EOS(float, float);

template<class Tp, class Th>
__global__ void cudaZeroNonFluidEOS(size_t first, size_t last, const Tp* ptype, Th* rho, Th* p, Th* prho, Th* c)
{
    unsigned i = first + blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= last) return;

    // non-fluid particles have no thermodynamic state, 0 is a placeholder
    if (ptype[i] != 0)
    {
        rho[i]  = 0;
        p[i]    = 0;
        prho[i] = 0;
        c[i]    = 0;
    }
}

template<class Tp, class Th>
void zeroNonFluidEOS(size_t first, size_t last, const Tp* ptype, Th* rho, Th* p, Th* prho, Th* c)
{
    if (first == last) { return; }
    unsigned numThreads = 256;
    unsigned numBlocks  = cstone::iceil(last - first, numThreads);
    cudaZeroNonFluidEOS<<<numBlocks, numThreads>>>(first, last, ptype, rho, p, prho, c);
    checkGpuErrors(cudaDeviceSynchronize());
}

#define ZERO_NON_FLUID_EOS(Th, Tp)                                                                                     \
    template void zeroNonFluidEOS(size_t first, size_t last, const Tp* ptype, Th* rho, Th* p, Th* prho, Th* c)

ZERO_NON_FLUID_EOS(double, uint8_t);
ZERO_NON_FLUID_EOS(float, uint8_t);

template<class Tp, class Th>
__global__ void cudaZeroNonFluidFields(size_t first, size_t last, const Tp* ptype, Th* f1, Th* f2, Th* f3)
{
    unsigned i = first + blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= last) return;

    // non-fluid particles have no value for these fields, 0 is a placeholder (see zeroNonFluidEOS)
    if (ptype[i] != 0)
    {
        f1[i] = 0;
        f2[i] = 0;
        f3[i] = 0;
    }
}

template<class Tp, class Th>
void zeroNonFluidFields(size_t first, size_t last, const Tp* ptype, Th* f1, Th* f2, Th* f3)
{
    if (first == last) { return; }
    unsigned numThreads = 256;
    unsigned numBlocks  = cstone::iceil(last - first, numThreads);
    cudaZeroNonFluidFields<<<numBlocks, numThreads>>>(first, last, ptype, f1, f2, f3);
    checkGpuErrors(cudaDeviceSynchronize());
}

#define ZERO_NON_FLUID_FIELDS(Th, Tp)                                                                                  \
    template void zeroNonFluidFields(size_t first, size_t last, const Tp* ptype, Th* f1, Th* f2, Th* f3)

ZERO_NON_FLUID_FIELDS(double, uint8_t);
ZERO_NON_FLUID_FIELDS(float, uint8_t);

} // namespace gpu
} // namespace sph
