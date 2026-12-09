/*
 * Ryoanji N-body solver
 *
 * Copyright (c) 2026 CSCS, ETH Zurich
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: MIT License
 */

/*! @file
 * @brief Tests of the Cartesian quadrupole FMM translation operators M2L, L2L and L2P
 *
 * @author Timo Schwab <tischwab@ethz.ch>
 *
 * The local expansions are checked against a reference that does not use cartesian_qpole_fmm.hpp: the full (not
 * trace-reduced) derivative tensors of sum_j m_j / |c - x_j| up to third order, and a cubic polynomial evaluator that
 * reconstructs the dependent components of the trace-free tensors.
 */

#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

#include "gtest/gtest.h"

#include "cstone/focus/source_center.hpp"
#include "coord_samples/random.hpp"
#include "ryoanji/fmm/cartesian_qpole_fmm.hpp"

using namespace cstone;
using namespace ryoanji;

namespace
{

using T = double;

//! @brief Taylor coefficients of a third-order local expansion with all tensor components
struct FullLocal
{
    T pot{0};
    T d1[3]{};
    T d2[3][3]{};
    T d3[3][3][3]{};
};

//! @brief expand a CartesianLocal to full tensors, using the trace conditions for the components not stored
FullLocal expand(const CartesianLocal<T>& L)
{
    FullLocal F;
    F.pot   = L[Cli::pot];
    F.d1[0] = L[Cli::gx];
    F.d1[1] = L[Cli::gy];
    F.d1[2] = L[Cli::gz];

    T h[3][3] = {{L[Cli::txx], L[Cli::txy], L[Cli::txz]},
                 {L[Cli::txy], L[Cli::tyy], L[Cli::tyz]},
                 {L[Cli::txz], L[Cli::tyz], -L[Cli::txx] - L[Cli::tyy]}};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            F.d2[i][j] = h[i][j];

    // third derivatives indexed by the number of x, y and z indices
    auto third = [&L](int nx, int ny, int nz) -> T
    {
        if (nx == 3) return L[Cli::txxx];
        if (nx == 2 && ny == 1) return L[Cli::txxy];
        if (nx == 2 && nz == 1) return L[Cli::txxz];
        if (nx == 1 && ny == 2) return L[Cli::txyy];
        if (nx == 1 && ny == 1) return L[Cli::txyz];
        if (ny == 3) return L[Cli::tyyy];
        if (ny == 2 && nz == 1) return L[Cli::tyyz];
        if (nx == 1 && nz == 2) return -L[Cli::txxx] - L[Cli::txyy];
        if (ny == 1 && nz == 2) return -L[Cli::txxy] - L[Cli::tyyy];
        return -L[Cli::txxz] - L[Cli::tyyz]; // zzz
    };
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
            {
                int n[3] = {0, 0, 0};
                n[i]++, n[j]++, n[k]++;
                F.d3[i][j][k] = third(n[0], n[1], n[2]);
            }
    return F;
}

//! @brief potential and gradient of the cubic Taylor polynomial at offset d from the expansion center
cstone::Vec4<T> evalTaylor(const FullLocal& F, const cstone::Vec3<T>& d)
{
    T phi = F.pot;
    T g[3];
    for (int i = 0; i < 3; ++i)
    {
        g[i] = F.d1[i];
        phi += F.d1[i] * d[i];
        for (int j = 0; j < 3; ++j)
        {
            g[i] += F.d2[i][j] * d[j];
            phi += T(0.5) * F.d2[i][j] * d[i] * d[j];
            for (int k = 0; k < 3; ++k)
            {
                g[i] += T(0.5) * F.d3[i][j][k] * d[j] * d[k];
                phi += F.d3[i][j][k] * d[i] * d[j] * d[k] / T(6);
            }
        }
    }
    return {phi, g[0], g[1], g[2]};
}

//! @brief exact derivatives up to third order of sum_j m_j / |c - x_j| at the point c
FullLocal directDerivatives(const cstone::Vec3<T>& c, const T* x, const T* y, const T* z, const T* m, int n)
{
    FullLocal F;
    for (int s = 0; s < n; ++s)
    {
        cstone::Vec3<T> R{c[0] - x[s], c[1] - y[s], c[2] - z[s]};
        T       r2 = norm2(R), r = std::sqrt(r2);
        T       r3 = r2 * r, r5 = r3 * r2, r7 = r5 * r2;

        F.pot += m[s] / r;
        for (int i = 0; i < 3; ++i)
        {
            F.d1[i] -= m[s] * R[i] / r3;
            for (int j = 0; j < 3; ++j)
            {
                T dij = (i == j);
                F.d2[i][j] += m[s] * (3 * R[i] * R[j] / r5 - dij / r3);
                for (int k = 0; k < 3; ++k)
                {
                    T dik = (i == k), djk = (j == k);
                    F.d3[i][j][k] += m[s] * (-15 * R[i] * R[j] * R[k] / r7 + 3 * (dij * R[k] + dik * R[j] + djk * R[i]) / r5);
                }
            }
        }
    }
    return F;
}

/*! @brief largest component difference of each derivative order k, in units of mAbs / R^(k+1)
 *
 * In these units an expansion error of relative order (s/R)^p is independent of the magnitude of the derivatives.
 */
std::array<T, 4> orderErrors(const FullLocal& a, const FullLocal& b, T mAbs, T R)
{
    std::array<T, 4> e{0, 0, 0, 0};
    e[0] = std::abs(a.pot - b.pot);
    for (int i = 0; i < 3; ++i)
    {
        e[1] = std::max(e[1], std::abs(a.d1[i] - b.d1[i]));
        for (int j = 0; j < 3; ++j)
        {
            e[2] = std::max(e[2], std::abs(a.d2[i][j] - b.d2[i][j]));
            for (int k = 0; k < 3; ++k)
            {
                e[3] = std::max(e[3], std::abs(a.d3[i][j][k] - b.d3[i][j][k]));
            }
        }
    }
    for (int k = 0; k < 4; ++k)
    {
        e[k] *= std::pow(R, k + 1) / mAbs;
    }
    return e;
}

CartesianLocal<T> randomLocal(std::mt19937& gen)
{
    std::uniform_real_distribution<T> dist(-1, 1);
    CartesianLocal<T>                 L;
    for (int k = 0; k < 16; ++k)
    {
        L[k] = dist(gen);
    }
    return L;
}

/*! @brief source cluster of random particles in [-1, 1]^3, multipole expanded around the |m|-weighted center
 *
 * With mixed signs, particles with x < 0 get negative masses. This gives a dipole of the same order as |m| times the
 * cluster size, so that errors in the dipole terms of M2L are not hidden behind the quadrupole truncation error.
 */
template<class MType>
struct SourceCluster
{
    SourceCluster(int n, bool mixedSigns)
        : coords(n, Box<T>(-1, 1))
        , m(n)
    {
        std::mt19937                      gen(42);
        std::uniform_real_distribution<T> dist(0.5, 1.0);
        for (int i = 0; i < n; ++i)
        {
            m[i] = (mixedSigns && x()[i] < 0) ? -dist(gen) : dist(gen);
            mAbs += std::abs(m[i]);
        }
        center = makeVec3(massCenter<T>(x(), y(), z(), m.data(), 0, n));
        P2M(x(), y(), z(), m.data(), 0, n, SourceCenterType<T>{center[0], center[1], center[2], 0}, multipole);
    }

    const T* x() const { return coords.x().data(); }
    const T* y() const { return coords.y().data(); }
    const T* z() const { return coords.z().data(); }
    int      n() const { return m.size(); }

    RandomCoordinates<T, SfcKind<unsigned>> coords;
    std::vector<T>                          m;
    T                                       mAbs{0};
    cstone::Vec3<T>                                 center;
    MType                                   multipole;
};

/*! @brief M2L error of each local order at distances R and 2R
 *
 * Returns err_k(R) / err_k(2R). An error of relative order (s/R)^p gives a ratio of 2^p.
 */
template<class MType>
std::array<T, 4> m2lConvergence(bool mixedSigns)
{
    SourceCluster<MType> src(100, mixedSigns);
    cstone::Vec3<T>              dir{3, -2, 5};
    dir = dir * (T(1) / std::sqrt(norm2(dir)));

    std::array<T, 4> err[2];
    T                R[2] = {20, 40};
    for (int i = 0; i < 2; ++i)
    {
        cstone::Vec3<T>           c = src.center + dir * R[i];
        CartesianLocal<T> L{0};
        M2L(c - src.center, src.multipole, L);
        err[i] = orderErrors(expand(L), directDerivatives(c, src.x(), src.y(), src.z(), src.m.data(), src.n()),
                             src.mAbs, R[i]);
    }

    std::array<T, 4> ratio;
    for (int k = 0; k < 4; ++k)
    {
        std::cout << "  order " << k << ": err(R) " << err[0][k] << ", err(2R) " << err[1][k] << ", ratio "
                  << err[0][k] / err[1][k] << std::endl;
        ratio[k] = err[0][k] / err[1][k];
    }
    return ratio;
}

} // namespace

//! @brief M2L of a single point mass has no truncation error, all local orders must be exact
TEST(FmmKernels, M2L_PointMass)
{
    T       x = 0.3, y = -0.2, z = 0.1, m = 1.7;
    cstone::Vec3<T> c{4.0, -6.0, 2.5};

    CartesianQuadrupole<T> qpole;
    P2M(&x, &y, &z, &m, 0, 1, SourceCenterType<T>{x, y, z, 0}, qpole);
    CartesianMDQpole<T> mdqpole;
    P2M(&x, &y, &z, &m, 0, 1, SourceCenterType<T>{x, y, z, 0}, mdqpole);

    FullLocal ref = directDerivatives(c, &x, &y, &z, &m, 1);
    T         R   = std::sqrt(norm2(c - cstone::Vec3<T>{x, y, z}));

    CartesianLocal<T> Lq{0}, Lmd{0};
    M2L(c - cstone::Vec3<T>{x, y, z}, qpole, Lq);
    M2L(c - cstone::Vec3<T>{x, y, z}, mdqpole, Lmd);

    for (T e : orderErrors(expand(Lq), ref, m, R))
    {
        EXPECT_LT(e, 1e-13);
    }
    for (T e : orderErrors(expand(Lmd), ref, m, R))
    {
        EXPECT_LT(e, 1e-13);
    }
}

/*! @brief convergence order of each local coefficient for CartesianQuadrupole sources with positive masses
 *
 * The dipole vanishes around the mass center. Order k of the local expansion uses source moments up to order 3 - k
 * (Dehnen 2002, eq. 4), so the first neglected term is the octupole for k = 0, 1 and the quadrupole for k = 2, 3:
 * errors of relative order (s/R)^3 and (s/R)^2. Doubling R has to reduce them by 8 and 4. A wrong or missing
 * quadrupole term in the potential or gradient reduces the ratio to 4 or less.
 */
TEST(FmmKernels, M2L_ConvergenceQpole)
{
    std::cout << "CartesianQuadrupole, positive masses" << std::endl;
    auto ratio = m2lConvergence<CartesianQuadrupole<T>>(false);

    EXPECT_GT(ratio[0], 6.5);
    EXPECT_GT(ratio[1], 6.5);
    EXPECT_GT(ratio[2], 3.3);
    EXPECT_GT(ratio[3], 3.3);
}

/*! @brief convergence order of each local coefficient for CartesianMDQpole sources with masses of both signs
 *
 * The |m|-weighted center leaves a non-zero dipole. It is included for k <= 2 and neglected for k = 3, which
 * therefore converges only at first order. A wrong or missing dipole term in k = 0, 1, 2 reduces their ratio to 2.
 */
TEST(FmmKernels, M2L_ConvergenceMDQpole)
{
    std::cout << "CartesianMDQpole, mixed sign masses" << std::endl;
    auto ratio = m2lConvergence<CartesianMDQpole<T>>(true);

    EXPECT_GT(ratio[0], 6.5);
    EXPECT_GT(ratio[1], 6.5);
    EXPECT_GT(ratio[2], 3.3);
    EXPECT_GT(ratio[3], 1.6);
}

/*! @brief L2L is a Taylor shift of a cubic polynomial and therefore exact
 *
 * The shifted expansion around c + d has to give the same potential and gradient as the original around c at any
 * point, and has to be added to the existing child expansion. Evaluating at more than 20 points fixes all
 * coefficients of the cubic, including the trace-free components that are not stored.
 */
TEST(FmmKernels, L2L_ExactShift)
{
    std::mt19937                      gen(1);
    std::uniform_real_distribution<T> dist(-1, 1);

    CartesianLocal<T> parent = randomLocal(gen);
    CartesianLocal<T> child0 = randomLocal(gen);
    cstone::Vec3<T>           d{0.25, -0.5, 0.4};

    CartesianLocal<T> child = child0;
    L2L(d, parent, child);

    CartesianLocal<T> shifted;
    for (int k = 0; k < 16; ++k)
    {
        shifted[k] = child[k] - child0[k];
    }

    // third derivatives are constant
    for (int k = Cli::txxx; k <= Cli::tyyz; ++k)
    {
        EXPECT_NEAR(shifted[k], parent[k], 1e-14);
    }

    FullLocal Fp = expand(parent), Fs = expand(shifted);
    for (int i = 0; i < 50; ++i)
    {
        cstone::Vec3<T> y{dist(gen), dist(gen), dist(gen)}; // relative to the child center
        cstone::Vec4<T> fromParent = evalTaylor(Fp, y + d);
        cstone::Vec4<T> fromChild  = evalTaylor(Fs, y);
        for (int k = 0; k < 4; ++k)
        {
            EXPECT_NEAR(fromParent[k], fromChild[k], 1e-12);
        }
    }
}

//! @brief L2P adds (-phi, grad phi) of the local expansion at the target to the accumulator
TEST(FmmKernels, L2P_EvaluatesExpansion)
{
    std::mt19937                      gen(2);
    std::uniform_real_distribution<T> dist(-1, 1);

    CartesianLocal<T> L = randomLocal(gen);
    FullLocal         F = expand(L);
    cstone::Vec3<T>           center{10, -3, 7};

    for (int i = 0; i < 20; ++i)
    {
        cstone::Vec3<T> target = center + cstone::Vec3<T>{dist(gen), dist(gen), dist(gen)};
        cstone::Vec4<T> acc0{dist(gen), dist(gen), dist(gen), dist(gen)};

        cstone::Vec4<T> acc = L2P(acc0, target, center, L);
        cstone::Vec4<T> ref = evalTaylor(F, target - center);

        EXPECT_NEAR(acc[0], acc0[0] - ref[0], 1e-12);
        EXPECT_NEAR(acc[1], acc0[1] + ref[1], 1e-12);
        EXPECT_NEAR(acc[2], acc0[2] + ref[2], 1e-12);
        EXPECT_NEAR(acc[3], acc0[3] + ref[3], 1e-12);
    }
}

/*! @brief full far-field chain P2M -> M2L -> L2L -> L2P vs direct summation
 *
 * A source cluster in [-1, 1]^3 acts on targets in a child cell of a distant parent. The M2L goes to the parent
 * center, L2L moves the expansion to the child center and L2P evaluates it at the targets.
 */
TEST(FmmKernels, M2L_L2L_L2P_vsP2P)
{
    SourceCluster<CartesianQuadrupole<T>> src(100, false);

    cstone::Vec3<T> parentCenter{24, -10, 14};
    cstone::Vec3<T> childCenter = parentCenter + cstone::Vec3<T>{0.5, -0.5, 0.5};

    CartesianLocal<T> parent{0}, child{0};
    M2L(parentCenter - src.center, src.multipole, parent);
    L2L(childCenter - parentCenter, parent, child);

    std::mt19937                      gen(3);
    std::uniform_real_distribution<T> dist(-0.5, 0.5);

    T maxRelErr = 0;
    for (int i = 0; i < 20; ++i)
    {
        cstone::Vec3<T> target = childCenter + cstone::Vec3<T>{dist(gen), dist(gen), dist(gen)};

        cstone::Vec4<T> direct{0, 0, 0, 0};
        for (int s = 0; s < src.n(); ++s)
        {
            direct = P2P(direct, target, cstone::Vec3<T>{src.x()[s], src.y()[s], src.z()[s]}, src.m[s], T(0), T(0));
        }
        cstone::Vec4<T> fmm = L2P(cstone::Vec4<T>{0, 0, 0, 0}, target, childCenter, child);

        cstone::Vec3<T> aDirect{direct[1], direct[2], direct[3]}, aFmm{fmm[1], fmm[2], fmm[3]};
        maxRelErr = std::max(maxRelErr, std::sqrt(norm2(aFmm - aDirect) / norm2(aDirect)));
        EXPECT_NEAR(fmm[0], direct[0], 1e-3 * std::abs(direct[0]));
    }
    std::cout << "max relative acceleration error " << maxRelErr << std::endl;
    EXPECT_LT(maxRelErr, 1e-3);
}
