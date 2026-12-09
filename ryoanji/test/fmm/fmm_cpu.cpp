/*
 * Ryoanji N-body solver
 *
 * Copyright (c) 2026 CSCS, ETH Zurich
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: MIT License
 */

/*! @file
 * @brief CPU Cartesian quadrupole FMM vs direct summation
 *
 * @author Timo Schwab <tischwab@ethz.ch>
 *
 * Multipoles are expanded around |m|-weighted mass centers. For positive masses the dipole about these centers
 * vanishes, so CartesianQuadrupole and CartesianMDQpole sources have to give the same result. With masses of both
 * signs the dipole is non-zero and only CartesianMDQpole keeps the first-order term.
 */

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "cstone/sfc/box.hpp"
#include "coord_samples/random.hpp"
#include "ryoanji/fmm/fmm_cpu.hpp"
#include "ryoanji/nbody/traversal_cpu.hpp"
#include "ryoanji/nbody/upsweep_cpu.hpp"

using namespace cstone;
using namespace ryoanji;

namespace
{

using T       = double;
using KeyType = uint64_t;

struct Forces
{
    std::vector<T> ax, ay, az;
    T              egrav = 0;

    explicit Forces(LocalIndex n)
        : ax(n, 0)
        , ay(n, 0)
        , az(n, 0)
    {
    }
};

struct ErrorStats
{
    double p50, p99, max;
};

//! @brief percentiles of |a - aRef| / |aRef| over all particles
ErrorStats relativeErrors(const Forces& a, const Forces& ref)
{
    std::vector<double> delta(a.ax.size());
    for (size_t i = 0; i < delta.size(); ++i)
    {
        ryoanji::Vec3<T> ai{a.ax[i], a.ay[i], a.az[i]}, ri{ref.ax[i], ref.ay[i], ref.az[i]};
        delta[i] = std::sqrt(norm2(ai - ri) / norm2(ri));
    }
    std::sort(delta.begin(), delta.end());
    size_t n = delta.size();
    return {delta[n / 2], delta[size_t(0.99 * n)], delta[n - 1]};
}

void printStats(const char* name, const ErrorStats& s)
{
    std::cout << "  " << name << ": p50 " << s.p50 << ", p99 " << s.p99 << ", max " << s.max << std::endl;
}

//! @brief Gaussian particle distribution with tree, expansion centers and direct-sum reference
class FmmTestProblem
{
public:
    FmmTestProblem(LocalIndex numParticles, bool mixedSigns, float theta)
        : invTheta_(1.0f / theta)
        , box_(-1, 1)
        , coords_(numParticles, box_)
        , masses_(numParticles, T(1) / numParticles)
        , reference_(numParticles)
    {
        coords_.adjustH(2, 5);
        if (mixedSigns)
        {
            for (size_t i = 0; i < masses_.size(); i += 2)
            {
                masses_[i] *= -1;
            }
        }

        auto [leaves, counts] = computeOctree(std::span(coords_.particleKeys()), bucketSize_);
        octree_.resize(nNodes(leaves));
        updateInternalTree<KeyType>(leaves, octree_.data());

        layout_.resize(octree_.numLeafNodes + 1, 0);
        std::inclusive_scan(counts.begin(), counts.end(), layout_.begin() + 1);

        centers_.resize(octree_.numNodes);
        computeLeafMassCenter<T, T, T>(coords_.x(), coords_.y(), coords_.z(), masses_, leafToInternal(octree_),
                                       layout_.data(), centers_.data());
        upsweep(octree_.levelRange, octree_.childOffsets.data(), centers_.data(), CombineSourceCenter<T>{});
        setMac<T, KeyType>(octree_.prefixes, centers_, invTheta_, box_);

        directSum(x(), y(), z(), h(), m(), numParticles, G_, {box_.lx(), box_.ly(), box_.lz()}, 0,
                  reference_.ax.data(), reference_.ay.data(), reference_.az.data(), potential_.data());
    }

    template<class MType>
    std::vector<MType> multipoles() const
    {
        std::vector<MType> mp(octree_.numNodes);
        computeLeafMultipoles(x(), y(), z(), m(), leafToInternal(octree_), layout_.data(), centers_.data(), mp.data());
        upsweepMultipoles(octree_.levelRange, octree_.childOffsets.data(), centers_.data(), mp.data());
        return mp;
    }

    template<class MType>
    Forces fmm() const
    {
        auto   mp = multipoles<MType>();
        Forces f(numParticles());
        computeGravityFmm(octree_.cdata(), centers_.data(), mp.data(), layout_.data(), x(), y(), z(), h(), m(), box_,
                          invTheta_, G_, (T*)nullptr, f.ax.data(), f.ay.data(), f.az.data(), &f.egrav);
        return f;
    }

    template<class MType>
    Forces barnesHut() const
    {
        auto   mp = multipoles<MType>();
        Forces f(numParticles());
        computeGravity(octree_.childOffsets.data(), octree_.parents.data(), octree_.internalToLeaf.data(),
                       centers_.data(), mp.data(), layout_.data(), 0, octree_.numLeafNodes, x(), y(), z(), h(), m(),
                       box_, G_, (T*)nullptr, f.ax.data(), f.ay.data(), f.az.data(), &f.egrav);
        return f;
    }

    const Forces& reference() const { return reference_; }
    LocalIndex    numParticles() const { return masses_.size(); }

private:
    const T* x() const { return coords_.x().data(); }
    const T* y() const { return coords_.y().data(); }
    const T* z() const { return coords_.z().data(); }
    const T* h() const { return coords_.h().data(); }
    const T* m() const { return masses_.data(); }

    static constexpr unsigned bucketSize_ = 64;
    static constexpr float    G_          = 1.0;

    float                                          invTheta_;
    Box<T>                                         box_;
    RandomGaussianCoordinates<T, SfcKind<KeyType>> coords_;
    std::vector<T>                                 masses_;
    OctreeData<KeyType, execution::Cpu>            octree_;
    std::vector<LocalIndex>                        layout_;
    std::vector<SourceCenterType<T>>               centers_;
    Forces                                         reference_;
    std::vector<T>                                 potential_ = std::vector<T>(masses_.size(), 0);
};

} // namespace

//! @brief all masses positive: dipoles about the mass centers vanish, both source types must agree
TEST(FmmCpu, DipoleIrrelevantForPositiveMasses)
{
    FmmTestProblem problem(20000, false, 0.5);

    Forces qpole   = problem.fmm<CartesianQuadrupole<T>>();
    Forces mdqpole = problem.fmm<CartesianMDQpole<T>>();

    auto errQ  = relativeErrors(qpole, problem.reference());
    auto errMD = relativeErrors(mdqpole, problem.reference());
    auto diff  = relativeErrors(qpole, mdqpole);

    std::cout << "positive masses, theta = 0.5" << std::endl;
    printStats("FMM Qpole   vs direct", errQ);
    printStats("FMM MDQpole vs direct", errMD);
    printStats("FMM Qpole   vs MDQpole", diff);
    printStats("BH  MDQpole vs direct", relativeErrors(problem.barnesHut<CartesianMDQpole<T>>(), problem.reference()));

    // measured p99 at theta = 0.5: 3.4e-3
    EXPECT_LT(errQ.p99, 5e-3);
    EXPECT_LT(errMD.p99, 5e-3);
    EXPECT_LT(diff.max, 1e-10);
}

//! @brief masses of both signs: dipoles are non-zero, dropping them must make the FMM clearly less accurate
TEST(FmmCpu, DipoleMattersForMixedSignMasses)
{
    FmmTestProblem problem(20000, true, 0.3);

    Forces qpole   = problem.fmm<CartesianQuadrupole<T>>();
    Forces mdqpole = problem.fmm<CartesianMDQpole<T>>();

    auto errQ  = relativeErrors(qpole, problem.reference());
    auto errMD = relativeErrors(mdqpole, problem.reference());

    std::cout << "mixed sign masses, theta = 0.3" << std::endl;
    printStats("FMM Qpole   vs direct", errQ);
    printStats("FMM MDQpole vs direct", errMD);
    printStats("BH  MDQpole vs direct", relativeErrors(problem.barnesHut<CartesianMDQpole<T>>(), problem.reference()));

    // measured p99 at theta = 0.3: MDQpole 9.6e-3, Qpole 9.2e-2. The missing dipole is a first-order error, the
    // FMM truncation is third order, so the gap widens for smaller theta (at theta = 0.5 it is only 4.5x).
    // Relative errors are larger than for positive masses because the forces partly cancel.
    EXPECT_LT(errMD.p99, 2e-2);
    EXPECT_GT(errQ.p99, 5 * errMD.p99);
}