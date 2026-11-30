/*
 * Ryoanji N-body solver
 *
 * Copyright (c) 2026 CSCS, ETH Zurich
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: MIT License
 */

/*! @file
 * @brief CPU Cartesian quadrupole FMM based on the cornerstone dual tree traversal
 *
 * @author Timo Schwab <tischwab@ethz.ch>
 * 
 * This file contains the necessary components to extend the cornerstone dual traversal to a fast multipole method.
 * It implements the downsweep, using the L2L translations from cartesian_qpole_fmm.hpp and the full gravity evaluation
 * in computeGravityFMM. We extend the MAC from cstone/traversal/macs.hpp to FMM, as explained below:
 *
 * Multipoles are expanded around the |m|-weighted mass centers computed by cstone (as in Barnes-Hut), local
 * expansions around the geometric cell centers.
 *
 * A target cell A and a source cell B interact via M2L if
 *
 *     d(box_A, com_B) >= l_B / theta + |com_B - geo_B|    and    d(box_B, geo_A) >= l_A / theta
 *
 * where d(box, x) is the shortest distance from point x to the box (0 if x is inside), l the longest edge of the
 * cell, geo its geometric center and com its |m|-weighted mass center. The first condition is the vector MAC of
 * Barnes-Hut (cstone::setMac), the second its counterpart for the target cell (cstone::geoMacSpheres). Otherwise the
 * larger cell is split, and leaf pairs that still fail are evaluated with P2P.
 */

#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <span>
#include <vector>

#include "cstone/focus/source_center.hpp"
#include "cstone/traversal/macs.hpp"
#include "cstone/traversal/traversal.hpp"
#include "cstone/tree/octree.hpp"
#include "ryoanji/nbody/kernel.hpp"
#include "cartesian_qpole_fmm.hpp"

namespace ryoanji
{

//! @brief interaction counts of one FMM evaluation
struct FmmStats
{
    uint64_t m2l      = 0; //!< accepted cell pairs
    uint64_t p2pCells = 0; //!< leaf pairs evaluated with P2P
    uint64_t p2pPairs = 0; //!< particle pairs evaluated with P2P
};

/*! @brief propagate local expansions from the root down to the leaves
 *
 * @param[in]    levelRange    first node index of each tree level, length maxTreeLevel + 2
 * @param[in]    childOffsets  index of the first child of each node, 0 for leaves
 * @param[in]    centers       local expansion centers of all nodes
 * @param[inout] locals        local expansions of all nodes, the shifted parent expansions are added to the children
 */
template<class Tc, class Local>
void downsweepLocals(std::span<const TreeNodeIndex> levelRange, const TreeNodeIndex* childOffsets,
                     const Vec3<Tc>* centers, Local* locals)
{
    int numLevels = int(levelRange.size()) - 1;

    for (int level = 0; level < numLevels; ++level)
    {
#pragma omp parallel for schedule(static)
        for (TreeNodeIndex i = levelRange[level]; i < levelRange[level + 1]; ++i)
        {
            TreeNodeIndex firstChild = childOffsets[i];
            if (firstChild == 0) { continue; }

            for (TreeNodeIndex c = firstChild; c < firstChild + 8; ++c)
            {
                L2L(centers[c] - centers[i], locals[i], locals[c]);
            }
        }
    }
}

/*! @brief collect disjoint subtrees that cover all leaves, used as independent targets of the dual traversal
 *
 * Returns all nodes at @p level plus all leaves above @p level. Each returned node is traversed against the
 * root by one task. Different tasks write to disjoint sets of local expansions and particles.
 */
inline std::vector<TreeNodeIndex> targetSubtreeRoots(std::span<const TreeNodeIndex> levelRange,
                                                     const TreeNodeIndex* childOffsets, int level)
{
    std::vector<TreeNodeIndex> roots;
    int                        lastLevel = std::min(level, int(levelRange.size()) - 2);

    for (int l = 0; l <= lastLevel; ++l)
    {
        for (TreeNodeIndex i = levelRange[l]; i < levelRange[l + 1]; ++i)
        {
            if (l == level || childOffsets[i] == 0) { roots.push_back(i); }
        }
    }
    return roots;
}

/*! @brief compute gravitational accelerations of all particles with a Cartesian quadrupole FMM
 *
 * @tparam       MType          CartesianQuadrupole or CartesianMDQpole
 * @param[in]    octree         fully linked octree
 * @param[in]    sourceCenters  |m|-weighted expansion centers with squared MAC radius in the 4th element (setMac)
 * @param[in]    multipoles     multipoles of all nodes, expanded around @p sourceCenters
 * @param[in]    layout         index of the first particle of each leaf, length numLeafNodes + 1
 * @param[in]    x,y,z,h,m      particle coordinates, smoothing lengths and masses in SFC order
 * @param[in]    box            global coordinate bounding box
 * @param[in]    invTheta       1 / opening angle, must be the same value as used for @p sourceCenters
 * @param[in]    G              gravitational constant
 * @param[inout] ugrav          per particle potential energy to add to, ignored if nullptr
 * @param[inout] ax,ay,az       accelerations to add to
 * @param[inout] ugravTot       total potential energy to add to
 * @param[out]   stats          interaction counts, ignored if nullptr
 */
template<class KeyType, class Tc, class Th, class Tm, class Ta, class MType>
void computeGravityFmm(cstone::OctreeView<const KeyType> octree, const cstone::SourceCenterType<Tc>* sourceCenters,
                       const MType* multipoles, const LocalIndex* layout, const Tc* x, const Tc* y, const Tc* z,
                       const Th* h, const Tm* m, const cstone::Box<Tc>& box, float invTheta, float G, Ta* ugrav,
                       Ta* ax, Ta* ay, Ta* az, Tc* ugravTot, FmmStats* stats = nullptr)
{
    using Local = CartesianLocal<Tc>;

    TreeNodeIndex numNodes     = octree.numNodes;
    LocalIndex    numParticles = layout[octree.numLeafNodes];

    std::span<const KeyType>       prefixes(octree.prefixes, numNodes);
    std::span<const TreeNodeIndex> levelRange     = octree.levelRangeSpan();
    const TreeNodeIndex*           childOffsets   = octree.childOffsets;
    const TreeNodeIndex*           toLeaf         = octree.internalToLeaf;
    std::span<const TreeNodeIndex> leafToInternal = octree.leafToInternalSpan();

    // geometric centers are the local expansion centers, the target MAC spheres have radius l / theta around them
    std::vector<Vec3<Tc>> geoCenters(numNodes), geoSizes(numNodes);
    cstone::nodeFpCenters(prefixes, geoCenters.data(), geoSizes.data(), box);
    std::vector<cstone::SourceCenterType<Tc>> targetSpheres(numNodes);
    cstone::geoMacSpheres(prefixes, targetSpheres.data(), invTheta, box);

    std::vector<Local> locals(numNodes, Local{0});
    std::vector<Vec4<Tc>>           potAcc(numParticles, Vec4<Tc>{0, 0, 0, 0});

    // a zero MAC radius marks sources without mass (setMac), they contribute nothing
    auto sourceIsEmpty = [sourceCenters](TreeNodeIndex i) { return sourceCenters[i][3] == Tc(0); };
    auto targetIsEmpty = [childOffsets, toLeaf, layout](TreeNodeIndex i)
    { return childOffsets[i] == 0 && layout[toLeaf[i]] == layout[toLeaf[i] + 1]; };

    /* true if target cell a and source cell b are too close for M2L, i.e. if either of
     *
     *     d(box_a, com_b) < l_b / theta + |com_b - geo_b|    (source sphere, radius^2 in sourceCenters[b][3], setMac)
     *     d(box_b, geo_a) < l_a / theta                      (target sphere, radius^2 in targetSpheres[a][3])
     *
     * with d(box, x) the shortest distance from point x to the box and l the longest cell edge.
     */
    auto continuation = [&](TreeNodeIndex a, TreeNodeIndex b)
    {
        return cstone::evaluateMac(util::makeVec3(sourceCenters[b]), sourceCenters[b][3], geoCenters[a],
                                   geoSizes[a]) ||
               cstone::evaluateMac(util::makeVec3(targetSpheres[a]), targetSpheres[a][3], geoCenters[b], geoSizes[b]);
    };

    std::atomic<uint64_t> numM2L{0}, numP2PCells{0}, numP2PPairs{0};

    constexpr int              taskLevel = 3;
    std::vector<TreeNodeIndex> targets   = targetSubtreeRoots(levelRange, childOffsets, taskLevel);

    // 1. far field into local expansions (M2L) and near field directly into particles (P2P)
#pragma omp parallel for schedule(dynamic)
    for (size_t task = 0; task < targets.size(); ++task)
    {
        uint64_t taskM2L = 0, taskP2PCells = 0, taskP2PPairs = 0;

        auto m2l = [&](TreeNodeIndex a, TreeNodeIndex b)
        {
            if (sourceIsEmpty(b) || targetIsEmpty(a)) { return; }
            M2L(geoCenters[a] - util::makeVec3(sourceCenters[b]), multipoles[b], locals[a]);
            ++taskM2L;
        };

        auto p2p = [&](TreeNodeIndex a, TreeNodeIndex b)
        {
            if (sourceIsEmpty(b)) { return; }

            LocalIndex firstTarget = layout[toLeaf[a]];
            LocalIndex lastTarget  = layout[toLeaf[a] + 1];
            LocalIndex firstSource = layout[toLeaf[b]];
            LocalIndex lastSource  = layout[toLeaf[b] + 1];

            for (LocalIndex t = firstTarget; t < lastTarget; ++t)
            {
                Vec3<Tc> target{x[t], y[t], z[t]};
                Vec4<Tc> acc{0, 0, 0, 0};
                for (LocalIndex s = firstSource; s < lastSource; ++s)
                {
                    acc = P2P(acc, target, Vec3<Tc>{x[s], y[s], z[s]}, m[s], h[t], h[s]);
                }
                potAcc[t] = potAcc[t] + acc;
            }
            ++taskP2PCells;
            taskP2PPairs += uint64_t(lastTarget - firstTarget) * (lastSource - firstSource);
        };

        cstone::dualTraversal(childOffsets, targets[task], TreeNodeIndex(0), continuation, m2l, p2p);

        numM2L += taskM2L;
        numP2PCells += taskP2PCells;
        numP2PPairs += taskP2PPairs;
    }

    // 2. local expansions from parents to children
    downsweepLocals(levelRange, childOffsets, geoCenters.data(), locals.data());

    // 3. local expansions of the leaves to their particles
#pragma omp parallel for schedule(static)
    for (size_t leafIdx = 0; leafIdx < leafToInternal.size(); ++leafIdx)
    {
        TreeNodeIndex node = leafToInternal[leafIdx];
        for (LocalIndex t = layout[leafIdx]; t < layout[leafIdx + 1]; ++t)
        {
            potAcc[t] = L2P(potAcc[t], Vec3<Tc>{x[t], y[t], z[t]}, geoCenters[node], locals[node]);
        }
    }

    Tc ugravLoc = 0;
#pragma omp parallel for reduction(+ : ugravLoc)
    for (LocalIndex t = 0; t < numParticles; ++t)
    {
        Tc u = G * m[t] * potAcc[t][0];
        ugravLoc += u;
        if (ugrav) { ugrav[t] += u; }
        ax[t] += G * potAcc[t][1];
        ay[t] += G * potAcc[t][2];
        az[t] += G * potAcc[t][3];
    }

    *ugravTot += Tc(0.5) * ugravLoc;

    if (stats) { *stats = {numM2L.load(), numP2PCells.load(), numP2PPairs.load()}; }
}

} // namespace ryoanji
