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
 * @brief A Propagator class for modern SPH with generalized volume elements, supporting
 *        multiple particle classes
 *
 * Particle class of a particle is given by its uint8 @p ptype field: 0 = fluid (SPH + gravity),
 * non-zero = gravity-only. Non-fluid particles keep their initial condition smoothing length
 * (gravity softening) and are integrated from gravity accelerations only.
 *
 * The SPH phase runs on the fluid-compacted index space [fluidFirst:fluidLast) realized by the
 * stable partition of the full SFC-ordered buffer; the full SFC layout is restored with the cached
 * inverse permutation before gravity and output. The two index spaces are the largest bug source:
 * exactly four layout transitions per step (computeForces steps 4/9, integrate steps 3/4), all via
 * the partition_/unpartition_ helper pair.
 *
 * Unconverged fluid particles (nc <= 1 after the h update, where the self-inclusive nc makes this
 * "no fluid neighbor") are removed at the next sync when removeUnconvergedParticles is set — the
 * flag arrives via the IC file attribute (ve parity, no CLI flag). Marking happens only in
 * updateSmoothingLength over the owned-fluid compacted range: gravity particles (ptype != 0) are
 * never marked and never removed. Without the flag,
 * unconverged particles throw "Neighbor search did not converge" as in ve. Dumps never contain
 * doomed particles: marking happens in integrate step 3, removal in the sync of the next
 * computeForces, and the driver's only dump site lies between a post-removal computeForces and
 * integrate (main/src/sphexa/sphexa.cpp), i.e. outside that window. A driver that dumped inside it
 * would write the doomed particles, and since keys are not dumped, a restart of such a dump would
 * recompute keys from the positions and resurrect them (identical to ve). Conserved totals
 * (mass/energy) intentionally drop while removals occur.
 *
 * SPH quantities of non-fluid particles are not computed (they are outside the fluid-compacted range) and
 * are left undefined: stale content from earlier phases, or finite garbage, ±inf or NaN where a
 * full-range EOS divides by the stale/uninitialized kx/xm/gradh (m is the true, non-zero mass). Dumps
 * write them as-is, there is no placeholder.
 * Only quantities whose zero is the truth are initialized in computeForces step 9: the accelerations
 * (gravity accumulator) and nc (no SPH neighbors). Consumers must mask with ptype, which is always part
 * of a ve-pt dump (saveFields enforces it); the shared observables are not ptype-filtered.
 *
 * @author Felix Thaler <thaler@cscs.ch>
 */

#pragma once

#include <algorithm>
#include <cassert>
#include <mpi.h>
#include <optional>
#include <span>

#include "cstone/fields/field_get.hpp"
#include "cstone/primitives/primitives_acc.hpp"
#include "cstone/primitives/primitives_gpu.h"
#include "cstone/util/tuple_util.hpp"
#include "sph/particles_data.hpp"
#include "sph/ptypes.hpp"
#include "sph/ptypes_gpu.hpp"
#include "sph/sph.hpp"

#include "ipropagator.hpp"
#include "gravity_wrapper.hpp"

namespace sphexa
{

using namespace sph;
using util::FieldList;

template<bool avClean, class DomainType, class DataType>
class HydroVePtProp : public Propagator<DomainType, DataType>
{
protected:
    using Base = Propagator<DomainType, DataType>;
    using Base::pmReader;
    using Base::timer;

    using T             = typename DataType::RealType;
    using KeyType       = typename DataType::KeyType;
    using Tmass         = typename DataType::HydroData::Tmass;
    using HydroType     = typename DataType::HydroData::HydroType;
    using MultipoleType = ryoanji::CartesianQuadrupole<Tmass>;

    using Acc       = typename DataType::Exec;
    using MHolder_t = std::conditional_t<cstone::execution::HaveGpu<Acc>{},
                                         MultipoleHolderGpu<MultipoleType, DomainType, typename DataType::HydroData>,
                                         MultipoleHolderCpu<MultipoleType, DomainType, typename DataType::HydroData>>;

    template<class ValueType>
    using AccVector =
        std::conditional_t<cstone::execution::HaveGpu<Acc>{}, cstone::DeviceVector<ValueType>, std::vector<ValueType>>;

    MHolder_t      mHolder_;
    GroupData<Acc> groups_;

    GroupData<Acc> driftGroups_;

    AccVector<cstone::LocalIndex> ordering_, orderingInv_;
    AccVector<uint64_t> partitionScratch_;

    std::optional<cstone::Halos<KeyType>> fluidHalos_;
    AccVector<uint64_t> fluidHaloSendScratch_, fluidHaloRecvScratch_;
    std::vector<cstone::LocalIndex> fluidLayoutHost_;
    AccVector<cstone::LocalIndex>   fluidLayoutAcc_;

    bool iadTrioRequested_{false};

    bool removalPending_{false};

    /*! @brief the list of conserved particles fields with values preserved between iterations
     *
     * x, y, z, h and m are automatically considered conserved and must not be specified in this list
     */
    using ConservedFields =
        FieldList<"temp", "vx", "vy", "vz", "x_m1", "y_m1", "z_m1", "du_m1", "alpha", "id", "ptype">;

    //! @brief list of dependent fields, these may be used as scratch space during domain sync
    using DependentFields_ = FieldList<"ax", "ay", "az", "prho", "c", "du", "c11", "c12", "c13", "c22", "c23", "c33",
                                       "xm", "kx", "nc", "dtCourant">;

    //! @brief velocity gradient fields will only be allocated when avClean is true
    using GradVFields = FieldList<"dV11", "dV12", "dV13", "dV22", "dV23", "dV33">;

    //! @brief what will be allocated based AV cleaning choice
    using DependentFields =
        std::conditional_t<avClean, decltype(DependentFields_{} + GradVFields{}), decltype(DependentFields_{})>;

public:
    HydroVePtProp(std::ostream& output, size_t rank)
        : Base(output, rank)
    {
        if (avClean && rank == 0) { std::cout << "AV cleaning is activated" << std::endl; }
    }

    std::vector<std::string> conservedFields() const override
    {
        std::vector<std::string> ret{"x", "y", "z", "h", "m"};
        for_each_tuple([&ret](auto f) { ret.push_back(f.value); }, make_tuple(ConservedFields{}));
        return ret;
    }

    void activateFields(DataType& simData) override
    {
        auto& d = simData.hydro;
        //! @brief Fields accessed in domain sync (x,y,z,h,m,keys) are not part of extensible lists.
        d.setConserved("x", "y", "z", "h", "m");
        d.setDependent("keys");
        std::apply([&d](auto... f) { d.setConserved(f.value...); }, make_tuple(ConservedFields{}));
        std::apply([&d](auto... f) { d.setDependent(f.value...); }, make_tuple(DependentFields{}));
    }

    void sync(DomainType& domain, DataType& simData) override
    {
        auto& d = simData.hydro;
        if (d.g != 0.0)
        {
            domain.syncGrav(get<"keys">(d), get<"x">(d), get<"y">(d), get<"z">(d), get<"h">(d), get<"m">(d),
                            get<ConservedFields>(d), get<DependentFields>(d));
        }
        else
        {
            domain.sync(get<"keys">(d), get<"x">(d), get<"y">(d), get<"z">(d), get<"h">(d),
                        std::tuple_cat(std::tie(get<"m">(d)), get<ConservedFields>(d)), get<DependentFields>(d));
        }

        if (removalPending_)
        {
            clearHaloRemovalMarks_(domain, simData);
            removalPending_ = false;
        }

        d.treeView = domain.octreeProperties();

        if (!fluidHalos_)
        {
            fluidHalos_.emplace(Base::rank_, domain.comm());
        }
    }

    void computeForces(DomainType& domain, DataType& simData) override
    {
        timer.start();
        pmReader.start();
        sync(domain, simData);
        timer.step("domain::sync");
        Base::logDomainStats(domain, simData);

        auto& d = simData.hydro;

        using HydroData = std::decay_t<decltype(d)>;
        auto isOutput   = [&d](const char* name)
        {
            int fidx = int(cstone::getFieldIndex(name, HydroData::fieldNames));
            return std::find(d.outputFieldIndices.begin(), d.outputFieldIndices.end(), fidx) !=
                   d.outputFieldIndices.end();
        };
        iadTrioRequested_ =
            isOutput("divv") || isOutput("curlv") || isOutput("gradh") || isOutput("rho") || isOutput("p");

        if (iadTrioRequested_) { d.setDependent("divv", "curlv", "gradh"); }

        d.resize(domain.nParticlesWithHalos());

        domain.exchangeHalos(std::tie(d.ptype, d.m), get<"ax">(d), get<"keys">(d));

        sph::computeFluidLayout(domain.exec(), domain.layout(), cstone::rawPtr(d.ptype), fluidLayoutAcc_,
                                fluidLayoutHost_, d.getAllocGrowthRate());
        size_t nFluid = fluidLayoutHost_.back();

        size_t fluidFirst = fluidLayoutHost_[domain.startCell()];
        size_t fluidLast  = fluidLayoutHost_[domain.endCell()];
        timer.step("fluidLayout");

        assert(fluidHalos_);
        fluidHalos_->exchangeRequests(domain.focusTree().treeLeaves(), domain.focusTree().assignment(),
                                      fluidLayoutHost_);
        timer.step("mpi::exchangeRequests");

        partition_(domain, simData, nFluid);
        timer.step("partition");

        auto fluidTreeView   = domain.octreeProperties();
        fluidTreeView.layout = cstone::rawPtr(fluidLayoutAcc_);
        d.treeView           = fluidTreeView;
        timer.step("fluidView");

        setGroupsAllActive(fluidFirst, fluidLast, groups_);
        timer.step("setGroupsAllActive");

        updateSmoothingLengthIterative(groups_.view(), d, domain.box());
        timer.step("updateSmoothingLengthIterative");

        findNeighborsSfc(groups_.view(), d, domain.box(), false, nFluid);
        timer.step("FindNeighbors");
        pmReader.step();

        computeXMass(d, domain.box());
        timer.step("XMass");

        exchangeFluidHalos_(domain, std::tie(get<"xm">(d)));
        timer.step("mpi::synchronizeHalos");

        computeVe(d, domain.box());
        timer.step("Generalized Volume Elements");
        exchangeFluidHalos_(domain, get<"vx", "vy", "vz", "kx">(d));
        timer.step("mpi::synchronizeHalos");

        if (!iadTrioRequested_)
        {
            release(d, "ay", "az");
            acquire(d, "divv", "gradh");
        }

        assert(!iadTrioRequested_ || get<"curlv">(d).size() == get<"x">(d).size());
        computeIadDivvCurlvGradh(d, domain.box());
        d.minDtRho = rhoTimestep(fluidFirst, fluidLast, d);
        timer.step("IadVelocityDivCurlGradh");

        computeEOS(fluidFirst, fluidLast, d);
        timer.step("EquationOfState");

        exchangeFluidHalos_(domain, get<"c11", "c12", "c13", "c22", "c23", "c33", "divv", "c">(d));
        timer.step("mpi::synchronizeHalos");

        computeAVswitches(d, domain.box());
        timer.step("AVswitches");

        if (avClean)
        {
            exchangeFluidHalos_(domain, get<"dV11", "dV12", "dV13", "dV22", "dV23", "dV33", "prho", "alpha">(d));
        }
        else { exchangeFluidHalos_(domain, get<"prho", "alpha">(d)); }
        timer.step("mpi::synchronizeHalos");

        if (!iadTrioRequested_)
        {
            release(d, "divv", "gradh");
            acquire(d, "ay", "az");
        }

        computeMomentumEnergy<avClean>(groups_.view(), nullptr, d, domain.box());
        timer.step("MomentumAndEnergy");
        pmReader.step();

        size_t bufSize = domain.nParticlesWithHalos();
        cstone::fill(domain.exec(), cstone::rawPtr(d.ax) + nFluid, cstone::rawPtr(d.ax) + bufSize, HydroType(0));
        cstone::fill(domain.exec(), cstone::rawPtr(d.ay) + nFluid, cstone::rawPtr(d.ay) + bufSize, HydroType(0));
        cstone::fill(domain.exec(), cstone::rawPtr(d.az) + nFluid, cstone::rawPtr(d.az) + bufSize, HydroType(0));

        // just for correct neighbor count diagnostics
        cstone::fill(domain.exec(), cstone::rawPtr(d.nc) + nFluid, cstone::rawPtr(d.nc) + bufSize, 0u);

        unpartition_(domain, simData);
        timer.step("partitionRestore");

        if (d.g != 0.0)
        {
            mHolder_.upsweep(d, domain);
            timer.step("Upsweep");
            pmReader.step();
            mHolder_.traverse(d, domain);
            timer.step("Gravity");
            pmReader.step();

            auto stats = mHolder_.readStats();
            timer.logStatistics("sumP2P", stats[0] / timer.getLastStepTime());
            timer.logStatistics("sumM2P", stats[2] / timer.getLastStepTime());
        }
    }

    void integrate(DomainType& domain, DataType& simData) override
    {
        auto&  d     = simData.hydro;
        size_t first = domain.startIndex();
        size_t last  = domain.endIndex();

        computeTimestep(first, last, d);
        timer.step("Timestep");

        setGroupsAllActive(first, last, driftGroups_);
        computePositions(driftGroups_.view(), d, domain.box(), d.minDt, {float(d.minDt_m1)}, nullptr,
                         cstone::rawPtr(d.ptype));
        timer.step("UpdateQuantities");

        applyPartition_(domain, simData);
        bool haveUnconvergedParticles = updateSmoothingLength(groups_.view(), d);
        if (haveUnconvergedParticles)
        {
            if (not d.removeUnconvergedParticles) { throw std::runtime_error("Neighbor search did not converge\n"); }
            removalPending_ = true;
        }
        timer.step("partition");

        unpartition_(domain, simData);
        timer.step("partitionRestore");
    }

    void saveFields(IFileWriter* writer, size_t first, size_t last, DataType& simData,
                    const cstone::Box<T>& /* box */) override
    {
        auto& d             = simData.hydro;
        auto  fieldPointers = d.data();
        auto  indicesDone   = d.outputFieldIndices;
        auto  namesDone     = d.outputFieldNames;

        using HydroData = std::decay_t<decltype(d)>;

        const int ptypeIdx = cstone::getFieldIndex("ptype", HydroData::fieldNames);
        if (std::find(indicesDone.begin(), indicesDone.end(), ptypeIdx) == indicesDone.end())
        {
            throw std::runtime_error("ve-pt output requires 'ptype' in the field list, add it to -f");
        }

        const int rhoIdx = cstone::getFieldIndex("rho", HydroData::fieldNames);
        const int pIdx   = cstone::getFieldIndex("p", HydroData::fieldNames);

        auto isOutputField = [&indicesDone](int fieldIdx)
        { return std::find(indicesDone.begin(), indicesDone.end(), fieldIdx) != indicesDone.end(); };
        const bool rhoPOutput = isOutputField(rhoIdx) || isOutputField(pIdx);

        auto output = [&]()
        {
            for (int i = int(indicesDone.size()) - 1; i >= 0; --i)
            {
                int fidx = indicesDone[i];
                if (d.isAllocated(fidx))
                {
                    int column = std::find(d.outputFieldIndices.begin(), d.outputFieldIndices.end(), fidx) -
                                 d.outputFieldIndices.begin();
                    std::visit(
                        [writer, c = column, key = namesDone[i]](auto field)
                        {
                            auto&& tmp = cstone::toHost(*field);
                            writeField(writer, key, tmp.data(), c);
                        },
                        fieldPointers[fidx]);
                    indicesDone.erase(indicesDone.begin() + i);
                    namesDone.erase(namesDone.begin() + i);
                }
            }
        };

        // first output pass: write everything allocated at the end of computeForces()
        output();

        // second output pass: write temporary quantities produced by the EOS (when requested)
        if (rhoPOutput)
        {
            release(d, "c11", "c12");
            acquire(d, "rho", "p");
            computeEOS(first, last, d);
            output();
            release(d, "rho", "p");
            acquire(d, "c11", "c12");
        }

        /* The following data is now lost and no longer available in the integration step
         *  c11, c12: hold the rho/p scratch (or the EOS values written by the second pass) in [first:last);
         *            harmless, nothing consumes cij before the next IAD
         *  prho, c: the second pass (if any) overwrote their non-fluid slots with the EOS's undefined
         *           values (inf/NaN); the fluid values are unchanged and are rewritten in the next
         *           phase-7 EOS
         */

        if (!indicesDone.empty() && Base::rank_ == 0)
        {
            std::cout << "WARNING: the following fields are not in use and therefore not output: ";
            for (std::size_t fidx = 0; fidx < indicesDone.size() - 1; ++fidx)
            {
                std::cout << d.fieldNames[indicesDone[fidx]] << ",";
            }
            std::cout << d.fieldNames[indicesDone.back()] << std::endl;
        }
        timer.step("FileOutput");
    }

private:
    auto fixedGatherList(DataType& simData)
    {
        auto& d = simData.hydro;
        return std::tuple_cat(std::tie(get<"keys">(d), get<"x">(d), get<"y">(d), get<"z">(d), get<"h">(d)),
                              std::tie(get<"m">(d)), get<ConservedFields>(d), get<DependentFields>(d));
    }

    template<class... Arrays>
    void applyPermutation_(const Acc& exec, std::span<const cstone::LocalIndex> ordering, std::tuple<Arrays&...> arrays)
    {
        size_t bufSize = ordering.size();
        util::for_each_tuple(
            [bufSize](auto& field)
            {
                if (field.size() != bufSize)
                {
                    throw std::runtime_error("ve-pt partition: field size does not match buffer size\n");
                }
            },
            arrays);
        cstone::gatherArrays(exec, ordering, 0, arrays, std::tie(partitionScratch_));
    }

    void partition_(DomainType& domain, DataType& simData, size_t nFluid)
    {
        auto&  d       = simData.hydro;
        size_t bufSize = domain.nParticlesWithHalos();

        ordering_.resize(bufSize);
        orderingInv_.resize(bufSize);
        partitionScratch_.resize(bufSize);

        sph::stablePartition(domain.exec(), cstone::rawPtr(d.ptype), bufSize, nFluid, cstone::rawPtr(ordering_),
                             cstone::rawPtr(orderingInv_),
                             reinterpret_cast<unsigned*>(cstone::rawPtr(partitionScratch_)));

        applyPartition_(domain, simData);
    }

    void applyPartition_(DomainType& domain, DataType& simData)
    {
        auto&  d       = simData.hydro;
        size_t bufSize = domain.nParticlesWithHalos();

        if (ordering_.size() != bufSize) { throw std::runtime_error("ve-pt: partition ordering size mismatch\n"); }

        applyPermutation_(domain.exec(), {cstone::rawPtr(ordering_), bufSize}, fixedGatherList(simData));
        if (iadTrioRequested_)
        {
            applyPermutation_(domain.exec(), {cstone::rawPtr(ordering_), bufSize},
                              std::tie(get<"divv">(d), get<"curlv">(d), get<"gradh">(d)));
        }
    }

    void unpartition_(DomainType& domain, DataType& simData)
    {
        auto&  d       = simData.hydro;
        size_t bufSize = domain.nParticlesWithHalos();

        if (orderingInv_.size() != bufSize)
        {
            throw std::runtime_error("ve-pt: inverse partition ordering size mismatch\n");
        }

        applyPermutation_(domain.exec(), {cstone::rawPtr(orderingInv_), bufSize}, fixedGatherList(simData));
        if (iadTrioRequested_)
        {
            applyPermutation_(domain.exec(), {cstone::rawPtr(orderingInv_), bufSize},
                              std::tie(get<"divv">(d), get<"curlv">(d), get<"gradh">(d)));
        }

        d.treeView = domain.octreeProperties();
    }

    template<class... Vectors>
    void exchangeFluidHalos_(DomainType& domain, std::tuple<Vectors&...> arrays)
    {
        size_t bufSize = domain.nParticlesWithHalos();
        util::for_each_tuple(
            [bufSize](auto& field)
            {
                if (field.size() != bufSize)
                {
                    throw std::runtime_error("ve-pt fluid halo exchange: field size does not match buffer size\n");
                }
            },
            arrays);
        fluidHalos_->exchangeHalos(domain.exec(), arrays, fluidHaloSendScratch_, fluidHaloRecvScratch_);
    }

    void clearHaloRemovalMarks_(const DomainType& domain, DataType& simData)
    {
        auto& d = simData.hydro;

        auto sanitizeRange = [&domain, &d](size_t first, size_t last)
        {
            if (first >= last) { return; }

            cstone::fill(domain.exec(), cstone::rawPtr(d.keys) + first, cstone::rawPtr(d.keys) + last, KeyType(0));
            cstone::computeSfcKeys(domain.exec(), cstone::rawPtr(d.x) + first, cstone::rawPtr(d.y) + first,
                                   cstone::rawPtr(d.z) + first, cstone::sfcKindPointer(cstone::rawPtr(d.keys)) + first,
                                   last - first, domain.box());
        };

        sanitizeRange(0, domain.startIndex());
        sanitizeRange(domain.endIndex(), domain.nParticlesWithHalos());
    }
};

} // namespace sphexa
