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
 * @brief Contains the object holding all particle data
 *
 */

#pragma once

#include <array>
#include <cstring>
#include <iostream>
#include <string_view>
#include <vector>
#include <variant>

#include "cstone/cuda/cuda_utils.hpp"
#include "cstone/fields/data_util.hpp"
#include "cstone/fields/field_states.hpp"
#include "cstone/primitives/primitives_acc.hpp"
#include "cstone/tree/definitions.h"
#include "cstone/tree/octree.hpp"
#include "cstone/util/reallocate.hpp"

#include "sph/eos.hpp"
#include "sph/id_layout.hpp"
#include "sph/neighborhood.hpp"
#include "sph/neighborhood_gpu.hpp"
#include "sph/kernels.hpp"
#include "sph/types.hpp"

#include "sph_kernels.hpp"

namespace sphexa
{

template<cstone::execution::Policy Execution>
class ParticlesData : public cstone::FieldStates<ParticlesData<Execution>>
{
public:
    using Exec                   = Execution;
    static constexpr bool useGpu = cstone::execution::HaveGpu<Execution>();
    static constexpr Exec exec   = []
    {
        if constexpr (useGpu)
            return cstone::execution::gpuDefaultStream;
        else
            return cstone::execution::cpu;
    }();

    using KeyType   = sph::SphTypes::KeyType;
    using RealType  = sph::SphTypes::CoordinateType;
    using HydroType = sph::SphTypes::HydroType;
    using XM1Type   = sph::SphTypes::XM1Type;
    using Tmass     = sph::SphTypes::Tmass;

    template<class ValueType>
    using FieldVector = std::conditional_t<useGpu, cstone::DeviceVector<ValueType>, std::vector<ValueType>>;

    using FieldVariant = std::variant<FieldVector<float>*, FieldVector<double>*, FieldVector<unsigned>*,
                                      FieldVector<uint64_t>*, FieldVector<uint8_t>*>;

    ParticlesData() { createSphKernel(); }
    ParticlesData(const ParticlesData&) = delete;

    uint64_t iteration{1};
    uint64_t numParticlesGlobal{0};
    uint64_t numParticlesGlobalPrev{};

    //! @brief default mean desired number of neighbors per particle, can be overriden per test case or input file
    unsigned ng0{100};

    //! @brief default maximum number of neighbors per particle before additional h-adjustment will be triggered
    unsigned ngmax{150};

    //! @brief whether to remove unconverged particles when the smoothing length update failed
    int removeUnconvergedParticles{false};

    RealType ttot{0.0}, etot{0.0}, ecin{0.0}, eint{0.0}, egrav{0.0};
    RealType linmom{0.0}, angmom{0.0};

    //! current and previous (global) time-steps
    RealType minDt{1e-12}, minDt_m1{1e-12};

    //! temporary MPI rank local timesteps;
    RealType minDtCourant{INFINITY}, minDtRho{INFINITY};
    //! @brief Fraction of Courant condition for timestep
    RealType Kcour{0.2};
    //! @brief Fraction of 1/|divv| condition for timestep
    RealType Krho{0.06};

    //! @brief gravitational constant
    RealType g{0.0};
    //! @brief gravitational smoothing
    RealType eps{0.005};
    //! @brief acceleration based time-step control
    RealType etaAcc{0.2};

    //! @brief EOS parameters
    sph::EosType eosChoice{sph::EosType::idealGas};
    //! @brief adiabatic index
    RealType gamma{5.0 / 3.0};
    //! @brief polytropic index
    RealType polytropic_index{5. / 3.};
    //! @brief polytropic constant
    RealType polytropic_const{1.};
    //! @brief mean molecular weight of ions for models that use one value for all particles
    Tmass muiConst{10.0};
    //! @brief constant sound speed for isothermal EOS
    HydroType soundSpeedConst{1.0};

    // AV switches floor and ceiling
    HydroType alphamin{0.05};
    HydroType alphamax{1.0};
    HydroType decay_constant{0.2};

    // Min. Atwood number in ramp function in momentum equation (crossed/uncrossed selection)
    // Complete uncrossed option (Atmin>=1.d50, Atmax it doesn't matter).
    // Complete crossed (Atmin and Atmax negative)
    constexpr static HydroType Atmin = 0.1;
    constexpr static HydroType Atmax = 0.2;
    constexpr static HydroType ramp  = 1.0 / (Atmax - Atmin);

    constexpr static RealType maxDtIncrease = 1.1;

    //! @brief exponent n of sinc-kernel S_n
    RealType sincIndex{6.0};
    //! @brief choice of smoothing kernel type
    sph::SphKernelType kernelChoice{sph::SphKernelType::sinc_n};

    HydroType      iadConditionQuality{0.0};
    const unsigned iadRegBit{IDLayout::iadRegBit};

    //! @brief Unified interface to attribute initialization, reading and writing
    template<class Archive>
    void loadOrStoreAttributes(Archive* ar)
    {
        //! @brief load or store an attribute, skips non-existing attributes on load.
        auto optionalIO = [ar](const std::string& attribute, auto* location, size_t attrSize)
        {
            try
            {
                if constexpr (std::is_enum_v<std::decay_t<decltype(*location)>>)
                {
                    // handle pointers to enum by casting to the underlying type
                    using EType = std::decay_t<decltype(*location)>;
                    using UType = std::underlying_type_t<EType>;
                    auto tmp    = static_cast<UType>(*location);
                    ar->stepAttribute(attribute, &tmp, attrSize);
                    *location = static_cast<EType>(tmp);
                }
                else { ar->stepAttribute(attribute, location, attrSize); }
            }
            catch (std::out_of_range&)
            {
                if (ar->rank() == 0)
                {
                    std::cout << "Attribute " << attribute << " not set in file, setting to default value " << *location
                              << std::endl;
                }
            }
        };

        ar->stepAttribute("iteration", &iteration, 1);
        ar->stepAttribute("numParticlesGlobal", &numParticlesGlobal, 1);
        optionalIO("ng0", &ng0, 1);
        optionalIO("ngmax", &ngmax, 1);
        optionalIO("removeUnconvergedParticles", &removeUnconvergedParticles, 1);
        ar->stepAttribute("time", &ttot, 1);
        ar->stepAttribute("minDt", &minDt, 1);
        ar->stepAttribute("minDt_m1", &minDt_m1, 1);
        optionalIO("Kcour", &Kcour, 1);
        optionalIO("Krho", &Krho, 1);
        ar->stepAttribute("gravConstant", &g, 1);
        optionalIO("eps", &eps, 1);
        optionalIO("etaAcc", &etaAcc, 1);

        // EOS parameters
        optionalIO("gamma", &gamma, 1);
        optionalIO("eosChoice", &eosChoice, 1);
        optionalIO("muiConst", &muiConst, 1);
        optionalIO("soundSpeedConst", &soundSpeedConst, 1);
        optionalIO("polytropic_index", &polytropic_index, 1);
        optionalIO("polytropic_const", &polytropic_const, 1);

        optionalIO("alphamin", &alphamin, 1);
        optionalIO("alphamax", &alphamax, 1);
        optionalIO("decay_constant", &decay_constant, 1);

        optionalIO("sincIndex", &sincIndex, 1);
        optionalIO("kernelChoice", &kernelChoice, 1);
        optionalIO("iadConditionQuality", &iadConditionQuality, 1);

        createSphKernel();
    }

    //! @brief Interpolation kernel normalization constant, will be recomputed on initialization
    RealType K{0};

    //! @brief non-stateful variables for statistics
    uint64_t totalNeighbors{0}, localNeighbors{0}, maxHalos{0}, numIadRegBits{0};

    /*! @brief Particle fields
     *
     * The length of these arrays equals the local number of particles including halos
     * if the field is active and is zero if the field is inactive.
     */
    FieldVector<RealType>  x, y, z;                            // Positions
    FieldVector<XM1Type>   x_m1, y_m1, z_m1;                   // Difference between current and previous positions
    FieldVector<HydroType> vx, vy, vz;                         // Velocities
    FieldVector<HydroType> rho;                                // Density
    FieldVector<RealType>  temp;                               // Temperature
    FieldVector<RealType>  u;                                  // Internal Energy
    FieldVector<HydroType> p;                                  // Pressure
    FieldVector<HydroType> prho;                               // p / (kx * m^2 * gradh)
    FieldVector<HydroType> tdpdTrho;                           // temp * dp/dT * prho
    FieldVector<HydroType> h;                                  // Smoothing Length
    FieldVector<Tmass>     m;                                  // Mass
    FieldVector<HydroType> c;                                  // Speed of sound
    FieldVector<HydroType> cv;                                 // Specific heat
    FieldVector<HydroType> mue, mui;                           // mean molecular weight (electrons, ions)
    FieldVector<HydroType> divv, curlv;                        // Div(velocity), Curl(velocity)
    FieldVector<HydroType> ugrav;                              // Gravitational potential
    FieldVector<HydroType> ax, ay, az;                         // acceleration
    FieldVector<RealType>  du;                                 // energy rate of change (du/dt)
    FieldVector<XM1Type>   du_m1;                              // previous energy rate of change (du/dt)
    FieldVector<HydroType> c11, c12, c13, c22, c23, c33;       // IAD components
    FieldVector<HydroType> alpha;                              // AV coeficient
    FieldVector<HydroType> xm;                                 // Volume element definition
    FieldVector<HydroType> kx;                                 // Volume element normalization
    FieldVector<HydroType> gradh;                              // grad(h) term
    FieldVector<KeyType>   keys;                               // Particle space-filling-curve keys
    FieldVector<unsigned>  nc;                                 // number of neighbors of each particle
    FieldVector<HydroType> dV11, dV12, dV13, dV22, dV23, dV33; // Velocity gradient components
    FieldVector<uint8_t>   rung;                               // rung per particle of previous timestep
    FieldVector<uint8_t>   ptype;     // particle class: 0 = fluid (SPH + gravity), non-zero = gravity-only
    //! true iff ptype was read from the input file by restoreDataset (a restored class set, even if all-fluid)
    bool ptypeRestoredFromFile{false};
    FieldVector<uint64_t>  id;        // unique particle id
    FieldVector<HydroType> dtCourant; // per-particle timestep restriction

    std::conditional_t<useGpu, sph::DeviceNeighborhoodData, sph::NeighborhoodData> neighborhood;
    cstone::OctreeNsView<RealType, KeyType>                                        treeView;

    //! @brief SPH-kernel
    sph::KernelVariant<HydroType> wh;

    FieldVector<cstone::LocalIndex> traversalStack;
    //! @brief non-stateful variables for statistics
    size_t stackUsedGravity{0};

    /*! @brief
     * Name of each field as string for use e.g in HDF5 output. Order has to correspond to what's returned by data().
     */
    inline static constexpr std::array fieldNames{
        "x",     "y",    "z",        "x_m1",  "y_m1",  "z_m1",      "vx",    "vy",  "vz",   "rho",  "u",
        "p",     "prho", "tdpdTrho", "h",     "m",     "c",         "ugrav", "ax",  "ay",   "az",   "du",
        "du_m1", "c11",  "c12",      "c13",   "c22",   "c23",       "c33",   "mue", "mui",  "temp", "cv",
        "xm",    "kx",   "divv",     "curlv", "alpha", "gradh",     "keys",  "nc",  "dV11", "dV12", "dV13",
        "dV22",  "dV23", "dV33",     "rung",  "id",    "dtCourant", "ptype"};

    //! @brief dataset prefix to be prepended to fieldNames for structured output
    static const inline std::string prefix{};

    /*! @brief return a tuple of field references
     *
     * Note: this needs to be in the same order as listed in fieldNames
     */
    auto dataTuple()
    {
        auto ret = std::tie(x, y, z, x_m1, y_m1, z_m1, vx, vy, vz, rho, u, p, prho, tdpdTrho, h, m, c, ugrav, ax, ay,
                            az, du, du_m1, c11, c12, c13, c22, c23, c33, mue, mui, temp, cv, xm, kx, divv, curlv, alpha,
                            gradh, keys, nc, dV11, dV12, dV13, dV22, dV23, dV33, rung, id, dtCourant, ptype);

#if defined(__clang__) || __GNUC__ > 11
        static_assert(std::tuple_size_v<decltype(ret)> == fieldNames.size());
#endif
        return ret;
    }

    /*! @brief return a vector of pointers to field vectors
     *
     * We implement this by returning an rvalue to prevent having to store pointers and avoid
     * non-trivial copy/move constructors.
     */
    auto data()
    {
        return std::apply([](auto&... fields) { return std::array<FieldVariant, sizeof...(fields)>{&fields...}; },
                          dataTuple());
    }

    /*! @brief mark fields file output
     *
     * @param outFields  list of field names
     *
     * Selected fields that match existing names contained in @a fieldNames will be removed from the argument
     * @p field names.
     */
    void setOutputFields(std::vector<std::string>& outFields)
    {
        auto hasField = [](const std::string& field)
        { return cstone::getFieldIndex(field, fieldNames) < fieldNames.size(); };

        std::copy_if(outFields.begin(), outFields.end(), std::back_inserter(outputFieldNames), hasField);
        outputFieldIndices = cstone::fieldStringsToInt(outputFieldNames, fieldNames);
        std::for_each(outputFieldNames.begin(), outputFieldNames.end(), [](auto& f) { f = prefix + f; });

        outFields.erase(std::remove_if(outFields.begin(), outFields.end(), hasField), outFields.end());
    }

    void resize(size_t size)
    {
        auto data_ = data();

        auto deallocateVector = [size](auto* devVectorPtr)
        {
            using VecType = std::decay_t<decltype(*devVectorPtr)>;
            if (devVectorPtr->capacity() < size) { *devVectorPtr = VecType{}; }
        };

        for (size_t i = 0; i < data_.size(); ++i)
        {
            if (this->isAllocated(i) && not this->isConserved(i)) { std::visit(deallocateVector, data_[i]); }
        }

        for (size_t i = 0; i < data_.size(); ++i)
        {
            if (this->isAllocated(i))
            {
                bool wasEmpty = std::visit([](auto* arg) { return arg->empty(); }, data_[i]);
                std::visit([size, gr = allocGrowthRate_](auto* arg) { reallocate(*arg, size, gr); }, data_[i]);
                //! ptype's default is all-fluid (0). This is the single central initialization point: the
                //! device/host pool allocator does not value-initialize newly allocated memory
                //! (util::uninitialized_allocator), so without this a freshly allocated ptype holds random
                //! bytes and an initial condition that does not zero it would silently classify arbitrary
                //! particles as non-fluid. Only the first allocation (empty -> size) is zeroed; later
                //! resizes must preserve the conserved classes, which the domain sync fills for newly
                //! arrived particles.
                if (wasEmpty && std::string_view(fieldNames[i]) == "ptype")
                {
                    std::visit(
                        [](auto* arg)
                        {
                            if (!arg->empty())
                                cstone::fill(ParticlesData::exec, arg->data(), arg->data() + arg->size(), uint8_t(0));
                        },
                        data_[i]);
                }
            }
        }
    }

    size_t size()
    {
        auto data_ = data();
        for (size_t i = 0; i < data_.size(); ++i)
        {
            if (this->isAllocated(i))
            {
                return std::visit([](auto* arg) { return arg->size(); }, data_[i]);
            }
        }
        return 0;
    }

    util::array<std::size_t, 5> memStats()
    {
        auto        data_ = data();
        std::size_t sumOfSize{0}, sumOfCap{0};
        for (size_t i = 0; i < data_.size(); ++i)
        {
            sumOfSize +=
                std::visit([]<class V>(V* arg) { return sizeof(typename V::value_type) * arg->size(); }, data_[i]);
            sumOfCap +=
                std::visit([]<class V>(V* arg) { return sizeof(typename V::value_type) * arg->capacity(); }, data_[i]);
        }

        std::size_t free{0}, total{0};
        return {size(), sumOfSize, sumOfCap, free, total};
    }

    //! @brief particle fields selected for file output
    std::vector<int>         outputFieldIndices;
    std::vector<std::string> outputFieldNames;

    float getAllocGrowthRate() const { return allocGrowthRate_; }

    void disableNeighborLists() { neighborhood.disableNeighborLists(); }

private:
    void createSphKernel()
    {
        wh = sph::getSphKernel<HydroType>(kernelChoice, sincIndex);
        std::visit([this](auto const& kernel) { K = sph::kernel_3D_k(kernel); }, wh);
    }

    //! @brief buffer growth factor when reallocating
    float allocGrowthRate_{1.05};
};

template<class Dataset, class... Fs>
void release(Dataset& d, const Fs&... fs)
{
    d.release(fs...);
}

template<class Dataset, class... Fs>
void acquire(Dataset& d, const Fs&... fs)
{
    d.acquire(fs...);
}

// TODO move this to a better place
template<class Vector, cstone::execution::Policy Exec>
void fillMassHalos(Exec exec, Vector& m, std::size_t first, std::size_t last)
{
    using T = std::decay_t<Vector>::value_type;
    T mass;
    if constexpr (cstone::IsDeviceVector<Vector>{})
    {
        cstone::memcpyD2HAsync(exec, m.data() + first, 1, &mass);
        cstone::syncGpu(exec);
    }
    else { mass = m[first]; }

    cstone::fill(exec, m.begin(), m.begin() + first, mass);
    cstone::fill(exec, m.begin() + last, m.end(), mass);
}

} // namespace sphexa
