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

/*!@file
 * @brief utilities for initial condition generation
 *
 * @author Sebastian Keller <sebastian.f.keller@gmail.com>
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "cstone/cuda/cuda_utils.hpp"
#include "cstone/primitives/gather.hpp"
#include "cstone/primitives/primitives_acc.hpp"
#include "cstone/primitives/mpi_wrappers.hpp"
#include "cstone/sfc/sfc.hpp"
#include "io/id_tag_utils.hpp"
#include "io/ifile_io.hpp"
#include "init/settings.hpp"

namespace sphexa
{

//! @brief sort x,y,z coordinates in the unit cube by SFC keys
template<class KeyType, class T>
void sortBySfcKey(std::vector<T>& x, std::vector<T>& y, std::vector<T>& z)
{
    assert(x.size() == y.size() && y.size() == z.size());
    size_t blockSize = x.size();

    cstone::Box<T> box(0, 1);

    std::vector<KeyType> keys(blockSize);
    computeSfcKeys(x.data(), y.data(), z.data(), cstone::sfcKindPointer(keys.data()), blockSize, box);

    std::vector<cstone::LocalIndex> sfcOrder(blockSize);
    std::iota(begin(sfcOrder), end(sfcOrder), cstone::LocalIndex(0));
    cstone::sort_by_key(begin(keys), end(keys), begin(sfcOrder));

    std::vector<T> buffer(blockSize);
    cstone::gather<cstone::LocalIndex>(sfcOrder, x.data(), buffer.data());
    std::swap(x, buffer);
    cstone::gather<cstone::LocalIndex>(sfcOrder, y.data(), buffer.data());
    std::swap(y, buffer);
    cstone::gather<cstone::LocalIndex>(sfcOrder, z.data(), buffer.data());
    std::swap(z, buffer);
}

//! @brief read x,y,z coordinates from an H5Part file (at step 0)
template<class Vector>
void readTemplateBlock(const std::string& block, IFileReader* reader, Vector& x, Vector& y, Vector& z)
{
    reader->setStep(block, -1, FileMode::independent);
    size_t blockSize = reader->numParticles();
    x.resize(blockSize);
    y.resize(blockSize);
    z.resize(blockSize);

    reader->readField("x", x.data());
    reader->readField("y", y.data());
    reader->readField("z", z.data());

    reader->closeStep();
}

//! @brief read file attributes into an associative container
inline void readFileAttributes(InitSettings& settings, const std::string& settingsFile, IFileReader* reader,
                               bool verbose)
{
    if (not settingsFile.empty())
    {
        reader->setStep(settingsFile, -1, FileMode::independent);

        auto fileAttributes = reader->fileAttributes();
        for (const auto& attr : fileAttributes)
        {
            if (std::find(idTagFsStrings.begin(), idTagFsStrings.end(), attr) != idTagFsStrings.end()) { continue; }
            int64_t sz = reader->fileAttributeSize(attr);
            if (sz == 1)
            {
                bool settingRecognized = settings.count(attr);
                settings[attr]         = {};
                reader->fileAttribute(attr, &settings[attr], sz);
                if (reader->rank() == 0 && verbose)
                {
                    if (settingRecognized)
                    {
                        std::cout << "Override setting from " << settingsFile << ": " << attr << " = " << settings[attr]
                                  << std::endl;
                    }
                    else
                    {
                        std::cout << "Setting from " << settingsFile << ": " << attr << " = " << settings[attr]
                                  << " not recognized " << std::endl;
                    }
                }
            }
        }
        reader->closeStep();
    }
}

//! @brief generate particle IDs at the beginning of the simulation initialization
template<cstone::execution::Policy Exec>
void generateParticleIDs(Exec exec, std::span<uint64_t> id)
{
    int rank = 0, numRanks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);

    std::vector<uint64_t> ranksLocalParticles(numRanks);
    size_t                localNumRanks = id.size();

    // fill ranksLocalParticles with the number of particles per rank
    MPI_Allgather(&localNumRanks, 1, MpiType<uint64_t>{}, ranksLocalParticles.data(), 1, MpiType<uint64_t>{},
                  MPI_COMM_WORLD);

    std::exclusive_scan(ranksLocalParticles.begin(), ranksLocalParticles.end(), ranksLocalParticles.begin(),
                        uint64_t(0));
    cstone::sequence(exec, id.data(), id.data() + id.size(), ranksLocalParticles[rank]);
}

template<class Dataset>
void initFieldsAtRest(Dataset& d, double m_part)
{
    cstone::fill(d.exec, d.m.begin(), d.m.end(), m_part);
    cstone::fill(d.exec, d.du_m1.begin(), d.du_m1.end(), 0.0);
    cstone::fill(d.exec, d.mui.begin(), d.mui.end(), d.muiConst);
    cstone::fill(d.exec, d.alpha.begin(), d.alpha.end(), d.alphamin);

    cstone::fill(d.exec, d.vx.begin(), d.vx.end(), 0.0);
    cstone::fill(d.exec, d.vy.begin(), d.vy.end(), 0.0);
    cstone::fill(d.exec, d.vz.begin(), d.vz.end(), 0.0);
    cstone::fill(d.exec, d.x_m1.begin(), d.x_m1.end(), 0.0);
    cstone::fill(d.exec, d.y_m1.begin(), d.y_m1.end(), 0.0);
    cstone::fill(d.exec, d.z_m1.begin(), d.z_m1.end(), 0.0);

    cstone::fill(d.exec, d.u.begin(), d.u.end(), 0.0);
    cstone::fill(d.exec, d.temp.begin(), d.temp.end(), 0.0);

    generateParticleIDs(d.exec, d.id);
}

/*! @brief mixed-IC mechanism: mark a fraction of the particles non-fluid (per-init option)
 *
 * Default selection (contiguous = false): a function of the particle id only (rank-count independent):
 * every stride-th global id is marked non-fluid, with stride = round(1/frac). The id % stride rule
 * spreads the marked particles over the whole domain — unlike id < f*N, which for glass ICs (where id
 * follows the global SFC order) would select one spatially contiguous corner chunk. The rule only
 * realizes fractions of the form 1/stride: frac > 0.5 is rejected (stride would round to 1, marking
 * every particle), and very small fractions clamp to stride = UINT64_MAX, which degenerates to marking only
 * the particle with ordinal id 0, because ids are numbered from 0 (0 % UINT64_MAX == 0).
 *
 * Contiguous selection (contiguous = true): marks exactly the ids < F * Ntotal (F = frac, Ntotal =
 * global particle count). For glass ICs this empties a rank entirely — temporary test-only variant
 * for the zero-fluid-rank config (b); never used for production mixed runs.
 *
 * Idempotent: the selection is a pure function of the particle id, so re-marking an already-marked
 * dataset with the same fraction re-marks the same ids. A restart from a ptype-less dump zero-fills ptype
 * first (restoreDataset) and then marks. Marks are only ever set, never cleared, so re-marking with a
 * DIFFERENT fraction would union the classes (particles marked under either rule stay non-fluid).
 * applyNonFluidFraction guards against this: a dump whose ptype dataset was restored (see
 * ParticlesData::ptypeRestoredFromFile) is not re-marked and a fraction change on restart is rejected
 * (resolveNonFluidMarking). Looking at the file's datasets, rather than scanning ptype content, also
 * recognizes a restored dump whose ptype is legitimately all-fluid (e.g. all non-fluid particles already
 * consumed), which must not be re-marked.
 * GPU mechanics: generateParticleIDs is
 * host-MPI code, so ids are copied D2H, the selection runs on the host and ptype is uploaded H2D — no
 * kernels, no new .cu (host TU).
 *
 * Requires the ptype particle-class field: only the ve-pt propagator conserves ptype, i.e. it is the only
 * propagator for which the field gets allocated in ParticlesData::resize. With any other propagator ptype
 * is an empty vector, so this function throws instead of writing out of bounds / passing a nullptr to CUDA.
 */
template<class Dataset>
void markNonFluidFraction(Dataset& d, double frac, bool contiguous = false, MPI_Comm comm = MPI_COMM_WORLD)
{
    // NaN fails both comparisons and would reach 1.0/frac -> uint64 conversion, so reject it explicitly
    if (std::isnan(frac) || frac < 0.0 || frac > 1.0)
    {
        throw std::runtime_error("nonfluid fraction must be in [0:1]\n");
    }
    if (frac == 0.0) { return; }
    if (frac > 0.5 && not contiguous)
    {
        throw std::runtime_error("nonfluid fraction > 0.5 requires contiguous selection (--nonfluid-contiguous): "
                                 "the id % stride rule cannot realize it (stride rounds to 1, i.e. every particle "
                                 "marked)\n");
    }
    //! @brief ptype is only allocated by propagators that conserve it (ve-pt); guard before any ptype access,
    //! this also covers the restart path where the fraction is read from the dump's file attributes. The two
    //! checks are distinct: isAllocated is a field-state query (a legitimately allocated but zero-length ptype
    //! of a rank without particles keeps working), while the size check rejects a ptype that was never resized
    //! to the particle count or only partially so, which would run the copies below off the end of the buffer
    if (not d.isAllocated("ptype"))
    {
        throw std::runtime_error("nonfluid fraction requires the particle-class field 'ptype', which is only "
                                 "allocated by the 've-pt' propagator; the selected propagator does not allocate "
                                 "'ptype'. Use --prop ve-pt or drop --nonfluid-frac\n");
    }
    if (d.ptype.size() != d.id.size())
    {
        throw std::runtime_error("markNonFluidFraction: ptype has " + std::to_string(d.ptype.size()) +
                                 " entries, but there are " + std::to_string(d.id.size()) +
                                 " particles\n");
    }

    size_t                localCount = d.id.size();
    std::vector<uint64_t> idHost(localCount);
    std::vector<uint8_t>  ptypeHost(localCount);
    if constexpr (Dataset::useGpu)
    {
        cstone::memcpyD2HAsync(d.exec, cstone::rawPtr(d.id), localCount, idHost.data());
        cstone::memcpyD2HAsync(d.exec, cstone::rawPtr(d.ptype), localCount, ptypeHost.data());
        cstone::syncGpu(d.exec);
    }
    else
    {
        std::copy(d.id.begin(), d.id.end(), idHost.begin());
        std::copy(d.ptype.begin(), d.ptype.end(), ptypeHost.begin());
    }

    //! Ids may carry the tagging bits (runTagging runs before this function) and the IAD regularization
    //! bit; neither is part of the particle ordinal, so mask them off before the class selection compares
    //! ids. Without this, a tagged id (>= 2^54) is never < markCount and changes the residue for the spread
    //! rule.
    constexpr uint64_t idOrdinalMask = ~(taggingCheckMask | (uint64_t(1) << IDLayout::iadRegBit));

    if (contiguous)
    {
        // Ntotal via the same host Allgather as generateParticleIDs; id < F*Ntotal (round-to-nearest).
        // Use the caller's communicator (the simulation communicator) rather than a hardcoded world: the
        // per-rank counts and hence their sum are the same for any communicator over the same rank group.
        int numRanks = 0;
        MPI_Comm_size(comm, &numRanks);
        std::vector<uint64_t> ranksLocalParticles(numRanks);
        MPI_Allgather(&localCount, 1, MpiType<uint64_t>{}, ranksLocalParticles.data(), 1, MpiType<uint64_t>{}, comm);
        uint64_t globalCount = std::accumulate(ranksLocalParticles.begin(), ranksLocalParticles.end(), uint64_t(0));
        uint64_t markCount   = frac * globalCount + 0.5;
        for (size_t i = 0; i < localCount; ++i)
        {
            if ((idHost[i] & idOrdinalMask) < markCount) { ptypeHost[i] = 1; }
        }
    }
    else
    {
        // Guard the FP->integer conversion: 1/frac overflows uint64 for tiny positive frac (UB). Clamping to
        // u64Max only prevents the UB, it does not make the rule mark nothing: ordinal id 0 satisfies
        // 0 % u64Max == 0, so exactly that one particle is marked.
        constexpr uint64_t u64Max = std::numeric_limits<uint64_t>::max();
        double             invFrac = 1.0 / frac;
        uint64_t           stride =
            invFrac >= static_cast<double>(u64Max) ? u64Max : static_cast<uint64_t>(invFrac + 0.5);
        for (size_t i = 0; i < localCount; ++i)
        {
            if ((idHost[i] & idOrdinalMask) % stride == 0) { ptypeHost[i] = 1; }
        }
    }

    //! @brief the marked non-fluid h keeps its IC value (gravity softening) and feeds egrav and
    //! accelerationTimestep — assert it stays finite/sane
    //!
    //! The check is reduced across ranks: the contiguous selection above already entered a collective
    //! (MPI_Allgather), so a rank-local throw would abort a subset of the ranks and leave the rest in a
    //! mismatched collective. Participation is unconditional (a rank owning no particle contributes "ok"),
    //! which is safe because applyNonFluidFraction enters this function on all ranks. The reduction is
    //! skipped when MPI has not been initialized, so the unit tests can call this function without mpirun.
    {
        int localInvalid = 0;
        if (localCount > 0)
        {
            auto [hMin, hMax] = cstone::minMax(d.exec, cstone::rawPtr(d.h), cstone::rawPtr(d.h) + localCount);
            if (not std::isfinite(hMin) || not std::isfinite(hMax) || hMin <= 0) { localInvalid = 1; }
        }

        int globalInvalid = localInvalid;
        int mpiInitialized = 0;
        MPI_Initialized(&mpiInitialized);
        if (mpiInitialized)
        {
            MPI_Allreduce(&localInvalid, &globalInvalid, 1, MPI_INT, MPI_MAX, comm);
        }
        if (globalInvalid)
        {
            throw std::runtime_error("markNonFluidFraction: IC smoothing lengths are not finite/positive\n");
        }
    }

    if constexpr (Dataset::useGpu)
    {
        cstone::memcpyH2DAsync(d.exec, ptypeHost.data(), localCount, cstone::rawPtr(d.ptype));
        cstone::syncGpu(d.exec);
    }
    else { std::copy(ptypeHost.begin(), ptypeHost.end(), d.ptype.begin()); }
}

/*! @brief whether @p d holds any non-fluid particles on the local rank
 *
 * A content query (used as a safety fallback for pre-marked ICs): an empty or unallocated ptype yields
 * false. Whether a dump's classes were restored is decided from the input file's datasets (see
 * ParticlesData::ptypeRestoredFromFile), not from this content scan, because a restored dump can legitimately
 * hold no non-fluid particle (e.g. after all were consumed). ptype is copied to the host, which costs one
 * D2H transfer per init on GPU (acceptable at initialization.) This is a purely local query over the rank's
 * owned particles, _not_ a global property: a rank may own no non-fluid particles while others do. Callers
 * that make a collective decision must reduce the result across ranks first (see globalNonFluidRestored).
 */
template<class Dataset>
bool hasNonFluidParticles(const Dataset& d)
{
    if (not d.isAllocated("ptype") or d.ptype.empty()) { return false; }

    const auto& ptype = cstone::toHost(d.ptype);
    return std::any_of(ptype.begin(), ptype.end(), [](auto p) { return p != 0; });
}

/*! @brief combine the per-rank "ptype restored/marked" flags into one global decision
 *
 * The local query is not a global property: a rank can own no non-fluid particle even though the dataset
 * has some, so every rank must agree on the branch taken by applyNonFluidFraction. MPI_MAX over ints is
 * the required collective. Kept as a free function so the reduction itself is unit-testable.
 */
inline bool globalNonFluidRestored(bool localRestored, MPI_Comm comm)
{
    int local = localRestored ? 1 : 0, global = 0;
    MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MAX, comm);
    return global != 0;
}

//! @brief decision of whether the non-fluid fraction still has to be marked into the dataset
struct NonFluidMarking
{
    enum class Action
    {
        //!< nothing to mark: no fraction was requested or persisted, or ptype is already restored and the
        //!< persisted fraction is unchanged by the CLI request (see resolveNonFluidMarking)
        none,
        mark,         //!< mark the effective fraction with markNonFluidFraction
        keepRestored, //!< ptype restored from the dump is kept, the CLI fraction is ignored
        conflict      //!< CLI fraction differs from the persisted one on a ptype-restored dataset
    };

    Action action = Action::none;
    double frac   = 0.0; //!< effective fraction, the CLI value wins over the persisted one
};

/*! @brief decide whether and with which fraction the non-fluid classes have to be marked
 *
 * @param cliFrac         fraction requested on the command line, <= 0 if not given
 * @param persistedFrac   fraction persisted in the input file's attributes, if any
 * @param restoredClasses whether the dataset already contains non-fluid particles from a dump; must be the
 *                        MPI-reduced (global) flag, not a per-rank local value, so that all ranks agree
 * @return the effective fraction and the action to take
 *
 * Restored classes are never re-marked, because marks can only be set, not cleared: re-marking with a
 * different fraction would union the particle classes. An explicit CLI fraction that differs from the
 * persisted one is therefore reported as a conflict, while a matching (or absent) CLI fraction silently
 * keeps the restored ptype.
 *
 * Action::none is returned if the effective fraction is <= 0 (no CLI and no persisted fraction), and for a
 * restored ptype whose persisted fraction is unchanged: either the CLI fraction equals the persisted one, or
 * the CLI value is absent and the persisted fraction already describes the restored classes.
 */
inline NonFluidMarking resolveNonFluidMarking(double cliFrac, std::optional<double> persistedFrac, bool restoredClasses)
{
    NonFluidMarking plan;
    plan.frac = cliFrac > 0.0 ? cliFrac : persistedFrac.value_or(0.0);
    if (plan.frac <= 0.0) { return plan; }

    if (not restoredClasses)
    {
        plan.action = NonFluidMarking::Action::mark;
        return plan;
    }

    if (cliFrac > 0.0 and persistedFrac and std::abs(cliFrac - *persistedFrac) > 1e-12)
    {
        plan.action = NonFluidMarking::Action::conflict;
    }
    else if (cliFrac > 0.0 and not persistedFrac) { plan.action = NonFluidMarking::Action::keepRestored; }

    return plan;
}

//! @brief Used to read the default values of dataset attributes
class BuiltinReader
{
public:
    using FieldType = util::Reduce<std::variant, util::Map<std::add_pointer_t, IO::Types>>;

    explicit BuiltinReader(InitSettings& attrs)
        : attributes_(attrs)
    {
    }

    [[nodiscard]] static int rank() { return -1; }

    void stepAttribute(const std::string& key, FieldType val, int64_t /*size*/)
    {
        std::visit([this, &key](auto arg) { attributes_[key] = *arg; }, val);
    };

private:
    //! @brief reference to attributes
    InitSettings& attributes_;
};

//! @brief build up an associative container with test case settings
template<class Dataset>
[[nodiscard]] InitSettings buildSettings(Dataset&& d, const InitSettings& testCaseSettings,
                                         const std::string& settingsFile, IFileReader* reader)
{
    InitSettings settings;
    // first layer: class member defaults in code
    BuiltinReader extractor(settings);
    d.hydro.loadOrStoreAttributes(&extractor);

    // second layer: test-case specific settings
    for (const auto& kv : testCaseSettings)
    {
        settings[kv.first] = kv.second;
    }

    // third layer: settings override by file given on commandline (highest precedence)
    readFileAttributes(settings, settingsFile, reader, true);

    return settings;
}

} // namespace sphexa
