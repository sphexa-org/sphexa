/*
 * MIT License
 *
 * SPH-EXA
 * Copyright (c) 2024 CSCS, ETH Zurich, University of Basel, University of Zurich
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
 * @brief SPH-EXA application front-end and main function
 *
 * @author Ruben Cabezon <ruben.cabezon@unibas.ch>
 * @author Aurelien Cavelan
 * @author Jose A. Escartin <ja.escartin@gmail.com>
 * @author Sebastian Keller <sebastian.f.keller@gmail.com>
 */

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include "cstone/domain/domain.hpp"

#include "init/factory.hpp"
#include "init/utils.hpp"
#include "io/arg_parser.hpp"
#include "io/factory.hpp"
#include "observables/factory.hpp"
#include "propagator/factory.hpp"
#include "sph/types.hpp"
#include "util/timer.hpp"
#include "util/utils.hpp"

#include "simulation_data.hpp"

#ifdef SPH_EXA_USE_CATALYST2
#include "catalyst_adaptor.h"
using VizAdaptor = viz::CatalystAdaptor;
#elif SPH_EXA_USE_ASCENT
#include "ascent_adaptor.h"
using VizAdaptor = viz::AscentAdaptor;
#endif

#ifdef USE_CUDA
using Exec          = cstone::execution::Gpu;
constexpr Exec exec = cstone::execution::gpuDefaultStream;
#else
using Exec          = cstone::execution::Cpu;
constexpr Exec exec = cstone::execution::cpu;
#endif

namespace fs = std::filesystem;
using namespace sphexa;

bool stopConditionReached(size_t iteration, double time, const std::string& maxStepStr);
bool syncedWallClockElapsed(float totalTimeElapsed, float wallClockLimit, float dt);
void printHelp(char* binName, int rank);
int  getNumLocalRanks(int);

int main(int argc, char** argv)
{
    MPIScope mpi;
    auto [rank, numRanks] = mpi.info();

    const ArgParser parser(argc, (const char**)argv);

    if (parser.exists("-h") || parser.exists("--h") || parser.exists("-help") || parser.exists("--help"))
    {
        printHelp(argv[0], rank);
        return EXIT_SUCCESS;
    }

    using Dataset = SimulationData<Exec>;
    using Domain  = cstone::Domain<sph::SphTypes::KeyType, sph::SphTypes::CoordinateType, Exec>;

    const std::string        initCond             = parser.get("--init");
    const size_t             problemSize          = parser.get("-n", 50);
    const std::string        glassBlock           = parser.get("--glass");
    const std::string        propChoice           = parser.get("--prop", std::string("ve"));
    const std::string        maxStepStr           = parser.get("-s", std::string("200"));
    std::vector<std::string> writeExtra           = parser.getCommaList("--wextra");
    std::vector<std::string> outputFields         = parser.getCommaList("-f");
    const bool               ascii                = parser.exists("--ascii");
    const bool               quiet                = parser.exists("--quiet");
    const bool               avClean              = parser.exists("--avclean");
    const int                simDuration          = parser.get("--duration", std::numeric_limits<int>::max());
    const std::string        writeFreqStr         = parser.get("-w", std::string("0"));
    const bool               writeEnabled         = writeFreqStr != "0" || !writeExtra.empty();
    const std::string        profFreqStr          = parser.get("--profile", maxStepStr);
    const bool               profEnabled          = parser.exists("--profile") || writeEnabled;
    const std::string        pmroot               = parser.get("--pmroot", std::string("")); // /sys/cray/pm_counters
    std::string              outFile              = parser.get("-o", "dump_" + removeModifiers(initCond));
    std::string              profFile             = parser.get("-op", std::string("profile"));
    const bool               disableNeighborLists = parser.exists("--disable-neighbor-lists");
    const double             nonFluidFrac         = parser.get("--nonfluid-frac", 0.0);
    const bool               nonFluidContiguous   = parser.exists("--nonfluid-contiguous");

    //! @brief validate the non-fluid fraction in the driver, rank-uniformly (every rank parses the same command
    //! line), instead of relying on the guards inside markNonFluidFraction: those are only reached when classes
    //! are actually marked, so NaN (std::stod accepts "nan") and negative values would silently behave like
    //! "option absent" and a malformed request would go unreported on a restart that keeps restored classes.
    //! The feasibility rule for a fraction > 0.5 without --nonfluid-contiguous is deliberately left to
    //! markNonFluidFraction: it must only fire when the fraction is actually marked, otherwise a restart whose
    //! restored ptype already encodes such a persisted fraction would abort without marking anything.
    if (std::isnan(nonFluidFrac) || nonFluidFrac < 0.0 || nonFluidFrac > 1.0)
    {
        throw std::runtime_error("--nonfluid-frac must be in [0, 1], got " + std::to_string(nonFluidFrac) + "\n");
    }
    //! --nonfluid-contiguous only modifies how a fraction is marked, it has no effect on its own. Requiring an
    //! explicit fraction here also keeps a restart from silently switching the (persisted) fraction to the
    //! contiguous rule.
    if (nonFluidContiguous && nonFluidFrac <= 0.0)
    {
        throw std::runtime_error("--nonfluid-contiguous requires an explicit --nonfluid-frac\n");
    }

    std::ofstream nullOutput("/dev/null");
    std::ostream& output = (quiet || rank) ? nullOutput : std::cout;
    std::ofstream constantsFile(fs::path(outFile).parent_path() / fs::path("constants.txt"));

    //! @brief evaluate user choice for different kind of actions
    auto fileWriter  = fileWriterFactory(ascii, MPI_COMM_WORLD);
    auto fileReader  = fileReaderFactory(ascii, MPI_COMM_WORLD);
    auto simInit     = initializerFactory<Dataset>(initCond, glassBlock, fileReader.get());
    auto propagator  = propagatorFactory<Domain, Dataset>(propChoice, avClean, output, rank, simInit->constants());
    auto observables = observablesFactory<Dataset>(simInit->constants(), constantsFile);

    //! @brief per-init mixed-IC option: applied inside simInit->init() after initImpl and runTagging, before
    //! the first sync which stamps halo ptype and computes the fluid layout
    simInit->setNonFluidFraction(nonFluidFrac, nonFluidContiguous);

    Dataset simData;
    simData.comm = MPI_COMM_WORLD;

    Timer totalTimer(output);
    MPI_Barrier(MPI_COMM_WORLD);
    totalTimer.start();

    propagator->addCounters(pmroot, getNumLocalRanks(numRanks));
    propagator->activateFields(simData);
    //! @brief --nonfluid-frac needs the ptype particle-class field. Whether ptype is allocated is decided by the
    //! propagator's field activation (only ve-pt conserves ptype), so reject an incompatible combination here, with
    //! a clear message, instead of relying on the check inside markNonFluidFraction alone
    if (nonFluidFrac > 0.0 and not simData.hydro.isAllocated("ptype"))
    {
        throw std::runtime_error("--nonfluid-frac requires the particle-class field 'ptype', which is only "
                                 "allocated by the 've-pt' propagator, but --prop " +
                                 propChoice + " was selected\n");
    }
    propagator->load(initCond, fileReader.get());
    auto box = simInit->init(rank, numRanks, problemSize, simData, fileReader.get());

    auto& d = simData.hydro;
    simData.setOutputFields(outputFields.empty() ? propagator->conservedFields() : outputFields);

    if (disableNeighborLists) d.disableNeighborLists();

    if (parser.exists("--G")) { d.g = parser.get<double>("--G"); }
    bool  haveGrav = (d.g != 0.0);
    float theta    = parser.get("--theta", haveGrav ? 0.5f : 1.0f);

    if (!parser.exists("-o")) { outFile += fileWriter->suffix(); }
    if (writeEnabled)
    {
        //! @brief persist the effective non-fluid fraction with the IC: it travels into the dump's file attributes
        //! and lets a restart detect a changed fraction request (see applyNonFluidFraction). Persist what was
        //! actually applied, not the raw CLI request: when restored ptype ignored the request, no fraction is written.
        InitSettings extra;
        double       persistFrac = simInit->nonFluidFractionToPersist();
        if (persistFrac > 0.0) { extra[nonFluidFracKey] = persistFrac; }
        writeSettings(simInit->constants(), outFile, fileWriter.get(), extra);
    }
    if (rank == 0) { std::cout << "Data generated for " << d.numParticlesGlobal << " global particles\n"; }

    uint64_t bucketSizeFocus = 64;
    // ~100 global nodes per rank to decompose the domain with +-1% accuracy
    uint64_t bucketSize = std::max(bucketSizeFocus, d.numParticlesGlobal / (100 * numRanks));
    Domain   domain(exec, rank, numRanks, bucketSize, bucketSizeFocus, theta, MPI_COMM_WORLD, box);
    domain.setGrowthAllocRate(simData.hydro.getAllocGrowthRate());

    propagator->sync(domain, simData);
    if (rank == 0) std::cout << "Domain synchronized, nLocalParticles " << d.x.size() << std::endl;

#ifdef SPH_EXA_WITH_VISUALIZATION
    VizAdaptor viz(argc, argv);
#endif

    size_t startIteration    = d.iteration;
    bool   isOutputTriggered = false;

    for (bool keepRunning = true; keepRunning; d.iteration++)
    {
        propagator->computeForces(domain, simData);
        box = domain.box();

        if (propagator->isSynced())
        {
            observables->computeAndWrite(simData, domain.startIndex(), domain.endIndex(), box);
        }

        bool isWallClockReached = syncedWallClockElapsed(totalTimer.elapsed(), simDuration, propagator->stepElapsed());

        isOutputTriggered =
            (isOutputStep(d.iteration, writeFreqStr) || isOutputTime(d.ttot - d.minDt, d.ttot, writeFreqStr) ||
             isExtraOutputStep(d.iteration, d.ttot - d.minDt, d.ttot, writeExtra) ||
             (isWallClockReached && writeEnabled) || isOutputTriggered) &&
            d.iteration > startIteration;

        if (isOutputTriggered && propagator->isSynced())
        {
            fileWriter->addStep(domain.startIndex(), domain.endIndex(), outFile);
            simData.hydro.loadOrStoreAttributes(fileWriter.get());
            box.loadOrStore(fileWriter.get());
            propagator->saveFields(fileWriter.get(), domain.startIndex(), domain.endIndex(), simData, box);
            propagator->save(fileWriter.get());
            fileWriter->closeStep();
            isOutputTriggered = false;
        }
        keepRunning = not(stopConditionReached(d.iteration, d.ttot, maxStepStr) || isWallClockReached) ||
                      not propagator->isSynced();

#ifdef SPH_EXA_WITH_VISUALIZATION
        viz.execute(d, domain.startIndex(), domain.endIndex());
#endif

        propagator->integrate(domain, simData);
        propagator->printIterationTimings(domain, simData);

        if (isOutputStep(d.iteration, profFreqStr) || isOutputTime(d.ttot - d.minDt, d.ttot, profFreqStr) ||
            isWallClockReached)
        {
            auto fileWriterSeq = fileWriterFactory(ascii, MPI_COMM_WORLD, true);
            if (profEnabled) { propagator->writeMetrics(fileWriterSeq.get(), profFile); }
        }
    }
    totalTimer.step("Total execution time of " + std::to_string(d.iteration - startIteration) + " iterations of " +
                    initCond + " up to t = " + std::to_string(d.ttot));

    constantsFile.close();

    return EXIT_SUCCESS;
}

//! @brief check whether the stop conditions based on evolved time (not wall-clock) or iteration count are reached
bool stopConditionReached(size_t iteration, double time, const std::string& maxStepStr)
{
    bool lastIteration = strIsIntegral(maxStepStr) && iteration >= std::stoull(maxStepStr);
    bool simTimeLimit  = !strIsIntegral(maxStepStr) && time > std::stod(maxStepStr);

    return lastIteration || simTimeLimit;
}

/*! @brief check whether wall clock limit was reached on any rank
 *
 * We do this to account for the fact that the total runtime timestamp might not be taken at exactly the same moment
 * across ranks.
 */
bool syncedWallClockElapsed(float totalTimeElapsed, float wallClockLimit, float dt)
{
    // if total time elapsed is getting close to (within dt) of the limit
    if (totalTimeElapsed + dt > wallClockLimit)
    {
        int isLimitReachedAny = totalTimeElapsed > wallClockLimit;
        mpiAllreduce(MPI_IN_PLACE, &isLimitReachedAny, 1, MPI_SUM, MPI_COMM_WORLD);
        return isLimitReachedAny;
    }
    return false;
}

int getNumLocalRanks(int defValue)
{
    return getenv("SLURM_NTASKS_PER_NODE") == nullptr ? defValue : std::stoi(getenv("SLURM_NTASKS_PER_NODE"));
}

void printHelp(char* name, int rank)
{
    if (rank == 0)
    {
        printf("\nUsage:\n\n");
        printf("%s [OPTIONS]\n", name);
        printf("\nWhere possible options are:\n\n");

        printf("\t--init \t\t Test case selection (evrard, sedov, noh, isobaric-cube, wind-shock, turbulence)\n"
               "\t\t\t or an HDF5 file with initial conditions\n\n");
        printf("\t-n NUM \t\t Initialize data with (approx when using glass blocks) NUM^3 global particles [50]\n");
        printf("\t--glass FILE\t Use glass block as template to generate initial x,y,z configuration\n\n");

        printf("\t--theta NUM \t Gravity accuracy parameter [default 0.5 when self-gravity is active]\n\n");

        printf("\t--G NUM \t Gravitational constant [default dependent on test-case selection]\n\n");

        printf("\t--prop STRING \t Choice of SPH propagator [default: modern SPH]. For standard SPH, use \"std\" \n\n");

        printf("\t-s NUM \t\t int(NUM):  Number of iterations (time-steps) [200],\n\
                \t real(NUM): Time of simulation (time-model)\n\n");

        printf("\t--wextra LIST \t Comma-separated list of steps (integers) or ~times (floating point)\n"
               "\t\t\t at which to trigger file output\n"
               "\t\t\t e.g.: --wextra 1,10,0.77 (output at after iteration 1 and 10 and at simulation time 0.77s\n\n");

        printf("\t-w NUM \t\t NUM<=0:    Disable file output [default],\n\
                \t int(NUM):  Dump particle data every NUM iteration steps,\n\
                \t real(NUM): Dump particle data every NUM seconds of simulation (not wall-clock) time \n\n");

        printf("\t-f LIST \t Comma-separated list of field names to write for each dump.\n"
               "\t\t\t e.g: -f x,y,z,h,rho\n"
               "\t\t\t If omitted, the list will be set to all conserved fields,\n"
               "\t\t\t resulting in a restartable output file\n\n");

        printf("\t--ascii \t Dump file in ASCII format [binary HDF5 by default]\n\n");

        printf("\t--outDir PATH \t Path to directory where output will be saved [./].\n\
                \t Note that directory must exist and be provided with ending slash,\n\
                \t e.g: --outDir /home/user/folderToSaveOutputFiles/\n\n");

        printf("\t--quiet \t Don't print anything to stdout\n\n");

        printf("\t--duration \t Maximum wall-clock run time of the simulation in seconds.[MAX_INT]\n\n");

        printf("\t--profile \t\t Enable profiling output,\n\
                \t Profiling is enabled by default if file output is enabled.\n\n");

        printf("\t--profileFreq NUM \t\t [default]: the profiling data is outputted at the end of the simulation,\n\
                \t NUM<=0:    Disable profiling output,\n\
                \t int(NUM):  Dump profiling data every NUM iteration steps,\n\
                \t real(NUM): Dump profiling data every NUM seconds of simulation (not wall-clock) time \n\n");

        printf("\t--disable-neighbor-lists \t Disable neighbor lists and instead always traverse the full octree\n\
                \t for finding particle-particle interactions\n\n");

        printf("\t--nonfluid-frac F \t Mark fraction F of the particles as non-fluid (gravity-only).\n\
                \t Per-init option, persisted with the IC. A restart keeps the ptype provided by the input\n\
                \t dump: if the dump contains the ptype dataset, --nonfluid-frac is ignored (the stored\n\
                \t classes are kept, even if they are all fluid) and a different persisted fraction is\n\
                \t rejected; dumps without ptype are marked from scratch.\n\
                \t Valid range [0:0.5], or [0:1] with --nonfluid-contiguous. [default 0]\n\n");

        printf("\t--nonfluid-contiguous \t Use contiguous selection (ids < F*Ntotal) with --nonfluid-frac instead\n\
                \t of the spread rule; can empty a rank. Requires --nonfluid-frac. Temporary test-only option.\n\n");
    }
}
