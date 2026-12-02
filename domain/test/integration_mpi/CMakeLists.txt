include(cstone_add_mpi_test)

# workaround for compiling MPI with nvcc on cray systems
if (CSTONE_WITH_CUDA AND MPI_CXX_INCLUDE_PATH STREQUAL "" AND DEFINED ENV{CRAY_MPICH2_DIR} OR DEFINED ENV{CRAY_MPICH_DIR})
    message(STATUS "Applying MPI include workaround on CRAY")
    set(MPI_CXX_INCLUDE_PATH $ENV{MPICH_DIR}/include)
endif ()

cstone_add_mpi_test(TARGET globaloctree TESTNAME GlobalTreeTests RANKS 2 LABELS "2r;cpu" SOURCES globaloctree.cpp)
cstone_add_mpi_test(TARGET exchange_halos TESTNAME GlobalHaloExchange RANKS 2 LABELS "2r;cpu" SOURCES exchange_halos.cpp)
cstone_add_mpi_test(TARGET box_mpi TESTNAME GlobalBox RANKS 2 LABELS "2r;cpu" SOURCES box_mpi.cpp)
cstone_add_mpi_test(TARGET exchange_focus TESTNAME GlobalFocusExchange RANKS 2 LABELS "2r;cpu" SOURCES exchange_focus.cpp)
cstone_add_mpi_test(TARGET exchange_keys TESTNAME GlobalKeyExchange RANKS 2 LABELS "2r;cpu" SOURCES exchange_keys.cpp)
cstone_add_mpi_test(TARGET domain_2ranks TESTNAME GlobalDomain2Ranks RANKS 2 LABELS "2r;cpu" SOURCES domain_2ranks.cpp)
cstone_add_mpi_test(TARGET domain_resize TESTNAME GlobalDomainResize RANKS 2 LABELS "2r;cpu" SOURCES domain_resize.cpp)

cstone_add_mpi_test(TARGET treedomain TESTNAME GlobalDomainTreeIntregration RANKS 12 LABELS "12r;cpu" SOURCES treedomain.cpp)
cstone_add_mpi_test(TARGET exchange_general TESTNAME GeneralFocusExchange RANKS 12 LABELS "12r;cpu" SOURCES exchange_general.cpp)
cstone_add_mpi_test(TARGET exchange_domain TESTNAME GlobalDomainExchange RANKS 12 LABELS "12r;cpu" SOURCES exchange_domain.cpp)
cstone_add_mpi_test(TARGET focus_tree TESTNAME FocusTreeIntregration RANKS 12 LABELS "12r;cpu" SOURCES focus_tree.cpp)
cstone_add_mpi_test(TARGET domain_nranks TESTNAME GlobalDomainNRanks RANKS 12 LABELS "12r;cpu" SOURCES domain_nranks.cpp)

if (CSTONE_WITH_CUDA OR CSTONE_WITH_HIP)
    cstone_add_mpi_test(TARGET exchange_general_gpu TESTNAME ExchangeGeneralGpu RANKS 4 LABELS "4r;gpu" SOURCES exchange_general_gpu.cpp GPU)
    cstone_add_mpi_test(TARGET exchange_halos_gpu TESTNAME GlobalHaloExchangeGpu RANKS 2 LABELS "2r;gpu" SOURCES exchange_halos_gpu.cpp GPU)
    cstone_add_mpi_test(TARGET exchange_domain_gpu TESTNAME GlobalDomainExchangeGpu RANKS 2 LABELS "2r;gpu" SOURCES exchange_domain_gpu.cpp GPU)
    cstone_add_mpi_test(TARGET assignment_gpu TESTNAME AssignmentGpu RANKS 2 LABELS "2r;gpu" SOURCES assignment_gpu.cpp GPU)
    cstone_add_mpi_test(TARGET domain_gpu TESTNAME DomainGpu RANKS 2 LABELS "2r;gpu" SOURCES domain_gpu.cpp GPU)
endif ()
