add_subdirectory(hydro_turb)

set(UNIT_TESTS
        eos.cpp
        kernels.cpp
        positions.cpp
        ptypes.cpp
        std.cpp
        table_creation.cpp
        timestep.cpp
        ve.cpp
)

set(testname sph_tests)
add_executable(${testname} ${UNIT_TESTS})

target_compile_options(${testname} PRIVATE -Wall -Wextra -Wno-unknown-pragmas)
# timestep.cpp includes sph/ts_global.hpp, which includes <mpi.h>; sph itself does not carry the MPI
# include path or link flags, so the test target has to (same as main/test)
target_include_directories(${testname} PRIVATE ${MPI_CXX_INCLUDE_PATH} ${CSTONE_DIR} ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(${testname} PRIVATE ${MPI_CXX_LIBRARIES} GTest::gtest_main)
add_test(NAME ${testname} COMMAND ${testname})

install(TARGETS ${testname} RUNTIME DESTINATION ${CMAKE_INSTALL_SBINDIR}/hydro)
install(FILES ${PROJECT_SOURCE_DIR}/test/example_data.txt DESTINATION ${CMAKE_INSTALL_SBINDIR}/hydro)

# create a symbolic link in the build directory to the example data file
add_custom_command(TARGET ${testname} PRE_BUILD
        COMMAND ${CMAKE_COMMAND} -E create_symlink
        ${PROJECT_SOURCE_DIR}/test/example_data.txt $<TARGET_FILE_DIR:${testname}>/example_data.txt)

set(UNIT_TESTS_GPU eos.cu ptypes.cu timestep.cu)

if (CMAKE_SPH_EXA_WITH_HIPHIP_COMPILER)
    set_source_files_properties(${UNIT_TESTS_GPU} PROPERTIES LANGUAGE HIP)
endif ()

if (SPH_EXA_WITH_CUDA OR SPH_EXA_WITH_HIP)
    set(testname sph_gpu_tests)
    add_executable(${testname} ${UNIT_TESTS_GPU})

    # timestep.cu includes sph/ts_global.hpp, which includes <mpi.h>; sph itself does not carry the MPI
    # include path or link flags, so the test target has to (same as main/test). These tests only exercise
    # the GPU device kernels: computeTimestep is not called here, it is reached through the propagators.
    target_include_directories(${testname} PRIVATE ${MPI_CXX_INCLUDE_PATH} ${CSTONE_DIR} ${PROJECT_SOURCE_DIR}/include)
    target_link_libraries(${testname} PRIVATE sph_gpu ${MPI_CXX_LIBRARIES} GTest::gtest_main)
    # the timestep guard tests use cstone GPU primitives (minMax, DeviceVector)
    if (TARGET cstone_gpu)
        target_link_libraries(${testname} PRIVATE cstone_gpu)
    endif ()
    add_test(NAME ${testname} COMMAND ${testname})

    install(TARGETS ${testname} RUNTIME DESTINATION ${CMAKE_INSTALL_SBINDIR}/hydro)
    install(FILES ${PROJECT_SOURCE_DIR}/test/example_data.txt DESTINATION ${CMAKE_INSTALL_SBINDIR}/hydro)

endif()

if (SPH_EXA_WITH_HIP)
    set_target_properties(${testname} PROPERTIES LINKER_LANGUAGE CXX)
    target_link_libraries(${testname} PRIVATE cstone_thrust_incl)
endif ()
