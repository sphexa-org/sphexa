include(cstone_add_test)

function(cstone_add_mpi_test)
    cmake_parse_arguments(ARG "GPU" "TARGET;TESTNAME;RANKS;LABELS" "SOURCES;LINK;INCLUDE" ${ARGN})

    if(NOT ARG_SOURCES)
        message(FATAL_ERROR "cstone_add_mpi_test: SOURCES required")
    endif()

    list(APPEND ARG_SOURCES test_main.cpp)

    add_executable(${ARG_TARGET} ${ARG_SOURCES})
    target_include_directories(${ARG_TARGET} PRIVATE ${PROJECT_SOURCE_DIR}/include)
    target_include_directories(${ARG_TARGET} PRIVATE ${PROJECT_SOURCE_DIR}/test)
    target_include_directories(${ARG_TARGET} PRIVATE ${MPI_CXX_INCLUDE_PATH})
    target_compile_options(${ARG_TARGET} PRIVATE -Wno-unknown-pragmas)
    target_link_libraries(${ARG_TARGET} PRIVATE ${MPI_CXX_LIBRARIES} GTest::gtest_main)

    if(ARG_INCLUDE)
        target_include_directories(${ARG_TARGET} PRIVATE ${ARG_INCLUDE})
    endif()

    if(ARG_LINK)
        target_link_libraries(${ARG_TARGET} PRIVATE ${ARG_LINK})
    endif()

    cstone_add_test(${ARG_TESTNAME} EXECUTABLE ${ARG_TARGET} RANKS ${ARG_RANKS})
    set_tests_properties(${ARG_TESTNAME} PROPERTIES LABELS "${ARG_LABELS}")
    install(TARGETS ${ARG_TARGET} RUNTIME DESTINATION ${CMAKE_INSTALL_SBINDIR}/integration_mpi)

    if(ARG_GPU)
        target_link_libraries(${ARG_TARGET} PRIVATE cstone_gpu)
        if(CSTONE_WITH_CUDA)
            target_link_libraries(${ARG_TARGET} PRIVATE CUDA::cudart)
        endif()
        if(CSTONE_WITH_HIP)
            target_link_libraries(${ARG_TARGET} PRIVATE hip::host)
            target_compile_definitions(${ARG_TARGET} PRIVATE THRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_HIP)
            set_target_properties(${ARG_TARGET} PROPERTIES LINKER_LANGUAGE CXX)
        endif()
    endif()
endfunction()
