add_subdirectory(hydro_std)
add_subdirectory(hydro_turb)
add_subdirectory(hydro_ve)

set(SPH_GPU_KERNELS positions_gpu.cu ts_groups.cu find_neighbors_gpu.cu neighborhood_gpu.cu ptypes_gpu.cu)

if (SPH_EXA_WITH_HIP)
    set_source_files_properties(${SPH_GPU_KERNELS} PROPERTIES LANGUAGE HIP)
endif ()

if (SPH_EXA_WITH_CUDA OR SPH_EXA_WITH_HIP)
    add_library(sph_kernels_gpu OBJECT ${SPH_GPU_KERNELS})
    target_include_directories(sph_kernels_gpu PRIVATE ${CSTONE_DIR} ${PROJECT_SOURCE_DIR}/include)

    add_library(sph_gpu
            $<TARGET_OBJECTS:sph_kernels_gpu>
            $<TARGET_OBJECTS:hydro_std_gpu>
            $<TARGET_OBJECTS:hydro_turb_gpu>
            $<TARGET_OBJECTS:hydro_ve_gpu>)
    set_target_properties(sph_gpu PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif ()

if (SPH_EXA_WITH_HIP)
    target_link_libraries(sph_kernels_gpu PRIVATE roc::rocthrust hip::hipcub)
endif ()
