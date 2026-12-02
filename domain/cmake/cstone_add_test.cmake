function(cstone_add_test name)
  set(options FAILURE_EXPECTED RUN_SERIAL)
  set(one_value_args EXECUTABLE RANKS TIMEOUT)
  cmake_parse_arguments(
    ARG "${options}" "${one_value_args}" "" ${ARGN}
  )

  if(NOT ARG_RANKS)
    set(ARG_RANKS 1)
  endif()

  if(NOT ARG_EXECUTABLE)
    set(ARG_EXECUTABLE ${name})
  endif()

  if(TARGET ${ARG_EXECUTABLE})
    set(_exe "$<TARGET_FILE:${ARG_EXECUTABLE}>")
  else()
    set(_exe "${ARG_EXECUTABLE}")
  endif()

  if(ARG_RUN_SERIAL)
    set(run_serial TRUE)
  endif()

  set(cmd ${_exe})

  separate_arguments(_preflags UNIX_COMMAND "${MPIEXEC_PREFLAGS}")
  if(ARG_RANKS GREATER 1)
    list(PREPEND cmd "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}"
       "${ARG_RANKS}" "${_preflags}"
    )
  endif()

  add_test(NAME "${name}" COMMAND ${cmd})
  if(run_serial)
    set_tests_properties("${name}" PROPERTIES RUN_SERIAL TRUE)
  endif()

  if(ARG_TIMEOUT)
    set_tests_properties("${name}" PROPERTIES TIMEOUT ${ARG_TIMEOUT})
  endif()

  if(ARG_FAILURE_EXPECTED)
    set_tests_properties("${name}" PROPERTIES WILL_FAIL TRUE)
  endif()
endfunction()
