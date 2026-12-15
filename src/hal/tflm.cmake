set(EMG_HAL_DIR "${CMAKE_CURRENT_LIST_DIR}/hal")
set(TFLM_ROOT "${LF_PACKAGE_DIRECTORY}/third_party/pico-tflmicro")
set(TFLM_LIB  "${LF_PACKAGE_DIRECTORY}/build/tflm/libpico-tflmicro.a")

if(NOT EXISTS "${TFLM_LIB}")
  message(FATAL_ERROR "Missing ${TFLM_LIB}. Run `make tflm` first.")
endif()

if(NOT TARGET emg_tflm)
  add_library(emg_tflm INTERFACE)
  target_sources(emg_tflm INTERFACE
    ${EMG_HAL_DIR}/emg_dsp.c
    ${EMG_HAL_DIR}/tflm_runner.cpp
  )
  target_include_directories(emg_tflm INTERFACE
    ${EMG_HAL_DIR}
    ${TFLM_ROOT}/src
    ${TFLM_ROOT}/src/third_party/ruy
    ${TFLM_ROOT}/src/third_party/gemmlowp
    ${TFLM_ROOT}/src/third_party/flatbuffers
    ${TFLM_ROOT}/src/third_party/flatbuffers/include
    ${TFLM_ROOT}/src/third_party/cmsis/CMSIS/Core/Include
    ${TFLM_ROOT}/src/third_party/cmsis_nn/Include
  )
  target_compile_definitions(emg_tflm INTERFACE
    TF_LITE_STATIC_MEMORY=1
    CMSIS_NN=1
    ARDUINO=1
  )
  target_compile_options(emg_tflm INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-O3;-fno-rtti;-fno-exceptions;-fno-threadsafe-statics>
  )
  target_link_libraries(emg_tflm INTERFACE "${TFLM_LIB}")
endif()

target_link_libraries(${LF_MAIN_TARGET} PUBLIC emg_tflm)
