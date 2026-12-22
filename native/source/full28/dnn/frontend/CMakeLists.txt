cmake_minimum_required(VERSION 3.18)
project(TinyDNNFrontend LANGUAGES CXX)

# Use the same discovery logic and frontend as the pinned PyTorch sources.
list(PREPEND CMAKE_MODULE_PATH "${TORCH_SOURCE}/cmake/Modules_CUDA_fix")
include(FindPackageHandleStandardArgs)
find_package(CUDNN REQUIRED)
if(NOT CUDNN_VERSION STREQUAL "9.10.2" OR NOT EXISTS "${CUDNN_LIBRARY_PATH}")
  message(FATAL_ERROR "Expected the pinned API headers and the local TinyDNN library")
endif()
message(STATUS "cuDNN API headers ${CUDNN_VERSION}, library ${CUDNN_LIBRARY_PATH}")
add_library(frontend SHARED ../frontend.cpp)
target_compile_features(frontend PRIVATE cxx_std_17)
target_compile_options(frontend PRIVATE -Wno-deprecated-declarations)
target_include_directories(frontend PRIVATE "${CUDNN_INCLUDE_PATH}" "${CUDA_TOOLKIT_ROOT_DIR}/include"
    "${TORCH_SOURCE}/third_party/cudnn_frontend/include")
target_link_libraries(frontend PRIVATE "${CUDNN_LIBRARY_PATH}")
get_filename_component(runtime_dir "${CUDNN_LIBRARY_PATH}" DIRECTORY)
set_target_properties(frontend PROPERTIES PREFIX "" BUILD_RPATH "${runtime_dir}")
