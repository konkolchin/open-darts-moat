# Build openDARTS interpolation library -----------------------------------------
# Works both as a subdirectory of open-DARTS and standalone (also when mounted
# as a git submodule in another project: add_subdirectory(<path>/interpolation)).

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(DARTS_INTERPOLATION_STANDALONE ON)
  cmake_minimum_required(VERSION 3.26)
  project(darts_interpolation LANGUAGES C CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
else()
  set(DARTS_INTERPOLATION_STANDALONE OFF)
endif()

message(STATUS "Building openDARTS interpolation library")

# Build knobs: defined by the open-DARTS top-level CMakeLists.txt; defaults here
# keep the folder buildable on its own.
if(NOT DEFINED OPENDARTS_INTERPOLATOR_PROFILE)
  set(OPENDARTS_INTERPOLATOR_PROFILE "FULL" CACHE STRING
      "Interpolator compile profile: MINIMAL (multilinear uint64 only) or FULL (+linear uint64).")
  set_property(CACHE OPENDARTS_INTERPOLATOR_PROFILE PROPERTY STRINGS MINIMAL FULL)
endif()
if(NOT DEFINED OPENDARTS_MAX_DIMS)
  set(OPENDARTS_MAX_DIMS "8" CACHE STRING "Maximum number of OBL parameter-space dimensions.")
endif()

# Fallbacks for targets normally provided by the parent project
if(NOT TARGET opendarts_compiler_flags)
  add_library(opendarts_compiler_flags INTERFACE)
  target_compile_features(opendarts_compiler_flags INTERFACE cxx_std_20)
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(opendarts_compiler_flags INTERFACE OpenMP::OpenMP_CXX)
  endif()
endif()

if(NOT TARGET pybind11::pybind11)
  find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
  find_package(pybind11 CONFIG QUIET)
  if(NOT pybind11_FOUND)
    # Fall back to the pybind11 shipped next to this folder (open-DARTS layout);
    # otherwise set pybind11_DIR / CMAKE_PREFIX_PATH or pip install pybind11.
    set(_dip_pybind11_src ${CMAKE_CURRENT_SOURCE_DIR}/../thirdparty/pybind11)
    if(EXISTS ${_dip_pybind11_src}/CMakeLists.txt)
      add_subdirectory(${_dip_pybind11_src} ${CMAKE_CURRENT_BINARY_DIR}/_pybind11_external)
    else()
      message(FATAL_ERROR "pybind11 not found: set pybind11_DIR or CMAKE_PREFIX_PATH.")
    endif()
  endif()
endif()

# Header-only access to the interpolation interface (e.g. evaluator_iface.h) for
# consumers that do not need to link the library itself (engines, tests).
add_library(darts_interpolation_headers INTERFACE)
add_library(darts::interpolation_headers ALIAS darts_interpolation_headers)
target_include_directories(darts_interpolation_headers
  INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# Core interpolation library (OBJECT)
add_subdirectory(src)

# Helpers to build a Python module with a consumer-chosen set of (N_DIMS, N_OPS)
include(cmake/DartsInterpolatorModule.cmake)

# Default open-DARTS Python module (`interpolators`). Consumers that build their own
# module with darts_add_interpolator_ops() switch this off.
option(DARTS_INTERPOLATION_BUILD_MODULE "Build the default interpolators Python module" ON)
if(DARTS_INTERPOLATION_BUILD_MODULE)
  add_subdirectory(pybind11)
endif()

# Tests: always when standalone; inside open-DARTS only with ENABLE_TESTING
if(DARTS_INTERPOLATION_STANDALONE)
  enable_testing()
  add_subdirectory(tests)
elseif(ENABLE_TESTING)
  add_subdirectory(tests)
endif()

message(STATUS "Building openDARTS interpolation library - done!")
