# Build libtest_common ---------------------------------------------------------

# Set library files

# First the source files (private headers should also go here)
set(OD_LINEAR_SOLVERS_COMMON_SRC_FILES
  ${CMAKE_CURRENT_SOURCE_DIR}/test_common.cpp
)

# Then the public headers
set(OD_LINEAR_SOLVERS_COMMON_PUBLIC_HEADER_FILES
  ${CMAKE_CURRENT_SOURCE_DIR}/test_common.hpp
)

# Define the libtest_common library
# This is always a static library since we wish to use it internally only
add_library(linear_solvers_test_common STATIC "")

target_sources(linear_solvers_test_common
  PRIVATE
    ${OD_LINEAR_SOLVERS_COMMON_SRC_FILES}
    ${OD_LINEAR_SOLVERS_COMMON_PUBLIC_HEADER_FILES}  # if added as PUBLIC appears in all targets that link to it
)

target_link_libraries(linear_solvers_test_common
    opendarts_compiler_flags
    linear_solvers
)

# Define the include directories required internally (BUILD_INTERFACE)
# and the ones to propagate when linking to this library (INSTALL_INTERFACE)
target_include_directories(linear_solvers_test_common
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
)

# generate_tridiagonal_matrix<N> for every block size the solvers are built for
# (OD_LINSOLV_NMAX, top-level CMakeLists.txt), through the
# OD_INSTANTIATE_TEST_COMMON_FOR macro of test_common.cpp.
include(${CMAKE_SOURCE_DIR}/linear_solvers/cmake/od_emit_template_instantiations.cmake)
set(_od_test_common_gen_dir ${CMAKE_CURRENT_BINARY_DIR}/generated)
file(MAKE_DIRECTORY ${_od_test_common_gen_dir})
od_emit_template_instantiations(
  CLASS test_common
  MACRO OD_INSTANTIATE_TEST_COMMON_FOR
  MAX_N ${OD_LINSOLV_NMAX}
  OUTPUT_FILE ${_od_test_common_gen_dir}/test_common_instantiations.inc
)
target_include_directories(linear_solvers_test_common
  PRIVATE
    $<BUILD_INTERFACE:${_od_test_common_gen_dir}>
)

# Setup IDE directory structure for opendarts_linear_solvers_test_common
set_property(TARGET linear_solvers_test_common PROPERTY FOLDER "tests//common")
source_group(src FILES ${OD_LINEAR_SOLVERS_COMMON_SRC_FILES})
source_group(src FILES ${OD_LINEAR_SOLVERS_COMMON_PUBLIC_HEADER_FILES})

# ------------------------------------------------------------------------------
