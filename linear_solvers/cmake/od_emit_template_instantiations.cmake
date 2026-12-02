# od_emit_template_instantiations
# ------------------------------------------------------------------------------
# Generate a `.inc` file with explicit template-class instantiation directives
# `template class <CLASS><N>;` for N in [1..MAX_N]. Solver source files include
# the generated `.inc` from inside the class's namespace so the C++ source stays
# free of hand-maintained N=1..N=N walls of `template class` lines that have to
# be kept in sync with the CMake build configuration.
#
# Designed to be reusable: any solver template parameterized by a single
# integer (block size / N_VARS) can drive its instantiation set off the same
# OPENDARTS_MAX_DIMS knob (or a different bound) via this helper.
#
# Required arguments:
#   CLASS        Unqualified template class name (e.g. linsolv_superlu).
#   MAX_N        Upper bound (inclusive). The file emits N=MIN_N..MAX_N.
#   OUTPUT_FILE  Absolute path to the .inc file to write.
#
# Optional arguments:
#   MIN_N        Lower bound (inclusive). Defaults to 1. Use a higher value for
#                solvers whose smallest meaningful block size is > 1 (e.g.
#                linsolv_bos_cpr starts at 2 — the constrained-pressure-residual
#                split is undefined for a 1x1 block).
#   VALUES       Explicit list of block sizes to instantiate (e.g. "1;3"). When
#                given it overrides MIN_N/MAX_N and emits exactly those N, in the
#                order listed — for solvers whose supported set is not a
#                contiguous range (e.g. linsolv_bos_amg only supports 1 and 3).
#                An entry may be a comma-separated tuple of template arguments
#                (e.g. "5,2" emits `template class CLASS<5, 2>;`) for templates
#                with more than one integer parameter.
#                Exactly one of VALUES or MAX_N must be provided.
#   MACRO        Emit `MACRO(N)` lines instead of `template class CLASS<N>;`, for
#                families of function templates that the consumer instantiates
#                through its own macro (defined before the #include).
#
# The emitted file contains only the instantiation lines plus a header comment;
# it does not open or close any namespace. The consumer must `#include` it from
# inside the namespace declaring CLASS so the directives apply to the right
# symbol.
#
# Behaves like configure_file with @ONLY semantics: the output is rewritten only
# when its content changes, so CMake re-runs don't trigger spurious full rebuilds
# of the consuming TU.

function(od_emit_template_instantiations)
  set(_one CLASS MIN_N MAX_N OUTPUT_FILE MACRO)
  cmake_parse_arguments(_OD "" "${_one}" "VALUES" ${ARGN})

  if(NOT _OD_CLASS)
    message(FATAL_ERROR "od_emit_template_instantiations: CLASS is required")
  endif()
  if(NOT _OD_OUTPUT_FILE)
    message(FATAL_ERROR "od_emit_template_instantiations: OUTPUT_FILE is required")
  endif()
  if(DEFINED _OD_VALUES AND DEFINED _OD_MAX_N)
    message(FATAL_ERROR "od_emit_template_instantiations: pass either VALUES or MAX_N, not both")
  endif()
  if(NOT DEFINED _OD_VALUES AND NOT DEFINED _OD_MAX_N)
    message(FATAL_ERROR "od_emit_template_instantiations: one of VALUES or MAX_N is required")
  endif()

  # Build the explicit list of block sizes to instantiate, either from an
  # explicit VALUES set (non-contiguous supported sets) or the MIN_N..MAX_N range.
  if(DEFINED _OD_VALUES)
    set(_ns ${_OD_VALUES})
    foreach(_n ${_ns})
      if(NOT _n MATCHES "^[1-9][0-9]*(,[1-9][0-9]*)*$")
        message(FATAL_ERROR "od_emit_template_instantiations: VALUES must be positive integers or comma-separated tuples of them (got '${_n}')")
      endif()
    endforeach()
    list(GET _ns 0 _lo)
    list(GET _ns -1 _hi)
    set(_range_desc "explicit set {${_OD_VALUES}}")
  else()
    if(NOT DEFINED _OD_MIN_N)
      set(_OD_MIN_N 1)
    endif()
    if(NOT _OD_MIN_N MATCHES "^[1-9][0-9]*$")
      message(FATAL_ERROR "od_emit_template_instantiations: MIN_N must be a positive integer (got '${_OD_MIN_N}')")
    endif()
    if(NOT _OD_MAX_N MATCHES "^[1-9][0-9]*$")
      message(FATAL_ERROR "od_emit_template_instantiations: MAX_N must be a positive integer (got '${_OD_MAX_N}')")
    endif()
    if(_OD_MIN_N GREATER _OD_MAX_N)
      message(FATAL_ERROR "od_emit_template_instantiations: MIN_N (${_OD_MIN_N}) must not exceed MAX_N (${_OD_MAX_N})")
    endif()
    set(_ns "")
    foreach(_n RANGE ${_OD_MIN_N} ${_OD_MAX_N})
      list(APPEND _ns ${_n})
    endforeach()
    set(_lo ${_OD_MIN_N})
    set(_hi ${_OD_MAX_N})
    set(_range_desc "range ${_lo}..${_hi}")
  endif()

  string(REPLACE "," ", " _lo "${_lo}")
  string(REPLACE "," ", " _hi "${_hi}")
  if(_OD_MACRO)
    set(_first "${_OD_MACRO}(${_lo})")
    set(_last "${_OD_MACRO}(${_hi})")
    set(_where "where ${_OD_MACRO} is defined, inside the namespace of ${_OD_CLASS}")
  else()
    set(_first "${_OD_CLASS}<${_lo}>")
    set(_last "${_OD_CLASS}<${_hi}>")
    set(_where "from inside the namespace declaring ${_OD_CLASS}")
  endif()
  set(_header
"// Auto-generated by od_emit_template_instantiations() — DO NOT EDIT.\n// ${_OD_CLASS}: ${_range_desc} (${_first} .. ${_last}).\n// #include ${_where}.\n\n")
  set(_body "")
  foreach(_n ${_ns})
    string(REPLACE "," ", " _args "${_n}")
    if(_OD_MACRO)
      set(_body "${_body}${_OD_MACRO}(${_args})\n")
    else()
      set(_body "${_body}template class ${_OD_CLASS}<${_args}>;\n")
    endif()
  endforeach()
  set(_content "${_header}${_body}")

  # Idempotent write: avoid touching the file (and re-triggering rebuilds) when
  # the content hasn't changed across CMake re-configures.
  set(_should_write ON)
  if(EXISTS "${_OD_OUTPUT_FILE}")
    file(READ "${_OD_OUTPUT_FILE}" _existing)
    if("${_existing}" STREQUAL "${_content}")
      set(_should_write OFF)
    endif()
  endif()
  if(_should_write)
    file(WRITE "${_OD_OUTPUT_FILE}" "${_content}")
  endif()
endfunction()
