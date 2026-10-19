#include "py_globals_interpolation.h"
#include "op_program.hpp"
#include "operator_set_program_evaluator.hpp"

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <pybind11/numpy.h>

namespace py = pybind11;

namespace
{
using int_array = py::array_t<std::int64_t, py::array::c_style>;
using real_array = py::array_t<double, py::array::c_style>;

/**
 * @brief Entries of an integer array (any shape, C order) as int32.
 *
 * With mask_period > 0 the last entry of every mask_period entries is a gradient mask, which may also be given as
 * its unsigned 32-bit value.
 */
std::vector<int> int32_entries(const int_array &a, const char *name, const py::ssize_t mask_period = 0)
{
  const py::ssize_t n = a.size();
  const std::int64_t *src = a.data();
  std::vector<int> out(static_cast<size_t>(n));
  for (py::ssize_t i = 0; i < n; ++i)
  {
    const std::int64_t v = src[i];
    const bool is_mask = mask_period > 0 && i % mask_period == mask_period - 1;
    const std::int64_t hi = is_mask ? static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max())
                                    : static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max());
    if (v < static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::min()) || v > hi)
      throw py::value_error(std::string("op_program: ") + name + "[" + std::to_string(i) + "] = " +
                            std::to_string(v) + " does not fit in 32 bits");
    out[static_cast<size_t>(i)] = static_cast<int>(static_cast<std::uint32_t>(v));
  }
  return out;
}

/**
 * @brief Entries of a floating-point array (any shape, C order).
 */
std::vector<double> double_entries(const real_array &a)
{
  return std::vector<double>(a.data(), a.data() + a.size());
}
} // namespace

void pybind_operator_set_program(py::module &m)
{
  using namespace pybind11::literals;

  py::class_<op_program>(m, "op_program",
                         "Validated operator program: forward-mode dual-number instructions composing the engine "
                         "operators from the state and from the fields of a table at y = x[y_axes]")
      .def(py::init([](const int_array &code, const real_array &imm, const int_array &passthrough,
                       const int_array &y_axes, int n_regs, int n_vars, int n_ops, int n_fields) {
             return op_program(int32_entries(code, "code", op_program::code_width), double_entries(imm),
                               int32_entries(passthrough, "passthrough"), int32_entries(y_axes, "y_axes"), n_regs,
                               n_vars, n_ops, n_fields);
           }),
           "Validate and decode an encoded program: code (op, d, a, b, c, mask) per instruction, imm per "
           "instruction, passthrough (engine slot, field index) per entry, flattened in row-major order; raises "
           "ValueError naming the first violation",
           "code"_a, "imm"_a, "passthrough"_a, "y_axes"_a, "n_regs"_a, "n_vars"_a, "n_ops"_a, "n_fields"_a)
      .def_property_readonly("n_regs", &op_program::get_n_regs, "Number of registers")
      .def_property_readonly("n_vars", &op_program::get_n_vars, "Number of engine state variables (gradient columns)")
      .def_property_readonly("n_ops", &op_program::get_n_ops, "Number of engine operators per block")
      .def_property_readonly("n_fields", &op_program::get_n_fields, "Number of fields per table point")
      .def_property_readonly("n_instructions", &op_program::get_n_instructions, "Number of instructions")
      .def_property_readonly("n_passthrough", &op_program::get_n_passthrough, "Number of passthrough entries")
      .def_property_readonly(
          "y_axes",
          [](const op_program &p) {
            py::list out;
            for (const int y : p.get_y_axes())
              out.append(y);
            return out;
          },
          "State columns of the table coordinates")
      .def("validate", &op_program::validate, "Check the encoding again; raises ValueError on a violation")
      .def("__repr__", [](const op_program &p) {
        return "op_program(n_instructions=" + std::to_string(p.get_n_instructions()) +
               ", n_passthrough=" + std::to_string(p.get_n_passthrough()) + ", n_regs=" +
               std::to_string(p.get_n_regs()) + ", n_vars=" + std::to_string(p.get_n_vars()) +
               ", n_ops=" + std::to_string(p.get_n_ops()) + ", n_fields=" + std::to_string(p.get_n_fields()) + ")";
      });

  py::class_<operator_set_program_evaluator, operator_set_gradient_evaluator_iface>(
      m, "operator_set_program_evaluator",
      "Operator set running an operator program per block on the engine state and on the fields of a table "
      "(host entry: OpenMP CPU executor; device entry in GPU builds: CUDA kernel)")
      .def(py::init<operator_set_gradient_evaluator_iface *, const op_program &>(), py::keep_alive<1, 2>(),
           "Operator set over the fields table (kept alive by this object) and a copy of the program", "fields"_a,
           "program"_a)
      .def("evaluate", &operator_set_program_evaluator::evaluate, "Evaluate the operator values for one state",
           "state"_a, "values"_a)
      .def("evaluate_with_derivatives", &operator_set_program_evaluator::evaluate_with_derivatives,
           "Evaluate the operator values and gradients of the given blocks; returns 0, a negative code of the "
           "fields table, or -2 for a non-finite output",
           "states"_a, "states_idxs"_a, "values"_a, "derivatives"_a)
      .def("init_timer_node", &operator_set_program_evaluator::init_timer_node, "Initialize timer", "timer_node"_a)
      .def("get_n_ops", &operator_set_program_evaluator::get_n_ops, "Number of engine operators per block")
      .def_property_readonly("program", &operator_set_program_evaluator::get_program, "The operator program")
      .def_property("max_chunk_cells", &operator_set_program_evaluator::get_max_chunk_cells,
                    &operator_set_program_evaluator::set_max_chunk_cells,
                    "Upper bound on the blocks evaluated per chunk (scratch memory is proportional to it)");
}
