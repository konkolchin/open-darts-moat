#include "py_globals_interpolation.h"
#include "py_evaluator_iface.h"

namespace py = pybind11;

void pybind_evaluator_iface(py::module &m)
{
  using namespace pybind11::literals;

  py::class_<property_evaluator_iface, py_property_evaluator_iface /* <--- trampoline*/> property_evaluator_iface(m, "property_evaluator_iface");
  property_evaluator_iface
      .def(py::init<>())
      //.def("evaluate", &property_evaluator_iface::evaluate, "Evaluate property value", "state"_a);
      .def("evaluate", (value_t(property_evaluator_iface::*)(const std::vector<value_t> &)) & property_evaluator_iface::evaluate, "Evaluate property value", "state"_a)
      .def("evaluate", (int (property_evaluator_iface::*)(const std::vector<value_t> &, index_t, std::vector<value_t> &)) & property_evaluator_iface::evaluate, "Evaluate property values", "states"_a, "n_blocks"_a, "values"_a);

  py::class_<operator_set_evaluator_iface, py_operator_set_evaluator_iface /* <--- trampoline*/> operator_set_evaluator_iface(m, "operator_set_evaluator_iface");
  operator_set_evaluator_iface
      .def(py::init<>())
      .def("evaluate", &operator_set_evaluator_iface::evaluate, "Evaluate operator values", "states"_a, "values"_a)
      .def("evaluate_batch", &operator_set_evaluator_iface::evaluate_batch,
           "Batch-evaluate operator values for multiple points",
           "states"_a, "n_points"_a, "values"_a, "n_ops"_a);

  py::class_<operator_set_gradient_evaluator_iface>(m, "operator_set_gradient_evaluator_iface", operator_set_evaluator_iface);

  // Python-implementable operator set with gradients (engine-facing, no interpolator);
  // see py_operator_set_gradient_evaluator_cpu. init_timer_node is inherited.
  py::class_<operator_set_gradient_evaluator_cpu, py_operator_set_gradient_evaluator_cpu /* <--- trampoline*/,
             operator_set_gradient_evaluator_iface>(m, "operator_set_gradient_evaluator_cpu")
      .def(py::init<>())
      .def("evaluate", &operator_set_gradient_evaluator_cpu::evaluate, "Evaluate operator values for one state",
           "state"_a, "values"_a)
      .def("evaluate_with_derivatives", &operator_set_gradient_evaluator_cpu::evaluate_with_derivatives,
           "Evaluate operator values and gradients for the given blocks", "states"_a, "states_idxs"_a,
           "values"_a, "derivatives"_a)
      .def("set_host_mirror_shape", &operator_set_gradient_evaluator_cpu::set_host_mirror_shape,
           "State and operator counts per block, needed when a GPU engine calls this evaluator",
           "n_dims"_a, "n_ops"_a);
}
