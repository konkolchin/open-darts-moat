#include "py_globals_interpolation.h"
#include "operator_composition_cpu_interpolator.hpp"

#include <pybind11/pybind11.h>

namespace py = pybind11;

/**
 * Expose the generic post-interpolation operator composition. Non-template
 * (runtime n_dims/n_ops), physics-free: the user prescribes the algebra in Python
 * as a recipe of sums of products; C++ only executes it (open-DARTS split).
 *
 * Recipe encoding (plain Python data, parsed here):
 *   recipe = [ (out_slot, [ (coeff, [state_axes...], [op_slots...]), ... ]), ... ]
 *
 * Sequences are converted manually because std::vector<value_t>/<index_t> are opaque
 * in this module (bind_vector), which disables automatic list conversion.
 */
void pybind_operator_composition(py::module &m)
{
  using namespace pybind11::literals;

  py::class_<operator_composition_cpu_interpolator, operator_set_gradient_evaluator_iface>(
      m, "operator_composition_cpu_interpolator",
      "Generic post-interpolation composition: rewrites selected operator slots as "
      "user-prescribed sums of products of state coordinates and interpolated slots, "
      "with exact analytic gradients (recipe = data from Python; no physics in C++)")
      .def(py::init([](operator_set_gradient_evaluator_iface *inner, int n_dims, int n_ops,
                       py::sequence recipe_py) {
             std::vector<operator_composition_cpu_interpolator::output_t> recipe;
             for (auto out_h : recipe_py)
             {
               py::sequence out = out_h.cast<py::sequence>();
               operator_composition_cpu_interpolator::output_t o;
               o.out_slot = out[0].cast<int>();
               for (auto term_h : out[1].cast<py::sequence>())
               {
                 py::sequence term = term_h.cast<py::sequence>();
                 operator_composition_cpu_interpolator::term_t t;
                 t.coeff = term[0].cast<double>();
                 for (auto a : term[1].cast<py::sequence>())
                   t.state_axes.push_back(a.cast<int>());
                 for (auto s : term[2].cast<py::sequence>())
                   t.op_slots.push_back(s.cast<int>());
                 o.terms.push_back(std::move(t));
               }
               recipe.push_back(std::move(o));
             }
             return new operator_composition_cpu_interpolator(inner, n_dims, n_ops, recipe);
           }),
           "inner"_a, "n_dims"_a, "n_ops"_a, "recipe"_a,
           py::keep_alive<1, 2>() /* wrapper keeps inner alive */)
      .def("evaluate", &operator_composition_cpu_interpolator::evaluate,
           "Evaluate composed operator values for a single state", "state"_a, "values"_a)
      .def("evaluate_with_derivatives",
           &operator_composition_cpu_interpolator::evaluate_with_derivatives,
           "Interpolate inner fields and apply the composition recipe (values + exact gradients)",
           "states"_a, "states_idxs"_a, "values"_a, "derivatives"_a)
      .def_property_readonly(
          "inner",
          [](operator_composition_cpu_interpolator &self) { return self.inner; },
          py::return_value_policy::reference_internal);
}
